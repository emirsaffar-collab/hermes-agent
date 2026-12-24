import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { expect, test, vi } from 'vitest'
vi.mock('electron', () => ({ app: {}, ipcMain: {} }))
import { preparedJournal } from './prepared-submissions'

test('acknowledged journal mutations survive reopening with exact payload and origin isolation', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'prepared-journal-'))

  try {
    const origin = 'http://localhost:5174'
    const key = JSON.stringify(['remote', 'profile-a', 'stored-a'])
    const entry = { id: 'id-a', text: 'Ω 👩🏽‍💻 e\u0301\n  []', attachments: [{ id: 'asset', path: '/tmp/Ω' }], params: { session_id: 'live-a' } }
    preparedJournal(dir, origin).update(key, entry)
    preparedJournal(dir, origin).update('other-profile', { id: 'id-b' })
    expect(preparedJournal(dir, origin).read()[key]).toEqual(entry)
    expect(preparedJournal(dir, 'http://other:5174').read()).toEqual({})
    preparedJournal(dir, origin).update(key, null)
    expect(preparedJournal(dir, origin).read()).toEqual({ 'other-profile': { id: 'id-b' } })
  } finally {
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

test('a corrupt journal is quarantined with its bytes kept, and the origin can send again', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'prepared-journal-'))

  try {
    const origin = 'http://localhost:5174'
    preparedJournal(dir, origin).update('kept', { id: 'id-a' })
    const [file] = fs.readdirSync(dir).map(name => path.join(dir, name))
    fs.writeFileSync(file, '{"kept":{"id":"id-')

    expect(preparedJournal(dir, origin).read()).toEqual({})
    preparedJournal(dir, origin).update('next', { id: 'id-b' })
    expect(preparedJournal(dir, origin).read()).toEqual({ next: { id: 'id-b' } })
    const aside = fs.readdirSync(dir).filter(name => name.includes('.corrupt-'))
    expect(aside.map(name => fs.readFileSync(path.join(dir, name), 'utf8'))).toEqual(['{"kept":{"id":"id-'])
  } finally {
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

test('bounds retained entries on write and auto-prunes oversized existing journals on read', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'prepared-journal-cap-'))

  try {
    const origin = 'http://localhost:5174'
    const journal = preparedJournal(dir, origin, 3)

    for (let i = 1; i <= 5; i += 1) {
      journal.update(`k${i}`, { createdAt: i * 1000, text: `msg-${i}` })
    }

    expect(Object.keys(journal.read()).sort()).toEqual(['k3', 'k4', 'k5'])

    const files = fs.readdirSync(dir).filter(name => name.startsWith('prepared-submissions-'))
    const legacy: Record<string, unknown> = {}
    for (let i = 1; i <= 10; i += 1) {
      legacy[`old-${i}`] = { createdAt: i * 100, text: `legacy-${i}` }
    }
    fs.writeFileSync(path.join(dir, files[0]!), JSON.stringify(legacy), 'utf8')

    expect(Object.keys(journal.read()).sort()).toEqual(['old-10', 'old-8', 'old-9'])

    const lru = preparedJournal(dir, 'http://lru:5174', 2)
    lru.update('oldest', { text: 'a' })
    lru.update('second', { text: 'b' })
    lru.update('oldest', { text: 'a-retried' })
    lru.update('newest', { text: 'c' })
    expect(Object.keys(lru.read())).toEqual(['oldest', 'newest'])
    const onDisk = JSON.parse(fs.readFileSync(path.join(dir, files[0]!), 'utf8'))
    expect(Object.keys(onDisk).sort()).toEqual(['old-10', 'old-8', 'old-9'])
  } finally {
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

test('auto-prunes oversized legacy ts===0 orphans and real-epoch TTL entries while protecting active screenshots', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'prepared-journal-bytes-'))
  const now = 1_798_000_000_000

  try {
    const origin = 'http://localhost:5174'
    const journal = preparedJournal(dir, origin, 64, { now: () => now })

    // Seed a legacy timestamp-less 1.2 MB entry + a small recent entry directly on disk
    journal.update('seed', { text: 'init' })
    const [file] = fs.readdirSync(dir).map(name => path.join(dir, name))
    const oversizedLegacy = {
      'legacy-orphan': { id: 'big-old', text: 'x'.repeat(1_200_000) },
      'recent-small': { id: 'small-1', text: 'hello' }
    }
    fs.writeFileSync(file!, JSON.stringify(oversizedLegacy), 'utf8')

    // On read(), the 1.2 MB legacy orphan is evicted and persisted down below 512 KiB
    const afterRead = journal.read()
    expect(Object.keys(afterRead)).toEqual(['recent-small'])
    expect(fs.statSync(file!).size).toBeLessThan(1024)

    // Real-epoch TTL: > 7 days old evicted, < 7 days old kept
    const eightDaysMs = 8 * 24 * 60 * 60 * 1000
    const twoDaysMs = 2 * 24 * 60 * 60 * 1000
    const ttlJournal = preparedJournal(dir, 'http://ttl:5174', 64, { now: () => now })
    ttlJournal.update('expired', { createdAt: now - eightDaysMs, text: 'stale' })
    ttlJournal.update('fresh', { createdAt: now - twoDaysMs, text: 'valid' })
    expect(Object.keys(ttlJournal.read())).toEqual(['fresh'])

    // Active multi-window grace (< 15m): Window A writes 600 KB screenshot, Window B writes 200 B 5s later -> BOTH kept
    let clock = now
    const multiWindow = preparedJournal(dir, 'http://multi:5174', 64, { now: () => clock })
    multiWindow.update('win-a-shot', { createdAt: clock, text: 's'.repeat(600_000) })
    clock += 5_000
    multiWindow.update('win-b-msg', { createdAt: clock, text: 'short follow-up' })
    expect(Object.keys(multiWindow.read()).sort()).toEqual(['win-a-shot', 'win-b-msg'])

    // Once past 15m grace, the oversized inactive entry IS evicted while win-b-msg stays
    clock += 16 * 60 * 1000
    expect(Object.keys(multiWindow.read())).toEqual(['win-b-msg'])

    // Single oversized entry is always preserved on read() and write()
    const singleBig = preparedJournal(dir, 'http://single:5174', 64, { now: () => now })
    singleBig.update('only-entry', { createdAt: now - 30 * 60 * 1000, text: 'z'.repeat(600_000) })
    expect(Object.keys(singleBig.read())).toEqual(['only-entry'])
  } finally {
    fs.rmSync(dir, { recursive: true, force: true })
  }
})
