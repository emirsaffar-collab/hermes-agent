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
