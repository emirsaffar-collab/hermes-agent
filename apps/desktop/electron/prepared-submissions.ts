import { createHash } from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'

import { app, ipcMain } from 'electron'

import { writeSecretFileAtomic } from './hardening'

// Bound the prepared-submissions journal so orphaned retries from old sessions or deleted
// connections cannot accumulate indefinitely and force multi-megabyte full-file rewrites on
// every prompt send.
export const MAX_PREPARED_ENTRIES = 64
export const MAX_ENTRY_AGE_MS = 7 * 24 * 60 * 60 * 1000
// Real epoch-ms floor (~2001-09-09) so synthetic low numeric timestamps (e.g. 1970-epoch test
// fixtures) and legacy timestamp-less entries (ts === 0) are never swept by TTL unexpectedly.
export const MIN_REAL_EPOCH_MS = 1_000_000_000_000
export const MAX_JOURNAL_BYTES = 512 * 1024
// Protect recently journaled entries (e.g. an in-flight screenshot in another window) from
// byte-cap eviction while their send is still active.
export const ACTIVE_BYTE_GRACE_MS = 15 * 60 * 1000

export interface PreparedJournalLimits {
  activeGraceMs?: number
  maxAgeMs?: number
  maxBytes?: number
  now?: () => number
}

function entryTimestamp(value: unknown): number {
  if (value && typeof value === 'object') {
    const record = value as Record<string, unknown>

    if (typeof record.updatedAt === 'number' && Number.isFinite(record.updatedAt)) {return record.updatedAt}
    if (typeof record.createdAt === 'number' && Number.isFinite(record.createdAt)) {return record.createdAt}
  }

  return 0
}

function pruneJournal(
  journal: Record<string, unknown>,
  maxEntries: number,
  limits: { activeGraceMs: number; maxAgeMs: number; maxBytes: number; now: number }
): boolean {
  let changed = false

  // 1. TTL eviction — only for real millisecond epoch timestamps.
  if (limits.maxAgeMs > 0) {
    for (const key of Object.keys(journal)) {
      const ts = entryTimestamp(journal[key])

      if (ts >= MIN_REAL_EPOCH_MS && limits.now - ts > limits.maxAgeMs) {
        delete journal[key]
        changed = true
      }
    }
  }

  // 2. Entry-count LRU eviction.
  const keys = Object.keys(journal)

  if (keys.length > maxEntries) {
    const ordered = keys
      .map((key, index) => ({ index, key, ts: entryTimestamp(journal[key]) }))
      .sort((left, right) => (left.ts !== right.ts ? left.ts - right.ts : left.index - right.index))

    for (const doomed of ordered.slice(0, keys.length - maxEntries)) {
      delete journal[doomed.key]
      changed = true
    }
  }

  // 3. Byte-size eviction — drop oldest non-grace entries (including legacy ts === 0 orphans)
  //    while always preserving at least the newest entry and any active < 15m entry.
  if (limits.maxBytes > 0) {
    const remainingKeys = Object.keys(journal)

    if (remainingKeys.length > 1 && Buffer.byteLength(JSON.stringify(journal), 'utf8') > limits.maxBytes) {
      const ordered = remainingKeys
        .map((key, index) => ({ index, key, ts: entryTimestamp(journal[key]) }))
        .sort((left, right) => (left.ts !== right.ts ? left.ts - right.ts : left.index - right.index))

      const newestKey = ordered[ordered.length - 1]!.key
      let retainedCount = remainingKeys.length

      for (const candidate of ordered) {
        if (retainedCount <= 1 || candidate.key === newestKey) {break}

        const inActiveGrace =
          candidate.ts >= MIN_REAL_EPOCH_MS &&
          limits.now - candidate.ts < limits.activeGraceMs

        if (inActiveGrace) {continue}

        delete journal[candidate.key]
        retainedCount -= 1
        changed = true

        if (Buffer.byteLength(JSON.stringify(journal), 'utf8') <= limits.maxBytes) {break}
      }
    }
  }

  return changed
}

// Match localStorage's origin isolation; destination keys additionally carry
// connection/profile/session authority. No renderer-provided filesystem paths.
export function preparedJournal(
  userData: string,
  origin: string,
  maxEntries = MAX_PREPARED_ENTRIES,
  options?: PreparedJournalLimits
) {
  const file = path.join(userData, `prepared-submissions-${createHash('sha256').update(origin).digest('hex')}.json`)
  const currentLimits = () => ({
    activeGraceMs: options?.activeGraceMs ?? ACTIVE_BYTE_GRACE_MS,
    maxAgeMs: options?.maxAgeMs ?? MAX_ENTRY_AGE_MS,
    maxBytes: options?.maxBytes ?? MAX_JOURNAL_BYTES,
    now: (options?.now ?? Date.now)()
  })

  const persist = (journal: Record<string, unknown>) => {
    fs.mkdirSync(userData, { recursive: true })
    // Same private atomic replacement used for native connection settings.
    // Return only after write+rename: process termination cannot lose an ACKed
    // entry to Chromium's deferred localStorage commit. Not a power-loss promise.
    writeSecretFileAtomic(file, JSON.stringify(journal), { encoding: 'utf8' })
  }

  const read = (): Record<string, unknown> => {
    let raw: string

    try {
      raw = fs.readFileSync(file, 'utf8')
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'ENOENT') {return {}}
      throw error
    }

    try {
      const parsed: unknown = JSON.parse(raw)

      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
        const journal = parsed as Record<string, unknown>

        if (pruneJournal(journal, maxEntries, currentLimits())) {
          try {
            persist(journal)
          } catch (error) {
            console.warn(`[prepared-submissions] skipped startup trim persist for ${path.basename(file)}`, error)
          }
        }

        return journal
      }
    } catch { /* quarantined below */ }

    // A torn/garbled journal (crash mid-write on a filesystem without atomic rename, disk
    // corruption) is unrecoverable as JSON. Throwing here blocked every later send of the origin,
    // since each send must journal first. Move it aside with its bytes intact for diagnosis; its
    // uncertain entries are lost to automatic retry, which only ever was an explicit user action.
    fs.renameSync(file, `${file}.corrupt-${Date.now()}`)
    console.warn(`[prepared-submissions] quarantined unreadable journal ${path.basename(file)}`)

    return {}
  }

  const write = (journal: Record<string, unknown>, key: string, entry: unknown | null) => {
    delete journal[key]
    if (entry !== null) {
      Object.defineProperty(journal, key, { value: entry, enumerable: true, configurable: true })
    }

    pruneJournal(journal, maxEntries, currentLimits())
    persist(journal)
  }

  return {
    read,
    update(key: string, entry: unknown | null) {
      write(read(), key, entry)
    },
    /** Replace `key` only while it still holds exactly `expected` (null = absent): create-if-absent
     *  and compare-and-delete in one synchronous main-process step, so windows sharing the origin's
     *  journal cannot interleave between the check and the write. Returns the record now stored. */
    compareAndSet(key: string, expected: unknown | null, entry: unknown | null): { applied: boolean; current: unknown | null } {
      const journal = read()
      const current = Object.hasOwn(journal, key) ? journal[key] : null

      if (JSON.stringify(current) !== JSON.stringify(expected)) {return { applied: false, current }}
      write(journal, key, entry)

      return { applied: true, current: entry }
    }
  }
}

export function registerPreparedSubmissions() {
  const store = (event: Electron.IpcMainInvokeEvent) =>
    preparedJournal(app.getPath('userData'), new URL(event.senderFrame!.url).origin)

  ipcMain.handle('hermes:prepared-submissions:read', event => JSON.stringify(store(event).read()))
  ipcMain.handle('hermes:prepared-submissions:update', (event, key: string, entry: string | null) => {
    if (typeof key !== 'string' || (entry !== null && typeof entry !== 'string')) {
      throw new Error('Invalid prepared submission')
    }

    store(event).update(key, entry === null ? null : JSON.parse(entry))
  })
  ipcMain.handle('hermes:prepared-submissions:compare-and-set', (event, key: string, expected: string | null, entry: string | null) => {
    if (typeof key !== 'string' || [expected, entry].some(value => value !== null && typeof value !== 'string')) {
      throw new Error('Invalid prepared submission comparison')
    }

    const parse = (value: string | null) => value === null ? null : JSON.parse(value)
    const { applied, current } = store(event).compareAndSet(key, parse(expected), parse(entry))

    return { applied, current: current === null ? null : JSON.stringify(current) }
  })
}
