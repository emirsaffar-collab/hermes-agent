import { createHash } from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'

import { app, ipcMain } from 'electron'

import { type SecretFileAsyncOptions, writeSecretFileAtomic, writeSecretFileAtomicAsync } from './hardening'

interface JournalChange {
  applied: boolean
  current: unknown | null
}

// One operation at a time per journal file, for the platform whose writes yield: the read-check-write
// steps of windows sharing an origin's journal are ordered here instead of by a blocked event loop.
const journalTails = new Map<string, Promise<unknown>>()

/** Journal operations still running, for a quit to wait on while the windows can still be answered. */
export const pendingSubmissionWrites = (): ReadonlyMap<string, Promise<unknown>> => journalTails

function inJournalOrder<T>(file: string, operation: () => Promise<T> | T): Promise<T> {
  const result = (journalTails.get(file) ?? Promise.resolve()).then(operation)

  // A failed operation is its caller's to report; the next one still runs.
  const tail = result
    .catch(() => undefined)
    .then(() => {
      if (journalTails.get(file) === tail) {journalTails.delete(file)}
    })

  journalTails.set(file, tail)

  return result
}

interface PendingChange {
  args: [key: string, entry: unknown | null, expected?: { value: unknown | null }]
  /** Set when the change was finished in line because the app is ending. */
  result?: JournalChange
  /** The journal text being written, once this change's turn has come. */
  text?: string
}

// Changes the IPC handlers accepted that are not on disk yet, oldest first, with how to finish them.
const pendingJournals = new Map<string, { changes: Set<PendingChange>; finish: (changes: Set<PendingChange>) => void }>()
const appEnding = new AbortController()

/** Put every accepted change on disk before returning, and serve later ones in line. For the last
 *  moment of the process, where nothing asynchronous completes: one blocking write per journal. */
function finishPendingJournals(): void {
  appEnding.abort()

  for (const [file, { changes, finish }] of pendingJournals) {
    try {
      finish(changes)
    } catch (error) {
      console.error(`[prepared-submissions] could not finish ${path.basename(file)}: ${String(error)}`)
    }
  }

  pendingJournals.clear()
}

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
  maxEntriesOrOptions: number | (SecretFileAsyncOptions & PreparedJournalLimits) = MAX_PREPARED_ENTRIES,
  maybeOptions: SecretFileAsyncOptions & PreparedJournalLimits = {}
) {
  const maxEntries = typeof maxEntriesOrOptions === 'number' ? maxEntriesOrOptions : MAX_PREPARED_ENTRIES
  const options = typeof maxEntriesOrOptions === 'number' ? maybeOptions : maxEntriesOrOptions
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

  /** `journal` with `key` replaced, or left alone when `expected` is given and is not what it holds. */
  const apply = (journal: Record<string, unknown>, ...[key, entry, expected]: PendingChange['args']): JournalChange => {
    const current = Object.hasOwn(journal, key) ? journal[key] : null

    if (expected && JSON.stringify(current) !== JSON.stringify(expected.value)) {return { applied: false, current }}

    delete journal[key]
    if (entry !== null) {
      Object.defineProperty(journal, key, { value: entry, enumerable: true, configurable: true })
    }

    pruneJournal(journal, maxEntries, currentLimits())
    fs.mkdirSync(userData, { recursive: true })

    return { applied: true, current: entry }
  }

  // Same private atomic replacement used for native connection settings.
  // Return only after write+rename: process termination cannot lose an ACKed
  // entry to Chromium's deferred localStorage commit. Not a power-loss promise.
  const changeSync = (...args: PendingChange['args']): JournalChange => {
    const journal = read()
    const result = apply(journal, ...args)

    if (result.applied) {writeSecretFileAtomic(file, JSON.stringify(journal), { encoding: 'utf8' })}

    return result
  }

  const changeInOrder = async (...args: PendingChange['args']): Promise<JournalChange> => {
    if (appEnding.signal.aborted) {return changeSync(...args)}

    const pending: PendingChange = { args }
    const { changes } = pendingJournals.get(file) ?? { changes: new Set<PendingChange>() }
    pendingJournals.set(file, { changes: changes.add(pending), finish })

    return inJournalOrder(file, async () => {
      try {
        if (pending.result) {return pending.result}

        const journal = read()
        const result = apply(journal, ...args)

        if (result.applied) {
          pending.text = JSON.stringify(journal)
          await writeSecretFileAtomicAsync(file, pending.text, { ...options, encoding: 'utf8', signal: appEnding.signal })
        }

        return result
      } finally {
        changes.delete(pending)
      }
    })
  }

  const finish = (changes: Set<PendingChange>): void => {
    const writing = [...changes].find(change => change.text !== undefined)
    const journal = writing ? JSON.parse(writing.text!) : read()
    let changed = Boolean(writing)

    for (const change of changes) {
      if (change !== writing) {
        change.result = apply(journal, ...change.args)
        changed ||= change.result.applied
      }
    }

    if (changed) {writeSecretFileAtomic(file, JSON.stringify(journal), { encoding: 'utf8' })}
  }

  return {
    read,
    update(key: string, entry: unknown | null) {
      changeSync(key, entry)
    },
    /** Replace `key` only while it still holds exactly `expected` (null = absent): create-if-absent
     *  and compare-and-delete in one main-process step, so windows sharing the origin's journal
     *  cannot interleave between the check and the write. Returns the record now stored. */
    compareAndSet: (key: string, expected: unknown | null, entry: unknown | null): JournalChange =>
      changeSync(key, entry, { value: expected }),
    /** The operations the IPC handlers serve, resolved once they are on disk. Every send writes here
     *  at least twice, and on Windows each write starts `icacls`: run in line, that process start
     *  (seconds under antivirus) froze every window. A change still waiting when the app ends is
     *  finished in line (finishPendingJournals). Elsewhere owner-only is a chmod, done in line. */
    served:
      (options.platform || process.platform) === 'win32'
        ? {
            read: () => inJournalOrder(file, read),
            change: changeInOrder
          }
        : { read: async () => read(), change: async (...args: PendingChange['args']) => changeSync(...args) }
  }
}

export function registerPreparedSubmissions() {
  const store = (event: Electron.IpcMainInvokeEvent) =>
    preparedJournal(app.getPath('userData'), new URL(event.senderFrame!.url).origin).served

  // Every exit reaches `quit`: app.quit(), and the app.exit() of an in-app relaunch, which skips
  // before-quit and will-quit. Windows shutdown or sign-out may end the process without it.
  app.on('quit', finishPendingJournals)
  app.on('browser-window-created', (_event, window) => {
    window.on('session-end', finishPendingJournals)
  })

  ipcMain.handle('hermes:prepared-submissions:read', async event => JSON.stringify(await store(event).read()))
  ipcMain.handle('hermes:prepared-submissions:update', async (event, key: string, entry: string | null) => {
    if (typeof key !== 'string' || (entry !== null && typeof entry !== 'string')) {
      throw new Error('Invalid prepared submission')
    }

    await store(event).change(key, entry === null ? null : JSON.parse(entry))
  })
  ipcMain.handle('hermes:prepared-submissions:compare-and-set', async (event, key: string, expected: string | null, entry: string | null) => {
    if (typeof key !== 'string' || [expected, entry].some(value => value !== null && typeof value !== 'string')) {
      throw new Error('Invalid prepared submission comparison')
    }

    const parse = (value: string | null) => value === null ? null : JSON.parse(value)
    const { applied, current } = await store(event).change(key, parse(entry), { value: parse(expected) })

    return { applied, current: current === null ? null : JSON.stringify(current) }
  })
}
