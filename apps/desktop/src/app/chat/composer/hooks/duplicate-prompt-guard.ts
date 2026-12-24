// Per-session rolling ring buffer that catches accidental duplicate prompt pastes (both direct
// A -> A repeats and alternating A -> B -> A sweeps across rapid pastes) without blocking short
// commands, slash commands, or attachment sends. First repeat warns inline and keeps the draft
// focused; pressing Enter again within the confirmation TTL overrides immediately.

export const DUPLICATE_PROMPT_MIN_CHARS = 24
export const DUPLICATE_PROMPT_WINDOW_MS = 120_000
export const DUPLICATE_PROMPT_HISTORY_LIMIT = 8
export const DUPLICATE_PROMPT_CONFIRM_TTL_MS = 25_000
const MAX_SCOPES = 64

export interface DuplicateCheckOptions {
  hasAttachments?: boolean
  now?: number
}

interface RecentEntry {
  at: number
  normalized: string
}

interface ArmedConfirm {
  at: number
  normalized: string
}

interface ScopeState {
  armed: ArmedConfirm | null
  history: RecentEntry[]
}

export function normalizePromptForDuplicateCheck(text: string): string {
  return text.trim().replace(/\s+/g, ' ')
}

function isGuardedPrompt(normalized: string, hasAttachments: boolean): boolean {
  if (hasAttachments) {
    return false
  }

  if (normalized.length < DUPLICATE_PROMPT_MIN_CHARS) {
    return false
  }

  if (normalized.startsWith('/')) {
    return false
  }

  return true
}

export class DuplicatePromptGuard {
  private readonly scopes = new Map<string, ScopeState>()

  check(scopeKey: string, text: string, opts?: DuplicateCheckOptions): 'allow' | 'warn' {
    const now = opts?.now ?? Date.now()
    const hasAttachments = Boolean(opts?.hasAttachments)
    const normalized = normalizePromptForDuplicateCheck(text)
    const state = this.scopes.get(scopeKey)

    if (!isGuardedPrompt(normalized, hasAttachments)) {
      if (state) {
        state.armed = null
      }

      return 'allow'
    }

    if (!state) {
      return 'allow'
    }

    this.pruneHistory(state, now)

    if (
      state.armed &&
      state.armed.normalized === normalized &&
      now - state.armed.at <= DUPLICATE_PROMPT_CONFIRM_TTL_MS
    ) {
      state.armed = null

      return 'allow'
    }

    const recentlySent = state.history.some(entry => entry.normalized === normalized)

    if (recentlySent) {
      state.armed = { at: now, normalized }

      return 'warn'
    }

    state.armed = null

    return 'allow'
  }

  record(scopeKey: string, text: string, opts?: DuplicateCheckOptions): void {
    const now = opts?.now ?? Date.now()
    const hasAttachments = Boolean(opts?.hasAttachments)
    const normalized = normalizePromptForDuplicateCheck(text)

    if (!isGuardedPrompt(normalized, hasAttachments)) {
      return
    }

    let state = this.scopes.get(scopeKey)

    if (!state) {
      state = { armed: null, history: [] }
    } else {
      // Refresh LRU order
      this.scopes.delete(scopeKey)
    }

    this.scopes.set(scopeKey, state)
    this.pruneHistory(state, now)

    state.history = state.history.filter(entry => entry.normalized !== normalized)
    state.history.push({ at: now, normalized })

    if (state.history.length > DUPLICATE_PROMPT_HISTORY_LIMIT) {
      state.history = state.history.slice(state.history.length - DUPLICATE_PROMPT_HISTORY_LIMIT)
    }

    state.armed = null

    if (this.scopes.size > MAX_SCOPES) {
      const oldestKey = this.scopes.keys().next().value

      if (oldestKey !== undefined) {
        this.scopes.delete(oldestKey)
      }
    }
  }

  clearArmed(scopeKey: string): void {
    const state = this.scopes.get(scopeKey)

    if (state) {
      state.armed = null
    }
  }

  reset(): void {
    this.scopes.clear()
  }

  private pruneHistory(state: ScopeState, now: number): void {
    state.history = state.history.filter(entry => now - entry.at <= DUPLICATE_PROMPT_WINDOW_MS)
  }
}

export const composerDuplicateGuard = new DuplicatePromptGuard()
