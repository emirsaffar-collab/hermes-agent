import { describe, expect, it } from 'vitest'

import {
  DUPLICATE_PROMPT_CONFIRM_TTL_MS,
  DUPLICATE_PROMPT_HISTORY_LIMIT,
  DUPLICATE_PROMPT_WINDOW_MS,
  DuplicatePromptGuard
} from './duplicate-prompt-guard'

const PROMPT_A = 'rca full pipeline and go, handle it all without me'
const PROMPT_B = 'check store 614 router logs and summarize root cause'

describe('DuplicatePromptGuard', () => {
  it('warns on direct repeat within 120s and allows immediate second-Enter override within 25s', () => {
    const guard = new DuplicatePromptGuard()
    const t0 = 1_798_000_000_000

    expect(guard.check('sess-1', PROMPT_A, { now: t0 })).toBe('allow')
    guard.record('sess-1', PROMPT_A, { now: t0 })

    // Whitespace-normalized repeat 5s later warns
    expect(guard.check('sess-1', `  ${PROMPT_A}   `, { now: t0 + 5_000 })).toBe('warn')

    // Second Enter 2s later overrides
    expect(guard.check('sess-1', PROMPT_A, { now: t0 + 7_000 })).toBe('allow')
    guard.record('sess-1', PROMPT_A, { now: t0 + 7_000 })
  })

  it('catches alternating A -> B -> A duplicate-paste sweeps within the same session', () => {
    const guard = new DuplicatePromptGuard()
    const t0 = 1_798_000_000_000

    guard.record('sess-1', PROMPT_A, { now: t0 })
    expect(guard.check('sess-1', PROMPT_B, { now: t0 + 3_000 })).toBe('allow')
    guard.record('sess-1', PROMPT_B, { now: t0 + 3_000 })

    // Pasting A again after B still triggers warn
    expect(guard.check('sess-1', PROMPT_A, { now: t0 + 6_000 })).toBe('warn')
  })

  it('re-warns if confirmation TTL (25s) expires before the second Enter', () => {
    const guard = new DuplicatePromptGuard()
    const t0 = 1_798_000_000_000

    guard.record('sess-1', PROMPT_A, { now: t0 })
    expect(guard.check('sess-1', PROMPT_A, { now: t0 + 5_000 })).toBe('warn')

    // Past 25s confirm TTL, still warns instead of silently firing
    expect(guard.check('sess-1', PROMPT_A, { now: t0 + 5_000 + DUPLICATE_PROMPT_CONFIRM_TTL_MS + 1000 })).toBe('warn')
  })

  it('allows short commands (< 24 chars), slash commands, attachments, different sessions, and expired entries', () => {
    const guard = new DuplicatePromptGuard()
    const t0 = 1_798_000_000_000

    // Short commands never warn
    for (const short of ['go', 'rca', 'wrap', 'yes, proceed please']) {
      guard.record('sess-1', short, { now: t0 })
      expect(guard.check('sess-1', short, { now: t0 + 1_000 })).toBe('allow')
    }

    // Slash commands >= 24 chars never warn
    const longSlash = '/compress keep all verified database receipts and paths'
    guard.record('sess-1', longSlash, { now: t0 })
    expect(guard.check('sess-1', longSlash, { now: t0 + 1_000 })).toBe('allow')

    // Attachments bypass the guard
    guard.record('sess-1', PROMPT_A, { now: t0 })
    expect(guard.check('sess-1', PROMPT_A, { hasAttachments: true, now: t0 + 1_000 })).toBe('allow')

    // Different session scope never warns
    expect(guard.check('sess-2', PROMPT_A, { now: t0 + 1_000 })).toBe('allow')

    // Past 120s window, same prompt is allowed again
    expect(guard.check('sess-1', PROMPT_A, { now: t0 + DUPLICATE_PROMPT_WINDOW_MS + 1_000 })).toBe('allow')
  })

  it('caps per-session history at 8 prompts (evicts oldest)', () => {
    const guard = new DuplicatePromptGuard()
    const t0 = 1_798_000_000_000

    for (let i = 0; i < DUPLICATE_PROMPT_HISTORY_LIMIT + 2; i += 1) {
      guard.record('sess-1', `distinct long prompt number ${i} for ring buffer check`, { now: t0 + i * 1_000 })
    }

    // Entry 0 was evicted by ring cap -> allowed
    expect(
      guard.check('sess-1', 'distinct long prompt number 0 for ring buffer check', { now: t0 + 20_000 })
    ).toBe('allow')

    // Entry 9 is still inside the last 8 -> warns
    expect(
      guard.check('sess-1', 'distinct long prompt number 9 for ring buffer check', { now: t0 + 20_000 })
    ).toBe('warn')
  })
})
