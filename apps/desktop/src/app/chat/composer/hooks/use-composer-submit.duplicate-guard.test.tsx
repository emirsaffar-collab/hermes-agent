// @vitest-environment jsdom
import { act, renderHook, waitFor } from '@testing-library/react'
import { createRef } from 'react'
import { describe, expect, it, vi } from 'vitest'

import { $notifications, clearNotifications } from '@/store/notifications'

import { useComposerSubmit } from './use-composer-submit'

const LONG_PROMPT = 'rca full pipeline and go, handle it all without me'

function setupHook(initialText: string, onSubmit = vi.fn(async () => true)) {
  const draftRef = { current: initialText }
  const clearDraft = vi.fn(() => {
    draftRef.current = ''
  })
  const focusInput = vi.fn()
  const draftScopeRef = { current: 'sess-dup-1' as string | null }
  const activeQueueSessionKeyRef = { current: 'sess-dup-1' as string | null }

  const hook = renderHook(() =>
    useComposerSubmit({
      activeQueueSessionKey: 'sess-dup-1',
      activeQueueSessionKeyRef,
      attachments: [],
      backendTransition: null,
      busy: false,
      busyInputMode: 'interrupt',
      clearDraft,
      compacting: false,
      connectionUnusable: false,
      disabled: false,
      draftRef,
      draftScopeRef,
      drainNextQueued: vi.fn(async () => true),
      editorRef: createRef<HTMLDivElement>(),
      exitQueuedEdit: vi.fn(),
      focusInput,
      inputDisabled: false,
      loadIntoComposer: vi.fn(),
      onCancel: vi.fn(),
      onSteer: vi.fn(async () => true),
      onSteerHidden: vi.fn(async () => true),
      onSubmit,
      queueCurrentDraft: vi.fn(async () => true),
      queueEdit: null,
      queuedPrompts: [],
      sessionId: 'sess-dup-1',
      sessionLoading: false,
      setComposerText: vi.fn(),
      stashAt: vi.fn()
    })
  )

  return { clearDraft, draftRef, focusInput, hook, onSubmit }
}

describe('useComposerSubmit duplicate prompt confirmation guard', () => {
  it('warns on accidental duplicate paste, keeps draft + focus, and overrides on second Enter', async () => {
    clearNotifications()
    const { clearDraft, draftRef, focusInput, hook, onSubmit } = setupHook(LONG_PROMPT)

    // 1st send succeeds and records prompt once accepted
    act(() => {
      hook.result.current.submitDraft()
    })
    await waitFor(() => expect(onSubmit).toHaveBeenCalledTimes(1))
    expect(clearDraft).toHaveBeenCalledTimes(1)

    // User accidentally pastes the exact same prompt again and hits Enter -> warns, draft preserved, input focused
    draftRef.current = LONG_PROMPT
    focusInput.mockClear()
    act(() => {
      hook.result.current.submitDraft()
    })
    expect(onSubmit).toHaveBeenCalledTimes(1)
    expect(draftRef.current).toBe(LONG_PROMPT)
    expect(focusInput).toHaveBeenCalled()
    expect($notifications.get().some(n => n.title === 'Same prompt just sent')).toBe(true)

    // Pressing Enter a second time within 25s overrides and sends
    act(() => {
      hook.result.current.submitDraft()
    })
    await waitFor(() => expect(onSubmit).toHaveBeenCalledTimes(2))
  })

  it('does not record rejected submissions so retrying a failed send never warns', async () => {
    clearNotifications()
    let calls = 0
    const onSubmit = vi.fn(async () => {
      calls += 1

      return calls > 1
    })
    const { draftRef, hook } = setupHook(LONG_PROMPT, onSubmit)

    // 1st send is rejected (returns false)
    act(() => {
      hook.result.current.submitDraft()
    })
    await waitFor(() => expect(onSubmit).toHaveBeenCalledTimes(1))

    // Retrying immediately goes straight through without warning
    draftRef.current = LONG_PROMPT
    act(() => {
      hook.result.current.submitDraft()
    })
    await waitFor(() => expect(onSubmit).toHaveBeenCalledTimes(2))
    expect($notifications.get().some(n => n.title === 'Same prompt just sent')).toBe(false)
  })
})
