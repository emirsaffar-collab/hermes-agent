import type { GatewayEvent } from '@hermes/shared'
import { cleanup, render, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const { normalizeOrLocalPreviewTarget, openPreview, reachablePreviewUrl } = vi.hoisted(() => ({
  normalizeOrLocalPreviewTarget: vi.fn(),
  openPreview: vi.fn(),
  reachablePreviewUrl: vi.fn(async (url: string) => url)
}))

vi.mock('@/lib/local-preview', () => ({ normalizeOrLocalPreviewTarget }))
vi.mock('@/lib/preview-reach', () => ({ reachablePreviewUrl }))
vi.mock('@/store/preview', async importOriginal => {
  const actual = await importOriginal<typeof import('@/store/preview')>()

  return {
    ...actual,
    openPreview
  }
})

import { createClientSessionState } from '@/lib/chat-runtime'
import { $activeSessionId, $currentCwd, $selectedStoredSessionId, $sessions } from '@/store/session'
import { dropSessionState, publishSessionState } from '@/store/session-states'
import type { SessionInfo } from '@/types/hermes'

import { usePreviewRouting } from './use-preview-routing'

describe('usePreviewRouting preview.open background queueing', () => {
  let dispatch: ((event: GatewayEvent) => void) | null = null
  const baseHandleGatewayEvent = vi.fn()
  const requestGateway = vi.fn(async () => ({}))

  function Harness() {
    const routing = usePreviewRouting({
      baseHandleGatewayEvent,
      currentCwd: '/prop/cwd',
      requestGateway: requestGateway as <T = unknown>(method: string, params?: Record<string, unknown>) => Promise<T>
    })
    dispatch = routing.handleDesktopGatewayEvent

    return null
  }

  beforeEach(() => {
    vi.clearAllMocks()
    dispatch = null
    $activeSessionId.set('rt-fg-1')
    $selectedStoredSessionId.set('stored-fg-1')
    $currentCwd.set('/focused/cwd')
    $sessions.set([
      { id: 'stored-fg-1', profile: 'default' } as SessionInfo,
      { id: 'stored-bg-1', profile: 'work' } as SessionInfo
    ])
    publishSessionState('rt-fg-1', {
      ...createClientSessionState(),
      storedSessionId: 'stored-fg-1'
    })
    publishSessionState('rt-bg-1', {
      ...createClientSessionState(),
      storedSessionId: 'stored-bg-1'
    })

    normalizeOrLocalPreviewTarget.mockResolvedValue({
      kind: 'file',
      label: 'board.html',
      path: '/remote/board.html',
      previewKind: 'html',
      source: '/remote/board.html',
      url: 'file:///remote/board.html'
    })
  })

  afterEach(() => {
    cleanup()
    dropSessionState('rt-fg-1')
    dropSessionState('rt-bg-1')
    $sessions.set([])
    $activeSessionId.set(null)
    $selectedStoredSessionId.set(null)
    $currentCwd.set('')
  })

  it('queues background preview.open for an off-screen session with a known stored owner', async () => {
    render(<Harness />)
    dispatch?.({
      payload: { label: 'Board', url: '/remote/board.html' },
      session_id: 'rt-bg-1',
      type: 'preview.open'
    } as GatewayEvent)

    await waitFor(() => expect(openPreview).toHaveBeenCalledTimes(1))
    expect(normalizeOrLocalPreviewTarget).toHaveBeenCalledWith('/remote/board.html', undefined, {
      sessionId: 'rt-bg-1'
    })
    expect(openPreview).toHaveBeenCalledWith(
      expect.objectContaining({ label: 'Board', path: '/remote/board.html' }),
      'stored-bg-1',
      'rt-bg-1',
      'work',
      { background: true }
    )
  })

  it('opens immediately for an on-screen session and passes focused cwd', async () => {
    render(<Harness />)
    dispatch?.({
      payload: { label: 'Live', url: '/remote/board.html' },
      session_id: 'rt-fg-1',
      type: 'preview.open'
    } as GatewayEvent)

    await waitFor(() => expect(openPreview).toHaveBeenCalledTimes(1))
    expect(normalizeOrLocalPreviewTarget).toHaveBeenCalledWith('/remote/board.html', '/focused/cwd', {
      sessionId: 'rt-fg-1'
    })
    expect(openPreview).toHaveBeenCalledWith(
      expect.objectContaining({ label: 'Live', path: '/remote/board.html' }),
      'stored-fg-1',
      'rt-fg-1',
      'default',
      { background: false }
    )
  })

  it('drops off-screen preview.open when no stored owner is known', async () => {
    render(<Harness />)
    dispatch?.({
      payload: { url: '/remote/board.html' },
      session_id: 'rt-unknown-draft',
      type: 'preview.open'
    } as GatewayEvent)

    await new Promise(resolve => setTimeout(resolve, 20))
    expect(normalizeOrLocalPreviewTarget).not.toHaveBeenCalled()
    expect(openPreview).not.toHaveBeenCalled()
  })
})
