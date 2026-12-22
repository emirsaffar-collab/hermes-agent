import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopVersionInfo } from '@/global'
import { $connection } from '@/store/session'
import { $updateSignal } from '@/store/update-signal'
import {
  $backendUpdateApply,
  $backendUpdateStatus,
  $desktopVersion,
  $updateApply,
  $updateStatus,
  startActiveUpdate,
  type UpdateApplyState
} from '@/store/updates'

const IDLE_APPLY: UpdateApplyState = {
  applying: false,
  command: '',
  error: null,
  log: [],
  message: '',
  percent: 0,
  stage: 'idle'
}

function makeVersion(bundleSwapPending: boolean): DesktopVersionInfo {
  return {
    appVersion: '0.1.0',
    bundleOutOfSync: false,
    bundleSwapPending,
    commit: '75f4054716',
    electronVersion: '35.0.0',
    hermesRoot: '/Users/test/.hermes',
    nodeVersion: '22.0.0',
    platform: 'darwin'
  }
}

function setConnectionMode(mode: 'local' | 'remote'): void {
  $connection.set({
    address: mode === 'local' ? 'http://127.0.0.1:9119' : 'http://127.0.0.1:59000',
    mode,
    reachable: true
  } as unknown as ReturnType<typeof $connection.get>)
}

function resetStores(): void {
  setConnectionMode('local')
  $updateStatus.set({
    behind: 0,
    supported: true,
    updateAvailable: false
  } as unknown as ReturnType<typeof $updateStatus.get>)
  $backendUpdateStatus.set({
    behind: 0,
    supported: true,
    updateAvailable: false
  } as unknown as ReturnType<typeof $backendUpdateStatus.get>)
  $updateApply.set(IDLE_APPLY)
  $backendUpdateApply.set(IDLE_APPLY)
  $desktopVersion.set(null)
}

describe('bundleSwapPending update signal', () => {
  beforeEach(() => {
    resetStores()
  })

  afterEach(() => {
    resetStores()
    vi.restoreAllMocks()
  })

  it('surfaces ready client signal when an external updater swapped the bundle (local connection, behind === 0)', () => {
    $desktopVersion.set(makeVersion(true))

    expect($updateSignal.get()).toEqual({
      bundleSwap: true,
      news: 'bundle-swap:75f4054716',
      phase: 'ready',
      target: 'client'
    })
  })

  it('surfaces ready client signal even when connected to a remote backend (mini-2) whose backend is current', () => {
    setConnectionMode('remote')
    $desktopVersion.set(makeVersion(true))

    expect($updateSignal.get()).toEqual({
      bundleSwap: true,
      news: 'bundle-swap:75f4054716',
      phase: 'ready',
      target: 'client'
    })
  })

  it('returns null when bundleSwapPending is false and repos are current', () => {
    $desktopVersion.set(makeVersion(false))

    expect($updateSignal.get()).toBeNull()
  })

  it('startActiveUpdate relaunches directly when bundleSwapPending is true for client target', () => {
    const relaunchApp = vi.fn().mockResolvedValue(undefined)
    vi.stubGlobal('window', { hermesDesktop: { relaunchApp } })

    try {
      $desktopVersion.set(makeVersion(true))

      startActiveUpdate('client')

      expect(relaunchApp).toHaveBeenCalledTimes(1)
    } finally {
      vi.unstubAllGlobals()
    }
  })
})
