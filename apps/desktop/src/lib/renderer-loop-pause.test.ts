import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  createRendererLoopPauseController,
  installRendererAnimationPauseState,
  RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE
} from './renderer-loop-pause'

describe('installRendererAnimationPauseState', () => {
  afterEach(() => {
    document.documentElement.removeAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)
    vi.restoreAllMocks()
  })

  it('keeps visible animations running across blur and focus, and cleans up its root state', () => {
    let focused = true
    vi.spyOn(document, 'hasFocus').mockImplementation(() => focused)

    const dispose = installRendererAnimationPauseState()
    expect(document.documentElement.hasAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)).toBe(false)

    focused = false
    window.dispatchEvent(new Event('blur'))
    expect(document.documentElement.hasAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)).toBe(false)

    focused = true
    window.dispatchEvent(new Event('focus'))
    expect(document.documentElement.hasAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)).toBe(false)

    focused = false
    window.dispatchEvent(new Event('blur'))
    dispose()
    expect(document.documentElement.hasAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)).toBe(false)
  })

  it('pauses continuous decorative animations while on battery power and resumes on AC', async () => {
    const listeners = new Set<() => void>()

    const battery = {
      charging: false,
      addEventListener: vi.fn((_type: string, cb: () => void) => listeners.add(cb)),
      removeEventListener: vi.fn((_type: string, cb: () => void) => listeners.delete(cb))
    }

    const nav = navigator as Navigator & { getBattery?: () => Promise<typeof battery> }
    const origGetBattery = nav.getBattery
    nav.getBattery = vi.fn(async () => battery)

    try {
      const dispose = installRendererAnimationPauseState()
      await Promise.resolve()
      expect(document.documentElement.hasAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)).toBe(true)

      battery.charging = true

      for (const cb of listeners) {cb()}
      expect(document.documentElement.hasAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)).toBe(false)

      battery.charging = false

      for (const cb of listeners) {cb()}
      expect(document.documentElement.hasAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)).toBe(true)

      dispose()
      expect(document.documentElement.hasAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)).toBe(false)
    } finally {
      nav.getBattery = origGetBattery
    }
  })

  it('pauses continuous decorative animations via Electron hermesDesktop battery IPC on file:// protocol', async () => {
    let batteryListener: ((onBattery: boolean) => void) | null = null
    const triggerBattery = (onBattery: boolean) => {
      batteryListener?.(onBattery)
    }
    const prevDesktop = window.hermesDesktop
    window.hermesDesktop = {
      ...(prevDesktop ?? {}),
      getOnBattery: vi.fn(async () => true),
      onBatteryChanged: vi.fn((cb: (onBattery: boolean) => void) => {
        batteryListener = cb

        return () => {
          batteryListener = null
        }
      })
    } as unknown as typeof window.hermesDesktop

    try {
      const dispose = installRendererAnimationPauseState()
      await Promise.resolve()
      expect(document.documentElement.hasAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)).toBe(true)

      triggerBattery(false)
      expect(document.documentElement.hasAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)).toBe(false)

      triggerBattery(true)
      expect(document.documentElement.hasAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)).toBe(true)

      dispose()
      expect(document.documentElement.hasAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)).toBe(false)
    } finally {
      window.hermesDesktop = prevDesktop
    }
  })

  it('defaults createRendererLoopPauseController to pauseOnBattery=true while honoring explicit pauseOnBattery=false', async () => {
    const prevDesktop = window.hermesDesktop
    window.hermesDesktop = {
      ...(prevDesktop ?? {}),
      getOnBattery: vi.fn(async () => true),
      onBatteryChanged: vi.fn(() => () => undefined)
    } as unknown as typeof window.hermesDesktop

    try {
      const defaultChanges = vi.fn()
      const explicitOptOutChanges = vi.fn()
      const defaultController = createRendererLoopPauseController(defaultChanges)

      const explicitOptOutController = createRendererLoopPauseController(explicitOptOutChanges, {
        pauseOnBattery: false
      })

      await Promise.resolve()

      expect(defaultController.isPaused()).toBe(true)
      expect(defaultChanges).toHaveBeenCalledTimes(1)
      expect(explicitOptOutController.isPaused()).toBe(false)
      expect(explicitOptOutChanges).not.toHaveBeenCalled()

      defaultController.dispose()
      explicitOptOutController.dispose()
    } finally {
      window.hermesDesktop = prevDesktop
    }
  })

  it('does not pause finite Radix exit animations via a wildcard animation-play-state rule', () => {
    const css = readFileSync(resolve(import.meta.dirname, '../styles.css'), 'utf8')

    const wildcardBlocks = Array.from(
      css.matchAll(/:root\[data-renderer-animations-paused\]\s+\*[^{]*\{([^}]*)\}/g),
      match => match[1] ?? ''
    )

    expect(wildcardBlocks.length).toBeGreaterThan(0)

    for (const block of wildcardBlocks) {
      expect(block).not.toMatch(/animation-play-state\s*:\s*paused/i)
      expect(block).toMatch(/backdrop-filter\s*:\s*none\s*!important/i)
    }

    const allowlistMatch = css.match(
      /(:root\[data-renderer-animations-paused\][\s\S]*?\{[^}]*animation-play-state\s*:\s*paused\s*!important;[^}]*\})/
    )

    expect(allowlistMatch?.[1]).toBeTruthy()
    const allowlistRule = allowlistMatch?.[1] ?? ''

    for (const selector of [
      '.shimmer',
      '.shimmer::before',
      '.\\[\\&_svg\\]\\:animate-spin svg',
      '.animate-spin',
      '.animate-pulse',
      '.animate-bounce',
      '.animate-ping',
      '.hover-marquee-inner',
      '.particle__sway',
      '[data-tip-target]',
      '.driver-popover.tour-pop-accent::before',
      ".thread-timeline-tick[aria-busy='true'] [data-slot='timeline-bar']"
    ]) {
      expect(allowlistRule).toContain(selector)
    }

    expect(css).toMatch(/\[data-slot='code-card'\]\[data-streaming='true'\][^{]*\{[^}]*animation-play-state:\s*running,\s*paused\s*!important/s)
  })

  it('ignores stale getOnBattery resolution if onBatteryChanged pushed first, and survives sync throw or post-dispose race', async () => {
    let resolveInitial: ((val: boolean) => void) | undefined
    let pushBattery: ((val: boolean) => void) | undefined
    const prevDesktop = window.hermesDesktop
    window.hermesDesktop = {
      ...(prevDesktop ?? {}),
      getOnBattery: vi.fn(
        () =>
          new Promise<boolean>(resolve => {
            resolveInitial = resolve
          })
      ),
      onBatteryChanged: vi.fn(cb => {
        pushBattery = cb

        return () => undefined
      })
    } as unknown as typeof window.hermesDesktop

    try {
      const dispose = installRendererAnimationPauseState()
      await Promise.resolve()
      // Push arrives while initial getOnBattery() is still in flight
      pushBattery?.(false)
      // Stale initial read resolves true afterwards -> must NOT clobber fresher push
      resolveInitial?.(true)
      await Promise.resolve()
      await Promise.resolve()
      expect(document.documentElement.hasAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)).toBe(false)
      dispose()

      // Sync throw in getOnBattery must not throw out of installRendererAnimationPauseState
      window.hermesDesktop = {
        ...(prevDesktop ?? {}),
        getOnBattery: vi.fn(() => {
          throw new Error('bridge unavailable')
        }),
        onBatteryChanged: vi.fn(() => () => undefined)
      } as unknown as typeof window.hermesDesktop

      const dispose2 = installRendererAnimationPauseState()
      await Promise.resolve()
      await Promise.resolve()
      expect(document.documentElement.hasAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)).toBe(false)
      dispose2()
    } finally {
      window.hermesDesktop = prevDesktop
    }
  })

  it('prefers Electron hermesDesktop battery IPC over navigator.getBattery so dual-source races cannot latch pause on AC', async () => {
    const listeners = new Set<() => void>()

    const battery = {
      charging: false,
      addEventListener: vi.fn((_type: string, cb: () => void) => listeners.add(cb)),
      removeEventListener: vi.fn((_type: string, cb: () => void) => listeners.delete(cb))
    }

    const nav = navigator as Navigator & { getBattery?: () => Promise<typeof battery> }
    const origGetBattery = nav.getBattery
    nav.getBattery = vi.fn(async () => battery)

    const prevDesktop = window.hermesDesktop
    window.hermesDesktop = {
      ...(prevDesktop ?? {}),
      getOnBattery: vi.fn(async () => false),
      onBatteryChanged: vi.fn(() => () => undefined)
    } as unknown as typeof window.hermesDesktop

    try {
      const dispose = installRendererAnimationPauseState()
      await Promise.resolve()
      await Promise.resolve()
      expect(nav.getBattery).not.toHaveBeenCalled()
      expect(document.documentElement.hasAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)).toBe(false)

      for (const cb of listeners) {cb()}
      expect(document.documentElement.hasAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)).toBe(false)
      dispose()
    } finally {
      nav.getBattery = origGetBattery
      window.hermesDesktop = prevDesktop
    }
  })

  it('clears windowPaused when window-state-changed reports visible and unminimized after hide', () => {
    const windowStateCallbacks: Array<(payload: { isMinimized?: boolean; isVisible?: boolean }) => void> = []
    const prevDesktop = window.hermesDesktop
    window.hermesDesktop = {
      ...(prevDesktop ?? {}),
      getOnBattery: vi.fn(async () => false),
      onBatteryChanged: vi.fn(() => () => undefined),
      onWindowStateChanged: vi.fn(cb => {
        windowStateCallbacks.push(cb)

        return () => {
          const idx = windowStateCallbacks.indexOf(cb)

          if (idx >= 0) {
            windowStateCallbacks.splice(idx, 1)
          }
        }
      })
    } as unknown as typeof window.hermesDesktop

    try {
      const dispose = installRendererAnimationPauseState()
      expect(document.documentElement.hasAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)).toBe(false)

      for (const cb of windowStateCallbacks) {cb({ isVisible: false, isMinimized: false })}
      expect(document.documentElement.hasAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)).toBe(true)

      for (const cb of windowStateCallbacks) {cb({ isVisible: true, isMinimized: false })}
      expect(document.documentElement.hasAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)).toBe(false)
      dispose()
    } finally {
      window.hermesDesktop = prevDesktop
    }
  })
})
