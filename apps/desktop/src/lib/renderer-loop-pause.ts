interface WindowStatePayload {
  isMinimized?: boolean
  isVisible?: boolean
}

interface BatteryManagerLike {
  addEventListener?: (type: string, listener: () => void) => void
  charging?: boolean
  removeEventListener?: (type: string, listener: () => void) => void
}

type BatteryNavigator = Navigator & {
  getBattery?: () => Promise<BatteryManagerLike>
}

export const RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE = 'data-renderer-animations-paused'

export function createRendererLoopPauseController(
  onChange: () => void,
  { pauseOnBattery = true, pauseWhenUnfocused = false } = {}
) {
  let windowPaused = false
  let windowFocused = document.hasFocus()
  let onBattery = false
  let disposed = false
  let hasDesktopBatteryPush = false
  let batteryRef: BatteryManagerLike | null = null
  let offDesktopBattery: (() => void) | undefined

  const setBatteryState = (next: boolean) => {
    if (disposed || onBattery === next) {
      return
    }

    onBattery = next
    onChange()
  }

  const onVisibilityChange = () => {
    if (disposed) {
      return
    }

    onChange()
  }

  const onBlur = () => {
    if (!disposed && windowFocused) {
      windowFocused = false
      onChange()
    }
  }

  const onFocus = () => {
    if (!disposed && !windowFocused) {
      windowFocused = true
      onChange()
    }
  }

  const onBatteryChange = () => {
    if (disposed || !batteryRef) {
      return
    }

    setBatteryState(batteryRef.charging === false)
  }

  const offWindowState = window.hermesDesktop?.onWindowStateChanged?.((payload: WindowStatePayload) => {
    if (disposed) {
      return
    }

    const next = payload?.isMinimized === true || payload?.isVisible === false

    if (windowPaused === next) {
      return
    }

    windowPaused = next
    onChange()
  })

  document.addEventListener('visibilitychange', onVisibilityChange)

  if (pauseWhenUnfocused) {
    window.addEventListener('blur', onBlur)
    window.addEventListener('focus', onFocus)
  }

  if (pauseOnBattery) {
    const getOnBattery = window.hermesDesktop?.getOnBattery
    const hasDesktopBatteryIpc = typeof getOnBattery === 'function'

    offDesktopBattery = window.hermesDesktop?.onBatteryChanged?.((next: boolean) => {
      hasDesktopBatteryPush = true
      setBatteryState(Boolean(next))
    })

    if (hasDesktopBatteryIpc) {
      try {
        void Promise.resolve(getOnBattery())
          .then(next => {
            if (disposed || hasDesktopBatteryPush) {
              return
            }

            setBatteryState(Boolean(next))
          })
          .catch(() => undefined)
      } catch {
        // Ignore synchronous preload bridge throw so listeners stay healthy.
      }
    } else if (typeof navigator !== 'undefined') {
      const nav = navigator as BatteryNavigator

      if (typeof nav.getBattery === 'function') {
        try {
          void Promise.resolve(nav.getBattery())
            .then(battery => {
              if (disposed || !battery) {
                return
              }

              batteryRef = battery
              onBatteryChange()
              battery.addEventListener?.('chargingchange', onBatteryChange)
            })
            .catch(() => undefined)
        } catch {
          // Ignore synchronous Web Battery API throw.
        }
      }
    }
  }

  return {
    dispose: () => {
      disposed = true
      document.removeEventListener('visibilitychange', onVisibilityChange)
      if (pauseWhenUnfocused) {
        window.removeEventListener('blur', onBlur)
        window.removeEventListener('focus', onFocus)
      }
      batteryRef?.removeEventListener?.('chargingchange', onBatteryChange)
      batteryRef = null
      offDesktopBattery?.()
      offWindowState?.()
    },
    isPaused: () =>
      document.visibilityState === 'hidden' ||
      (pauseWhenUnfocused && !windowFocused) ||
      (pauseOnBattery && onBattery) ||
      windowPaused
  }
}

/**
 * Mirrors the main window's observability onto :root so continuous decorative
 * CSS animations can sleep with the JS renderer loops. The caller owns the
 * returned cleanup; overlay windows intentionally do not install this state.
 */
export function installRendererAnimationPauseState(): () => void {
  const root = document.documentElement
  let controller: ReturnType<typeof createRendererLoopPauseController> | null = null

  const sync = () => {
    if (!controller) {
      return
    }

    root.toggleAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE, controller.isPaused())
  }

  controller = createRendererLoopPauseController(sync, { pauseOnBattery: true })
  sync()

  return () => {
    controller?.dispose()
    root.removeAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)
  }
}
