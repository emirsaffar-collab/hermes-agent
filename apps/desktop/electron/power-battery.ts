export interface PowerBatteryMonitorLike {
  isOnBatteryPower(): boolean
  on(event: 'on-battery' | 'on-ac' | 'resume' | 'unlock-screen', listener: () => void): unknown
}

export type TimerHandle = ReturnType<typeof setTimeout> | number

export interface PowerBatteryControllerOptions {
  clearTimer?: (handle: TimerHandle) => void
  settleDelayMs?: number
  setTimer?: (callback: () => void, delayMs: number) => TimerHandle
}

export interface PowerBatteryController {
  attach(): void
  dispose(): void
  getCurrent(): boolean
  readLive(): boolean
  set(next: boolean): void
  sync(): boolean
}

const DEFAULT_RESUME_SETTLE_MS = 2000

/**
 * Tracks OS AC/battery power state for Electron main without letting a missed
 * `on-ac` / `on-battery` transition stay latched across reloads or sleep/wake.
 * Every IPC `get`, wake/unlock, and post-wake USB-C PD settle window reconciles
 * against live `powerMonitor.isOnBatteryPower()`.
 */
export function createPowerBatteryController(
  monitor: PowerBatteryMonitorLike,
  broadcast: (onBattery: boolean) => void,
  options: PowerBatteryControllerOptions = {}
): PowerBatteryController {
  const settleDelayMs = options.settleDelayMs ?? DEFAULT_RESUME_SETTLE_MS

  const setTimer: (callback: () => void, delayMs: number) => TimerHandle =
    options.setTimer ?? ((callback, delayMs) => setTimeout(callback, delayMs))

  const clearTimer: (handle: TimerHandle) => void =
    options.clearTimer ?? (handle => clearTimeout(handle as ReturnType<typeof setTimeout>))

  let onBatteryPower: boolean | null = null
  let attached = false
  let disposed = false
  let settleHandle: TimerHandle | null = null

  const clearSettleTimer = (): void => {
    if (settleHandle !== null) {
      clearTimer(settleHandle)
      settleHandle = null
    }
  }

  const apply = (next: boolean, emit: boolean): boolean => {
    if (onBatteryPower === next) {
      return next
    }

    onBatteryPower = next

    if (emit && !disposed) {
      broadcast(next)
    }

    return next
  }

  const readLive = (): boolean => {
    try {
      const hadInitialState = onBatteryPower !== null

      return apply(Boolean(monitor.isOnBatteryPower()), hadInitialState)
    } catch {
      return onBatteryPower === true
    }
  }

  const sync = (): boolean => {
    clearSettleTimer()

    return readLive()
  }

  const scheduleSettleSync = (): void => {
    if (disposed || settleDelayMs <= 0) {
      return
    }

    clearSettleTimer()
    settleHandle = setTimer(() => {
      settleHandle = null

      if (!disposed) {
        readLive()
      }
    }, settleDelayMs)
  }

  const set = (next: boolean): void => {
    clearSettleTimer()
    apply(Boolean(next), true)
  }

  const onWake = (): void => {
    if (disposed) {
      return
    }

    readLive()
    scheduleSettleSync()
  }

  const attach = (): void => {
    if (attached || disposed) {
      return
    }

    attached = true
    monitor.on('on-battery', () => {
      if (!disposed) {
        set(true)
      }
    })
    monitor.on('on-ac', () => {
      if (!disposed) {
        set(false)
      }
    })
    monitor.on('resume', onWake)
    monitor.on('unlock-screen', onWake)

    try {
      apply(Boolean(monitor.isOnBatteryPower()), false)
    } catch {
      // powerMonitor can throw before app 'ready' on some platforms.
    }
  }

  const dispose = (): void => {
    disposed = true
    clearSettleTimer()
  }

  return {
    attach,
    dispose,
    getCurrent: () => onBatteryPower === true,
    readLive,
    set,
    sync
  }
}
