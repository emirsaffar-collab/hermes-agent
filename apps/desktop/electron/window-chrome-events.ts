interface WindowChromeEvents {
  on(event: string, listener: () => void): unknown
}

export interface WindowChromeStateLike {
  isFullscreen?: boolean
  isMaximized?: boolean
  isMinimized?: boolean
  isVisible?: boolean
}

export interface BindWindowChromeEventsOptions<T> {
  onFocus?: (target: T) => void
}

/**
 * Deduplicates per-window chrome-state broadcasts so non-mutating lifecycle
 * events (such as repeated OS `'focus'` events) do not spam renderer IPC or
 * trigger redundant `$connection` updates, while still healing missed
 * `'show'` / `'restore'` transitions immediately when state actually drifted.
 */
export function createDeduplicatedWindowStatePublisher<T extends object, S extends WindowChromeStateLike>(
  readState: (target: T, nextIsFullscreen?: boolean) => S | null,
  emit: (target: T, state: S) => void
): (nextIsFullscreen: boolean | undefined, target: T) => boolean {
  const lastSerializedByWindow = new WeakMap<T, string>()

  return (nextIsFullscreen, target) => {
    const state = readState(target, nextIsFullscreen)

    if (!state) {
      return false
    }

    const serialized = JSON.stringify(state)

    if (lastSerializedByWindow.get(target) === serialized) {
      return false
    }

    lastSerializedByWindow.set(target, serialized)
    emit(target, state)

    return true
  }
}

/** Every window publishes its own chrome state, never the primary's. */
export function bindWindowChromeEvents<T extends WindowChromeEvents>(
  win: T,
  publish: (isFullscreen: boolean | undefined, target: T) => void,
  options: BindWindowChromeEventsOptions<T> = {}
): void {
  for (const event of ['will-enter-full-screen', 'enter-full-screen']) {
    win.on(event, () => publish(true, win))
  }

  for (const event of ['will-leave-full-screen', 'leave-full-screen']) {
    win.on(event, () => publish(false, win))
  }

  for (const event of ['maximize', 'unmaximize', 'minimize', 'restore', 'hide', 'show']) {
    win.on(event, () => publish(undefined, win))
  }

  win.on('focus', () => {
    publish(undefined, win)
    options.onFocus?.(win)
  })
}
