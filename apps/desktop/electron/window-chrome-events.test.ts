import { EventEmitter } from 'node:events'

import { describe, expect, it, vi } from 'vitest'

import { bindWindowChromeEvents, createDeduplicatedWindowStatePublisher } from './window-chrome-events'

describe('window chrome events', () => {
  it.each(['maximize', 'unmaximize', 'minimize', 'restore', 'hide', 'show', 'focus'])(
    'publishes %s for the emitting window only',
    event => {
      const primary = new EventEmitter()
      const secondary = new EventEmitter()
      const publish = vi.fn()
      bindWindowChromeEvents(primary, publish)
      bindWindowChromeEvents(secondary, publish)

      secondary.emit(event)

      expect(publish).toHaveBeenCalledExactlyOnceWith(undefined, secondary)
    }
  )

  it.each([
    ['will-enter-full-screen', true],
    ['enter-full-screen', true],
    ['will-leave-full-screen', false],
    ['leave-full-screen', false]
  ] as const)('routes %s to its owner with the transition state', (event, fullscreen) => {
    const primary = new EventEmitter()
    const secondary = new EventEmitter()
    const publish = vi.fn()
    bindWindowChromeEvents(primary, publish)
    bindWindowChromeEvents(secondary, publish)

    secondary.emit(event)

    expect(publish).toHaveBeenCalledExactlyOnceWith(fullscreen, secondary)
  })

  it('deduplicates unchanged focus chrome-state broadcasts while still healing drifted state and invoking onFocus', () => {
    const win = new EventEmitter()
    const emit = vi.fn()
    const onFocus = vi.fn()
    let state = { isFullscreen: false, isMaximized: false, isMinimized: false, isVisible: true }

    const publish = createDeduplicatedWindowStatePublisher(
      (_target, nextIsFullscreen) => ({
        ...state,
        isFullscreen: typeof nextIsFullscreen === 'boolean' ? nextIsFullscreen : state.isFullscreen
      }),
      emit
    )

    bindWindowChromeEvents(win, publish, { onFocus })

    // Initial focus emits once to establish baseline; repeated unchanged focus emits 0 redundant IPCs
    win.emit('focus')
    win.emit('focus')
    win.emit('focus')
    expect(emit).toHaveBeenCalledTimes(1)
    expect(onFocus).toHaveBeenCalledTimes(3)

    // Hide changes visibility -> emits once
    state = { ...state, isVisible: false }
    win.emit('hide')
    expect(emit).toHaveBeenCalledTimes(2)

    // Window becomes visible again without delivering 'show'; 'focus' heals the drift with 1 emission
    state = { ...state, isVisible: true }
    win.emit('focus')
    win.emit('focus')
    expect(emit).toHaveBeenCalledTimes(3)
    expect(emit).toHaveBeenLastCalledWith(win, state)
  })
})
