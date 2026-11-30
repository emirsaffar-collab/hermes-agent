import { EventEmitter } from 'node:events'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { describe, expect, it, vi } from 'vitest'

import { createPowerBatteryController, type PowerBatteryMonitorLike } from './power-battery'

class FakePowerMonitor extends EventEmitter implements PowerBatteryMonitorLike {
  onBattery: boolean
  shouldThrow = false

  constructor(initialOnBattery: boolean) {
    super()
    this.onBattery = initialOnBattery
  }

  isOnBatteryPower(): boolean {
    if (this.shouldThrow) {
      throw new Error('powerMonitor unavailable before app ready')
    }

    return this.onBattery
  }
}

describe('power battery main-process wiring', () => {
  it('reads live powerMonitor.isOnBatteryPower() on hermes:power-battery:get and reconciles on resume/unlock-screen', () => {
    const mainTs = readFileSync(resolve(import.meta.dirname, './main.ts'), 'utf8')

    expect(mainTs).not.toMatch(/ipcMain\.handle\('hermes:power-battery:get',\s*\(\)\s*=>\s*onBatteryPower === true\)/)
    expect(mainTs).toMatch(/syncBatteryState|createPowerBatteryController/)
    expect(mainTs).toContain("ipcMain.handle('hermes:power-battery:get', () => powerBattery.readLive())")
    expect(mainTs).toContain('powerBattery.attach()')
  })

  it('heals a missed on-ac event when readLive() queries powerMonitor.isOnBatteryPower()', () => {
    const monitor = new FakePowerMonitor(true)
    const broadcast = vi.fn()
    const controller = createPowerBatteryController(monitor, broadcast)

    controller.attach()
    expect(controller.getCurrent()).toBe(true)
    expect(broadcast).not.toHaveBeenCalled()

    // OS transitioned to AC during sleep/USB-C renegotiation without delivering on-ac
    monitor.onBattery = false
    expect(controller.readLive()).toBe(false)
    expect(controller.getCurrent()).toBe(false)
    expect(broadcast).toHaveBeenCalledExactlyOnceWith(false)

    // Subsequent live read with no drift does not spam duplicate broadcasts
    expect(controller.readLive()).toBe(false)
    expect(broadcast).toHaveBeenCalledTimes(1)
  })

  it('reconciles battery drift on resume and unlock-screen events', () => {
    const monitor = new FakePowerMonitor(true)
    const broadcast = vi.fn()
    const controller = createPowerBatteryController(monitor, broadcast, { settleDelayMs: 0 })

    controller.attach()
    monitor.onBattery = false
    monitor.emit('resume')
    expect(controller.getCurrent()).toBe(false)
    expect(broadcast).toHaveBeenLastCalledWith(false)

    monitor.onBattery = true
    monitor.emit('unlock-screen')
    expect(controller.getCurrent()).toBe(true)
    expect(broadcast).toHaveBeenLastCalledWith(true)
    controller.dispose()
  })

  it('reconciles delayed macOS USB-C PD settle drift after resume', () => {
    const monitor = new FakePowerMonitor(true)
    const broadcast = vi.fn()
    const timers: Array<{ callback: () => void; cleared: boolean; delayMs: number }> = []

    const controller = createPowerBatteryController(monitor, broadcast, {
      clearTimer: handle => {
        const entry = timers[Number(handle)]

        if (entry) {
          entry.cleared = true
        }
      },
      setTimer: (callback, delayMs) => {
        const id = timers.push({ callback, cleared: false, delayMs }) - 1

        return id as unknown as ReturnType<typeof setTimeout>
      },
      settleDelayMs: 2000
    })

    controller.attach()
    // On resume, macOS USB-C PD charger hasn't finished renegotiating yet
    monitor.emit('resume')
    expect(controller.getCurrent()).toBe(true)
    expect(timers).toHaveLength(1)
    expect(timers[0]?.delayMs).toBe(2000)

    // 1s later IOKit updates to AC without firing on-ac; settle timer reconciles it
    monitor.onBattery = false
    timers[0]?.callback()
    expect(controller.getCurrent()).toBe(false)
    expect(broadcast).toHaveBeenLastCalledWith(false)
    controller.dispose()
  })

  it('keeps attach() idempotent and does not broadcast on initial readLive() seed before attach()', () => {
    const monitor = new FakePowerMonitor(false)
    const broadcast = vi.fn()
    const controller = createPowerBatteryController(monitor, broadcast)

    // Pre-attach readLive seeds initial state without a spurious broadcast
    expect(controller.readLive()).toBe(false)
    expect(broadcast).not.toHaveBeenCalled()

    controller.attach()
    controller.attach()
    expect(monitor.listenerCount('on-battery')).toBe(1)
    expect(monitor.listenerCount('resume')).toBe(1)

    monitor.emit('on-battery')
    expect(broadcast).toHaveBeenCalledExactlyOnceWith(true)
    controller.dispose()
  })

  it('deduplicates on-battery and on-ac transitions and fails safe if powerMonitor throws before ready', () => {
    const monitor = new FakePowerMonitor(false)
    monitor.shouldThrow = true
    const broadcast = vi.fn()
    const controller = createPowerBatteryController(monitor, broadcast)

    controller.attach()
    expect(controller.readLive()).toBe(false)
    expect(broadcast).not.toHaveBeenCalled()

    monitor.shouldThrow = false
    monitor.emit('on-battery')
    monitor.emit('on-battery')
    expect(broadcast).toHaveBeenCalledExactlyOnceWith(true)

    monitor.emit('on-ac')
    monitor.emit('on-ac')
    expect(broadcast).toHaveBeenCalledTimes(2)
    expect(broadcast).toHaveBeenLastCalledWith(false)
  })
})
