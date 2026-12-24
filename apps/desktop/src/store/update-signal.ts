/**
 * Whether this window has an update to tell the person about, for the target it would install (the
 * same choice as the palette's Update row): one derivation for every surface that signals it (the
 * rail's update row, the notifications tray). Null when there is nothing to say, so a surface that
 * reads it adds no chrome while the install is current. Hermes Cloud updates its own agents.
 */

import { computed } from 'nanostores'

import { windowPrimaryRowId } from '@/app/gateway/hooks/cloud-primary'
import type { DesktopUpdateStage } from '@/global'
import { $cloudOwnsUpdates, updateTargetFor } from '@/store/cloud-updates'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $activeConnectionId } from '@/store/connections'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { $machinesBehind, type MachineBehind } from '@/store/machine-versions'
import { $connection } from '@/store/session'
import { $backendUpdateApply, $backendUpdateStatus, $desktopVersion, $updateApply, $updateStatus, type UpdateTarget } from '@/store/updates'

export type UpdateSignal =
  /** An update is waiting to be installed. */
  | { phase: 'available'; target: UpdateTarget; news: string }
  /** Nothing waits on this window's own machine, but updates wait on these other saved machines:
   *  the row leads to Settings ▸ Machines, where each one has its own Update. */
  | { phase: 'available'; target: 'machines'; news: string; machines: readonly MachineBehind[] }
  /** It finished downloading or an external updater swapped the bundle: a restart applies it. */
  | { phase: 'ready'; target: UpdateTarget; news: string; bundleSwap?: true }
  /** It is installing now. */
  | { phase: 'installing'; target: UpdateTarget; stage: DesktopUpdateStage }

const $windowUpdateSignal = computed(
  [$connection, $cloudOwnsUpdates, $updateStatus, $backendUpdateStatus, $updateApply, $backendUpdateApply, $desktopVersion],
  (connection, cloudOwns, client, backend, clientApply, backendApply, desktopVersion): null | UpdateSignal => {
    const target = updateTargetFor(connection)
    const apply = target === 'backend' ? backendApply : clientApply

    if (cloudOwns[target]) {
      return null
    }

    if (apply.applying || apply.stage === 'restart') {
      return { phase: 'installing', stage: apply.stage, target }
    }

    if (target !== 'client' && !cloudOwns.client && (clientApply.applying || clientApply.stage === 'restart')) {
      return { phase: 'installing', stage: clientApply.stage, target: 'client' }
    }

    // An external updater (such as daytime non-disruptive swap) replaced the on-disk bundle while
    // this app stayed open: git HEAD already matches origin so behind === 0, and on remote
    // connections target === 'backend'. Surface the client restart badge unless cloud owns client.
    if (desktopVersion?.bundleSwapPending && !cloudOwns.client) {
      const news = `bundle-swap:${desktopVersion.commit ?? desktopVersion.appVersion ?? 'pending'}`

      return { bundleSwap: true, news, phase: 'ready', target: 'client' }
    }

    const status = target === 'backend' ? backend : client

    if (!status?.supported || status.error) {
      return null
    }

    if (!((status.behind ?? 0) > 0 || status.updateAvailable)) {
      return null
    }

    // What the update installs: a newer target is news again. Checks run at most daily in the
    // background (store/updates.ts), so a busy branch is news no more often than that.
    const news = status.targetSha ?? status.latestTag ?? 'available'

    return { news, phase: status.prestageStatus === 'ready' ? 'ready' : 'available', target }
  }
)

/** The other saved machines an update waits on: never the window's own, which its own check speaks for. */
const $otherMachinesBehind = computed(
  [$machinesBehind, $activeConnectionId, $connectionsRegistry, $primaryGatewayRoute],
  (behind, active, registry, route) => {
    const own = active ?? windowPrimaryRowId(registry, route) ?? 'local'

    return behind.filter(machine => machine.id !== own)
  }
)

/** The window's own update first (it carries the install itself); otherwise any other machine's. */
export const $updateSignal = computed(
  [$windowUpdateSignal, $otherMachinesBehind],
  (own, machines): null | UpdateSignal => {
    if (own || machines.length === 0) {
      return own
    }

    return {
      machines,
      news: `machines:${machines.map(machine => `${machine.id}@${machine.target ?? '?'}`).join(',')}`,
      phase: 'available',
      target: 'machines'
    }
  }
)
