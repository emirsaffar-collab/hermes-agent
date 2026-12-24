import type { CanonicalClientIdentity } from '@hermes/shared'

import { isBrowserHostedDesktop } from '@/lib/platform'

// The backend's rule for a label's version: 1-64 printable ASCII, no whitespace.
const VERSION = /^[!-~]{1,64}$/

// What the version readers answer when they know nothing.
const NO_VERSION = new Set(['0.0.0', 'unknown', 'v0.0.0'])

// How long the hello waits for the version. Reading it asks this machine's install, and until the hello
// lands this connection's turns carry no client.
const VERSION_WAIT_MS = 1000
// Cooldown before retrying a failed or empty version read so transient boot/IPC errors never latch '' for
// the entire lifetime of the window.
const RETRY_COOLDOWN_MS = 5000

let reading: Promise<string> | null = null
let cachedVersion = ''
let retryAfter = 0

function usable(candidate: unknown): candidate is string {
  return typeof candidate === 'string' && VERSION.test(candidate) && !NO_VERSION.has(candidate)
}

function baseClientIdentity(): CanonicalClientIdentity {
  return isBrowserHostedDesktop()
    ? { kind: 'webapp', name: 'hermes-webapp' }
    : { kind: 'desktop', name: 'hermes-desktop' }
}

function readVersion(): Promise<string> {
  if (cachedVersion) {
    return Promise.resolve(cachedVersion)
  }

  if (reading) {
    return reading
  }

  if (Date.now() < retryAfter) {
    return Promise.resolve('')
  }

  const desktop = window.hermesDesktop
  const reader = desktop?.getClientVersion ?? desktop?.getVersion

  if (!reader) {
    return Promise.resolve('')
  }

  // Prefer the dedicated client-only IPC (`getClientVersion`) so remote-primary windows never stall on
  // backend/forced-local resolution. Fall back to `getVersion` on the browser bridge or older preloads.
  let raw: Promise<unknown> | unknown

  try {
    raw = reader()
  } catch {
    retryAfter = Date.now() + RETRY_COOLDOWN_MS

    return Promise.resolve('')
  }

  const inflight = Promise.resolve(raw as Promise<{ appVersion?: unknown; baseVersion?: unknown; clientVersion?: unknown } | undefined>)
    .then(info => {
      const version = [info?.clientVersion, info?.baseVersion, info?.appVersion].find(usable) ?? ''

      if (version) {
        cachedVersion = version
      } else {
        reading = null
        retryAfter = Date.now() + RETRY_COOLDOWN_MS
      }

      return version
    })
    .catch(() => {
      reading = null
      retryAfter = Date.now() + RETRY_COOLDOWN_MS

      return ''
    })

  reading = inflight

  return inflight
}

/** The version when it is known within `ms`, else none: the label matters more than its version. */
function versionWithin(ms: number): Promise<string> {
  return new Promise(resolve => {
    const timer = setTimeout(() => resolve(''), ms)

    void readVersion().then(version => {
      clearTimeout(timer)
      resolve(version)
    })
  })
}

/**
 * Synchronously known client identity (`kind` and `name`, plus `version` once cached).
 * Used to populate `client.hello.capabilities.client` without waiting on `getVersion()`.
 */
export function desktopClientIdentitySync(): CanonicalClientIdentity {
  const client = baseClientIdentity()

  return cachedVersion ? { ...client, version: cachedVersion } : client
}

/**
 * Which client this window is, for the per-connection hello (`client.capabilities {client}`): the Electron
 * app or the same renderer behind the browser bridge. A label for attribution only; it grants nothing.
 */
export async function desktopClientIdentity(): Promise<CanonicalClientIdentity> {
  const client = baseClientIdentity()

  const version = await versionWithin(VERSION_WAIT_MS)

  return version ? { ...client, version } : client
}
