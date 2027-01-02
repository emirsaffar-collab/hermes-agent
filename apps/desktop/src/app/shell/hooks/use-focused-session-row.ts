import { useStoreSelector } from '@/lib/use-session-slice'
import { $sessions, sessionMatchesStoredId } from '@/store/session'

const sessionCostUsd = (session: { actual_cost_usd?: number | null; estimated_cost_usd?: number | null }): number =>
  session.actual_cost_usd || session.estimated_cost_usd || 0

/**
 * The focused session's stored row scalars: its cold/fallback start time and
 * cwd, its persisted dollar spend, and the gateway it runs on (a
 * Connections-tagged row names its gateway; an untagged one is the window's
 * primary, which decides whether the OS file manager on this computer can show
 * its workspace at all). Each is selected on its own, so a session-list write
 * (title updates, poll refreshes, archives) re-renders the statusbar only when
 * one of these answers flips.
 */
/**
 * Whether a focused row runs on another gateway than the one in front, whose
 * filesystem the folder picker browses and whose projects the menu lists. A row
 * tagged with the front gateway's own id is that gateway's: a Webapp tab tags
 * every listed row `local`, the id of the gateway serving it.
 */
export function rowOnOtherGateway(rowConnectionId: string, frontConnectionId: null | string | undefined): boolean {
  return Boolean(rowConnectionId) && rowConnectionId !== (frontConnectionId?.trim() || '')
}


export function useFocusedSessionRow(focusedStoredSessionId: null | string, fallbackStoredSessionId?: null | string) {
  const row = (sessions: ReturnType<typeof $sessions.get>) =>
    focusedStoredSessionId ? sessions.find(s => sessionMatchesStoredId(s, focusedStoredSessionId)) : undefined

  const costId = focusedStoredSessionId || fallbackStoredSessionId || null

  return {
    focusedRowConnectionId: useStoreSelector($sessions, sessions => row(sessions)?.connection_id?.trim() || ''),
    focusedRowCostUsd: useStoreSelector($sessions, sessions => {
      const s = costId ? sessions.find(item => sessionMatchesStoredId(item, costId)) : undefined

      return s ? sessionCostUsd(s) : 0
    }),
    focusedRowCwd: useStoreSelector($sessions, sessions => row(sessions)?.cwd?.trim() || ''),
    focusedRowStartedAt: useStoreSelector($sessions, sessions => row(sessions)?.started_at ?? null)
  }
}
