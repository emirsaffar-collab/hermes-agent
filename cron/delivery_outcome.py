"""Write a queued cron delivery's terminal outcome back onto the run that queued it.

An agent run hands its send to ``cron.delivery_queue`` and books ``last_status =
"delivery_queued"`` / ledger ``delivery_outcome = "queued"``. Once a gateway drain sends,
refuses, suppresses or fences the send ``unknown``, the job record and the execution
ledger must carry the real result (main's inline ``ok``/``delivered`` and
``delivery_failed``/``failed`` + ``last_delivery_error``); otherwise ``hermes cron list``
says "delivery still in progress" forever and refused sends never surface.

Both sides call :func:`settle_queued_delivery`: the drain right after it terminalizes a
row, and the run right after its own bookkeeping (a drain can finish before the run's
``mark_job_run`` lands). Every write is fenced on the execution id, so the call is
idempotent and never rewrites a later run's status.
"""
from __future__ import annotations

import logging
import sqlite3
from contextlib import closing
from typing import Optional

from cron.delivery_queue import queue_path
from hermes_cli.sqlite_safe_read import connect_tracked
from sqlite_support import read_only_db_uri

logger = logging.getLogger(__name__)

# Queue terminal status -> ledger delivery_outcome. ``unknown`` (owner died mid-send, never
# retried) is stored as ``failed`` (the ledger has no ``unknown`` outcome); ``reported_outcomes``
# restores ``unknown`` for readers.
_LEDGER_OUTCOME = {
    "delivered": "delivered", "suppressed": "suppressed", "failed": "failed", "unknown": "failed",
}


def _settle_job_record(job_id: str, execution_id: str, delivery_error: Optional[str]) -> bool:
    """Stamp the outcome onto the job only while *execution_id* is still its current run:
    the ledger's latest attempt for the job AND the job's latest recorded completion."""
    from cron.executions import latest_execution
    from cron.jobs import _with_job, save_jobs
    from cron.jobs_error_text import sanitize_persisted_error

    # The queue row is redacted but not length-bounded; jobs.json gets the same cap as every
    # other last_delivery_error writer, and the no-op check compares the stored form.
    delivery_error = sanitize_persisted_error(delivery_error)
    latest = latest_execution(job_id)
    if latest is None or latest.get("id") != execution_id:
        return False

    def apply(jobs, _i, job):
        completions = job.get("canonical_completions") or []
        if not job.get("no_agent") and (not completions or completions[-1] != execution_id):
            return False
        status = job.get("last_status")
        if status == "delivery_queued":
            status = "delivery_failed" if delivery_error else "ok"
        if (status, delivery_error, None) == (
            job.get("last_status"), job.get("last_delivery_error"), job.get("last_delivery_queued")
        ):
            return True
        job["last_status"] = status
        job["last_delivery_error"] = delivery_error
        job["last_delivery_queued"] = None
        save_jobs(jobs)
        return True

    return bool(_with_job(job_id, apply, missing=False))


def _bot_chat_terminal(job_id: Optional[str]) -> Optional[tuple[str, Optional[str]]]:
    """Check ``last_delivery_queued`` Bot Chat receipts in ``bot_live_delivery``; return
    ``(ledger_outcome, delivery_error)`` once all queued Bot Chat targets are terminal."""
    if not job_id:
        return None
    from cron.jobs import get_job
    from hermes_constants import get_hermes_home
    from bots.live_delivery import read_delivery_result

    job = get_job(str(job_id)) or {}
    ldq = job.get("last_delivery_queued")
    if not isinstance(ldq, dict) or not ldq or "canonical" in ldq:
        return None
    home = get_hermes_home()
    errors: list[str] = []
    saw_target = False
    for target, rec in ldq.items():
        if not isinstance(rec, dict):
            return None
        did = rec.get("delivery_id")
        if not did:
            return None
        live = read_delivery_result(home, did)
        if not live:
            return None
        st = live.get("status")
        if st in ("queued", "claimed", "canonical"):
            return None
        saw_target = True
        if st != "settled":
            err = live.get("error") or live.get("reason") or f"bot-chat delivery {st}"
            errors.append(f"{target} {st} (receipt {did}): {err}")
    if not saw_target:
        return None
    if errors:
        return "failed", "; ".join(errors)
    return "delivered", None


def _job_id_for_execution(execution_id: str) -> Optional[str]:
    try:
        from cron.executions import _connect
        with _connect() as conn:
            row = conn.execute(
                "SELECT job_id FROM executions WHERE id = ?", (str(execution_id),)
            ).fetchone()
            if not row:
                return None
            return str(row["job_id"] if hasattr(row, "keys") else row[0])
    except Exception:
        return None


def _terminal(execution_id: str, job_id: Optional[str] = None) -> Optional[tuple[str, Optional[str]]]:
    """``(ledger_outcome, delivery_error)`` once the queue row is terminal, else None."""
    from cron.delivery_queue import get_status

    row = get_status(str(execution_id))
    if row and row["status"] in _LEDGER_OUTCOME:
        from cron.bot_chat_legacy import parked_outcome
        if row["status"] == "delivered" and (parked := parked_outcome(str(execution_id))):
            return None if parked[0] == "queued" else parked
        delivery_error = None
        if row["status"] in ("failed", "unknown"):
            delivery_error = str(row.get("error") or f"delivery {row['status']}")
        return _LEDGER_OUTCOME[row["status"]], delivery_error
    resolved_job_id = job_id or _job_id_for_execution(str(execution_id))
    return _bot_chat_terminal(resolved_job_id)


def settled_outcome(execution_id: str, job_id: Optional[str] = None) -> Optional[str]:
    """The ledger outcome a drain already reached for *execution_id* (None while queued)."""
    terminal = _terminal(execution_id, job_id=job_id)
    return terminal[0] if terminal else None


def _due_delivery_incident(job: dict, *, has_lane: bool) -> Optional[str]:
    """Open or refresh the job's lane-keyed delivery incident; its id when a notice is due.

    The signature is the lane, not the adapter's error text (retry-after counts and receipt keys
    vary per run and would mint a new incident each time, #112746). For these incidents
    ``alerted`` means a notice was queued: it is stamped then, not when the notice lands, so two
    refusals queued behind each other cannot both find the incident un-notified. A notice is due
    while the incident is ``detected`` (none queued yet, including refusals seen before any lane
    existed) or ``alerted`` past ``cron.failure_repeat_alert_hours``; an operator-``closed`` one
    stays quiet. A target that refuses every run costs one notice per cooldown, not one per tick."""
    from cron.incidents import DELIVERY_FAILURE_TYPE, get_incident, set_incident_state, upsert_incident
    from cron.scheduler import _repeat_alert_withheld

    lane = job.get("deliver") or "local"
    if isinstance(lane, (list, tuple)):
        lane = ",".join(str(target) for target in lane)
    incident_id, _ = upsert_incident(
        job["id"], f"output delivery to {lane} failed", job_name=job.get("name"),
        failure_type=DELIVERY_FAILURE_TYPE)
    if not has_lane:
        return None
    incident = get_incident(incident_id) or {}
    state = incident.get("state")
    if state == "detected" or (state == "alerted" and not _repeat_alert_withheld(incident)):
        set_incident_state(incident_id, "alerted")
        return incident_id
    return None


def _send_notice_now(notice_id: str) -> None:
    """Script jobs have no gateway draining the queue: claim and send only this notice.
    Terminal rows and concurrent gateway claims still fence duplicate sends."""
    from cron import scheduler
    from cron.delivery_queue import drain

    def send(job, text, for_failure):
        # The notice's own key, not the run's: a restart-safe worker re-queues a send keyed by the
        # run's execution id, which already holds the refused output. A script job has no run
        # session to file into the Inbox, so nothing needs the run's id here. Set on drain's own
        # (transient) row dict: drain reads the suppression flag back from it.
        job["execution_id"] = notice_id
        error = scheduler._deliver_result(job, text, for_failure=for_failure)
        # A notice every target hid (warning notifications off) is a disposition, not an alert.
        if not error and not job.get("_notification_all_targets_suppressed"):
            scheduler._mark_incident_alerted(job.get("_failure_incident_id"))
        return error

    drain(send, limit=1, execution_id=notice_id)


def _target_key(target: dict) -> tuple:
    return (str(target["platform"]).lower(), str(target["chat_id"]), target.get("thread_id"))


def _notice_lane(job: dict) -> tuple[Optional[str], bool]:
    """Where a delivery-failure notice goes (None for nowhere), and whether this code built bare
    platform names into it (a home fallback or an expanded ``all``) rather than the user.

    The job's ``failure_deliver`` when set; else the home channel of each platform the output went
    to, kept only where it is a DIFFERENT destination from the targets that refused: the notice
    never re-sends to the target that refused."""
    from cron.scheduler_delivery import (
        _expand_routing_tokens, _normalize_deliver_value, _resolve_delivery_targets)

    refused = _resolve_delivery_targets(dict(job, failure_deliver=None))
    refused_keys = {_target_key(target) for target in refused}

    def elsewhere(part: str) -> bool:
        """*part* reaches somewhere, and none of it is a target that refused (aliases included:
        ``origin`` or a bare platform can resolve to the very chat that refused)."""
        reached = _resolve_delivery_targets(dict(job, deliver=part, failure_deliver=None))
        return bool(reached) and not any(_target_key(target) in refused_keys for target in reached)

    failure_lane = str(job.get("failure_deliver") or "").strip()
    if failure_lane:
        if _normalize_deliver_value(failure_lane) == "local":
            return None, False
        written = [part.strip() for part in failure_lane.split(",") if part.strip()]
        # ``all`` expands to each home first, so one home that refused drops only itself.
        parts = [platform for part in written for platform in _expand_routing_tokens(part)]
        built = any(_expand_routing_tokens(part) != [part] for part in written)
    else:
        parts = list(dict.fromkeys(str(target["platform"]).lower() for target in refused))
        built = True
    return ",".join(part for part in parts if elsewhere(part)) or None, built


def record_delivery_result(
    job: dict, execution_id: str, delivery_error: Optional[str], *, for_failure: bool = False,
    direct: bool = False, uncertain: bool = False,
) -> None:
    """React to one terminal send of a run's output.

    A clean send resolves the job's delivery incidents. A refused one opens (or refreshes) a
    lane-keyed incident, so ``hermes cron incidents`` lists it, and queues ONE notice
    (``_notice_lane``) behind that incident's throttle. A failed notice never produces another
    notice. ``direct`` sends the notice now (no gateway will drain it); ``uncertain`` words it
    for a send whose owner died mid-send and may have delivered."""
    if for_failure:
        return
    try:
        if not delivery_error:
            from cron.bot_chat_legacy import parked_outcome
            from cron.incidents import resolve_delivery_incidents

            if job.get("_bot_chat_delivery_receipts") and parked_outcome(execution_id):
                return  # A queue hand-off is not a recovery while parked or refused.
            resolve_delivery_incidents(job["id"])
            return
        lane, built = _notice_lane(job)
        incident_id = _due_delivery_incident(job, has_lane=lane is not None)
        if incident_id is None or lane is None:
            logger.info("Cron delivery %s: no failure notice (no lane other than the refused "
                        "target, or the incident was already raised)", execution_id)
            return
        from agent.redact import redact_sensitive_text
        from cron.delivery_queue import enqueue
        from cron.scheduler_failure_copy import delivery_failed_notice

        notice_id = f"{execution_id}:delivery-failure"
        cleaned = redact_sensitive_text(str(delivery_error), force=True, redact_url_credentials=True)
        content = delivery_failed_notice(
            job.get("name") or job["id"], job["id"], " ".join(cleaned.split())[:180],
            uncertain=uncertain)
        # The payload keeps the run's execution id (an Inbox failure lane files into that run's
        # session); the queue key is the notice's own.
        notice_job = dict(job, failure_deliver=lane, _failure_incident_id=incident_id,
                          _delivery_failure_notice=True)
        if built:
            # Bare platforms this code put in the lane would each resolve as a mirror-eligible
            # "home" target the user never addressed, so that notice never mirrors into chat
            # history (cron/AGENTS.md). A lane only filtered of refused explicit targets keeps
            # the job's own attach_to_session.
            notice_job["attach_to_session"] = False
        enqueue(notice_id, notice_job, content, for_failure=True)
        if direct:
            _send_notice_now(notice_id)
    except Exception:
        logger.warning("Cron delivery %s: could not record delivery result", execution_id,
                       exc_info=True)


# Reported outcome (``reported_outcomes``) of the previous message-bearing run -> the caveat the
# next run's continuity block carries. Silent ticks (``suppressed``) never produced the archive
# continuity reads.
_UNDELIVERED_NOTES = {
    "failed": ("That output was NOT delivered: the platform refused it{reason}. The user has not "
               "seen it, so do not treat it as already reported."),
    "not_configured": ("That output was not delivered anywhere (the job had no delivery target). "
                       "The user has not seen it."),
    "queued": "Delivery of that output was never confirmed; the user may not have seen it.",
    "unknown": ("Delivery of that output is unknown. It may already have reached the user. "
                "Do not resend it solely because confirmation is missing."),
    "unverified": ("Sending that output failed or was cut off{reason}, and the delivery queue could "
                   "not be read to tell which. The user may not have seen it."),
}
_SILENT_OUTCOMES = (None, "suppressed", "suppressed_acked")


def _unknown_deliveries(execution_ids: list[str]) -> set[str]:
    """Read one execution page without opening a writer or racing retention between tables.

    Raises OSError / sqlite3.Error when the queue exists but cannot be read."""
    if not execution_ids:
        return set()
    path = queue_path()
    try:
        path.stat()
    except FileNotFoundError:
        return set()  # Inline-only homes have no queue.
    keys = ",".join(f"?{i}" for i in range(1, len(execution_ids) + 1))
    with closing(connect_tracked(read_only_db_uri(path), tracking_path=path, uri=True, timeout=0.1)) as conn:
        rows = conn.execute(
            f"""SELECT execution_id FROM deliveries
                WHERE execution_id IN ({keys}) AND status='unknown'
                UNION ALL SELECT execution_id FROM delivery_tombstones
                WHERE execution_id IN ({keys}) AND terminal_status='unknown'""",
            execution_ids,
        )
        return {row[0] for row in rows}


def reported_outcomes(rows: list[dict]) -> dict[str, Optional[str]]:
    """A fenced send is stored as failed, which is not proof the platform refused it.

    A ``failed`` run the queue cannot be read for is ``unverified``: it may be a refusal or a
    fenced send, so neither "the user has not seen it" nor "it may have arrived" is true."""
    outcomes = {row["id"]: row.get("delivery_outcome") for row in rows}
    candidates = [key for key, value in outcomes.items() if value in ("failed", "queued")]
    try:
        unknown = _unknown_deliveries(candidates)
    except (OSError, sqlite3.Error) as exc:
        logger.warning(
            "Cron delivery queue %s could not be read (%s); failed sends are shown as 'failed or "
            "cut off' until it can. Check the file's permissions and integrity.", queue_path(), exc)
        return {key: "unverified" if value == "failed" else value for key, value in outcomes.items()}
    for key in unknown:
        outcomes[key] = "unknown"
    return outcomes


def _last_message_outcome(job_id: str) -> Optional[str]:
    """Delivery outcome of the job's latest message-bearing run: the run that wrote the archive
    continuity injects (silent ticks write none). Pages the whole retained ledger, not a fixed
    window, so a long quiet stretch cannot hide an unseen report."""
    from cron.executions import list_executions

    cursor = None
    while True:
        rows = list_executions(job_id=job_id, limit=500, before_claimed_at=cursor)
        for row in rows:
            if row.get("delivery_outcome") not in _SILENT_OUTCOMES:
                return reported_outcomes([row])[row["id"]]
        if len(rows) < 500:
            return None
        cursor = rows[-1]["claimed_at"]


def previous_output_delivery_note(job: dict) -> str:
    """Caveat for ``context_from: self``: "" when the previous run's message reached the user."""
    try:
        outcome = _last_message_outcome(str(job.get("id") or ""))
    except Exception:
        logger.debug("Cron job %s: ledger unreadable for continuity note", job.get("id"),
                     exc_info=True)
        return ""
    note = _UNDELIVERED_NOTES.get(outcome or "")
    if note is None:
        return ""
    error = " ".join(str(job.get("last_delivery_error") or "").split())[:160]
    return note.format(reason=f" ({error})" if error else "")


def settle_queued_delivery(job_id: Optional[str], execution_id: Optional[str]) -> bool:
    """Apply the queue's terminal outcome for *execution_id*; False while still in flight."""
    if not job_id or not execution_id:
        return False
    terminal = _terminal(str(execution_id), job_id=str(job_id))
    if terminal is None:
        return False
    from cron.executions import settle_delivery_outcome

    settle_delivery_outcome(str(execution_id), terminal[0])
    _settle_job_record(str(job_id), str(execution_id), terminal[1])
    return True


def settle_quietly(job_id: Optional[str], execution_id: Optional[str]) -> None:
    """Bookkeeping failure must not undo a terminal at-most-once send or fail its run."""
    try:
        settle_queued_delivery(job_id, execution_id)
    except Exception:
        logger.warning("Cron delivery %s: outcome write-back failed", execution_id, exc_info=True)


def settle_bot_chat_delivery_by_id(delivery_id: Optional[str]) -> int:
    """Reconcile any cron job whose ``last_delivery_queued`` references *delivery_id* (or all
    jobs with settled Bot Chat receipts when *delivery_id* is None). Returns count of settled jobs."""
    from cron.executions import latest_execution, settle_delivery_outcome
    from cron.jobs import _with_job, load_jobs, save_jobs

    settled_jobs = 0
    candidate_ids: list[str] = []
    for job in load_jobs():
        ldq = job.get("last_delivery_queued")
        if not isinstance(ldq, dict) or not ldq or "canonical" in ldq:
            continue
        if delivery_id is not None and not any(
            isinstance(r, dict) and r.get("delivery_id") == delivery_id for r in ldq.values()
        ):
            continue
        if job.get("id"):
            candidate_ids.append(str(job["id"]))

    for jid in candidate_ids:
        terminal = _bot_chat_terminal(jid)
        if terminal is None:
            continue
        outcome, delivery_error = terminal
        latest = latest_execution(jid)
        if latest and latest.get("delivery_outcome") == "queued":
            settle_delivery_outcome(str(latest["id"]), outcome)

        def _apply(jobs, _i, j, _err=delivery_error):
            if j.get("last_status") == "delivery_queued":
                j["last_status"] = "delivery_failed" if _err else "ok"
            if _err:
                j["last_delivery_error"] = _err
            j["last_delivery_queued"] = None
            save_jobs(jobs)
            return True

        if _with_job(jid, _apply, missing=False):
            settled_jobs += 1
    return settled_jobs


def settle_redelivered(obligation_id: str) -> None:
    """A text the live adapter had refused arrived through the gateway's delivery ledger (#175701).

    Its run is booked delivered. The job's status and its delivery incident follow only while that
    run is the job's latest send, checked under the job lock every newer run's bookkeeping takes."""
    from cron.delivery_queue import mark_redelivered
    from cron.executions import latest_send_execution_id, settle_owed_redelivery
    from cron.incidents import resolve_delivery_incidents
    from cron.jobs import _with_job, save_jobs

    run = settle_owed_redelivery(obligation_id)
    if run is None:
        return
    mark_redelivered(run["id"])

    def apply(jobs, _i, job):
        if latest_send_execution_id(run["job_id"]) != run["id"]:
            return
        if job.get("last_status") == "delivery_failed":
            job["last_status"] = "ok"
        job["last_delivery_error"] = None
        save_jobs(jobs)
        if run["status"] == "completed":  # a failed run's text was its failure notice, not output
            resolve_delivery_incidents(run["job_id"])

    _with_job(run["job_id"], apply)
