"""Fail-closed completion booking for cron runs (#93820).

The scheduler booked every finished run as ``cron_complete`` based on the run
lifecycle alone: a job whose agent turn died after a tool call, mid-API-wait,
or without any assistant text still surfaced as a healthy run (one audited
day held 10 such silently-failed sessions). The fix classifies the session's
LAST message row through the existing ``session_lifecycle_statuses`` helper
before ``end_session``: only a real assistant reply — a plain answer or the
``[SILENT]`` sentinel, both assistant-text rows — books as ``cron_complete``;
anything else books as ``cron_incomplete_no_output``. Classification is
best-effort: a probe failure keeps the historical reason rather than
mislabeling a healthy run.
"""

import os
from types import SimpleNamespace

from gateway import session_cron

import pytest

import cron.scheduler as cron_scheduler
from gateway.session_context import reset_session_vars
from persistence.conversation.sessions import SessionLifecycleStatus


class _FakeCronAgent:
    def __init__(self, *args, **kwargs):
        pass

    def run_conversation(self, prompt, *, task_id):
        return {
            "completed": True,
            "failed": False,
            "final_response": "done",
            "turn_exit_reason": "",
        }

    def close(self):
        pass


class _RecordingStore:
    """Storage interface handle double with a configurable lifecycle classification."""

    def __init__(self, *args, **kwargs):
        self.ended: list[tuple[str, str]] = []
        self.lifecycle = type(self).next_lifecycle
        self.sessions = self.lineage = self

    next_lifecycle = "complete"

    def set_title(self, *args, **kwargs):
        return True

    def tip(self, session_id):
        return session_id

    def lifecycle_statuses(self, session_ids):
        if isinstance(type(self).next_lifecycle, Exception):
            raise type(self).next_lifecycle
        return {sid: SessionLifecycleStatus(type(self).next_lifecycle) for sid in session_ids}

    def end(self, session_id, reason):
        self.ended.append((session_id, reason))

    def close(self):
        pass


def _run_booked_job(monkeypatch, tmp_path):
    import run_agent

    from persistence_assembly import profile_scope

    db = _RecordingStore()
    owner = SimpleNamespace(persistence=SimpleNamespace(scope=profile_scope(home=tmp_path), serves_same_store=lambda _store: True))
    monkeypatch.setattr("persistence_assembly.open_persistence", lambda _scope, eager=False: db)
    monkeypatch.setattr(run_agent, "AIAgent", _FakeCronAgent)
    monkeypatch.setattr(
        "hermes_constants.resolve_reasoning_config", lambda *_a, **_k: None
    )
    # The runtime key is read from the environment (never a literal here);
    # AIAgent and the store are fakes above, so the value is never used.
    monkeypatch.setenv("HERMES_TEST_RUNTIME_KEY", "unused-placeholder")

    def _fake_runtime(**_kwargs):
        return {
            "api_key": os.environ.get("HERMES_TEST_RUNTIME_KEY", ""),
            "base_url": None,
            "provider": "test-provider",
            "api_mode": None,
            "command": None,
            "args": None,
        }

    monkeypatch.setattr(
        "hermes_cli.runtime_provider.resolve_runtime_provider", _fake_runtime
    )
    monkeypatch.setattr("tools.mcp_tool_discovery.discover_mcp_tools", list)
    monkeypatch.setattr(cron_scheduler, "_get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(cron_scheduler, "get_fallback_chain", lambda _cfg: [])
    monkeypatch.setattr(
        cron_scheduler, "_guard_job_credential_exfil", lambda _job: None
    )
    token = session_cron._execution.set((owner, "verify-session", "verify-complete", "verify-fire"))
    try:
        result = cron_scheduler.run_job(
            {"id": "verify-complete", "name": "Verification", "prompt": "Do the thing",
             "schedule_display": "manual"}, execution_id="verify-fire")
    finally:
        session_cron._execution.reset(token)
    assert result[0] and result[2] == "done", result
    assert db.ended[0][0] == "verify-session"
    return [db]


@pytest.fixture(autouse=True)
def _clean_state():
    reset_session_vars()
    _RecordingStore.next_lifecycle = "complete"
    yield
    reset_session_vars()


def test_run_without_final_assistant_message_books_incomplete(monkeypatch, tmp_path):
    """Last row a tool result / pending call (lifecycle 'interrupted') must
    not surface as a healthy complete run."""
    _RecordingStore.next_lifecycle = "interrupted"

    instances = _run_booked_job(monkeypatch, tmp_path)

    assert instances, "the store was never opened"
    reasons = [reason for _sid, reason in instances[0].ended]
    assert reasons == ["cron_incomplete_no_output"]


def test_run_with_final_assistant_reply_books_complete(monkeypatch, tmp_path):
    """A real assistant reply (plain answer or [SILENT] — both assistant
    text rows) keeps the healthy booking."""
    instances = _run_booked_job(monkeypatch, tmp_path)

    reasons = [reason for _sid, reason in instances[0].ended]
    assert reasons == ["cron_complete"]


def test_classification_probe_failure_keeps_historical_reason(monkeypatch, tmp_path):
    """Best-effort metadata: a failing classifier must not mislabel a run."""
    _RecordingStore.next_lifecycle = RuntimeError("db busy")

    instances = _run_booked_job(monkeypatch, tmp_path)

    reasons = [reason for _sid, reason in instances[0].ended]
    assert reasons == ["cron_complete"]


def test_interrupted_run_books_cron_interrupted(monkeypatch, tmp_path):
    """An interrupted cron run (result['interrupted']=True or cancel_event set) must book
    end_reason='cron_interrupted' rather than 'cron_complete' or 'cron_incomplete_no_output'."""
    import threading
    import run_agent
    from persistence_assembly import profile_scope

    class _InterruptedCronAgent(_FakeCronAgent):
        def run_conversation(self, prompt, *, task_id):
            return {
                "completed": False,
                "failed": False,
                "interrupted": True,
                "final_response": "",
                "turn_exit_reason": "interrupted",
            }

    db = _RecordingStore()
    owner = SimpleNamespace(
        persistence=SimpleNamespace(
            scope=profile_scope(home=tmp_path),
            serves_same_store=lambda _store: True,
        )
    )
    monkeypatch.setattr("persistence_assembly.open_persistence", lambda _scope, eager=False: db)
    monkeypatch.setattr(run_agent, "AIAgent", _InterruptedCronAgent)
    monkeypatch.setattr("hermes_constants.resolve_reasoning_config", lambda *_a, **_k: None)
    monkeypatch.setenv("HERMES_TEST_RUNTIME_KEY", "unused-placeholder")
    monkeypatch.setattr(
        "hermes_cli.runtime_provider.resolve_runtime_provider",
        lambda **_kw: {
            "api_key": os.environ.get("HERMES_TEST_RUNTIME_KEY", ""),
            "base_url": None,
            "provider": "test-provider",
            "api_mode": None,
            "command": None,
            "args": None,
        },
    )
    monkeypatch.setattr("tools.mcp_tool_discovery.discover_mcp_tools", list)
    monkeypatch.setattr(cron_scheduler, "_get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(cron_scheduler, "get_fallback_chain", lambda _cfg: [])
    monkeypatch.setattr(cron_scheduler, "_guard_job_credential_exfil", lambda _job: None)

    job = {
        "id": "verify-interrupted",
        "name": "InterruptedVerification",
        "prompt": "Do the thing",
        "schedule_display": "manual",
    }
    token = session_cron._execution.set((owner, "verify-int-session", "verify-interrupted", "verify-int-fire"))
    try:
        result = cron_scheduler.run_job(job, execution_id="verify-int-fire", cancel_event=threading.Event())
    finally:
        session_cron._execution.reset(token)

    assert result[0] is False
    assert job.get("_run_interrupted") is True
    assert db.ended == [("verify-int-session", "cron_interrupted")]


def test_cancel_event_books_cron_interrupted_and_session_cron_fallback(monkeypatch, tmp_path):
    """F-A5: a cancel_event-triggered stop (gateway shutdown/restart) marks _run_interrupted and
    books 'cron_interrupted' both in _finalize_cron_session and in gateway/session_cron.py."""
    import asyncio
    import threading
    import run_agent
    from persistence_assembly import profile_scope

    cancel_ev = threading.Event()

    class _SlowCancelledAgent(_FakeCronAgent):
        def run_conversation(self, prompt, *, task_id):
            cancel_ev.set()
            return {
                "completed": True,
                "failed": False,
                "interrupted": False,
                "final_response": "partial",
                "turn_exit_reason": "",
            }

    db = _RecordingStore()
    owner = SimpleNamespace(
        persistence=SimpleNamespace(
            scope=profile_scope(home=tmp_path),
            serves_same_store=lambda _store: True,
        )
    )
    monkeypatch.setattr("persistence_assembly.open_persistence", lambda _scope, eager=False: db)
    monkeypatch.setattr(run_agent, "AIAgent", _SlowCancelledAgent)
    monkeypatch.setattr("hermes_constants.resolve_reasoning_config", lambda *_a, **_k: None)
    monkeypatch.setenv("HERMES_TEST_RUNTIME_KEY", "unused-placeholder")
    monkeypatch.setattr(
        "hermes_cli.runtime_provider.resolve_runtime_provider",
        lambda **_kw: {
            "api_key": os.environ.get("HERMES_TEST_RUNTIME_KEY", ""),
            "base_url": None,
            "provider": "test-provider",
            "api_mode": None,
            "command": None,
            "args": None,
        },
    )
    monkeypatch.setattr("tools.mcp_tool_discovery.discover_mcp_tools", list)
    monkeypatch.setattr(cron_scheduler, "_get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(cron_scheduler, "get_fallback_chain", lambda _cfg: [])
    monkeypatch.setattr(cron_scheduler, "_guard_job_credential_exfil", lambda _job: None)

    job = {
        "id": "verify-cancel",
        "name": "CancelVerification",
        "prompt": "Do the thing",
        "schedule_display": "manual",
    }
    token = session_cron._execution.set((owner, "verify-cancel-session", "verify-cancel", "verify-cancel-fire"))
    try:
        cron_scheduler.run_job(job, execution_id="verify-cancel-fire", cancel_event=cancel_ev)
    finally:
        session_cron._execution.reset(token)

    assert job.get("_run_interrupted") is True
    assert db.ended == [("verify-cancel-session", "cron_interrupted")]

    # Verify gateway/session_cron.py fallback also chooses 'cron_interrupted' when job['_run_interrupted'] is set.
    import json
    ended_fallback: list[tuple[str, str]] = []

    class _FakeAuthority:
        db = SimpleNamespace(end_session=lambda sid, reason: ended_fallback.append((sid, reason)))
        persistence = SimpleNamespace(scope=profile_scope(home=tmp_path))
        sessions = {"fallback-int-sid": SimpleNamespace(source=SimpleNamespace(user_id="u1"))}
        pending_results: dict = {}

    def _fake_run_job(j, **_kw):
        j["_run_interrupted"] = True
        return (False, "", "", "interrupted")

    monkeypatch.setattr("cron.scheduler.run_job", _fake_run_job)
    monkeypatch.setattr(session_cron, "_ensure_fresh_cron_modules", lambda: None)

    ref = SimpleNamespace(session_id="fallback-int-sid")
    row = {
        "admission_id": "adm-1",
        "request_id": "fire-1",
        "principal_id": "u1",
        "payload": {"text": ""},
        "owner_epoch": 1,
        "generation": 1,
    }
    policy = SimpleNamespace(
        request_json=json.dumps({
            "cron_job": {"id": "j1", "name": "j1", "prompt": "p"},
            "request_id": "fire-1",
            "extra_prompt": None,
        })
    )
    with pytest.raises(RuntimeError, match="interrupted"):
        asyncio.run(session_cron.execute(_FakeAuthority(), ref, row, policy))
    assert ended_fallback == [("fallback-int-sid", "cron_interrupted")]

    # Run 2 truncated-output scenario: run_job returns success=True but job['_run_interrupted']=True.
    ended_fallback.clear()

    def _fake_run_job_truncated_ok(j, **_kw):
        j["_run_interrupted"] = True
        return (True, "partial", "partial", None)

    monkeypatch.setattr("cron.scheduler.run_job", _fake_run_job_truncated_ok)
    asyncio.run(session_cron.execute(_FakeAuthority(), ref, row, policy))
    assert ended_fallback == [("fallback-int-sid", "cron_interrupted")]
