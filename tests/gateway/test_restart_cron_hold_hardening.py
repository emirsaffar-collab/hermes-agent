"""Polarity tests for CF-115 (webhook cron restart gate) and CF-116 (bounded restart-idle self-heal).

RCA 2026-12-16:
- CF-115: WebhookAdapter._handle_cron_trigger bypassed _inprocess_cron_can_dispatch(), allowing
  webhook-driven cron jobs (chat-fast-lane) to keep spawning multi-minute in-process runs during
  await_idle() and livelocking graceful restart cutover.
- CF-116: An orphaned SIGUSR1 / pause-for-update held _restart_requested=True indefinitely while
  _inprocess_cron_can_dispatch() returned False, starving scheduled crons for 91 minutes.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from gateway.config import PlatformConfig
from gateway.platforms.webhook import WebhookAdapter
from tests.gateway.restart_test_helpers import make_restart_runner
from gateway.restart_when_idle import (
    DEFAULT_RESTART_IDLE_MAX_WAIT_S,
    _resolve_restart_idle_max_wait,
    request_service_restart,
)
from gateway.run_bootstrap import _inprocess_cron_can_dispatch


class _DummyRunner:
    def __init__(self, *, active: int = 1, max_wait: float | None = None) -> None:
        self._active = active
        self._restart_task_started = False
        self._restart_requested = False
        self._restart_detached = False
        self._restart_via_service = False
        self._restart_task = None
        self._restart_force_event = None
        self._stop_task = None
        self._draining = False
        self._external_drain_active = False
        self._restart_after_turn_timeout = 1800.0
        self._restart_drain_timeout = 30.0
        self._cron_drain_timeout = 30.0
        if max_wait is not None:
            self._restart_idle_max_wait = max_wait
        self.status_writes: list[str] = []
        self.stop_calls: list[dict] = []
        self.config = SimpleNamespace(multiplex_profiles=False)
        self.session_ticket_store = None
        self.session_authorities = SimpleNamespace()
        self.adapters = {}

    def served_profile_names(self) -> list[str]:
        return ["default"]

    def session_runtime_descriptor(self) -> dict:
        return {"state": "running", "capabilities": []}

    def _awaitable_work_count(self) -> int:
        return self._active

    def _describe_active_work(self) -> list[dict]:
        return [{"kind": "chat", "session": "agent:default:local:dm:local-1"}] if self._active else []

    def _serving_state(self) -> str:
        return "running"

    def _scale_to_zero_status(self, state: str, _err_msg: str) -> None:
        self.status_writes.append(state)

    async def stop(self, **kwargs) -> None:
        self.stop_calls.append(kwargs)


def _make_webhook_adapter() -> WebhookAdapter:
    cfg = PlatformConfig(
        enabled=True,
        extra={
            "host": "127.0.0.1",
            "port": 0,
            "routes": {
                "chat-fast-lane": {
                    "path": "/webhooks/chat-fast-lane",
                    "cron_job": "c247fast0001",
                    "secret": "test-webhook-secret",
                }
            },
        },
    )
    return WebhookAdapter(cfg)


@pytest.mark.asyncio
async def test_cf115_webhook_cron_trigger_defers_503_during_restart_and_drain(monkeypatch) -> None:
    """Positive & negative polarity for CF-115."""
    monkeypatch.delenv("HERMES_WEBHOOK_CRON_RESTART_GATE", raising=False)
    adapter = _make_webhook_adapter()
    runner = _DummyRunner(active=1)
    authority = SimpleNamespace(runner=runner)
    loop = asyncio.get_running_loop()
    fired: list[tuple[str, str]] = []

    def _fake_exec(job_ref: str, event_context: str) -> dict:
        fired.append((job_ref, event_context))
        return {"success": True}

    route_cfg = {"cron_job": "c247fast0001"}

    with patch("gateway.session_cron.owner_for_home", return_value=(authority, loop)), \
         patch("tools.cronjob_tools.execute_job_for_event", side_effect=_fake_exec):
        # 1. Restart requested -> 503 deferred, nothing spawned.
        runner._restart_requested = True
        resp = adapter._handle_cron_trigger("msg", route_cfg, "chat-fast-lane", "chat", "deliv-1")
        assert resp.status == 503
        assert resp.headers.get("Retry-After") == "30"
        body = json.loads(resp.text or "{}")
        assert body["status"] == "deferred"
        assert body["reason"] == "gateway_restarting"
        assert len(adapter._background_tasks) == 0
        assert fired == []

        # 2. Draining -> 503 with gateway_draining.
        runner._draining = True
        resp_drain = adapter._handle_cron_trigger("msg", route_cfg, "chat-fast-lane", "chat", "deliv-2")
        assert resp_drain.status == 503
        assert json.loads(resp_drain.text or "{}")["reason"] == "gateway_draining"

        # 3. Rollback switch HERMES_WEBHOOK_CRON_RESTART_GATE=0 disables deferral.
        monkeypatch.setenv("HERMES_WEBHOOK_CRON_RESTART_GATE", "0")
        resp_bypass = adapter._handle_cron_trigger("msg", route_cfg, "chat-fast-lane", "chat", "deliv-3")
        assert resp_bypass.status == 202
        await asyncio.gather(*list(adapter._background_tasks))
        assert len(fired) == 1

        # 4. Normal running state (switch back on) -> 202 accepted and executed.
        monkeypatch.setenv("HERMES_WEBHOOK_CRON_RESTART_GATE", "1")
        runner._draining = False
        runner._restart_requested = False
        resp_ok = adapter._handle_cron_trigger("msg", route_cfg, "chat-fast-lane", "chat", "deliv-4")
        assert resp_ok.status == 202
        await asyncio.gather(*list(adapter._background_tasks))
        assert len(fired) == 2


@pytest.mark.asyncio
async def test_cf116_restart_when_idle_self_heals_after_max_wait(monkeypatch) -> None:
    """Positive polarity for CF-116: bounded wait auto-cancels so cron dispatch resumes without stop()."""
    monkeypatch.setenv("HERMES_RESTART_IDLE_MAX_WAIT", "0.18")
    runner, _adapter = make_restart_runner()
    runner._running_agents["agent:default:local:dm:local-1"] = MagicMock()
    stop_calls: list[dict] = []

    async def _fake_stop(**kwargs) -> None:
        stop_calls.append(kwargs)

    status_writes: list[str] = []
    runner._scale_to_zero_status = lambda state, _msg: status_writes.append(state)
    runner.stop = _fake_stop

    assert _inprocess_cron_can_dispatch(runner) is True
    assert request_service_restart(runner) is True
    assert runner._restart_requested is True
    assert _inprocess_cron_can_dispatch(runner) is False

    task = runner._restart_task
    assert task is not None
    await asyncio.wait_for(task, timeout=2.0)

    # Self-healed: no stop() called, cron dispatch unblocked, status restored, next restart works.
    assert stop_calls == []
    assert runner._restart_requested is False
    assert runner._restart_task_started is False
    assert runner._restart_task is None
    assert _inprocess_cron_can_dispatch(runner) is True
    assert status_writes[-1] == "running"

    # Subsequent restart succeeds cleanly once work finishes.
    runner._running_agents.clear()
    assert request_service_restart(runner) is True
    await asyncio.wait_for(runner._restart_task, timeout=2.0)
    assert len(stop_calls) == 1
    assert stop_calls[0]["service_restart"] is True


def test_cf116_resolve_max_wait_defaults_and_zero_disable(monkeypatch) -> None:
    """Config/env polarity for _resolve_restart_idle_max_wait."""
    monkeypatch.delenv("HERMES_RESTART_IDLE_MAX_WAIT", raising=False)
    r_default = _DummyRunner()
    assert _resolve_restart_idle_max_wait(r_default) == DEFAULT_RESTART_IDLE_MAX_WAIT_S == 480.0

    r_attr = _DummyRunner(max_wait=120.0)
    assert _resolve_restart_idle_max_wait(r_attr) == 120.0

    monkeypatch.setenv("HERMES_RESTART_IDLE_MAX_WAIT", "0")
    assert _resolve_restart_idle_max_wait(r_attr) == 0.0

    monkeypatch.setenv("HERMES_RESTART_IDLE_MAX_WAIT", "300")
    assert _resolve_restart_idle_max_wait(r_attr) == 300.0

    # E2: non-finite values (nan / inf) must fall back to DEFAULT_RESTART_IDLE_MAX_WAIT_S
    for bad in ("nan", "NaN", "inf", "-inf"):
        monkeypatch.setenv("HERMES_RESTART_IDLE_MAX_WAIT", bad)
        assert _resolve_restart_idle_max_wait(r_default) == DEFAULT_RESTART_IDLE_MAX_WAIT_S == 480.0


@pytest.mark.asyncio
async def test_cf115_http_503_does_not_poison_delivery_id_dedupe(monkeypatch) -> None:
    """E1 regression: a 503-deferred webhook cron request MUST NOT record delivery_id so the
    caller's retry with the SAME delivery_id executes (202) instead of being dropped (200 duplicate)."""
    from aiohttp.test_utils import make_mocked_request

    monkeypatch.delenv("HERMES_WEBHOOK_CRON_RESTART_GATE", raising=False)
    adapter = _make_webhook_adapter()
    runner = _DummyRunner(active=1)
    runner._restart_requested = True
    authority = SimpleNamespace(runner=runner)
    loop = asyncio.get_running_loop()
    fired: list[tuple[str, str]] = []

    def _fake_exec(job_ref: str, event_context: str) -> dict:
        fired.append((job_ref, event_context))
        return {"success": True}

    import hashlib, hmac
    payload_bytes = json.dumps({"text": "hello"}).encode("utf-8")
    sig = "sha256=" + hmac.new(b"test-webhook-secret", payload_bytes, hashlib.sha256).hexdigest()

    async def _make_req(delivery_hdr: str):
        req = make_mocked_request(
            "POST",
            "/webhooks/chat-fast-lane",
            match_info={"route_name": "chat-fast-lane"},
            headers={
                "Content-Type": "application/json",
                "X-Delivery-Id": delivery_hdr,
                "X-Hub-Signature-256": sig,
            },
        )
        async def _read() -> bytes:
            return payload_bytes
        req.read = _read  # type: ignore[method-assign]
        return req

    with patch("gateway.session_cron.owner_for_home", return_value=(authority, loop)), \
         patch("tools.cronjob_tools.execute_job_for_event", side_effect=_fake_exec):
        # First attempt during restart -> 503 Retry-After: 30, NOT recorded in dedupe cache
        r1 = await adapter._handle_webhook(await _make_req("retry-same-id-42"))
        assert r1.status == 503
        assert r1.headers.get("Retry-After") == "30"
        assert fired == []

        # Restart clears -> retry with the EXACT SAME delivery_id MUST return 202 and execute!
        runner._restart_requested = False
        r2 = await adapter._handle_webhook(await _make_req("retry-same-id-42"))
        assert r2.status == 202, f"Expected 202 on retry after 503, got {r2.status}: {r2.text}"
        await asyncio.gather(*list(adapter._background_tasks))
        assert len(fired) == 1

        # Third request with SAME delivery_id AFTER 202 accepted -> genuine duplicate (200)
        r3 = await adapter._handle_webhook(await _make_req("retry-same-id-42"))
        assert r3.status == 200
        assert json.loads(r3.text or "{}")["status"] == "duplicate"
