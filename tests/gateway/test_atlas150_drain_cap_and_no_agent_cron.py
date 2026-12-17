"""ATLAS-150 / CF-117 regression & 2-way polarity tests:
1. Cap gateway drain at <=10 min (600s) across passive idle wait, cutover-retry loops,
   orphaned external drain markers, and combined passive+active shutdown drain.
2. Keep ``no_agent`` script/watchdog cron jobs ticking during passive restart waits
   while non-cron work is live, without violating CF-103 (zero livelock) or CF-115.
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import gateway.drain_control as dc
import gateway.restart_when_idle as rwi
from tests.gateway.restart_test_helpers import make_restart_runner


class TestRestartIdleCumulativeCapAndCeiling:
    def test_max_wait_env_clamped_to_600s_ceiling(self, monkeypatch):
        runner, _ = make_restart_runner()
        assert rwi.MAX_RESTART_IDLE_MAX_WAIT_S == 600.0
        assert rwi.DEFAULT_RESTART_IDLE_MAX_WAIT_S <= rwi.MAX_RESTART_IDLE_MAX_WAIT_S

        monkeypatch.setenv("HERMES_RESTART_IDLE_MAX_WAIT", "1800")
        assert rwi._resolve_restart_idle_max_wait(runner) == 600.0

        # Preserve CF-116 rollback disable (=0) and valid smaller overrides.
        monkeypatch.setenv("HERMES_RESTART_IDLE_MAX_WAIT", "0")
        assert rwi._resolve_restart_idle_max_wait(runner) == 0.0

        monkeypatch.setenv("HERMES_RESTART_IDLE_MAX_WAIT", "120")
        assert rwi._resolve_restart_idle_max_wait(runner) == 120.0

    @pytest.mark.asyncio
    async def test_cutover_retry_loop_shares_cumulative_ttl_and_self_heals(self, monkeypatch):
        """Repeated failed _try_idle_cutover attempts must NOT reset the idle TTL or loop forever."""
        runner, _ = make_restart_runner()
        runner._restart_idle_max_wait = 0.25
        runner._scale_to_zero_status = MagicMock()
        runner._serving_state = MagicMock(return_value="ready")
        runner.stop = AsyncMock()
        monkeypatch.setattr(rwi, "_POLL_S", 0.02)

        cutover_calls = 0

        async def _always_busy_cutover(_runner):
            nonlocal cutover_calls
            cutover_calls += 1
            return False

        monkeypatch.setattr(rwi, "_try_idle_cutover", _always_busy_cutover)

        assert rwi.request_restart(runner, detached=False, via_service=True) is True
        await asyncio.wait_for(runner._restart_task, timeout=2.0)

        assert cutover_calls >= 2
        assert runner._restart_requested is False
        assert runner._restart_task_started is False
        runner.stop.assert_not_awaited()
        runner._scale_to_zero_status.assert_called()

    @pytest.mark.asyncio
    async def test_busy_then_failed_cutover_does_not_reset_clock(self, monkeypatch):
        """Busy work followed by a failed cutover must keep the original started_at clock."""
        runner, _ = make_restart_runner()
        runner._restart_idle_max_wait = 0.30
        runner._scale_to_zero_status = MagicMock()
        runner._serving_state = MagicMock(return_value="ready")
        runner.stop = AsyncMock()
        monkeypatch.setattr(rwi, "_POLL_S", 0.02)

        runner._running_agents["s1"] = MagicMock()
        cutover_calls = 0

        async def _fail_cutover_and_rebusy(_runner):
            nonlocal cutover_calls
            cutover_calls += 1
            runner._running_agents["s2"] = MagicMock()
            return False

        monkeypatch.setattr(rwi, "_try_idle_cutover", _fail_cutover_and_rebusy)

        async def _briefly_clear():
            await asyncio.sleep(0.12)  # health: allow HX013 -- timed busy->cutover->busy window verifies cumulative wall-clock TTL
            runner._running_agents.clear()

        t0 = time.monotonic()
        assert rwi.request_restart(runner, detached=False, via_service=True) is True
        clearer = asyncio.create_task(_briefly_clear())
        await asyncio.wait_for(runner._restart_task, timeout=1.5)
        await clearer
        elapsed = time.monotonic() - t0

        assert cutover_calls == 1
        assert elapsed < 0.40, f"expected cumulative <=0.30s cap without reset, took {elapsed:.3f}s"
        assert runner._restart_requested is False
        runner.stop.assert_not_awaited()


class TestExternalDrainMaxAgeCap:
    def test_max_age_constant_is_capped_at_10_minutes(self):
        assert dc.DRAIN_REQUEST_MAX_AGE_SECONDS <= 600.0
        assert dc.DRAIN_REQUEST_MAX_AGE_SECONDS == 600.0

    def test_missing_or_corrupt_timestamp_expires_by_file_mtime(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        path = dc.drain_request_path()

        # Positive: fresh legacy marker without requested_at is still honoured.
        path.write_text(
            json.dumps({"action": "drain", "epoch": dc.current_instantiation_epoch()}),
            encoding="utf-8",
        )
        assert dc.drain_requested() is True

        # Negative: once file mtime exceeds DRAIN_REQUEST_MAX_AGE_SECONDS, it expires.
        stale = time.time() - (dc.DRAIN_REQUEST_MAX_AGE_SECONDS + 30)
        os.utime(path, (stale, stale))
        assert dc.drain_requested() is False

        # Corrupt requested_at with stale mtime also expires.
        path.write_text(
            json.dumps(
                {"action": "drain", "epoch": dc.current_instantiation_epoch(), "requested_at": "garbage"}
            ),
            encoding="utf-8",
        )
        os.utime(path, (stale, stale))
        assert dc.drain_requested() is False


class TestTotalDrainEnvelopeCap:
    @pytest.mark.asyncio
    async def test_stop_drain_clamps_cron_budget_by_elapsed_passive_wait(self):
        """480s passive wait + 300s cron drain would be 780s (>10m); must clamp total <= 600s."""
        from gateway.run_shutdown import GatewayShutdownMixin

        assert rwi.MAX_RESTART_IDLE_MAX_WAIT_S == 600.0

        runner, _ = make_restart_runner()
        runner._cron_drain_timeout = 300.0
        runner._restart_drain_timeout = 45.0
        runner._stop_requested_by_signal = False
        runner._restart_idle_started_at = time.monotonic() - 480.0
        runner._active_cron_job_count = MagicMock(return_value=1)
        runner._active_api_run_count = MagicMock(return_value=0)

        captured: dict[str, float] = {}

        async def _fake_drain_agents(chat_timeout, cron_timeout):
            captured["chat_timeout"] = chat_timeout
            captured["cron_timeout"] = cron_timeout
            return {}, False

        runner._drain_active_agents = _fake_drain_agents
        ctx = GatewayShutdownMixin._StopContext(deferred_count=lambda: 0, started_at=time.monotonic())

        with patch("gateway.run.GatewayRunner._mark_running_sessions_resume_pending", AsyncMock(return_value=[])):
            await GatewayShutdownMixin._stop_drain_active_work(runner, 45.0, ctx)

        assert 45.0 <= captured["cron_timeout"] <= 122.0, captured

    @pytest.mark.asyncio
    async def test_stop_drain_keeps_full_cron_budget_when_no_long_passive_wait(self):
        """Fast restart (no long passive wait) retains full 300s cron drain budget."""
        from gateway.run_shutdown import GatewayShutdownMixin

        runner, _ = make_restart_runner()
        runner._cron_drain_timeout = 300.0
        runner._restart_drain_timeout = 45.0
        runner._stop_requested_by_signal = False
        runner._restart_idle_started_at = time.monotonic() - 2.0
        runner._active_cron_job_count = MagicMock(return_value=1)
        runner._active_api_run_count = MagicMock(return_value=0)

        captured: dict[str, float] = {}

        async def _fake_drain_agents(chat_timeout, cron_timeout):
            captured["chat_timeout"] = chat_timeout
            captured["cron_timeout"] = cron_timeout
            return {}, False

        runner._drain_active_agents = _fake_drain_agents
        ctx = GatewayShutdownMixin._StopContext(deferred_count=lambda: 0, started_at=time.monotonic())

        with patch("gateway.run.GatewayRunner._mark_running_sessions_resume_pending", AsyncMock(return_value=[])):
            await GatewayShutdownMixin._stop_drain_active_work(runner, 45.0, ctx)

        assert captured["cron_timeout"] == pytest.approx(300.0, abs=1.0)


class TestNoAgentCronDuringPassiveRestartWait:
    def test_can_dispatch_no_agent_polarity(self, monkeypatch):
        from gateway.run_bootstrap import (
            _inprocess_cron_can_dispatch,
            _inprocess_cron_can_dispatch_no_agent,
        )

        runner, _ = make_restart_runner()
        runner._draining = False
        runner._external_drain_active = False
        runner._restart_requested = True
        runner._running_agents["chat:1"] = MagicMock()
        runner._wedged_chat_agent_count = MagicMock(return_value=0)

        # CF-103 / CF-115 invariant preserved: general dispatch stays False.
        assert _inprocess_cron_can_dispatch(runner) is False
        # Positive: non-cron work is live -> no_agent script crons MAY tick.
        assert _inprocess_cron_can_dispatch_no_agent(runner) is True

        # Negative (anti-livelock): once non-cron work clears, no_agent dispatch stops so await_idle converges.
        runner._running_agents.clear()
        assert _inprocess_cron_can_dispatch_no_agent(runner) is False

        # Negative: if the only chat turn is wedged, do NOT dispatch new no_agent jobs.
        runner._running_agents["chat:wedged"] = MagicMock()
        runner._wedged_chat_agent_count = MagicMock(return_value=1)
        assert _inprocess_cron_can_dispatch_no_agent(runner) is False

        # Negative: active _draining or _external_drain_active blocks no_agent too.
        runner._wedged_chat_agent_count = MagicMock(return_value=0)
        runner._draining = True
        assert _inprocess_cron_can_dispatch_no_agent(runner) is False
        runner._draining = False
        runner._external_drain_active = True
        assert _inprocess_cron_can_dispatch_no_agent(runner) is False
        runner._external_drain_active = False

        # Negative: config/runner rollback toggle disables no_agent dispatch during restart.
        runner._cron_no_agent_during_restart = False
        assert _inprocess_cron_can_dispatch_no_agent(runner) is False

    def test_scheduler_tick_no_agent_only_filters_and_preserves_agent_jobs(self, monkeypatch):
        """With can_dispatch=False and no_agent_only=True, only no_agent jobs advance & run."""
        from cron import scheduler as _sched
        from cron import scheduler_tick

        due = [
            {"id": "job-watchdog", "name": "watchdog", "no_agent": True, "script": "echo ok"},
            {"id": "job-llm", "name": "llm-job", "no_agent": False, "prompt": "do work"},
        ]
        advanced_ids: list[str] = []
        dispatched_ids: list[str] = []

        monkeypatch.setattr(_sched, "_should_yield_tick_to_fresh_gateway", lambda: None)
        monkeypatch.setattr(scheduler_tick, "_acquire_tick_lock_or_degrade", lambda _s: 99)
        monkeypatch.setattr(_sched, "_release_tick_lock", lambda _fd: None)
        monkeypatch.setattr(scheduler_tick, "_pre_dispatch_housekeeping", lambda _s, _h: None)
        monkeypatch.setattr(_sched, "_maybe_run_worktree_maintenance", lambda: None)
        monkeypatch.setattr(_sched, "get_due_jobs", lambda: list(due))
        monkeypatch.setattr(_sched, "_sweep_stale_inflight_for_tick", lambda _jobs: None)
        monkeypatch.setattr(_sched, "_sweep_mcp_orphans", lambda: None)
        monkeypatch.setattr(_sched, "_sweep_mcp_orphans_when_all_done", lambda _f: None)
        monkeypatch.setattr(_sched, "_resolve_max_parallel_workers", lambda: 1)
        monkeypatch.setattr(_sched, "_get_parallel_pool", lambda _w: object())

        def _fake_advance(ids):
            advanced_ids.extend(ids)

        def _fake_submit(job, _pool, _fn):
            dispatched_ids.append(job["id"])
            fut = MagicMock()
            fut.result.return_value = True
            return fut

        monkeypatch.setattr(_sched, "advance_next_runs", _fake_advance)
        monkeypatch.setattr(_sched, "_submit_with_guard", _fake_submit)

        with patch("cron.scheduler_gateway_gate.refuse_agent_jobs_without_gateway", side_effect=lambda j, **k: j):
            count = scheduler_tick.tick(
                verbose=False, sync=False, can_dispatch=lambda: True, no_agent_only=True
            )
        assert count == 1
        assert advanced_ids == ["job-watchdog"]
        assert dispatched_ids == ["job-watchdog"]

        # Negative (TOCTOU lock-wait race): if the no_agent gate flips False before the
        # post-lock check runs, even no_agent_only=True must abort without dispatching.
        advanced_ids.clear()
        dispatched_ids.clear()
        count_race = scheduler_tick.tick(
            verbose=False, sync=False, can_dispatch=lambda: False, no_agent_only=True
        )
        assert count_race == 0
        assert advanced_ids == []
        assert dispatched_ids == []

        advanced_ids.clear()
        dispatched_ids.clear()
        count_paused = scheduler_tick.tick(
            verbose=False, sync=False, can_dispatch=lambda: False
        )
        assert count_paused == 0
        assert advanced_ids == []
        assert dispatched_ids == []

    def test_inprocess_scheduler_single_and_multiplex_pass_no_agent_only(self, tmp_path, monkeypatch):
        """End-to-end InProcessCronScheduler loop invokes tick(no_agent_only=True) during passive hold."""
        from cron.scheduler_provider import InProcessCronScheduler

        sched = InProcessCronScheduler()
        monkeypatch.setattr(sched, "recover_interrupted", lambda: 0)
        def no_agent_gate() -> bool:
            return True

        calls_single: list[dict] = []
        stop_single = threading.Event()

        def _fake_tick_single(*args, **kwargs):
            calls_single.append(dict(kwargs))
            stop_single.set()
            return 0

        with (
            patch("cron.scheduler.tick", side_effect=_fake_tick_single),
            patch("cron.jobs.record_ticker_heartbeat"),
            patch("cron.jobs.clear_ticker_error"),
            patch("cron.jobs.record_ticker_error"),
            patch("cron.scheduler_ownership.register_ticked_homes"),
            patch("cron.dispatch_hold.note_held") as mock_held,
        ):
            sched.start(
                stop_single,
                interval=0.01,
                can_dispatch=lambda: False,
                can_dispatch_no_agent=no_agent_gate,
            )

        assert len(calls_single) == 1
        assert calls_single[0].get("no_agent_only") is True
        assert calls_single[0].get("can_dispatch") is no_agent_gate
        mock_held.assert_called()

        # Multiplex loop parity
        calls_multi: list[dict] = []
        stop_multi = threading.Event()

        def _fake_tick_multi(*args, **kwargs):
            calls_multi.append(dict(kwargs))
            stop_multi.set()
            return 0

        with (
            patch("cron.scheduler.tick", side_effect=_fake_tick_multi),
            patch("cron.jobs.record_ticker_heartbeat"),
            patch("cron.jobs.clear_ticker_error"),
            patch("cron.jobs.record_ticker_error"),
            patch("cron.scheduler_ownership.register_ticked_homes"),
            patch("cron.dispatch_hold.note_held_profiles") as mock_held_profiles,
            patch("cron.scheduler_preflight.primary_routes_pass"),
        ):
            sched.start(
                stop_multi,
                interval=0.01,
                profile_homes=[("default", tmp_path)],
                can_dispatch=lambda: False,
                can_dispatch_no_agent=no_agent_gate,
            )

        assert len(calls_multi) == 1
        assert calls_multi[0].get("no_agent_only") is True
        assert calls_multi[0].get("can_dispatch") is no_agent_gate
        mock_held_profiles.assert_called()

    def test_cancelled_restart_clears_idle_started_at_so_later_shutdown_not_clamped(self):
        """A cancelled pending restart must not leave stale _restart_idle_started_at behind."""
        runner, _ = make_restart_runner()
        runner._restart_requested = True
        runner._restart_task_started = True
        runner._restart_idle_started_at = time.monotonic() - 590.0

        res = rwi.cancel_update_pause(runner)
        assert res["cancelled"] is True
        assert "_restart_idle_started_at" not in runner.__dict__
        assert rwi.clamp_cron_drain_timeout(runner, 300.0, 30.0) == 300.0
