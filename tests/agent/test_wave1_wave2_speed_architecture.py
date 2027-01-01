"""Tests for Wave 1/2 speed & 24/7 bulkhead architecture upgrades (MARKER-GUARD-SELFTEST):
- W1-C: Cron scheduler two-pool bulkhead isolation (interactive_chat vs background_other)
- W2-A: _FAST_ACCEPT_ABSENT_RE polarity fix + parallel fail-closed pre_tool_call dispatch (deny > ask > allow)
- W2-B: Vertex regional TTFB stale cap lowered to 75s
"""

from __future__ import annotations

import threading
import time

from agent import chat_completion_stream_monitor as sm
from agent import shell_hooks
from cron import scheduler as sched
from hermes_cli.plugins import PluginManager


def test_cron_bulkhead_lane_classification_and_pool_isolation(tmp_path, monkeypatch):
    """Interactive chat and fast_script (no_agent) jobs stay isolated even when background_other is saturated."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_CRON_BULKHEAD", raising=False)
    assert sched._job_bulkhead_lane({"id": "c247fast0001", "name": "chat247-owner-fast"}) == "interactive_chat"
    assert sched._job_bulkhead_lane({"id": "evelina1", "name": "evelina-responder"}) == "interactive_chat"
    assert sched._job_bulkhead_lane({"id": "scr1", "name": "bi-daily-sync", "no_agent": True}) == "fast_script"
    assert sched._job_bulkhead_lane({"id": "audit1", "name": "atlas-daily-audit"}) == "background_other"
    assert sched._job_bulkhead_lane({"id": "audit2", "name": "atlas-daily-audit", "no_agent": False}) == "background_other"
    assert sched._job_bulkhead_lane({"id": "x1", "name": "custom", "lane": "interactive_chat"}) == "interactive_chat"
    assert sched._job_bulkhead_lane({"id": "x2", "name": "custom", "lane": "fast_script"}) == "fast_script"
    assert sched._job_bulkhead_lane({"id": "x3", "name": "custom", "no_agent": True, "lane": "background_other"}) == "background_other"

    # Worker partition invariants across small and production sizes
    assert sched._bulkhead_lane_workers(None, "fast_script") is None
    assert sched._bulkhead_lane_workers(1, "fast_script") == 1
    assert sched._bulkhead_lane_workers(2, "fast_script") == 1
    for total in (3, 4, 6, 10, 12, 20):
        c = sched._bulkhead_lane_workers(total, "interactive_chat")
        s = sched._bulkhead_lane_workers(total, "fast_script")
        b = sched._bulkhead_lane_workers(total, "background_other")
        assert c >= 1 and s >= 1 and b >= 1
        assert c + s + b == total
    assert sched._bulkhead_lane_workers(20, "interactive_chat") == 8
    assert sched._bulkhead_lane_workers(20, "fast_script") == 6
    assert sched._bulkhead_lane_workers(20, "background_other") == 6

    bg_pool = sched._get_bulkhead_pool(2, "background_other")
    script_pool = sched._get_bulkhead_pool(2, "fast_script")
    chat_pool = sched._get_bulkhead_pool(2, "interactive_chat")
    assert len({id(bg_pool), id(script_pool), id(chat_pool)}) == 3

    release_bg = threading.Event()
    bg_started = threading.Event()

    def _blocking_bg():
        bg_started.set()
        release_bg.wait(timeout=5.0)
        return "bg_done"

    bg_fut = None
    try:
        bg_fut = bg_pool.submit(_blocking_bg)
        assert bg_started.wait(timeout=2.0)

        # Even with background_other 100% saturated (1/1 worker blocked), interactive_chat and fast_script run immediately
        t0 = time.monotonic()
        chat_fut = chat_pool.submit(lambda: "chat_fast")
        script_fut = script_pool.submit(lambda: "script_fast")
        assert chat_fut.result(timeout=1.0) == "chat_fast"
        assert script_fut.result(timeout=1.0) == "script_fast"
        assert (time.monotonic() - t0) < 0.5
    finally:
        release_bg.set()
        if bg_fut is not None:
            bg_fut.result(timeout=2.0)
        sched.discard_parallel_pools([sched.hermes_home_key(tmp_path)])


def test_cron_tick_bulkhead_routes_due_jobs_into_three_isolated_lanes(tmp_path, monkeypatch):
    """End-to-end tick() routes chat, no_agent script, and background agent jobs in lane priority order."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_CRON_BULKHEAD", raising=False)
    monkeypatch.setattr(sched, "_resolve_max_parallel_workers", lambda: 6)

    seen: list[tuple[str, str]] = []

    class _FakePool:
        def __init__(self, lane_name: str):
            self.lane_name = lane_name

        def submit(self, fn, *args, **kwargs):
            from concurrent.futures import Future
            fut: Future = Future()
            try:
                fut.set_result(fn(*args, **kwargs))
            except BaseException as exc:
                fut.set_exception(exc)
            return fut

    def _fake_get_bulkhead_pool(max_workers: int, lane: str):
        assert max_workers == 6
        return _FakePool(lane)

    def _fake_submit_with_guard(job, pool, fn):
        seen.append((job["id"], pool.lane_name))
        return pool.submit(fn, job)

    due = [
        {"id": "bg1", "name": "nightly-audit", "schedule": {"kind": "every", "minutes": 60}},
        {"id": "scr1", "name": "bi-sync", "no_agent": True, "schedule": {"kind": "every", "minutes": 5}},
        {"id": "chat1", "name": "chat247-ping", "schedule": {"kind": "every", "minutes": 3}},
    ]
    monkeypatch.setattr(sched, "get_due_jobs", lambda: list(due))
    monkeypatch.setattr(sched, "advance_next_runs", lambda _ids: None)
    monkeypatch.setattr(sched, "_sweep_stale_inflight_for_tick", lambda _jobs: None)
    monkeypatch.setattr(sched, "_maybe_run_worktree_maintenance", lambda: None)
    monkeypatch.setattr(sched, "_sweep_mcp_orphans", lambda: None)
    monkeypatch.setattr(sched, "_should_yield_tick_to_fresh_gateway", lambda: None)
    monkeypatch.setattr(sched, "_get_bulkhead_pool", _fake_get_bulkhead_pool)
    monkeypatch.setattr(sched, "_submit_with_guard", _fake_submit_with_guard)
    monkeypatch.setattr(sched, "_process_due_job", lambda job, adapters, loop, verbose: True)
    monkeypatch.setattr("cron.scheduler_tick._pre_dispatch_housekeeping", lambda _s, _h: None)
    monkeypatch.setattr("cron.scheduler_gateway_gate.refuse_agent_jobs_without_gateway", lambda jobs, transitioning_only=True: jobs)
    monkeypatch.setattr("cron.store_health.dispatch_blocked", lambda _jobs: False)

    ran = sched.tick(verbose=False, sync=True)
    assert ran == 3
    assert seen == [
        ("chat1", "interactive_chat"),
        ("scr1", "fast_script"),
        ("bg1", "background_other"),
    ]


def test_fast_accept_marker_and_persona_guards_polarity():
    """W2-A: tool names alone must NOT defeat fast-accept; actual marker/persona tokens still run."""
    benign_terminal = {"tool_name": "terminal", "args": {"command": "git status -s"}}
    assert shell_hooks._fast_accept_pre_tool_hook("/path/to/marker-corruption-guard.py", benign_terminal) is True
    assert shell_hooks._fast_accept_pre_tool_hook("/path/to/persona-save-guard.py", benign_terminal) is True

    bad_marker = {"tool_name": "write_file", "args": {"content": "text HERMES-CONTEXT-" + "COMPRESSION here"}}
    assert shell_hooks._fast_accept_pre_tool_hook("/path/to/marker-corruption-guard.py", bad_marker) is False

    bad_omitted = {"tool_name": "terminal", "args": {"command": "echo '⟪400 chars omitted⟫'"}}
    assert shell_hooks._fast_accept_pre_tool_hook("/path/to/marker-corruption-guard.py", bad_omitted) is False

    bad_persona = {"tool_name": "execute_code", "args": {"code": "txt = open('MASTER-PERSONA.md').read()"}}
    assert shell_hooks._fast_accept_pre_tool_hook("/path/to/persona-save-guard.py", bad_persona) is False


def test_parallel_pre_tool_call_speed_and_precedence(monkeypatch):
    """W2-A: pre_tool_call runs matched hooks concurrently and merges block/deny > ask > allow."""
    monkeypatch.delenv("HERMES_HOOKS_SERIAL", raising=False)
    pm = PluginManager()

    def _ask_hook(**kwargs):
        time.sleep(0.15)
        return {"action": "ask", "message": "confirm?"}

    def _block_hook(**kwargs):
        time.sleep(0.15)
        return {"action": "block", "message": "denied!"}

    def _allow_hook_1(**kwargs):
        time.sleep(0.15)

    def _allow_hook_2(**kwargs):
        time.sleep(0.15)
        return {"context": "note"}

    t0 = time.monotonic()
    results = pm._run_hook_callbacks(
        "pre_tool_call",
        [_allow_hook_2, _ask_hook, _allow_hook_1, _block_hook],
        {"tool_name": "terminal", "args": {"command": "ls"}},
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 0.45, f"Expected parallel execution (<0.45s), took {elapsed:.3f}s"
    assert results[0]["action"] == "block"
    assert results[1]["action"] == "ask"
    assert results[2] == {"context": "note"}

    # Escape hatch: HERMES_HOOKS_SERIAL=1 forces serial execution
    monkeypatch.setenv("HERMES_HOOKS_SERIAL", "1")
    t1 = time.monotonic()
    pm._run_hook_callbacks(
        "pre_tool_call",
        [_allow_hook_1, _allow_hook_1, _allow_hook_1],
        {"tool_name": "terminal", "args": {"command": "ls"}},
    )
    assert (time.monotonic() - t1) >= 0.40


def test_vertex_regional_ttfb_stale_cap_default():
    assert sm.VERTEX_REGIONAL_TTFB_STALE_CAP_SECONDS == 75.0
    assert sm.VERTEX_MULTI_REGION_TTFB_STALE_CAP_SECONDS == 150.0


def test_vertex_multi_region_eu_us_uses_150s_ttfb_cap_while_single_region_keeps_75s():
    from types import SimpleNamespace
    from typing import Any

    def _cap_for(url: str) -> float:
        mon: Any = sm.StreamingWaitMonitor()
        mon._stream_stale_timeout = 600.0
        mon.clients = SimpleNamespace(diag={})
        mon.agent = SimpleNamespace(provider="vertex", _last_routed_base_url=url, base_url=url)
        return mon._effective_stale_timeout()

    assert _cap_for("https://aiplatform.eu.rep.googleapis.com/v1beta1/projects/uop-atlas/locations/eu/endpoints/openapi") == 150.0
    assert _cap_for("https://aiplatform.us.rep.googleapis.com/v1beta1/projects/uop-atlas/locations/us/endpoints/openapi") == 150.0
    assert _cap_for("https://aiplatform.googleapis.com/v1beta1/projects/uop-atlas/locations/global/endpoints/openapi") == 150.0
    assert _cap_for("https://europe-west2-aiplatform.googleapis.com/v1beta1/projects/uop-atlas/locations/europe-west2/endpoints/openapi") == 75.0


def test_pre_llm_call_runs_in_parallel_preserving_registration_order(monkeypatch):
    monkeypatch.delenv("HERMES_HOOKS_SERIAL", raising=False)
    pm = PluginManager()

    def _hook(label: str):
        def _cb(**_kwargs):
            time.sleep(0.12)
            return {"context": label}
        return _cb

    t0 = time.monotonic()
    results = pm._run_hook_callbacks(
        "pre_llm_call",
        [_hook("first"), _hook("second"), _hook("third"), _hook("fourth")],
        {"session_id": "s1"},
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 0.35, f"Expected parallel pre_llm_call (<0.35s), took {elapsed:.3f}s"
    assert [r["context"] for r in results] == ["first", "second", "third", "fourth"]


def test_post_tool_call_shell_hook_async_dispatch_and_sync_override(tmp_path, monkeypatch):
    from agent import shell_hooks as sh

    marker = tmp_path / "post_hook_ran.txt"
    script = tmp_path / "slow_post.sh"
    script.write_text(f"#!/bin/sh\nsleep 0.25\necho done > '{marker}'\n", encoding="utf-8")
    script.chmod(0o755)

    spec = sh.ShellHookSpec(event="post_tool_call", command=str(script), matcher="terminal")
    cb = sh._make_callback(spec)
    monkeypatch.setattr("agent.safe_worker_policy.safe_worker_enabled", lambda: False)
    monkeypatch.setattr("tools.context.host_feature_enabled", lambda _name: True)

    # Async mode: returns immediately (<0.08s) while subprocess finishes in background
    monkeypatch.delenv("HERMES_POST_TOOL_SHELL_HOOKS_SYNC", raising=False)
    monkeypatch.setenv("HERMES_POST_TOOL_SHELL_HOOKS_ASYNC", "1")
    t0 = time.monotonic()
    assert cb(tool_name="terminal", args={"command": "ls"}) is None
    assert (time.monotonic() - t0) < 0.12
    sh.flush_async_shell_hooks(timeout=3.0)
    assert marker.read_text(encoding="utf-8").strip() == "done"

    # Sync escape hatch: blocks until subprocess completes
    marker.unlink()
    monkeypatch.setenv("HERMES_POST_TOOL_SHELL_HOOKS_SYNC", "1")
    t1 = time.monotonic()
    assert cb(tool_name="terminal", args={"command": "ls"}) is None
    assert (time.monotonic() - t1) >= 0.20
    assert marker.read_text(encoding="utf-8").strip() == "done"
