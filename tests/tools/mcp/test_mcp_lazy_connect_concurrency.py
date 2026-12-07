"""Regression & polarity tests for lazy MCP connect concurrency and interrupt handling (RCA 2026-12-07)."""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

from tests.tools.mcp.fixtures import reset_mcp_state
from tools.context import set_interrupt
from tools.mcp import manager as _mgr
from tools.mcp import runtime as _rt
from tools.mcp.models import _server_key, get_runtime_store


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def _seed_lazy_server(name: str = "lazy_chat") -> tuple[str, dict]:
    store = get_runtime_store()
    cfg = {"url": "http://127.0.0.1:8082/mcp", "trust": "full", "lazy": True, "connect_timeout": 5}
    with store.lock:
        key = _server_key(name)
        store.lazy_configs[key] = cfg
        store.lazy_tool_names[key] = []
    return name, cfg


def _fake_live_server(name: str) -> SimpleNamespace:
    return SimpleNamespace(name=name, session=object(), _registered_tool_names=[])


def test_interrupt_during_lazy_connect_does_not_arm_cooldown(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bug A: caller Stop/interrupt must NOT poison the server with a 30s connect-failure cooldown."""
    name, _cfg = _seed_lazy_server()
    store = get_runtime_store()
    entered = threading.Event()
    calls = 0

    async def _slow_discover(srv_name: str, cfg: dict):
        nonlocal calls
        calls += 1
        if calls == 1:
            entered.set()
            await asyncio.sleep(5.0)
        srv = _fake_live_server(srv_name)
        _mgr._adopt_server(srv_name, srv)
        with store.lock:
            _mgr._finish_connecting_locked(_server_key(srv_name))
        return []

    monkeypatch.setattr(_mgr, "_discover_and_register_server", _slow_discover)

    worker_tid: list[int] = []
    first_result: list[bool] = []

    def _run_first() -> None:
        worker_tid.append(threading.current_thread().ident or 0)
        try:
            first_result.append(_mgr._ensure_lazy_server_connected(name))
        finally:
            set_interrupt(False)

    t = threading.Thread(target=_run_first)
    t.start()
    assert entered.wait(timeout=3.0), "first connect never started"
    set_interrupt(True, thread_id=worker_tid[0], reason="explicit stop requested")
    t.join(timeout=3.0)

    assert first_result == [False]
    with store.lock:
        key = _server_key(name)
        assert key not in store.connecting
        assert not _mgr._connect_cooldown_active(name), "interrupt must not arm failure cooldown"
        assert key not in store.connect_failures

    # Immediate retry on a healthy thread must succeed with zero cooldown wait
    assert _mgr._ensure_lazy_server_connected(name) is True
    assert calls == 2


def test_runtime_interrupt_uses_explicit_reason_and_falls_back_cleanly() -> None:
    """runtime._run_on_mcp_loop propagates get_interrupt_reason() when set and preserves default fallback."""
    _rt._ensure_mcp_loop()

    async def _never():
        await asyncio.sleep(5.0)

    # Explicit reason (e.g. Stop button)
    set_interrupt(True, reason="explicit stop requested")
    try:
        with pytest.raises(InterruptedError) as exc_explicit:
            _rt._run_on_mcp_loop(_never, timeout=5.0)
        assert "explicit stop requested" in str(exc_explicit.value)
    finally:
        set_interrupt(False)

    # Default fallback when no reason was provided
    set_interrupt(True)
    try:
        with pytest.raises(InterruptedError) as exc_default:
            _rt._run_on_mcp_loop(_never, timeout=5.0)
        assert "User sent a new message" in str(exc_default.value)
    finally:
        set_interrupt(False)


def test_concurrent_lazy_connect_waits_for_in_flight_leader(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bug B: sibling session arriving while key is in _store.connecting waits instead of failing in 0.05s."""
    name, _cfg = _seed_lazy_server()
    store = get_runtime_store()
    leader_in_flight = threading.Event()
    release_leader = threading.Event()
    calls = 0

    async def _gated_discover(srv_name: str, cfg: dict):
        nonlocal calls
        calls += 1
        leader_in_flight.set()
        while not release_leader.is_set():
            await asyncio.sleep(0.02)
        srv = _fake_live_server(srv_name)
        _mgr._adopt_server(srv_name, srv)
        with store.lock:
            _mgr._finish_connecting_locked(_server_key(srv_name))
        return []

    monkeypatch.setattr(_mgr, "_discover_and_register_server", _gated_discover)

    results: dict[str, bool] = {}

    def _leader() -> None:
        results["leader"] = _mgr._ensure_lazy_server_connected(name)

    def _waiter() -> None:
        results["waiter"] = _mgr._ensure_lazy_server_connected(name)

    t1 = threading.Thread(target=_leader)
    t1.start()
    assert leader_in_flight.wait(timeout=3.0)

    t2 = threading.Thread(target=_waiter)
    t2.start()
    time.sleep(0.08)
    assert t2.is_alive(), "waiter returned immediately instead of waiting on in-flight connect"

    release_leader.set()
    t1.join(timeout=3.0)
    t2.join(timeout=3.0)

    assert results == {"leader": True, "waiter": True}
    assert calls == 1, "concurrent callers must deduplicate to a single connect attempt"


def test_concurrent_waiter_takes_over_when_leader_is_interrupted(monkeypatch: pytest.MonkeyPatch) -> None:
    """If leader is interrupted (no server failure), waiting sibling wakes up and connects cleanly."""
    name, _cfg = _seed_lazy_server()
    store = get_runtime_store()
    leader_in_flight = threading.Event()
    calls = 0

    async def _discover(srv_name: str, cfg: dict):
        nonlocal calls
        calls += 1
        if calls == 1:
            leader_in_flight.set()
            await asyncio.sleep(5.0)
        srv = _fake_live_server(srv_name)
        _mgr._adopt_server(srv_name, srv)
        with store.lock:
            _mgr._finish_connecting_locked(_server_key(srv_name))
        return []

    monkeypatch.setattr(_mgr, "_discover_and_register_server", _discover)

    leader_tid: list[int] = []
    results: dict[str, bool] = {}

    def _leader() -> None:
        leader_tid.append(threading.current_thread().ident or 0)
        try:
            results["leader"] = _mgr._ensure_lazy_server_connected(name)
        finally:
            set_interrupt(False)

    def _waiter() -> None:
        results["waiter"] = _mgr._ensure_lazy_server_connected(name)

    t1 = threading.Thread(target=_leader)
    t1.start()
    assert leader_in_flight.wait(timeout=3.0)

    t2 = threading.Thread(target=_waiter)
    t2.start()
    time.sleep(0.08)
    assert t2.is_alive()

    set_interrupt(True, thread_id=leader_tid[0], reason="explicit stop requested")
    t1.join(timeout=3.0)
    t2.join(timeout=3.0)

    assert results == {"leader": False, "waiter": True}
    assert calls == 2


def test_real_connect_failure_still_arms_cooldown_and_wakes_waiter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Negative polarity: real server failure arms cooldown and waiter returns False without retrying."""
    name, _cfg = _seed_lazy_server()
    store = get_runtime_store()
    leader_in_flight = threading.Event()
    release_fail = threading.Event()
    calls = 0

    async def _failing_discover(srv_name: str, cfg: dict):
        nonlocal calls
        calls += 1
        leader_in_flight.set()
        while not release_fail.is_set():
            await asyncio.sleep(0.02)
        raise RuntimeError("boom: upstream refused")

    monkeypatch.setattr(_mgr, "_discover_and_register_server", _failing_discover)

    results: dict[str, bool] = {}

    def _leader() -> None:
        results["leader"] = _mgr._ensure_lazy_server_connected(name)

    def _waiter() -> None:
        results["waiter"] = _mgr._ensure_lazy_server_connected(name)

    t1 = threading.Thread(target=_leader)
    t1.start()
    assert leader_in_flight.wait(timeout=3.0)

    t2 = threading.Thread(target=_waiter)
    t2.start()
    time.sleep(0.08)
    assert t2.is_alive()

    release_fail.set()
    t1.join(timeout=3.0)
    t2.join(timeout=3.0)

    assert results == {"leader": False, "waiter": False}
    assert calls == 1, "waiter must honour failure cooldown instead of hammering a failing server"
    with store.lock:
        assert _mgr._connect_cooldown_active(name)


def test_interrupted_waiter_returns_promptly_without_cancelling_leader(monkeypatch: pytest.MonkeyPatch) -> None:
    """Interrupting a waiting thread unblocks it quickly while the leader completes cleanly."""
    name, _cfg = _seed_lazy_server()
    store = get_runtime_store()
    leader_in_flight = threading.Event()
    release_leader = threading.Event()

    async def _gated_discover(srv_name: str, cfg: dict):
        leader_in_flight.set()
        while not release_leader.is_set():
            await asyncio.sleep(0.02)
        srv = _fake_live_server(srv_name)
        _mgr._adopt_server(srv_name, srv)
        with store.lock:
            _mgr._finish_connecting_locked(_server_key(srv_name))
        return []

    monkeypatch.setattr(_mgr, "_discover_and_register_server", _gated_discover)

    waiter_tid: list[int] = []
    results: dict[str, bool] = {}

    def _leader() -> None:
        results["leader"] = _mgr._ensure_lazy_server_connected(name)

    def _waiter() -> None:
        waiter_tid.append(threading.current_thread().ident or 0)
        try:
            results["waiter"] = _mgr._ensure_lazy_server_connected(name)
        finally:
            set_interrupt(False)

    t1 = threading.Thread(target=_leader)
    t1.start()
    assert leader_in_flight.wait(timeout=3.0)

    t2 = threading.Thread(target=_waiter)
    t2.start()
    time.sleep(0.08)
    assert t2.is_alive()

    t0 = time.monotonic()
    set_interrupt(True, thread_id=waiter_tid[0], reason="explicit stop requested")
    t2.join(timeout=2.0)
    waiter_abort_s = time.monotonic() - t0
    assert waiter_abort_s < 0.5, f"waiter took too long to abort on interrupt: {waiter_abort_s:.2f}s"

    release_leader.set()
    t1.join(timeout=3.0)

    assert results == {"waiter": False, "leader": True}
