"""Tests for the concurrent authorization gate and human-wait accounting (#79719).

Before the fix, a worker wedged *inside* the authorization gate — a hanging
``pre_tool_call`` plugin, or an approval round-trip to a client that went
away — had two coupled failure modes:

1. The serialization lock was an unbounded blocking acquire: every other
   worker needing authorization blocked behind the wedged holder forever.
2. ``excluded_seconds()`` measured residency in ``gate.run()`` (arbitrary
   code), so an open window grew 1:1 with wall clock while the batch-deadline
   loop added it to the deadline on every poll — ``remaining`` was constant
   and the deadline NEVER fired. Algebraically:
   ``remaining = (deadline + (now - window_started)) - now = deadline - window_started``.

The fix moves deadline exclusion to the source of the human wait
(``approval.human_wait.human_wait_window`` around the CLI prompt and the gateway
approval poll loop) and bounds the serialization lock acquire. A wedged
plugin now contributes nothing to the exclusion, so the batch times out
normally; a genuine approval wait is still excluded in full.
"""

import threading
import time

import pytest

from agent.tool_executor import _ConcurrentToolAuthorizationGate
from approval import gate as approval_mod
from approval import context as approval_context
from approval import human_wait as approval_human_wait


@pytest.fixture(autouse=True)
def _clean_human_wait_state():
    with approval_human_wait._human_wait_lock:
        approval_human_wait._human_wait_states.clear()
    yield
    with approval_human_wait._human_wait_lock:
        approval_human_wait._human_wait_states.clear()


SESSION = "test-session-79719"


def _make_gate(**kwargs) -> _ConcurrentToolAuthorizationGate:
    # Pin the session key so contextvar/env noise from other tests can't
    # change which wait state the gate reads.
    return _ConcurrentToolAuthorizationGate(session_key=SESSION, **kwargs)


class TestHumanWaitTracker:

    def test_open_window_counts(self):
        opened = threading.Event()
        release = threading.Event()

        def _wait():
            with approval_human_wait.human_wait_window(SESSION):
                opened.set()
                release.wait(timeout=5)

        t = threading.Thread(target=_wait, daemon=True)
        t.start()
        assert opened.wait(timeout=5)
        time.sleep(0.05)
        assert approval_human_wait.human_wait_seconds(SESSION) > 0.0
        release.set()
        t.join(timeout=5)
        # Window closed: total is frozen (completed_seconds), not still growing.
        first = approval_human_wait.human_wait_seconds(SESSION)
        time.sleep(0.05)
        assert approval_human_wait.human_wait_seconds(SESSION) == pytest.approx(first)

    def test_overlapping_windows_coalesce(self):
        """Two concurrent windows on one session must not double-count wall clock."""
        release = threading.Event()
        started = threading.Barrier(3)

        def _wait():
            with approval_human_wait.human_wait_window(SESSION):
                started.wait(timeout=5)
                release.wait(timeout=5)

        threads = [threading.Thread(target=_wait, daemon=True) for _ in range(2)]
        start = time.monotonic()
        for t in threads:
            t.start()
        started.wait(timeout=5)
        time.sleep(0.1)
        release.set()
        for t in threads:
            t.join(timeout=5)
        elapsed = time.monotonic() - start
        # Coalesced: recorded ≤ wall clock (a double count would be ~2×).
        assert approval_human_wait.human_wait_seconds(SESSION) <= elapsed + 0.05

    def test_sessions_are_isolated(self):
        with approval_human_wait.human_wait_window("other-session"):
            time.sleep(0.05)
            assert approval_human_wait.human_wait_seconds(SESSION) == 0.0
        assert approval_human_wait.human_wait_seconds("other-session") > 0.0

    def test_open_window_clamped_to_approval_timeout(self, monkeypatch):
        """A window that overstays approvals.timeout is itself wedged and must
        stop extending the exclusion (belt-and-braces for #79719)."""
        monkeypatch.setattr(approval_context, "_get_approval_timeout", lambda: 300)
        with approval_human_wait.human_wait_window(SESSION):
            state = approval_human_wait._human_wait_states[SESSION]
            # Simulate a window that has been open for a full day.
            state.window_started = time.monotonic() - 86_400.0
            assert approval_human_wait.human_wait_seconds(SESSION) <= 300.0 + 60.0

    def test_eviction_keeps_pending_sessions(self):
        with approval_human_wait.human_wait_window(SESSION):
            for i in range(approval_human_wait._HUMAN_WAIT_MAX_SESSIONS + 8):
                with approval_human_wait.human_wait_window(f"burst-{i}"):
                    pass
            # The active session survived the eviction pressure and the table
            # stayed at (or under) its cap.
            assert SESSION in approval_human_wait._human_wait_states
            assert approval_human_wait._human_wait_states[SESSION].pending == 1
            assert (
                len(approval_human_wait._human_wait_states)
                <= approval_human_wait._HUMAN_WAIT_MAX_SESSIONS
            )

    def test_late_close_of_wedged_window_is_clamped(self, monkeypatch):
        """A wedged window that eventually CLOSES must not retroactively inject
        its full overstay into completed_seconds (close-side clamp)."""
        monkeypatch.setattr(approval_context, "_get_approval_timeout", lambda: 300)
        with approval_human_wait.human_wait_window(SESSION):
            state = approval_human_wait._human_wait_states[SESSION]
            # Simulate the window having been open for a full day before close.
            state.window_started = time.monotonic() - 86_400.0
        assert approval_human_wait.human_wait_seconds(SESSION) <= 300.0 + 60.0


class TestAuthorizationGate:
    def test_serializes_callbacks(self):
        gate = _make_gate()
        state_lock = threading.Lock()
        active = 0
        max_active = 0

        def _callback():
            nonlocal active, max_active
            with state_lock:
                active += 1
                max_active = max(max_active, active)
            try:
                time.sleep(0.03)
            finally:
                with state_lock:
                    active -= 1

        threads = [
            threading.Thread(target=lambda: gate.run(_callback), daemon=True)
            for _ in range(4)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)
        assert max_active == 1

    def test_lock_timeout_degrades_to_unserialized(self):
        """A wedged lock holder must not park later callers forever."""
        gate = _make_gate(lock_timeout=0.1)
        holder_in = threading.Event()
        release = threading.Event()

        def _wedged():
            holder_in.set()
            release.wait(timeout=10)

        holder = threading.Thread(target=lambda: gate.run(_wedged), daemon=True)
        holder.start()
        assert holder_in.wait(timeout=5)

        done = threading.Event()
        result = {}

        def _second():
            result["value"] = gate.run(lambda: "ran-unserialized")
            done.set()

        t = threading.Thread(target=_second, daemon=True)
        start = time.monotonic()
        t.start()
        assert done.wait(timeout=5), "second caller starved behind wedged holder"
        assert result["value"] == "ran-unserialized"
        assert time.monotonic() - start < 2.0
        release.set()
        holder.join(timeout=5)

    def test_wedged_callback_contributes_nothing_to_exclusion(self):
        """THE #79719 regression: gate residency is not deadline exclusion."""
        gate = _make_gate()
        wedged_in = threading.Event()
        release = threading.Event()

        def _wedged():
            wedged_in.set()
            release.wait(timeout=10)

        t = threading.Thread(target=lambda: gate.run(_wedged), daemon=True)
        t.start()
        assert wedged_in.wait(timeout=5)
        time.sleep(0.15)
        # No human prompt is pending — the wedge is invisible to the deadline.
        assert gate.excluded_seconds() == 0.0
        release.set()
        t.join(timeout=5)

    def test_deadline_arithmetic_converges_with_wedged_worker(self):
        """The issue's repro: remaining must DECREASE while a worker is wedged.

        Pre-fix, ``remaining = deadline - window_started`` was constant for
        the life of the wedge (24h simulated in the issue). Now the exclusion
        stays 0 for a wedge, so remaining tracks wall clock down to zero.
        """
        gate = _make_gate()
        wedged_in = threading.Event()
        release = threading.Event()

        def _wedged():
            wedged_in.set()
            release.wait(timeout=10)

        t = threading.Thread(target=lambda: gate.run(_wedged), daemon=True)
        t.start()
        assert wedged_in.wait(timeout=5)

        timeout_s = 0.3
        deadline = time.monotonic() + timeout_s
        first = deadline + gate.excluded_seconds() - time.monotonic()
        time.sleep(0.15)
        second = deadline + gate.excluded_seconds() - time.monotonic()
        assert second < first, "remaining is constant — deadline never fires (#79719)"
        time.sleep(0.25)
        assert deadline + gate.excluded_seconds() - time.monotonic() <= 0, (
            "deadline never became due despite the wedge"
        )
        release.set()
        t.join(timeout=5)

    def test_human_wait_is_excluded(self):
        """A genuine approval wait during the batch extends the deadline."""
        gate = _make_gate()
        with approval_human_wait.human_wait_window(SESSION):
            time.sleep(0.1)
        assert gate.excluded_seconds() >= 0.09

    def test_baseline_ignores_waits_before_batch(self):
        """Approval waits from BEFORE this batch must not extend its deadline."""
        with approval_human_wait.human_wait_window(SESSION):
            time.sleep(0.1)
        gate = _make_gate()
        assert gate.excluded_seconds() == 0.0

    def test_other_sessions_wait_not_excluded(self):
        gate = _make_gate()
        with approval_human_wait.human_wait_window("unrelated-session"):
            time.sleep(0.05)
        assert gate.excluded_seconds() == 0.0


class TestApprovalPathsRecordHumanWait:
    def test_await_gateway_decision_records_wait(self, monkeypatch):
        """The gateway approval poll loop must mark itself as human wait."""
        monkeypatch.setattr(approval_context, "_get_approval_timeout", lambda: 300)
        approval_data = {
            "command": "rm -rf /tmp/x",
            "description": "test",
            "pattern_key": "k",
            "pattern_keys": ["k"],
        }
        notified = threading.Event()
        result_holder = {}

        def _worker():
            result_holder["result"] = approval_mod._await_gateway_decision(
                SESSION, lambda _data: notified.set(), approval_data
            )

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        assert notified.wait(timeout=5)
        time.sleep(0.1)
        try:
            assert approval_human_wait.human_wait_seconds(SESSION) > 0.0
        finally:
            # Resolve the pending entry via the real production path.
            approval_mod.resolve_gateway_approval(SESSION, "deny", resolve_all=True)
            t.join(timeout=5)
        assert not t.is_alive()
        # Window closed once the wait resolved.
        assert approval_human_wait._human_wait_states[SESSION].pending == 0

    def test_prompt_dangerous_approval_records_wait(self, monkeypatch):
        """The CLI prompt path must mark itself as human wait."""
        observed = {}

        def _callback(_command, _description, **_kwargs):
            observed["during"] = approval_human_wait.human_wait_seconds()
            return "deny"

        choice = approval_mod.prompt_dangerous_approval(
            "rm -rf /tmp/x", "test", approval_callback=_callback
        )
        assert choice == "deny"
        # The window was open while the callback (the human prompt) ran.
        state = approval_human_wait._human_wait_states.get(
            approval_mod.get_current_session_key()
        )
        assert state is not None
        assert state.pending == 0

    def test_human_wait_window_custom_max_seconds_clamp(self, monkeypatch):
        """A human-wait window with max_seconds > approvals.timeout honors its higher ceiling
        while still clamping overstays, rejects non-positive/NaN values, clamps > MAX_SAFE_TIMEOUT_S,
        and never leaks its higher ceiling onto an outer default window."""
        from agent.deadline import MAX_SAFE_TIMEOUT_S

        monkeypatch.setattr(approval_context, "_get_approval_timeout", lambda: 60)
        fake_now = [1000.0]
        monkeypatch.setattr(approval_human_wait.time, "monotonic", lambda: fake_now[0])
        with approval_human_wait.human_wait_window(SESSION, max_seconds=660.0):
            fake_now[0] = 1500.0  # 500s elapsed (> default 120s ceiling, < 660s custom ceiling)
            assert approval_human_wait.human_wait_seconds(SESSION) == 500.0
            fake_now[0] = 2000.0  # 1000s elapsed (> 660s custom ceiling -> clamped!)
            assert approval_human_wait.human_wait_seconds(SESSION) == 660.0
        # Close-side clamp matches open-side clamp
        assert approval_human_wait.human_wait_seconds(SESSION) == 660.0
        assert approval_human_wait._human_wait_states[SESSION].pending == 0

        # Invalid max_seconds rejected fail-closed
        for bad in (0, -5.0, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                with approval_human_wait.human_wait_window(SESSION, max_seconds=bad):
                    pass

        # Huge max_seconds clamped to MAX_SAFE_TIMEOUT_S
        s_huge = f"{SESSION}:huge"
        fake_now[0] = 0.0
        with approval_human_wait.human_wait_window(s_huge, max_seconds=10**18):
            fake_now[0] = MAX_SAFE_TIMEOUT_S + 500.0
            assert approval_human_wait.human_wait_seconds(s_huge) == MAX_SAFE_TIMEOUT_S
        assert approval_human_wait.human_wait_seconds(s_huge) == MAX_SAFE_TIMEOUT_S

        # Nested windows: inner max_seconds=660 must NOT leak onto outer default window (120s ceiling)
        s_nest = f"{SESSION}:nest"
        fake_now[0] = 100.0
        with approval_human_wait.human_wait_window(s_nest):
            fake_now[0] = 110.0  # +10s
            with approval_human_wait.human_wait_window(s_nest, max_seconds=660.0):
                fake_now[0] = 310.0  # +200s inside inner (total 210s since outer start)
            # Inner exited at 310.0 -> banked 210.0s, clock restarted at 310.0 under default ceiling (120s)
            fake_now[0] = 810.0  # +500s on outer default window -> clamped to 120s!
            assert approval_human_wait.human_wait_seconds(s_nest) == 210.0 + 120.0
        assert approval_human_wait.human_wait_seconds(s_nest) == 210.0 + 120.0

    def test_user_device_authorize_records_human_wait_and_diagnostics(self, monkeypatch):
        """tools.user_device.dispatch._authorize and renew_standing_grant exclude consent wait
        from tool_executor deadline and accurately classify bridge vs fast errors."""
        from tools.user_device import dispatch as ud_dispatch
        from tools.user_device.routes import DeviceRequestError, GrantBook, renew_standing_grant

        token = approval_context.set_current_session_key(SESSION)
        try:
            gate = _make_gate()

            class _SlowRoute:
                descriptor = {"device_id": "dev-1"}
                grants = GrantBook()
                withdrawn = False
                session_id = SESSION

                def connected(self) -> bool:
                    return True

                def request(self, method, params, *, timeout, cancelled=lambda: False):
                    assert method == "device.authorize"
                    time.sleep(0.08)
                    assert not cancelled()
                    return {"grant": "g-1", "scope": "once"}

            grant, once = ud_dispatch._authorize(_SlowRoute(), "search_files", {"pattern": "*.pdf"}, "tc-1")
            assert grant == "g-1" and once is True
            assert gate.excluded_seconds() >= 0.07
            assert approval_human_wait._human_wait_states[SESSION].pending == 0

            # Real bridge timeout ("the Hermes Desktop app did not answer" after ~600s) -> actionable diagnostic
            fake_clock = [1000.0]
            with monkeypatch.context() as mp:
                mp.setattr(time, "monotonic", lambda: fake_clock[0])

                class _BridgeTimeoutRoute(_SlowRoute):
                    def request(self, method, params, *, timeout, cancelled=lambda: False):
                        fake_clock[0] += 600.0
                        raise DeviceRequestError(0, "the Hermes Desktop app did not answer")

                with pytest.raises(ud_dispatch._Refused) as exc_info:
                    ud_dispatch._authorize(_BridgeTimeoutRoute(), "search_files", {"pattern": "*.pdf"}, "tc-2")
                assert "authorization prompt timed out after 600s" in exc_info.value.message
                assert "Allow agent to use this computer" in exc_info.value.message

                # Fast code=0 error mentioning "timeout" must NOT be misclassified as a 600s prompt timeout
                class _FastSocketErrRoute(_SlowRoute):
                    def request(self, method, params, *, timeout, cancelled=lambda: False):
                        fake_clock[0] += 0.05
                        raise DeviceRequestError(0, "socket timeout on write")

                with pytest.raises(ud_dispatch._Refused) as exc_fast:
                    ud_dispatch._authorize(_FastSocketErrRoute(), "search_files", {"pattern": "*.pdf"}, "tc-fast")
                assert "authorization prompt timed out" not in exc_fast.value.message
                assert "socket timeout on write" in exc_fast.value.message

                # Explicit JSON-RPC timeout code (408 / -32008) from Desktop app -> timeout diagnostic
                class _RpcTimeoutRoute(_SlowRoute):
                    def request(self, method, params, *, timeout, cancelled=lambda: False):
                        fake_clock[0] += 60.0
                        raise DeviceRequestError(-32008, "prompt expired")

                with pytest.raises(ud_dispatch._Refused) as exc_rpc:
                    ud_dispatch._authorize(_RpcTimeoutRoute(), "search_files", {"pattern": "*.pdf"}, "tc-rpc")
                assert "authorization prompt timed out after 60s" in exc_rpc.value.message

            # Stopped diagnostic when cancelled() is True
            class _CancelRoute(_SlowRoute):
                def request(self, method, params, *, timeout, cancelled=lambda: False):
                    raise DeviceRequestError(0, "the Hermes Desktop app did not answer")

            with pytest.raises(ud_dispatch._Refused) as exc_cancel:
                ud_dispatch._authorize(
                    _CancelRoute(), "search_files", {"pattern": "*.pdf"}, "tc-3", cancelled=lambda: True
                )
            assert "(stopped)" in exc_cancel.value.message

            # renew_standing_grant also records human wait
            before_renew = approval_human_wait.human_wait_seconds(SESSION)
            renewed = renew_standing_grant(_SlowRoute())
            assert renewed == "g-1"
            assert approval_human_wait.human_wait_seconds(SESSION) >= before_renew + 0.07
        finally:
            approval_context.reset_current_session_key(token)

    def test_user_device_authorize_worker_thread_context_propagation(self):
        """Worker threads spawned by tool_executor inherit session_key via contextvars
        so _authorize's human_wait_window credits the same session gate."""
        import contextvars
        from tools.user_device import dispatch as ud_dispatch
        from tools.user_device.routes import GrantBook

        token = approval_context.set_current_session_key(SESSION)
        try:
            gate = _make_gate()

            class _WorkerRoute:
                descriptor = {"device_id": "dev-w"}
                grants = GrantBook()
                withdrawn = False
                session_id = "different-fallback-id"

                def connected(self) -> bool:
                    return True

                def request(self, method, params, *, timeout, cancelled=lambda: False):
                    time.sleep(0.08)
                    return {"grant": "g-w", "scope": "once"}

            ctx = contextvars.copy_context()
            result = {}

            def _worker():
                result["out"] = ctx.run(
                    ud_dispatch._authorize, _WorkerRoute(), "search_files", {"pattern": "*"}, "tc-w"
                )

            t = threading.Thread(target=_worker)
            t.start()
            t.join(timeout=5)
            assert result["out"] == ("g-w", True)
            assert gate.excluded_seconds() >= 0.07
        finally:
            approval_context.reset_current_session_key(token)
