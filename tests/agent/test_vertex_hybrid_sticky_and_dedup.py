import json
import os
from agent import vertex_adapter
from tools import file_tools_read_tracking as ftrt


def test_canonical_affinity_session_id_strips_bg_review():
    assert (
        vertex_adapter._canonical_affinity_session_id("20261114_010000_abc123:bg-review:2")
        == "20261114_010000_abc123"
    )
    assert (
        vertex_adapter._canonical_affinity_session_id("20261114_010000_abc123")
        == "20261114_010000_abc123"
    )


def test_turn1_sub_45k_global_records_sticky_affinity(monkeypatch):
    vertex_adapter.reset_vertex_hybrid_router_state()
    monkeypatch.setattr(vertex_adapter, "vertex_regional_cooldown_remaining", lambda: 10.0)
    region, slot = vertex_adapter.acquire_vertex_hybrid_region(
        "google/gemini-4-argon",
        configured_region="global",
        interactive=True,
        session_id="sess_turn1_39k",
        last_prompt_tokens=39_000,
    )
    assert region == "global"
    assert slot is False
    assert vertex_adapter.get_session_vertex_region_affinity("sess_turn1_39k") == "global"

    # Even after regional cooldown expires on Turn 2 (44k tokens), session stays pinned to global
    monkeypatch.setattr(vertex_adapter, "vertex_regional_cooldown_remaining", lambda: 0.0)
    region2, slot2 = vertex_adapter.acquire_vertex_hybrid_region(
        "google/gemini-4-argon",
        configured_region="global",
        interactive=True,
        session_id="sess_turn1_39k",
        last_prompt_tokens=44_000,
    )
    assert region2 == "global"
    assert slot2 is False


def test_bg_review_inherits_parent_europe_west2_affinity():
    vertex_adapter.reset_vertex_hybrid_router_state()
    parent_sid = "sess_parent_ew2"
    bg_sid = f"{parent_sid}:bg-review:1"
    vertex_adapter._record_session_vertex_region_affinity(parent_sid, "europe-west2")
    region, slot = vertex_adapter.acquire_vertex_hybrid_region(
        "google/gemini-4-argon",
        configured_region="global",
        interactive=False,
        session_id=bg_sid,
        last_prompt_tokens=120_000,
    )
    assert region == "europe-west2"
    assert slot is True
    vertex_adapter._EUROPE_WEST2_ARGON_SEMAPHORE.release()

    # Real build_cache_parity_fork shares parent.session_id directly (without :bg-review:)
    region_direct, slot_direct = vertex_adapter.acquire_vertex_hybrid_region(
        "google/gemini-4-argon",
        configured_region="global",
        interactive=False,
        session_id=parent_sid,
        last_prompt_tokens=0,
    )
    assert region_direct == "europe-west2"
    assert slot_direct is True
    vertex_adapter._EUROPE_WEST2_ARGON_SEMAPHORE.release()


def test_seed_file_dedup_from_messages_seeds_surviving_reads(tmp_path):
    f = tmp_path / "sample.py"
    f.write_text("x = 1\n" * 60, encoding="utf-8")
    resolved = os.path.realpath(str(f))
    tid = "sess_resume_1"
    dedup_key = (resolved, 1, 2000)

    with ftrt._read_tracker_lock:
        td = ftrt._task_data(tid)
        td["dedup"][dedup_key] = ftrt._file_metadata(resolved)
        td["dedup_generation_reads"].add(dedup_key)

    messages = [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_1",
                    "function": {
                        "name": "read_file",
                        "arguments": json.dumps({"path": resolved, "offset": 1, "limit": 2000}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": json.dumps({"content": "1|x = 1\n" * 60, "total_lines": 60}),
        },
    ]
    ftrt.reset_file_dedup(tid, surviving_messages=messages)
    _, _, stub_eligible = ftrt._dedup_lookup(tid, dedup_key)
    assert stub_eligible is True


def test_post_compaction_sentinel_preserves_europe_west2_affinity_and_clears_global():
    vertex_adapter.reset_vertex_hybrid_router_state()
    vertex_adapter._record_session_vertex_region_affinity("child_ew2", "europe-west2")
    region, slot = vertex_adapter.acquire_vertex_hybrid_region(
        "google/gemini-4-argon",
        configured_region="global",
        interactive=True,
        session_id="child_ew2",
        last_prompt_tokens=-1,
    )
    assert region == "europe-west2"
    assert slot is True
    vertex_adapter._EUROPE_WEST2_ARGON_SEMAPHORE.release()

    vertex_adapter._record_session_vertex_region_affinity("stuck_global", "global")
    region_g, slot_g = vertex_adapter.acquire_vertex_hybrid_region(
        "google/gemini-4-argon",
        configured_region="global",
        interactive=True,
        session_id="stuck_global",
        last_prompt_tokens=-1,
    )
    assert region_g == "europe-west2"
    assert slot_g is True
    vertex_adapter._EUROPE_WEST2_ARGON_SEMAPHORE.release()


def test_non_interactive_with_europe_west2_configured_region_routes_to_global_when_parent_not_ew2():
    vertex_adapter.reset_vertex_hybrid_router_state()
    vertex_adapter._record_session_vertex_region_affinity("parent_global", "global")
    region_bg, slot_bg = vertex_adapter.acquire_vertex_hybrid_region(
        "google/gemini-4-argon",
        configured_region="europe-west2",
        interactive=False,
        session_id="parent_global:bg-review:1",
        last_prompt_tokens=90_000,
    )
    assert (region_bg, slot_bg) == ("global", False)

    region_cron, slot_cron = vertex_adapter.acquire_vertex_hybrid_region(
        "google/gemini-4-argon",
        configured_region="europe-west2",
        interactive=False,
        session_id="cron_job_1",
        last_prompt_tokens=15_000,
    )
    assert (region_cron, slot_cron) == ("global", False)


def test_record_vertex_regional_429_pins_session_to_global_without_clobbering_from_bg_review(monkeypatch):
    vertex_adapter.reset_vertex_hybrid_router_state()
    vertex_adapter._record_session_vertex_region_affinity("sess_ew2", "europe-west2")
    vertex_adapter.record_vertex_regional_429(cooldown_seconds=5.0, session_id="sess_ew2")
    assert vertex_adapter.vertex_regional_cooldown_remaining() > 0.0
    assert vertex_adapter.get_session_vertex_region_affinity("sess_ew2") == "global"

    # Even after regional cooldown expires, sess_ew2 remains pinned to global for the epoch
    monkeypatch.setattr(vertex_adapter, "vertex_regional_cooldown_remaining", lambda: 0.0)
    region, slot = vertex_adapter.acquire_vertex_hybrid_region(
        "google/gemini-4-argon",
        configured_region="global",
        interactive=True,
        session_id="sess_ew2",
        last_prompt_tokens=20_000,
    )
    assert (region, slot) == ("global", False)

    # A :bg-review: session_id trips cooldown without overwriting parent's europe-west2 affinity
    vertex_adapter._record_session_vertex_region_affinity("sess_parent_keep", "europe-west2")
    vertex_adapter.record_vertex_regional_429(
        cooldown_seconds=5.0, session_id="sess_parent_keep:bg-review:1"
    )
    assert vertex_adapter.get_session_vertex_region_affinity("sess_parent_keep") == "europe-west2"


def test_route_classified_error_trips_vertex_regional_cooldown_on_empty_fallback_chain_and_timeout():
    from types import SimpleNamespace
    from agent.error_classifier import FailoverReason
    from agent.turn_recovery import TurnRetryState, route_classified_error

    # 1. Subagent with empty _fallback_chain hitting 429 on europe-west2
    vertex_adapter.reset_vertex_hybrid_router_state()
    vertex_adapter._record_session_vertex_region_affinity("subagent_ew2", "europe-west2")
    subagent = SimpleNamespace(
        provider="vertex",
        session_id="subagent_ew2",
        _fallback_index=0,
        _fallback_chain=[],
        _fallback_activated=False,
        _credential_pool=None,
        _write_origin=None,
        _memory_write_origin=None,
        _turn_origin=None,
        _buffer_diagnostic_status=lambda *_a, **_k: None,
    )
    classified_429 = SimpleNamespace(
        reason=FailoverReason.rate_limit,
        error_context={},
        compaction_helped=False,
        is_auth=False,
        should_fallback=False,
    )
    route_classified_error(
        subagent,
        RuntimeError("HTTP 429: TPM quota exhausted"),
        classified_429,
        TurnRetryState(),
        error_msg="HTTP 429: TPM quota exhausted",
        error_context={},
        recovered_with_pool=False,
        base_url="https://europe-west2-aiplatform.googleapis.com/v1beta1/projects/p/locations/europe-west2/endpoints/openapi",
        model="google/gemini-4-argon",
        messages=[],
        api_messages=[],
        system_message=None,
        active_system_prompt="",
        conversation_history=[],
        retry_count=1,
        max_retries=3,
        compression_attempts=0,
        max_compression_attempts=2,
        api_call_count=1,
        effective_task_id="subagent_ew2",
    )
    assert vertex_adapter.vertex_regional_cooldown_remaining() > 0.0
    assert vertex_adapter.get_session_vertex_region_affinity("subagent_ew2") == "global"

    # 2. Interactive session hitting StreamStaleTimeout (FailoverReason.timeout) on retry #1
    vertex_adapter.reset_vertex_hybrid_router_state()
    vertex_adapter._record_session_vertex_region_affinity("sess_timeout_ew2", "europe-west2")
    subagent.session_id = "sess_timeout_ew2"
    classified_timeout = SimpleNamespace(
        reason=FailoverReason.timeout,
        error_context={},
        compaction_helped=False,
        is_auth=False,
        should_fallback=False,
    )
    route_classified_error(
        subagent,
        TimeoutError("Stream stale for 600s"),
        classified_timeout,
        TurnRetryState(),
        error_msg="Stream stale for 600s",
        error_context={},
        recovered_with_pool=False,
        base_url="https://europe-west2-aiplatform.googleapis.com/v1beta1/projects/p/locations/europe-west2/endpoints/openapi",
        model="google/gemini-4-argon",
        messages=[],
        api_messages=[],
        system_message=None,
        active_system_prompt="",
        conversation_history=[],
        retry_count=1,
        max_retries=3,
        compression_attempts=0,
        max_compression_attempts=2,
        api_call_count=1,
        effective_task_id="sess_timeout_ew2",
    )
    assert vertex_adapter.vertex_regional_cooldown_remaining() > 0.0
    assert vertex_adapter.get_session_vertex_region_affinity("sess_timeout_ew2") == "global"


def test_cron_split_modules_concurrent_import_no_py314_deadlock():
    import importlib
    import sys
    import threading

    targets = (
        "cron",
        "cron.scheduler",
        "cron.scheduler_delivery",
        "cron.scheduler_delivery_standalone",
        "cron.scheduler_script",
        "cron.scheduler_preflight",
        "cron.scheduler_prompt",
    )
    for m in targets:
        importlib.import_module(m)
    saved = {k: v for k, v in sys.modules.items() if k == "cron" or k.startswith("cron.")}
    try:
        for _ in range(8):
            for k in list(sys.modules):
                if k == "cron" or k.startswith("cron."):
                    sys.modules.pop(k, None)
            barrier = threading.Barrier(len(targets))
            errors: list = []

            def worker(mod_name: str):
                try:
                    barrier.wait(timeout=5.0)
                    mod = importlib.import_module(mod_name)
                    if mod_name == "cron":
                        assert callable(mod.tick)
                    elif mod_name == "cron.scheduler_delivery":
                        assert callable(mod._sched.tick)
                        assert callable(mod._standalone_send)
                except BaseException as exc:
                    errors.append((mod_name, repr(exc)))

            threads = [threading.Thread(target=worker, args=(m,)) for m in targets]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10.0)
            assert not errors, f"Concurrent cron import failed: {errors}"
    finally:
        for k in list(sys.modules):
            if k == "cron" or k.startswith("cron."):
                sys.modules.pop(k, None)
        sys.modules.update(saved)
        cron_pkg = saved.get("cron")
        if cron_pkg is not None:
            for k, v in saved.items():
                if k.startswith("cron.") and "." not in k[5:]:
                    setattr(cron_pkg, k[5:], v)


def test_turn1_interactive_session_waits_for_europe_west2_slot():
    """Turn-1 interactive session (pinned_region=None) waits up to EUROPE_WEST2_INITIAL_WAIT_SECONDS
    for a slot that frees up within the window instead of immediately spilling to global."""
    import threading
    import time
    vertex_adapter.reset_vertex_hybrid_router_state()
    slots = []
    for i in range(vertex_adapter.EUROPE_WEST2_ARGON_MAX_CONCURRENCY):
        reg, slot = vertex_adapter.acquire_vertex_hybrid_region(
            "google/gemini-4-argon",
            configured_region="global",
            interactive=True,
            session_id=f"holder-{i}",
            sticky_wait_seconds=0.0,
        )
        assert reg == "europe-west2" and slot is True
        slots.append(slot)

    def _free_one_soon():
        time.sleep(0.05)
        vertex_adapter._EUROPE_WEST2_ARGON_SEMAPHORE.release()

    t = threading.Thread(target=_free_one_soon, daemon=True)
    t.start()
    try:
        reg_turn1, slot_turn1 = vertex_adapter.acquire_vertex_hybrid_region(
            "google/gemini-4-argon",
            configured_region="global",
            interactive=True,
            session_id="new-turn1-session",
            last_prompt_tokens=38_000,
        )
        try:
            assert reg_turn1 == "europe-west2" and slot_turn1 is True
            assert vertex_adapter.get_session_vertex_region_affinity("new-turn1-session") == "europe-west2"
        finally:
            if slot_turn1:
                vertex_adapter._EUROPE_WEST2_ARGON_SEMAPHORE.release()
    finally:
        t.join(timeout=1.0)
        for _ in slots[1:]:
            vertex_adapter._EUROPE_WEST2_ARGON_SEMAPHORE.release()
        vertex_adapter.reset_vertex_hybrid_router_state()


def test_eu_west2_macro_clusters_and_guardrail_reset_after_compaction():
    from agent import realtime_spend_breaker as rsb
    from agent.tool_guardrails import ToolCallGuardrailController, ToolCallSignature

    assert "0L8P" in rsb._EU_WEST2_MACRO_CLUSTERS
    assert "l-oP" in rsb._EU_WEST2_MACRO_CLUSTERS
    assert "7bQP" not in rsb._EU_WEST2_MACRO_CLUSTERS
    assert "7PIP" not in rsb._EU_WEST2_MACRO_CLUSTERS
    assert vertex_adapter.EUROPE_WEST2_INITIAL_WAIT_SECONDS == 8.0
    assert vertex_adapter.EUROPE_WEST2_STICKY_WAIT_SECONDS == 15.0
    assert vertex_adapter.EUROPE_WEST2_DEEP_EPOCH_WAIT_SECONDS == 30.0

    ctrl = ToolCallGuardrailController()
    sig = ToolCallSignature("search_files", '{"pattern":"foo"}')
    ctrl._no_progress[sig] = ("hash1", 5)
    ctrl._identical_streak_sig = sig
    ctrl._identical_streak_count = 5
    ctrl._call_history.append((sig, "hash1", False))
    ctrl.reset_after_compaction()
    assert len(ctrl._no_progress) == 0
    assert ctrl._identical_streak_sig is None
    assert ctrl._identical_streak_count == 0
    assert len(ctrl._call_history) == 0


def test_active_europe_west2_session_ttl_expires_stale_sessions_while_preserving_affinity():
    """Once 8 sessions register on europe-west2, sessions idle past EUROPE_WEST2_ACTIVE_SESSION_TTL_SECONDS
    no longer lock out new sessions from europe-west2, while still retaining their own sticky affinity."""
    vertex_adapter.reset_vertex_hybrid_router_state()
    for i in range(vertex_adapter.EUROPE_WEST2_MAX_ACTIVE_SESSIONS):
        vertex_adapter._record_session_vertex_region_affinity(f"ew2_sess_{i}", "europe-west2")
    assert vertex_adapter.get_active_europe_west2_session_count() == 8

    # While all 8 are fresh (<180s), a 9th new session spills to global (asia-southeast1/us-central1 disabled)
    reg_9, slot_9 = vertex_adapter.acquire_vertex_hybrid_region(
        "google/gemini-4-argon",
        configured_region="global",
        interactive=True,
        session_id="ew2_sess_8",
        sticky_wait_seconds=0.0,
    )
    assert (reg_9, slot_9) == ("global", False)

    # Age 5 of the 8 europe-west2 sessions beyond EUROPE_WEST2_ACTIVE_SESSION_TTL_SECONDS
    with vertex_adapter._EUROPE_WEST2_STATE_LOCK:
        for i in range(5):
            vertex_adapter._session_region_last_seen[f"ew2_sess_{i}"] -= (
                vertex_adapter.EUROPE_WEST2_ACTIVE_SESSION_TTL_SECONDS + 10.0
            )
    assert vertex_adapter.get_active_europe_west2_session_count() == 3

    # New session now routes to europe-west2 instead of being locked out!
    reg_new, slot_new = vertex_adapter.acquire_vertex_hybrid_region(
        "google/gemini-4-argon",
        configured_region="global",
        interactive=True,
        session_id="ew2_sess_after_ttl",
        sticky_wait_seconds=0.0,
    )
    assert (reg_new, slot_new) == ("europe-west2", True)
    vertex_adapter._EUROPE_WEST2_ARGON_SEMAPHORE.release()

    # And an aged session that wakes back up still retains its own europe-west2 sticky affinity
    assert vertex_adapter.get_session_vertex_region_affinity("ew2_sess_0") == "europe-west2"
    assert (
        vertex_adapter._canonical_affinity_session_id("review-ew2_sess_0")
        == "ew2_sess_0"
    )
    assert (
        vertex_adapter.get_session_vertex_region_affinity("review-ew2_sess_0")
        == "europe-west2"
    )


def test_blocking_events_include_pre_verify_and_known_manifest_fields_include_provides_middleware():
    from agent import shell_hooks
    from hermes_cli.plugins_manifest import _KNOWN_MANIFEST_FIELDS

    assert "pre_verify" in shell_hooks._BLOCKING_EVENTS
    assert "pre_llm_call" in shell_hooks._BLOCKING_EVENTS
    assert "provides_middleware" in _KNOWN_MANIFEST_FIELDS
    specs = shell_hooks._parse_hooks_block(
        {
            "pre_verify": [
                {"command": "/tmp/verify_gate.sh", "fail_closed": True},
            ]
        }
    )
    assert len(specs) == 1
    assert specs[0].fail_closed is True


def test_deep_ew2_waits_out_full_cooldown_and_sheds_over_cap_only_at_compaction():
    """Deep europe-west2 sessions (>= 55k tokens) wait out a <=15s 429 cooldown instead of
    spilling an uncached call to global mid-epoch, while over-cap (>8) sessions rebalance at
    compaction boundary (last_prompt_tokens < 0) where prefix cache resets anyway."""
    vertex_adapter.reset_vertex_hybrid_router_state()
    assert vertex_adapter.EUROPE_WEST2_COOLDOWN_TAIL_WAIT_SECONDS == 15.0
    assert vertex_adapter.GLOBAL_STICKY_EPOCH_MIN_TOKENS == 55_000

    vertex_adapter._record_session_vertex_region_affinity("deep_ew2", "europe-west2")
    vertex_adapter.record_vertex_regional_429(
        cooldown_seconds=0.05,
        session_id="deep_ew2",
        last_prompt_tokens=90_000,
    )
    reg, slot = vertex_adapter.acquire_vertex_hybrid_region(
        "google/gemini-4-argon",
        configured_region="global",
        interactive=True,
        session_id="deep_ew2",
        last_prompt_tokens=90_000,
    )
    try:
        assert (reg, slot) == ("europe-west2", True)
        assert vertex_adapter.get_session_vertex_region_affinity("deep_ew2") == "europe-west2"
    finally:
        if slot:
            vertex_adapter._EUROPE_WEST2_ARGON_SEMAPHORE.release()

    # When >8 sessions are active on europe-west2, a session hitting compaction (-1) spills to global (asia-southeast1 disabled)
    for i in range(9):
        vertex_adapter._record_session_vertex_region_affinity(f"herd_{i}", "europe-west2")
    assert vertex_adapter.get_active_europe_west2_session_count() > vertex_adapter.EUROPE_WEST2_MAX_ACTIVE_SESSIONS
    reg_rebal, slot_rebal = vertex_adapter.acquire_vertex_hybrid_region(
        "google/gemini-4-argon",
        configured_region="global",
        interactive=True,
        session_id="herd_8",
        last_prompt_tokens=-1,
    )
    assert (reg_rebal, slot_rebal) == ("global", False)
    assert vertex_adapter.get_session_vertex_region_affinity("herd_8") == "global"


def test_deep_regional_session_survives_overlapping_cooldown_and_clears_recovered_strike():
    """When a sibling session extends the regional cooldown mid-sleep, a deep-cache session
    loops until cooldown clears and still has its full semaphore wait budget; and once a
    session recovers past the 25s retry window, its single strike is cleared."""
    import threading
    import time

    vertex_adapter.reset_vertex_hybrid_router_state()
    vertex_adapter._record_session_vertex_region_affinity("deep_overlap", "europe-west2")
    vertex_adapter.record_vertex_regional_429(
        cooldown_seconds=0.06,
        session_id="deep_overlap",
        last_prompt_tokens=160_000,
    )

    def _extend_cooldown_mid_sleep():
        time.sleep(0.02)
        vertex_adapter.record_vertex_regional_429(
            cooldown_seconds=0.06,
            session_id="sibling_ew2",
            last_prompt_tokens=160_000,
        )

    ext_thread = threading.Thread(target=_extend_cooldown_mid_sleep, daemon=True)
    ext_thread.start()
    try:
        reg, slot = vertex_adapter.acquire_vertex_hybrid_region(
            "google/gemini-4-argon",
            configured_region="global",
            interactive=True,
            session_id="deep_overlap",
            last_prompt_tokens=160_000,
        )
        try:
            assert (reg, slot) == ("europe-west2", True)
            assert vertex_adapter.get_session_vertex_region_affinity("deep_overlap") == "europe-west2"
        finally:
            if slot:
                vertex_adapter._EUROPE_WEST2_ARGON_SEMAPHORE.release()
    finally:
        ext_thread.join(timeout=1.0)

    # Simulate strike 1 aged >25s followed by a clean regional checkout -> strike cleared
    with vertex_adapter._EUROPE_WEST2_STATE_LOCK:
        vertex_adapter._session_regional_429_strikes["deep_overlap"] = (1, time.monotonic() - 30.0)
    vertex_adapter._record_session_vertex_region_affinity("deep_overlap", "europe-west2")
    assert "deep_overlap" not in vertex_adapter._session_regional_429_strikes
    # Subsequent isolated 429 is treated as strike 1 (kept on europe-west2), not strike 2 demotion
    vertex_adapter.record_vertex_regional_429(
        cooldown_seconds=0.01,
        session_id="deep_overlap",
        last_prompt_tokens=160_000,
    )
    assert vertex_adapter.get_session_vertex_region_affinity("deep_overlap") == "europe-west2"


def test_overnight_peak_burst_12_concurrent_deep_sessions_zero_cold_spills():
    """Stress-tests the overnight 00:00-06:30 CET peak burst profile: 6 concurrent deep-cache
    (180k-token) sessions on europe-west2 across 5 slots executing 3 turns each (18 acquisitions)
    while overlapping regional 429 cooldown waves fire, and verifies asia-southeast1/us-central1
    cannot be selected even when explicitly requested."""
    import threading
    import time

    vertex_adapter.reset_vertex_hybrid_router_state()
    for disabled_reg in (
        vertex_adapter.ASIA_SOUTHEAST1_VERTEX_REGION,
        vertex_adapter.US_CENTRAL1_VERTEX_REGION,
    ):
        r_dis, s_dis = vertex_adapter.acquire_vertex_hybrid_region(
            "google/gemini-4-argon",
            configured_region=disabled_reg,
            interactive=True,
            session_id=f"dis_{disabled_reg}",
            sticky_wait_seconds=0.0,
        )
        assert r_dis not in (
            vertex_adapter.ASIA_SOUTHEAST1_VERTEX_REGION,
            vertex_adapter.US_CENTRAL1_VERTEX_REGION,
        )
        if s_dis:
            vertex_adapter._EUROPE_WEST2_ARGON_SEMAPHORE.release()

    vertex_adapter.reset_vertex_hybrid_router_state()
    for i in range(6):
        vertex_adapter._record_session_vertex_region_affinity(f"ew2_batch_{i}", "europe-west2")

    results = []
    lock = threading.Lock()

    def _worker(sid: str, expected_reg: str):
        for turn in range(3):
            if turn == 1 and sid.endswith("_0"):
                vertex_adapter.record_vertex_regional_429(
                    cooldown_seconds=0.03,
                    session_id=sid,
                    last_prompt_tokens=180_000,
                )
            reg, slot = vertex_adapter.acquire_vertex_hybrid_region(
                "google/gemini-4-argon",
                configured_region="global",
                interactive=True,
                session_id=sid,
                last_prompt_tokens=180_000,
            )
            try:
                time.sleep(0.015)
                with lock:
                    results.append((sid, turn, reg, slot, expected_reg))
            finally:
                if slot and reg == "europe-west2":
                    vertex_adapter._EUROPE_WEST2_ARGON_SEMAPHORE.release()

    threads = []
    for i in range(6):
        threads.append(threading.Thread(target=_worker, args=(f"ew2_batch_{i}", "europe-west2")))
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert len(results) == 18
    cold_spills = [r for r in results if r[2] != r[4] or not r[3]]
    assert cold_spills == [], f"Expected 0 cold spills across 18 burst turns, got: {cold_spills}"








