"""Regression tests for post-compaction spillover sticky-global affinity and
subagent source classification under inherited HERMES_SESSION_SOURCE='desktop'."""

from __future__ import annotations

from types import SimpleNamespace

from agent import realtime_spend_breaker as rsb
from agent import vertex_adapter


def test_post_compaction_turn1_spillover_pins_global_for_epoch():
    """When a rotated/compacted session pinned to europe-west2 has last_prompt_tokens=-1
    (or <45k) on Turn 1 and spills to global because all 5 regional slots are busy,
    it must record global affinity so Turn 2 does not hop back to europe-west2."""
    vertex_adapter.reset_vertex_hybrid_router_state()
    holders = []
    for i in range(vertex_adapter.EUROPE_WEST2_ARGON_MAX_CONCURRENCY):
        r, acq = vertex_adapter.acquire_vertex_hybrid_region(
            "google/gemini-4-argon",
            configured_region="global",
            interactive=True,
            session_id=f"holder_{i}",
        )
        assert (r, acq) == (vertex_adapter.EUROPE_WEST2_VERTEX_REGION, True)
        holders.append(SimpleNamespace(_vertex_regional_slot_held=True))

    # Rotated child session starts pinned to europe-west2 with last_prompt_tokens=-1
    child_sid = "20261114_042500_child"
    vertex_adapter._record_session_vertex_region_affinity(
        child_sid, vertex_adapter.EUROPE_WEST2_VERTEX_REGION
    )
    r1, acq1 = vertex_adapter.acquire_vertex_hybrid_region(
        "google/gemini-4-argon",
        configured_region="global",
        interactive=True,
        session_id=child_sid,
        sticky_wait_seconds=0.01,
        last_prompt_tokens=-1,
    )
    assert (r1, acq1) == (vertex_adapter.GLOBAL_VERTEX_REGION, False)
    assert (
        vertex_adapter.get_session_vertex_region_affinity(child_sid)
        == vertex_adapter.GLOBAL_VERTEX_REGION
    )

    # Even after a regional slot frees up on Turn 2 (52k tokens), child_sid stays on global
    assert vertex_adapter.release_vertex_hybrid_slot(holders.pop()) is True
    r2, acq2 = vertex_adapter.acquire_vertex_hybrid_region(
        "google/gemini-4-argon",
        configured_region="global",
        interactive=True,
        session_id=child_sid,
        last_prompt_tokens=52_000,
    )
    assert (r2, acq2) == (vertex_adapter.GLOBAL_VERTEX_REGION, False)

    for h in holders:
        assert vertex_adapter.release_vertex_hybrid_slot(h) is True


def test_bg_review_spillover_does_not_overwrite_parent_europe_west2_affinity():
    """A :bg-review: fork spilling to global when all 5 slots are busy must not
    clobber its parent session's europe-west2 affinity."""
    vertex_adapter.reset_vertex_hybrid_router_state()
    holders = []
    for i in range(vertex_adapter.EUROPE_WEST2_ARGON_MAX_CONCURRENCY):
        r, acq = vertex_adapter.acquire_vertex_hybrid_region(
            "google/gemini-4-argon",
            configured_region="global",
            interactive=True,
            session_id=f"parent_{i}",
        )
        assert (r, acq) == (vertex_adapter.EUROPE_WEST2_VERTEX_REGION, True)
        holders.append(SimpleNamespace(_vertex_regional_slot_held=True))

    bg_sid = "parent_0:bg-review:1"
    r_bg, acq_bg = vertex_adapter.acquire_vertex_hybrid_region(
        "google/gemini-4-argon",
        configured_region="global",
        interactive=False,
        session_id=bg_sid,
        sticky_wait_seconds=0.01,
        last_prompt_tokens=120_000,
    )
    assert (r_bg, acq_bg) == (vertex_adapter.GLOBAL_VERTEX_REGION, False)
    assert (
        vertex_adapter.get_session_vertex_region_affinity("parent_0")
        == vertex_adapter.EUROPE_WEST2_VERTEX_REGION
    )

    for h in holders:
        assert vertex_adapter.release_vertex_hybrid_slot(h) is True


def test_deep_europe_west2_epoch_preserves_regional_affinity_across_transient_cooldown():
    """A session that already has a warm >=35k-token cache on europe-west2 must NOT
    permanently exile itself to the 8-cluster global pool just because another session
    triggered a 15-second regional 429 cooldown or momentary slot saturation."""
    vertex_adapter.reset_vertex_hybrid_router_state()
    sid = "deep-ew2-session-140k"
    vertex_adapter._record_session_vertex_region_affinity(sid, vertex_adapter.EUROPE_WEST2_VERTEX_REGION)

    # Another session triggers a temporary regional 429 cooldown
    vertex_adapter.record_vertex_regional_429(cooldown_seconds=15.0, session_id="other-session-429")

    # While cooldown > sticky_wait_seconds is active, the deep session (140k tokens) spills over for this single call
    r1, acq1 = vertex_adapter.acquire_vertex_hybrid_region(
        "google/gemini-4-argon",
        configured_region="global",
        interactive=True,
        session_id=sid,
        sticky_wait_seconds=0.01,
        last_prompt_tokens=140_000,
    )
    assert (r1, acq1) == (vertex_adapter.GLOBAL_VERTEX_REGION, False)
    # CRITICAL: its regional affinity is preserved so the next call after cooldown returns to europe-west2!
    assert vertex_adapter.get_session_vertex_region_affinity(sid) == vertex_adapter.EUROPE_WEST2_VERTEX_REGION

    # Once cooldown clears, the next call resumes on europe-west2
    vertex_adapter._europe_west2_cooldown_until = 0.0
    r2, acq2 = vertex_adapter.acquire_vertex_hybrid_region(
        "google/gemini-4-argon",
        configured_region="global",
        interactive=True,
        session_id=sid,
        last_prompt_tokens=142_000,
    )
    assert (r2, acq2) == (vertex_adapter.EUROPE_WEST2_VERTEX_REGION, True)
    assert vertex_adapter.release_vertex_hybrid_slot(SimpleNamespace(_vertex_regional_slot_held=True)) is True


def test_subagent_under_desktop_session_env_classifies_as_subagent_and_trips_breaker(
    tmp_path, monkeypatch
):
    """A delegate_task subagent inheriting HERMES_SESSION_SOURCE='desktop' from its
    parent must be classified as source='subagent' (non-interactive) rather than
    'desktop' so Tier 1A spend breaker caps apply."""
    from agent.session_source import session_source_for

    db_file = tmp_path / "ai-spend-realtime.db"
    status_file = tmp_path / "ai-cost-realtime-status.json"
    monkeypatch.setenv("HERMES_AI_SPEND_DB_PATH", str(db_file))
    monkeypatch.setenv("HERMES_AI_SPEND_STATUS_PATH", str(status_file))
    monkeypatch.setenv("HERMES_SESSION_SOURCE", "desktop")

    # Raw session_source_for("subagent") returns inherited "desktop"
    assert session_source_for("subagent") == "desktop"

    subagent = SimpleNamespace(
        session_id="subagent_runaway_1",
        platform="subagent",
        _delegate_depth=1,
        _write_origin=None,
        _memory_write_origin=None,
        _turn_origin=None,
    )
    rt_src = (
        "background_review"
        if (
            getattr(subagent, "_write_origin", None) == "background_review"
            or getattr(subagent, "_memory_write_origin", None) == "background_review"
            or getattr(subagent, "_turn_origin", None) == "background_review"
        )
        else "subagent"
        if (
            getattr(subagent, "platform", None) == "subagent"
            or int(getattr(subagent, "_delegate_depth", 0) or 0) > 0
        )
        else session_source_for(getattr(subagent, "platform", None))
    )
    assert rt_src == "subagent"

    for i in range(12):
        rsb.record_realtime_llm_call(
            session_id="subagent_runaway_1",
            source=rt_src,
            provider="vertex",
            model="google/gemini-4-argon",
            prompt_tokens=200_000,
            uncached_input_tokens=210_000,
            cache_read_tokens=0,
            output_tokens=0,
            request_id=f"sub_req_{i}",
        )

    verdict = rsb.evaluate_realtime_spend_breaker(
        session_id="subagent_runaway_1",
        source=rt_src,
        making_productive_progress=False,
    )
    assert verdict["allowed"] is False
    assert "tier1_session_15m_cap" in verdict["reason"]


def test_interactive_desktop_subagent_allowed_under_tier3_but_capped_by_tier1_family_lineage(
    tmp_path, monkeypatch
):
    """Bounded subagents spawned by an interactive desktop parent must:
    1) Be allowed under Tier 3 (€195/day estate cap) when family 15m spend < €4.00.
    2) Trip Tier 1A (€4.00/15m) across sibling subagent session_ids sharing job_name='parent:<root_sid>'.
    3) Report exit_reason='error' (truncated=False) with turn_exit_reason in entry['error'], never
       masquerading as exit_reason='max_iterations' when stopped by realtime_spend_breaker."""
    from tools.delegate_tool_child_run import _SchemaOutcome, _build_result_entry

    db_file = tmp_path / "ai-spend-realtime.db"
    status_file = tmp_path / "ai-cost-realtime-status.json"
    monkeypatch.setenv("HERMES_AI_SPEND_DB_PATH", str(db_file))
    monkeypatch.setenv("HERMES_AI_SPEND_STATUS_PATH", str(status_file))

    # Seed estate spend above €195/day Tier 3 cap
    rsb.record_realtime_llm_call(
        session_id="earlier_bulk_session",
        source="desktop",
        provider="vertex",
        model="google/gemini-4-argon",
        prompt_tokens=120_000_000,
        uncached_input_tokens=120_000_000,
        cache_read_tokens=0,
        output_tokens=100_000,
        request_id="req_estate_over_195",
    )

    # 1) Unparented / cron subagent is still blocked by Tier 3
    v_cron_sub = rsb.evaluate_realtime_spend_breaker(
        session_id="sub_cron_1",
        source="subagent",
        parent_session_id="cron_parent_1",
        parent_source="cron",
    )
    assert v_cron_sub["allowed"] is False
    assert "tier3_daily_hard_cap" in v_cron_sub["reason"]

    # 2) Interactive Desktop subagent with < €4.00 family spend is ALLOWED through Tier 3
    v_desk_sub_ok = rsb.evaluate_realtime_spend_breaker(
        session_id="sub_desk_child_1",
        source="subagent",
        parent_session_id="desk_root_1",
        parent_source="desktop",
        making_productive_progress=True,
    )
    assert v_desk_sub_ok["allowed"] is True
    assert v_desk_sub_ok["reason"] == "interactive_subagent_allowed"

    # 2b) Iteration 0 (consecutive_calls_since_user=0, before first LLM/tool call so
    #     ToolGuardrailController.is_making_productive_progress() is False) must also be allowed,
    #     while stalled loop (making_productive_progress=False, consecutive_calls_since_user>=12) is blocked.
    v_desk_sub_iter0 = rsb.evaluate_realtime_spend_breaker(
        session_id="sub_desk_child_iter0",
        source="subagent",
        parent_session_id="desk_root_1",
        parent_source="desktop",
        making_productive_progress=False,
        consecutive_calls_since_user=0,
    )
    assert v_desk_sub_iter0["allowed"] is True
    assert v_desk_sub_iter0["reason"] == "interactive_subagent_allowed"

    v_desk_sub_stalled = rsb.evaluate_realtime_spend_breaker(
        session_id="sub_desk_child_stalled",
        source="subagent",
        parent_session_id="desk_root_1",
        parent_source="desktop",
        making_productive_progress=False,
        consecutive_calls_since_user=12,
    )
    assert v_desk_sub_stalled["allowed"] is False
    assert v_desk_sub_stalled["reason"].startswith("tier1_interactive_subagent_stall_cap")

    # 3) 3 healthy parallel interactive siblings (~€1.61 each = €4.85 < N=3 dynamic cap €6.50)
    #    MUST remain allowed even while estate_today >= €195 (normal Desktop daily spend).
    for idx in range(3):
        rsb.record_realtime_llm_call(
            session_id=f"sub_desk_child_{idx}",
            source="subagent",
            job_name="parent:desk_root_1",
            provider="vertex",
            model="google/gemini-4-argon",
            prompt_tokens=900_000,
            uncached_input_tokens=900_000,  # ~€1.61 net each -> 3 * €1.61 = €4.85 < €6.50 (N=3)
            cache_read_tokens=0,
            output_tokens=1_000,
            request_id=f"req_fam_{idx}",
        )

    v_desk_sub_healthy_3 = rsb.evaluate_realtime_spend_breaker(
        session_id="sub_desk_child_2",
        source="subagent",
        parent_session_id="desk_root_1",
        parent_source="desktop",
        making_productive_progress=True,
    )
    assert v_desk_sub_healthy_3["allowed"] is True
    assert v_desk_sub_healthy_3["reason"] == "interactive_subagent_allowed"

    # Pushing those 3 siblings past the N=3 dynamic family cap (€6.50: +€0.72 each -> ~€7.01)
    # MUST trip tier1_session_15m_cap and quarantine subagent_family:desk_root_1 so a fresh 4th
    # child cannot inflate N and evade the family cap, while desktop itself stays unquarantined.
    for idx in range(3):
        rsb.record_realtime_llm_call(
            session_id=f"sub_desk_child_{idx}",
            source="subagent",
            job_name="parent:desk_root_1",
            provider="vertex",
            model="google/gemini-4-argon",
            prompt_tokens=400_000,
            uncached_input_tokens=400_000,  # +~€0.72 each -> family ~€7.01 >= €6.50
            cache_read_tokens=0,
            output_tokens=1_000,
            request_id=f"req_fam_over_{idx}",
        )

    v_desk_sub_capped = rsb.evaluate_realtime_spend_breaker(
        session_id="sub_desk_child_fresh_4",
        source="subagent",
        parent_session_id="desk_root_1",
        parent_source="desktop",
        making_productive_progress=True,
    )
    assert v_desk_sub_capped["allowed"] is False
    assert "tier1_session_15m_cap" in v_desk_sub_capped["reason"]
    assert "scope=family n_children=3" in v_desk_sub_capped["reason"]

    v_desk_sub_fresh_5 = rsb.evaluate_realtime_spend_breaker(
        session_id="sub_desk_child_fresh_5",
        source="subagent",
        parent_session_id="desk_root_1",
        parent_source="desktop",
        making_productive_progress=True,
    )
    assert v_desk_sub_fresh_5["allowed"] is False
    assert "quarantined:tier1_session_15m_cap" in v_desk_sub_fresh_5["reason"]

    # 4) Verify _build_result_entry never masquerades realtime_spend_breaker exit as max_iterations
    child_stub = SimpleNamespace(
        model="google/gemini-4-argon",
        session_prompt_tokens=0,
        session_completion_tokens=0,
        session_estimated_cost_usd=0.0,
        session_cost_status="complete",
        _delegate_role="leaf",
    )
    breaker_reason = f"realtime_spend_breaker:{v_cron_sub['reason']}"
    entry = _build_result_entry(
        child_stub,
        {
            "final_response": None,
            "completed": False,
            "failed": False,
            "interrupted": False,
            "api_calls": 0,
            "turn_exit_reason": breaker_reason,
            "failure_reason": "spend_cap_deferred",
            "messages": [],
        },
        0,
        1.05,
        _SchemaOutcome(None, None, [], 0),
    )
    assert entry["status"] == "failed"
    assert entry["exit_reason"] == "error"
    assert entry["truncated"] is False
    assert entry["error"] == breaker_reason
    assert entry["turn_exit_reason"] == breaker_reason


def test_cron_or_global_session_429_does_not_poison_europe_west2_cooldown():
    """A 429 or timeout on a cron_*, subagent_*, or global-pinned session must NOT
    trip the europe-west2 regional cooldown and evict warm europe-west2 sessions."""
    vertex_adapter.reset_vertex_hybrid_router_state()
    ew2_sid = "20261118_desktop_ew2"
    vertex_adapter._record_session_vertex_region_affinity(
        ew2_sid, vertex_adapter.EUROPE_WEST2_VERTEX_REGION
    )
    global_sid = "20261118_desktop_global"
    vertex_adapter._record_session_vertex_region_affinity(
        global_sid, vertex_adapter.GLOBAL_VERTEX_REGION
    )

    # Cron and global-pinned 429s must leave europe-west2 cooldown at 0.0
    vertex_adapter.record_vertex_regional_429(cooldown_seconds=15.0, session_id="cron_chat247_1")
    vertex_adapter.record_vertex_regional_429(cooldown_seconds=15.0, session_id="subagent_worker_1")
    vertex_adapter.record_vertex_regional_429(cooldown_seconds=15.0, session_id=global_sid)
    assert vertex_adapter.vertex_regional_cooldown_remaining() == 0.0

    # Deep (>=55k) asia-southeast1 session 429 via last_prompt_tokens must neither trip
    # europe-west2 cooldown nor overwrite its asia-southeast1 affinity on strike 1,
    # while tripping asia-southeast1's own cooldown so attempt 2/3 spills to global.
    ase1_sid = "20261119_145920_22e131"
    vertex_adapter._record_session_vertex_region_affinity(
        ase1_sid, vertex_adapter.ASIA_SOUTHEAST1_VERTEX_REGION
    )
    vertex_adapter.record_vertex_regional_429(
        cooldown_seconds=15.0,
        session_id=ase1_sid,
        last_prompt_tokens=192_566,
    )
    assert vertex_adapter.vertex_regional_cooldown_remaining() == 0.0
    assert vertex_adapter.vertex_asia_southeast1_cooldown_remaining() > 0.0
    assert (
        vertex_adapter.get_session_vertex_region_affinity(ase1_sid)
        == vertex_adapter.ASIA_SOUTHEAST1_VERTEX_REGION
    )
    r_ase1_retry, acq_ase1_retry = vertex_adapter.acquire_vertex_hybrid_region(
        "google/gemini-4-argon",
        configured_region="global",
        interactive=True,
        session_id=ase1_sid,
        sticky_wait_seconds=0.01,
        last_prompt_tokens=192_566,
    )
    assert (r_ase1_retry, acq_ase1_retry) == (vertex_adapter.GLOBAL_VERTEX_REGION, False)
    assert (
        vertex_adapter.get_session_vertex_region_affinity(ase1_sid)
        == vertex_adapter.ASIA_SOUTHEAST1_VERTEX_REGION
    )
    # Strike 2 within 180s demotes repeat-offending regional session to global
    vertex_adapter.record_vertex_regional_429(
        cooldown_seconds=15.0,
        session_id=ase1_sid,
        last_prompt_tokens=192_566,
    )
    assert (
        vertex_adapter.get_session_vertex_region_affinity(ase1_sid)
        == vertex_adapter.GLOBAL_VERTEX_REGION
    )

    # Warm europe-west2 session continues on europe-west2 without spilling
    r, acq = vertex_adapter.acquire_vertex_hybrid_region(
        "google/gemini-4-argon",
        configured_region="global",
        interactive=True,
        session_id=ew2_sid,
        last_prompt_tokens=95_000,
    )
    assert (r, acq) == (vertex_adapter.EUROPE_WEST2_VERTEX_REGION, True)
    assert vertex_adapter.release_vertex_hybrid_slot(SimpleNamespace(_vertex_regional_slot_held=True)) is True

    # When both europe-west2 (8) and asia-southeast1 (8) hit active-session cap (16 total),
    # the 17th session spills directly to global (never us-central1, which returns HTTP 404 for gemini-4-argon).
    assert vertex_adapter.REGIONAL_VERTEX_REGIONS == (
        vertex_adapter.EUROPE_WEST2_VERTEX_REGION,
        vertex_adapter.ASIA_SOUTHEAST1_VERTEX_REGION,
    )
    assert vertex_adapter.US_CENTRAL1_VERTEX_REGION not in vertex_adapter.REGIONAL_VERTEX_REGIONS
    vertex_adapter.reset_vertex_hybrid_router_state()
    vertex_adapter._session_region_affinity["stale_usc1"] = vertex_adapter.US_CENTRAL1_VERTEX_REGION
    assert vertex_adapter.get_session_vertex_region_affinity("stale_usc1") is None
    for i in range(vertex_adapter.EUROPE_WEST2_MAX_ACTIVE_SESSIONS):
        vertex_adapter._record_session_vertex_region_affinity(
            f"ew2_cap_{i}", vertex_adapter.EUROPE_WEST2_VERTEX_REGION
        )
    for i in range(vertex_adapter.ASIA_SOUTHEAST1_MAX_ACTIVE_SESSIONS):
        vertex_adapter._record_session_vertex_region_affinity(
            f"ase1_cap_{i}", vertex_adapter.ASIA_SOUTHEAST1_VERTEX_REGION
        )
    r_17, acq_17 = vertex_adapter.acquire_vertex_hybrid_region(
        "google/gemini-4-argon",
        configured_region="global",
        interactive=True,
        session_id="overflow_17",
    )
    assert (r_17, acq_17) == (vertex_adapter.GLOBAL_VERTEX_REGION, False)
    assert (
        vertex_adapter.get_session_vertex_region_affinity("overflow_17")
        == vertex_adapter.GLOBAL_VERTEX_REGION
    )
    # Regional 404 (force_demote_to_global=True) demotes even a deep >=55k session on strike 1
    vertex_adapter._record_session_vertex_region_affinity(
        "deep_404_sid", vertex_adapter.EUROPE_WEST2_VERTEX_REGION
    )
    vertex_adapter.record_vertex_regional_429(
        cooldown_seconds=15.0,
        session_id="deep_404_sid",
        last_prompt_tokens=180_000,
        force_demote_to_global=True,
    )
    assert (
        vertex_adapter.get_session_vertex_region_affinity("deep_404_sid")
        == vertex_adapter.GLOBAL_VERTEX_REGION
    )


def test_cold_prefill_gate_distributes_across_three_regional_clusters_and_shares_peer_cooldown(
    tmp_path, monkeypatch
):
    """Simultaneous cold prefills (>=25k uncached tokens) must be capped at 2 per
    regional cluster (2 in europe-west2, 2 in asia-southeast1 = 4 concurrent cold
    prefills total) before spilling to global, and peer-process 429 cooldowns written
    to HERMES_VERTEX_SHARED_STATE_PATH must be respected cross-process."""
    import json
    import time

    shared_file = tmp_path / "vertex-shared-router.json"
    monkeypatch.setenv("HERMES_VERTEX_SHARED_STATE_PATH", str(shared_file))
    vertex_adapter.reset_vertex_hybrid_router_state()

    cold_holders = []
    regions_seen = []
    for idx in range(4):
        reg, acq = vertex_adapter.acquire_vertex_hybrid_region(
            "google/gemini-4-argon",
            configured_region="global",
            interactive=True,
            session_id=f"cold_sess_{idx}",
            uncached_prompt_tokens=160_000,
        )
        assert acq is True
        regions_seen.append(reg)
        cold_holders.append(
            SimpleNamespace(
                _vertex_regional_slot_held=True,
                _vertex_regional_slot_region=reg,
            )
        )

    assert regions_seen == [
        vertex_adapter.EUROPE_WEST2_VERTEX_REGION,
        vertex_adapter.EUROPE_WEST2_VERTEX_REGION,
        vertex_adapter.ASIA_SOUTHEAST1_VERTEX_REGION,
        vertex_adapter.ASIA_SOUTHEAST1_VERTEX_REGION,
    ]

    # 5th simultaneous cold prefill spills to global because both supported regions have 2 cold prefills in-flight
    r7, acq7 = vertex_adapter.acquire_vertex_hybrid_region(
        "google/gemini-4-argon",
        configured_region="global",
        interactive=True,
        session_id="cold_sess_7",
        uncached_prompt_tokens=160_000,
    )
    assert (r7, acq7) == (vertex_adapter.GLOBAL_VERTEX_REGION, False)

    # Warm turn on cold_sess_0 (already pinned to europe-west2, uncached_prompt_tokens=0) still acquires slot #3 on europe-west2!
    r_warm, acq_warm = vertex_adapter.acquire_vertex_hybrid_region(
        "google/gemini-4-argon",
        configured_region="global",
        interactive=True,
        session_id="cold_sess_0",
        last_prompt_tokens=160_000,
        uncached_prompt_tokens=0,
    )
    assert (r_warm, acq_warm) == (vertex_adapter.EUROPE_WEST2_VERTEX_REGION, True)
    assert (
        vertex_adapter.release_vertex_hybrid_slot(
            SimpleNamespace(
                _vertex_regional_slot_held=True,
                _vertex_regional_slot_region=vertex_adapter.EUROPE_WEST2_VERTEX_REGION,
            )
        )
        is True
    )

    for h in cold_holders:
        assert vertex_adapter.release_vertex_hybrid_slot(h) is True

    # Simulate peer process (pid=999999) recording a 429 cooldown on europe-west2
    shared_file.write_text(
        json.dumps(
            {
                "cooldowns": {
                    vertex_adapter.EUROPE_WEST2_VERTEX_REGION: {
                        "until_wall": time.time() + 12.0,
                        "pid": 999999,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    vertex_adapter._peer_cd_cache_ts = 0.0
    assert vertex_adapter.vertex_regional_cooldown_remaining() > 5.0
    vertex_adapter.reset_vertex_hybrid_router_state()


def test_mid_fallback_switch_model_preserves_openrouter_fallback_chain_and_regional_404_demotes_global():
    """Calling switch_model(..., new_provider='vertex') while a session is mid-fallback
    on openrouter (_fallback_activated=True, _primary_runtime.provider='vertex') must NOT
    wipe the openrouter fallback entry from _fallback_chain in _finish_switch."""
    from agent.agent_runtime_helpers import _finish_switch

    agent = SimpleNamespace(
        model="google/gemini-4-argon",
        provider="openrouter",
        _fallback_activated=True,
        _provider_fallback_active=True,
        _provider_fallback_route={"provider": "openrouter", "model": "google/gemini-4-argon"},
        _fallback_index=1,
        _credential_pool_revert_id=None,
        _primary_runtime={"provider": "vertex", "model": "google/gemini-4-argon"},
        _fallback_chain=[
            {"provider": "vertex", "model": "google/gemini-4-argon"},
            {"provider": "openrouter", "model": "google/gemini-4-argon"},
        ],
        _fallback_model={"provider": "vertex", "model": "google/gemini-4-argon"},
        request_overrides={},
        _custom_providers=[],
    )
    _prev_primary_rt = getattr(agent, "_primary_runtime", None)
    _was_in_fallback = bool(
        getattr(agent, "_fallback_activated", False)
        or getattr(agent, "_provider_fallback_active", False)
    )
    old_norm = "openrouter"
    new_norm = "vertex"
    _prune_old_norm = (
        str(_prev_primary_rt.get("provider") or "").strip().lower()
        if (_was_in_fallback and isinstance(_prev_primary_rt, dict) and _prev_primary_rt.get("provider"))
        else old_norm
    )
    assert _prune_old_norm == "vertex"
    _finish_switch(agent, "vertex", _prune_old_norm, new_norm)
    assert agent._fallback_activated is False
    assert agent._fallback_chain == [
        {"provider": "vertex", "model": "google/gemini-4-argon"},
        {"provider": "openrouter", "model": "google/gemini-4-argon"},
    ]
    assert any(e.get("provider") == "openrouter" for e in agent._fallback_chain)

    # Regional 404 quarantine (force_demote_to_global=True) must quarantine the broken
    # region for >=3600s AND demote all sibling sessions pinned to that region to global.
    vertex_adapter.reset_vertex_hybrid_router_state()
    vertex_adapter._record_session_vertex_region_affinity(
        "sess_404_primary", vertex_adapter.EUROPE_WEST2_VERTEX_REGION
    )
    vertex_adapter._record_session_vertex_region_affinity(
        "sess_404_sibling", vertex_adapter.EUROPE_WEST2_VERTEX_REGION
    )
    vertex_adapter.record_vertex_regional_429(
        session_id="sess_404_primary",
        last_prompt_tokens=90_000,
        force_demote_to_global=True,
    )
    assert (
        vertex_adapter.get_session_vertex_region_affinity("sess_404_primary")
        == vertex_adapter.GLOBAL_VERTEX_REGION
    )
    assert (
        vertex_adapter.get_session_vertex_region_affinity("sess_404_sibling")
        == vertex_adapter.GLOBAL_VERTEX_REGION
    )
    assert vertex_adapter.vertex_regional_cooldown_remaining() >= 3000.0
    vertex_adapter.reset_vertex_hybrid_router_state()







def test_interactive_subagent_isolation_dynamic_caps_and_edge_cases(tmp_path, monkeypatch):
    """Regression suite covering cross-compaction isolation, N-sibling dynamic cap,
    single-child compaction anti-inflation, nested subagent spawn isolation, and
    Desktop parent compaction carry-over."""
    db_file = tmp_path / "ai-spend-realtime.db"
    status_file = tmp_path / "ai-cost-realtime-status.json"
    monkeypatch.setenv("HERMES_AI_SPEND_DB_PATH", str(db_file))
    monkeypatch.setenv("HERMES_AI_SPEND_STATUS_PATH", str(status_file))
    rsb._SESSION_PARENT_MAP.clear()
    rsb._SESSION_PARENT_EDGE_KIND.clear()
    now = 1_795_566_900.0

    def _record_eur(sid, *, source, job_name="", eur=1.0, cache_reset=0, req_id="", ts=None):
        # At google/gemini-4-argon vertex pricing, ~560_000 uncached_in ≈ €1.00 net.
        # cache_reset=1 triggers automatically when prompt > 110k, uncached > 70k, cached < 42k.
        tokens = round(eur * 560_000)
        if cache_reset:
            uncached = max(120_000, tokens)
            cached = 0
        else:
            uncached = tokens
            cached = 50_000
        return rsb.record_realtime_llm_call(
            session_id=sid,
            source=source,
            job_name=job_name,
            provider="vertex",
            model="google/gemini-4-argon",
            prompt_tokens=uncached + cached,
            uncached_input_tokens=uncached,
            cache_read_tokens=cached,
            output_tokens=0,
            request_id=req_id or f"req_{sid}_{ts}",
            ts=ts if ts is not None else now,
        )

    # Case 1: Cross-compaction 2+2 reset storm isolates ONLY runaway child; healthy sibling survives
    desk1 = "desk_case1"
    _record_eur(desk1, source="desktop", eur=1.0, req_id="c1_desk", ts=now - 300)
    rsb.record_session_parent("c1_v2", "c1_v1", overwrite=True, edge_kind="compaction")
    for i, sid in enumerate(["c1_v1", "c1_v1", "c1_v2", "c1_v2"]):
        _record_eur(
            sid, source="subagent", job_name=f"parent:{desk1}", eur=0.45, cache_reset=1, req_id=f"c1_r_{i}", ts=now - 100 + i * 10
        )
    _record_eur("c1_healthy", source="subagent", job_name=f"parent:{desk1}", eur=1.10, req_id="c1_ok", ts=now - 20)
    d_storm = rsb.evaluate_realtime_spend_breaker(
        session_id="c1_v2",
        source="subagent",
        job_name=f"parent:{desk1}",
        parent_session_id=desk1,
        parent_source="desktop",
        lineage_session_ids=("c1_v1",),
        now=now,
    )
    assert d_storm["allowed"] is False
    assert "tier1_cache_reset_storm" in d_storm["reason"]
    assert rsb._lookup_persisted_parent_session_id("c1_v2") == "c1_v1"
    d_sib = rsb.evaluate_realtime_spend_breaker(
        session_id="c1_healthy",
        source="subagent",
        job_name=f"parent:{desk1}",
        parent_session_id=desk1,
        parent_source="desktop",
        now=now + 1,
    )
    assert d_sib["allowed"] is True

    # Case 2: Dual-runaway N=2 dynamic cap (€5.00) catches ~€2.70 × 2 = ~€5.40
    desk2 = "desk_case2"
    _record_eur(desk2, source="desktop", eur=1.0, req_id="c2_desk", ts=now - 300)
    for sid in ("d2_a", "d2_b"):
        _record_eur(sid, source="subagent", job_name=f"parent:{desk2}", eur=2.70, req_id=f"c2_{sid}", ts=now - 15)
    d_dual = rsb.evaluate_realtime_spend_breaker(
        session_id="d2_b",
        source="subagent",
        job_name=f"parent:{desk2}",
        parent_session_id=desk2,
        parent_source="desktop",
        now=now,
    )
    assert d_dual["allowed"] is False
    assert "tier1_session_15m_cap" in d_dual["reason"]
    assert "n_children=2" in d_dual["reason"]

    # Case 3: Single-child 3-hop compaction counts as n_children=1, hits €3.00 per-child cap
    desk3 = "desk_case3"
    _record_eur(desk3, source="desktop", eur=1.0, req_id="c3_desk", ts=now - 300)
    rsb.record_session_parent("c3_v2", "c3_v1", overwrite=True, edge_kind="compaction")
    rsb.record_session_parent("c3_v3", "c3_v2", overwrite=True, edge_kind="compaction")
    for idx, sid in enumerate(("c3_v1", "c3_v2", "c3_v3")):
        _record_eur(sid, source="subagent", job_name=f"parent:{desk3}", eur=1.10, req_id=f"c3_{idx}", ts=now - 60 + idx * 10)
    d_3hop = rsb.evaluate_realtime_spend_breaker(
        session_id="c3_v3",
        source="subagent",
        job_name=f"parent:{desk3}",
        parent_session_id=desk3,
        parent_source="desktop",
        lineage_session_ids=("c3_v2",),
        now=now,
    )
    assert d_3hop["allowed"] is False
    assert "tier1_session_15m_cap" in d_3hop["reason"]
    assert "scope=own" in d_3hop["reason"]

    # Case 4: Nested subagent (desk4 -> sub_A -> sub_B -> sub_B_v2) NEVER quarantines sub_A
    desk4 = "desk_case4"
    _record_eur(desk4, source="desktop", eur=1.0, req_id="c4_desk", ts=now - 300)
    rsb.record_session_parent("sub_A", desk4, overwrite=True, edge_kind="spawn")
    rsb.record_session_parent("sub_B", "sub_A", overwrite=True, edge_kind="spawn")
    rsb.record_session_parent("sub_B_v2", "sub_B", overwrite=True, edge_kind="compaction")
    _record_eur("sub_A", source="subagent", job_name=f"parent:{desk4}", eur=1.20, req_id="c4_a", ts=now - 50)
    for i, sid in enumerate(("sub_B", "sub_B", "sub_B_v2", "sub_B_v2")):
        _record_eur(
            sid, source="subagent", job_name=f"parent:{desk4}", eur=0.35, cache_reset=1, req_id=f"c4_b_{i}", ts=now - 40 + i * 5
        )
    d_nested = rsb.evaluate_realtime_spend_breaker(
        session_id="sub_B_v2",
        source="subagent",
        job_name=f"parent:{desk4}",
        parent_session_id=desk4,
        parent_source="desktop",
        lineage_session_ids=("sub_B",),
        now=now,
    )
    assert d_nested["allowed"] is False
    assert "tier1_cache_reset_storm" in d_nested["reason"]
    d_sub_a = rsb.evaluate_realtime_spend_breaker(
        session_id="sub_A",
        source="subagent",
        job_name=f"parent:{desk4}",
        parent_session_id=desk4,
        parent_source="desktop",
        now=now + 1,
    )
    assert d_sub_a["allowed"] is True

    # Case 5: Desktop parent compaction (desk5_v1 -> desk5_v2) preserves family spend
    _record_eur("desk5_v1", source="desktop", eur=1.0, req_id="c5_desk", ts=now - 300)
    rsb.record_session_parent("desk5_v2", "desk5_v1", overwrite=True, edge_kind="compaction")
    _record_eur("d5_child1", source="subagent", job_name="parent:desk5_v1", eur=2.70, req_id="c5_1", ts=now - 40)
    _record_eur("d5_child2", source="subagent", job_name="parent:desk5_v2", eur=2.70, req_id="c5_2", ts=now - 10)
    d_desk_rot = rsb.evaluate_realtime_spend_breaker(
        session_id="d5_child2",
        source="subagent",
        job_name="parent:desk5_v2",
        parent_session_id="desk5_v2",
        parent_source="desktop",
        now=now,
    )
    assert d_desk_rot["allowed"] is False
    assert "tier1_session_15m_cap" in d_desk_rot["reason"]
    assert "scope=family" in d_desk_rot["reason"]
