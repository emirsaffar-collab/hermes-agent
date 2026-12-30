from agent import realtime_spend_breaker as rsb


def test_log_tail_does_not_inflate_non_interactive_breaker_or_fake_resets(tmp_path, monkeypatch):
    db_file = tmp_path / "ai-spend-realtime.db"
    status_file = tmp_path / "ai-cost-realtime-status.json"
    monkeypatch.setenv("HERMES_AI_SPEND_DB_PATH", str(db_file))
    monkeypatch.setenv("HERMES_AI_SPEND_STATUS_PATH", str(status_file))

    r1 = rsb.record_realtime_llm_call(
        session_id="log_tail:rid_sess_a",
        source="log_tail",
        provider="vertex",
        model="google/gemini-4-argon",
        prompt_tokens=160_000,
        uncached_input_tokens=10_000,
        cache_read_tokens=150_000,
        output_tokens=400,
        request_id="rid_sess_a",
    )
    r2 = rsb.record_realtime_llm_call(
        session_id="log_tail:rid_sess_b",
        source="log_tail",
        provider="vertex",
        model="google/gemini-4-argon",
        prompt_tokens=60_000,
        uncached_input_tokens=20_000,
        cache_read_tokens=40_000,
        output_tokens=300,
        request_id="rid_sess_b",
    )
    assert r1["cache_reset"] == 0
    assert r2["cache_reset"] == 0

    summary = rsb.get_realtime_spend_summary()
    assert summary["net_eur_today_non_interactive"] == 0.0
    assert summary["cache_resets_today"] == 0


def test_tier0_prefixes_and_cron_spend_cap_silent_deferral(tmp_path, monkeypatch):
    from agent.turn_failure_copy import exit_reason_failure
    from cron.scheduler import _final_response_from_result

    assert rsb.is_tier0_critical_cron("nw-chat-responder", "local-abc") is True
    assert rsb.is_tier0_critical_cron("chat247-responder", "local-abc") is True
    assert rsb.is_tier0_critical_cron("chat247-owner", "local-abc") is True
    assert rsb.is_tier0_critical_cron("newintra-builder-owner", "local-abc") is False
    assert rsb.is_tier0_critical_cron("lager-builder-owner", "local-abc") is False
    assert rsb.is_tier0_critical_cron("workos-builder-owner", "local-abc") is False
    assert rsb.is_tier0_critical_cron("morning-preemptive-audit", "local-abc") is True
    assert rsb.is_tier0_critical_cron("daily-retrospective", "local-abc") is True
    assert rsb.is_tier0_critical_cron("night-driver", "local-abc") is True
    assert rsb.is_tier0_critical_cron("saffar-inbox-brief", "local-abc") is True
    assert rsb.is_tier0_critical_cron("decision-log-pipeline", "local-abc") is True
    assert rsb.is_tier0_critical_cron("daily-db-backup-drill", "local-abc") is True
    assert rsb.is_tier0_critical_cron("atlas-watchdog", "local-abc") is False

    ef = exit_reason_failure("realtime_spend_breaker:tier3_daily_hard_cap")
    assert ef is not None
    assert ef.reason == "spend_cap_deferred"
    assert ef.fails_turn is False

    res = {
        "final_response": "[SILENT]",
        "completed": True,
        "failed": False,
        "interrupted": False,
        "turn_exit_reason": "realtime_spend_breaker:tier3_daily_hard_cap",
    }
    assert _final_response_from_result(res, "j1", "atlas-watchdog", object) == "[SILENT]"


def test_bq_verified_rates_and_in_process_upgrades_log_tail(tmp_path, monkeypatch):
    db_file = tmp_path / "ai-spend-realtime.db"
    status_file = tmp_path / "ai-cost-realtime-status.json"
    monkeypatch.setenv("HERMES_AI_SPEND_DB_PATH", str(db_file))
    monkeypatch.setenv("HERMES_AI_SPEND_STATUS_PATH", str(status_file))

    # Global Argon (g7QP) vs Regional europe-west2 Argon (0L8P = 1.10x)
    eur_global = rsb.compute_call_net_eur(
        provider="vertex",
        model="google/gemini-4-argon",
        prompt_tokens=250_000,
        uncached_input_tokens=100_000,
        cache_read_tokens=150_000,
        output_tokens=1_000,
        cluster_id="Ffg7QP",
    )
    eur_ew2 = rsb.compute_call_net_eur(
        provider="vertex",
        model="google/gemini-4-argon",
        prompt_tokens=250_000,
        uncached_input_tokens=100_000,
        cache_read_tokens=150_000,
        output_tokens=1_000,
        cluster_id="Ff0L8P",
    )
    assert round(eur_ew2 / eur_global, 4) == 1.10

    # log_tail row upgraded by live in-process row with reasoning tokens included
    rsb.record_realtime_llm_call(
        session_id="log_tail:CN_3atLcDrqFg7QPgvDv8QM",
        source="log_tail",
        provider="vertex",
        model="google/gemini-4-argon",
        prompt_tokens=85_995,
        uncached_input_tokens=47_806,
        cache_read_tokens=38_189,
        output_tokens=209,
        request_id="CN_3atLcDrqFg7QPgvDv8QM",
    )
    rsb.record_realtime_llm_call(
        session_id="20261114_045816_c001c5",
        source="desktop",
        provider="vertex",
        model="google/gemini-4-argon",
        prompt_tokens=85_995,
        uncached_input_tokens=47_806,
        cache_read_tokens=38_189,
        output_tokens=299,
        request_id="CN_3atLcDrqFg7QPgvDv8QM",
    )
    summary = rsb.get_realtime_spend_summary()
    assert summary["calls_today"] == 1
    assert summary["calls_today_all"] == 1
    assert summary["net_eur_today"] == summary["net_eur_today_all"]

    # Interactive human surfaces (desktop, mobile, tui) are never blocked by Tier 3 daily cap
    rsb.record_realtime_llm_call(
        session_id="cron_big",
        source="cron",
        provider="vertex",
        model="google/gemini-4-argon",
        prompt_tokens=20_000_000,
        uncached_input_tokens=20_000_000,
        cache_read_tokens=0,
        output_tokens=20_000_000,
        request_id="rid_big_cap",
    )
    verdict_mobile = rsb.evaluate_realtime_spend_breaker(
        session_id="20261114_053148_a1c3c5",
        source="mobile",
        model="google/gemini-4-argon",
        provider="vertex",
        making_productive_progress=True,
    )
    assert verdict_mobile["allowed"] is True
    assert verdict_mobile["reason"] == "interactive_allowed"
    verdict_tui = rsb.evaluate_realtime_spend_breaker(
        session_id="20261114_053148_a1c3c6",
        source="tui",
        model="google/gemini-4-argon",
        provider="vertex",
        making_productive_progress=True,
    )
    assert verdict_tui["allowed"] is True
    assert verdict_tui["reason"] == "interactive_allowed"


def test_manual_ha_emergency_brake_override_blocks_non_interactive_only(tmp_path, monkeypatch):
    db_file = tmp_path / "ai-spend-realtime.db"
    status_file = tmp_path / "ai-cost-realtime-status.json"
    brake_flag = tmp_path / "ai-emergency-brake-override.flag"
    monkeypatch.setenv("HERMES_AI_SPEND_DB_PATH", str(db_file))
    monkeypatch.setenv("HERMES_AI_SPEND_STATUS_PATH", str(status_file))
    monkeypatch.setenv("HERMES_AI_EMERGENCY_BRAKE_FLAG_PATH", str(brake_flag))

    assert rsb.is_manual_emergency_brake_active() is False
    v_ok = rsb.evaluate_realtime_spend_breaker(
        session_id="cron_normal",
        source="cron",
        job_name="atlas-watchdog",
    )
    assert v_ok["allowed"] is True

    brake_flag.write_text("on\n")
    assert rsb.is_manual_emergency_brake_active() is True
    summary = rsb.get_realtime_spend_summary()
    assert summary["manual_emergency_brake_active"] is True
    assert summary["breaker_state"] == "MANUAL_EMERGENCY_BRAKE"

    brake_flag.write_text('{"ts": 1.0, "active": false}\n')
    assert rsb.is_manual_emergency_brake_active() is False
    brake_flag.write_text('{"ts": 1.0, "active": true}\n')
    assert rsb.is_manual_emergency_brake_active() is True

    v_blocked = rsb.evaluate_realtime_spend_breaker(
        session_id="cron_normal",
        source="cron",
        job_name="atlas-watchdog",
    )
    assert v_blocked["allowed"] is False
    assert "manual_ha_emergency_brake" in v_blocked["reason"]

    v_tier0 = rsb.evaluate_realtime_spend_breaker(
        session_id="cron_tier0",
        source="cron",
        job_name="alert-triage",
    )
    assert v_tier0["allowed"] is True

    v_desktop = rsb.evaluate_realtime_spend_breaker(
        session_id="desktop_user",
        source="desktop",
        making_productive_progress=True,
    )
    assert v_desktop["allowed"] is True


def test_pruned_system_prompt_38k_floor_and_per_session_15m_reset_aggregation(tmp_path, monkeypatch):
    db_file = tmp_path / "ai-spend-realtime.db"
    status_file = tmp_path / "ai-cost-realtime-status.json"
    monkeypatch.setenv("HERMES_AI_SPEND_DB_PATH", str(db_file))
    monkeypatch.setenv("HERMES_AI_SPEND_STATUS_PATH", str(status_file))

    # 4 separate desktop sessions hitting warm 38,273-token messages[0] cache on Turn 1/2
    for idx in range(4):
        row = rsb.record_realtime_llm_call(
            session_id=f"desk_turn1_{idx}",
            source="desktop",
            provider="vertex",
            model="google/gemini-4-argon",
            prompt_tokens=72_394,
            uncached_input_tokens=34_121,
            cache_read_tokens=38_273,
            output_tokens=400,
            request_id=f"rid_turn1_{idx}",
        )
        assert row["cache_reset"] == 0

    summary = rsb.get_realtime_spend_summary()
    assert summary["cache_resets_15m"] == 0
    assert summary["cache_resets_15m_total"] == 0

    # Now desk_turn1_0 warms up to 145k cached, then suffers an intra-session floor reset to 38,273
    r_warm = rsb.record_realtime_llm_call(
        session_id="desk_turn1_0",
        source="desktop",
        provider="vertex",
        model="google/gemini-4-argon",
        prompt_tokens=150_000,
        uncached_input_tokens=5_000,
        cache_read_tokens=145_000,
        output_tokens=400,
        request_id="rid_warm_0",
    )
    assert r_warm["cache_reset"] == 0

    r_drop = rsb.record_realtime_llm_call(
        session_id="desk_turn1_0",
        source="desktop",
        provider="vertex",
        model="google/gemini-4-argon",
        prompt_tokens=165_000,
        uncached_input_tokens=126_727,
        cache_read_tokens=38_273,
        output_tokens=400,
        request_id="rid_drop_0",
    )
    assert r_drop["cache_reset"] == 1
    summary2 = rsb.get_realtime_spend_summary()
    assert summary2["cache_resets_15m"] == 1

    # Regional hybrid hop where cached_in >= 50% of prompt (94,284 / 141,852 = 66.5%) is not a reset
    rsb.record_realtime_llm_call(
        session_id="desk_turn1_1",
        source="desktop",
        provider="vertex",
        model="google/gemini-4-argon",
        prompt_tokens=130_541,
        uncached_input_tokens=8_649,
        cache_read_tokens=121_892,
        output_tokens=400,
        request_id="rid_reg_a",
    )
    r_reg_b = rsb.record_realtime_llm_call(
        session_id="desk_turn1_1",
        source="desktop",
        provider="vertex",
        model="google/gemini-4-argon",
        prompt_tokens=141_852,
        uncached_input_tokens=47_568,
        cache_read_tokens=94_284,
        output_tokens=400,
        request_id="rid_reg_b",
    )
    assert r_reg_b["cache_reset"] == 0


def test_ew2_macro_clusters_sustained_cold_cache_and_compression_rotation_lineage(tmp_path, monkeypatch):
    db_file = tmp_path / "ai-spend-realtime.db"
    status_file = tmp_path / "ai-cost-realtime-status.json"
    monkeypatch.setenv("HERMES_AI_SPEND_DB_PATH", str(db_file))
    monkeypatch.setenv("HERMES_AI_SPEND_STATUS_PATH", str(status_file))

    # 1) All 9 europe-west2 macro-clusters carry the 1.10x regional multiplier
    eur_global = rsb.compute_call_net_eur(
        provider="vertex",
        model="google/gemini-4-argon",
        prompt_tokens=200_000,
        uncached_input_tokens=80_000,
        cache_read_tokens=120_000,
        output_tokens=1_000,
        cluster_id="Kyg7QP",
    )
    for macro in ("0L8P", "l-oP", "9_oP", "6-wP", "6_gP", "08QP", "4ATb", "9wMP"):
        eur_reg = rsb.compute_call_net_eur(
            provider="vertex",
            model="google/gemini-4-argon",
            prompt_tokens=200_000,
            uncached_input_tokens=80_000,
            cache_read_tokens=120_000,
            output_tokens=1_000,
            cluster_id=f"Ky{macro}",
        )
        assert round(eur_reg / eur_global, 4) == 1.10

    # 2) Sustained 0% cold-cache failure on Flash (Turn 1-2 = 0, Turn 3+ = 1)
    resets = []
    for idx in range(6):
        row = rsb.record_realtime_llm_call(
            session_id="flash_cold_storm",
            source="cron",
            job_name="chat247-owner",
            provider="vertex",
            model="google/gemini-3.8-flash",
            prompt_tokens=60_000 + idx * 1_000,
            uncached_input_tokens=60_000 + idx * 1_000,
            cache_read_tokens=0,
            output_tokens=300,
            request_id=f"rid_flash_cold_{idx}",
        )
        resets.append(row["cache_reset"])
    assert resets == [0, 0, 1, 1, 1, 1]

    # 3) Compression child rotation (#CF-91) preserves rolling 15m spend across parent -> child
    for idx in range(2):
        rsb.record_realtime_llm_call(
            session_id="cron_parent_rot",
            source="cron",
            job_name="atlas-watchdog",
            provider="vertex",
            model="google/gemini-4-argon",
            prompt_tokens=800_000,
            uncached_input_tokens=800_000,  # ~€1.44 net each -> €2.89 total on parent
            cache_read_tokens=0,
            output_tokens=1_000,
            request_id=f"rid_rot_p_{idx}",
        )
    rsb.record_realtime_llm_call(
        session_id="cron_child_rot",
        source="cron",
        job_name="atlas-watchdog",
        provider="vertex",
        model="google/gemini-4-argon",
        prompt_tokens=800_000,
        uncached_input_tokens=800_000,  # +€1.44 on child -> combined €4.33 >= €4.00 Tier 1 cap
        cache_read_tokens=0,
        output_tokens=1_000,
        request_id="rid_rot_c_0",
    )
    verdict_rot = rsb.evaluate_realtime_spend_breaker(
        session_id="cron_child_rot",
        source="cron",
        job_name="atlas-watchdog",
        parent_session_id="cron_parent_rot",
        parent_source="cron",
    )
    assert verdict_rot["allowed"] is False
    assert "tier1_session_15m_cap" in verdict_rot["reason"]

    # 4) 10s write_realtime_status_snapshot(extra=None) preserves watchdog-enriched bq_mtd
    rsb.write_realtime_status_snapshot(
        extra={
            "bq_mtd": {"ok": True, "true_mtd_vertex_net_eur": 11078.32},
            "may_2027_sparplan_targets": {"gcp_vertex_ai_daily_target_eur": 250.0},
        }
    )
    snap_after = rsb.write_realtime_status_snapshot(extra=None)
    assert snap_after.get("bq_mtd", {}).get("ok") is True
    assert snap_after["bq_mtd"]["true_mtd_vertex_net_eur"] == 11078.32
    assert snap_after.get("may_2027_sparplan_targets", {}).get("gcp_vertex_ai_daily_target_eur") == 250.0


def test_tier0_cron_subagent_lineage_and_promo_cliff(tmp_path, monkeypatch):
    db_file = tmp_path / "ai-spend-realtime.db"
    status_file = tmp_path / "ai-cost-realtime-status.json"
    monkeypatch.setenv("HERMES_AI_SPEND_DB_PATH", str(db_file))
    monkeypatch.setenv("HERMES_AI_SPEND_STATUS_PATH", str(status_file))

    # 1) Promo-cliff rate switch verification
    assert rsb.resolve_vertex_rates("google/gemini-4-argon", ts=1796111999.0) == (1.7962, 0.08981, 8.981)
    assert rsb.resolve_vertex_rates("google/gemini-4-argon", ts=1796112000.0) == (3.5924, 0.17962, 17.962)
    assert rsb.resolve_vertex_rates("google/gemini-3.8-flash", ts=1798790399.0) == (0.673573, 0.067357, 3.367844)
    assert rsb.resolve_vertex_rates("google/gemini-3.8-flash", ts=1798790400.0) == (1.347146, 0.134714, 6.735688)

    # Seed estate desktop spend above €195/day Tier 3 cap
    rsb.record_realtime_llm_call(
        session_id="desktop_heavy_1",
        source="desktop",
        provider="vertex",
        model="google/gemini-4-argon",
        prompt_tokens=120_000_000,
        uncached_input_tokens=120_000_000,
        cache_read_tokens=0,
        output_tokens=100_000,
        request_id="req_desktop_heavy_1",
    )

    # 2) Subagent spawned by Tier-0 cron (daily-retrospective) inherits cron_job_name and passes Tier 3
    v_t0_sub = rsb.evaluate_realtime_spend_breaker(
        session_id="sub_retro_1",
        source="subagent",
        job_name="daily-retrospective",
        parent_session_id="cron_retro_parent",
        parent_source="cron",
    )
    assert v_t0_sub["allowed"] is True
    assert v_t0_sub["reason"] == "tier0_critical_cron_exempt"

    # 3) Subagent spawned by non-Tier-0 cron is blocked when estate_today >= €195
    v_nont0_sub = rsb.evaluate_realtime_spend_breaker(
        session_id="sub_other_1",
        source="subagent",
        job_name="atlas-watchdog",
        parent_session_id="cron_other_parent",
        parent_source="cron",
    )
    assert v_nont0_sub["allowed"] is False
    assert v_nont0_sub["reason"].startswith("tier3_daily_hard_cap")

    # 4) Summary breaker_state stays ARMED_OK when only interactive Desktop spend exceeds €195
    summary_after_desktop = rsb.get_realtime_spend_summary()
    assert summary_after_desktop["breaker_state"] == "ARMED_OK"


def test_manual_ui_pause_throttle_and_hourly_budget_cap(tmp_path, monkeypatch):
    import json
    import time

    db_file = tmp_path / "ai-spend-realtime.db"
    status_file = tmp_path / "ai-cost-realtime-status.json"
    cap_file = tmp_path / "ai-budget-cap.json"
    monkeypatch.setenv("HERMES_AI_SPEND_DB_PATH", str(db_file))
    monkeypatch.setenv("HERMES_AI_SPEND_STATUS_PATH", str(status_file))
    monkeypatch.setenv("HERMES_AI_BUDGET_CAP_PATH", str(cap_file))

    now = time.time()

    # 1) Manual UI pause blocks even productive interactive Desktop sessions (positive polarity)
    rsb.quarantine_session("sess_paused_ui", "manual_ui_pause:Pausad manuellt av Emir (45m)", 0.0, ttl_s=600.0, now=now)
    v_paused = rsb.evaluate_realtime_spend_breaker(
        session_id="sess_paused_ui",
        source="desktop",
        making_productive_progress=True,
        consecutive_calls_since_user=1,
        now=now + 1.0,
    )
    assert v_paused["allowed"] is False
    assert "manual_ui_pause:" in v_paused["reason"]

    # Negative polarity: automatic tier1 quarantine still allows productive interactive Desktop session
    rsb.quarantine_session("sess_auto_q", "tier1_stalled_desktop_loop", 3.5, ttl_s=600.0, now=now)
    v_auto_q = rsb.evaluate_realtime_spend_breaker(
        session_id="sess_auto_q",
        source="desktop",
        making_productive_progress=True,
        consecutive_calls_since_user=2,
        now=now + 1.0,
    )
    assert v_auto_q["allowed"] is True

    # 2) Manual UI throttle allows interactive session below €1.50/15m, blocks once >= €1.50/15m
    rsb.quarantine_session("sess_throttled_ui", "manual_ui_throttle:Strypt manuellt av Emir", 0.0, ttl_s=600.0, now=now)
    v_th_ok = rsb.evaluate_realtime_spend_breaker(
        session_id="sess_throttled_ui",
        source="desktop",
        making_productive_progress=True,
        consecutive_calls_since_user=3,
        now=now + 1.0,
    )
    assert v_th_ok["allowed"] is True

    rsb.record_realtime_llm_call(
        session_id="sess_throttled_ui",
        source="desktop",
        provider="vertex",
        model="google/gemini-4-argon",
        prompt_tokens=1_000_000,
        uncached_input_tokens=1_000_000,  # ~€1.80 >= €1.50 throttle limit
        cache_read_tokens=0,
        output_tokens=1_000,
        request_id="req_th_1",
    )
    v_th_blocked = rsb.evaluate_realtime_spend_breaker(
        session_id="sess_throttled_ui",
        source="desktop",
        making_productive_progress=True,
        consecutive_calls_since_user=4,
        now=now + 3.0,
    )
    assert v_th_blocked["allowed"] is False
    assert v_th_blocked["reason"].startswith("throttled:manual_ui_throttle:")

    # 3) Manual UI hourly budget cap ($15/h -> €13.50/h -> €3.38/15m)
    cap_file.write_text(
        json.dumps(
            {
                "ts": now,
                "expires_at": now + 3600.0,
                "cap_usd_hr": 15.0,
                "cap_eur_hr": 13.50,
                "cap_eur_15m": 3.38,
                "operator": "Emir",
                "active": True,
            }
        ),
        encoding="utf-8",
    )
    # Seed estate 15m spend above €3.38
    rsb.record_realtime_llm_call(
        session_id="sess_heavy_loop",
        source="desktop",
        provider="vertex",
        model="google/gemini-4-argon",
        prompt_tokens=2_000_000,
        uncached_input_tokens=2_000_000,  # ~€3.59 in 15m
        cache_read_tokens=0,
        output_tokens=1_000,
        request_id="req_cap_1",
    )
    # Non-Tier-0 cron is throttled under the $15/h UI cap
    v_cron_capped = rsb.evaluate_realtime_spend_breaker(
        session_id="cron_non_t0",
        source="cron",
        job_name="atlas-watchdog",
        now=now + 5.0,
    )
    assert v_cron_capped["allowed"] is False
    assert "manual_budget_cap_15m" in v_cron_capped["reason"]

    # Tier-0 critical cron remains exempt
    v_t0_exempt = rsb.evaluate_realtime_spend_breaker(
        session_id="cron_t0",
        source="cron",
        job_name="chat247-responder",
        now=now + 5.0,
    )
    assert v_t0_exempt["allowed"] is True

    # Runaway multi-call interactive loop (calls=8, session €3.59/15m) is throttled under $15/h UI cap
    v_loop_capped = rsb.evaluate_realtime_spend_breaker(
        session_id="sess_heavy_loop",
        source="desktop",
        making_productive_progress=True,
        consecutive_calls_since_user=8,
        now=now + 5.0,
    )
    assert v_loop_capped["allowed"] is False
    assert "manual_budget_cap_interactive_throttle" in v_loop_capped["reason"]

    # Immediate user turn (consecutive_calls_since_user=1) on the same session is NEVER blocked
    v_user_turn = rsb.evaluate_realtime_spend_breaker(
        session_id="sess_heavy_loop",
        source="desktop",
        making_productive_progress=True,
        consecutive_calls_since_user=1,
        now=now + 5.0,
    )
    assert v_user_turn["allowed"] is True


def test_compaction_storm_long_term_fixes_guardrails_budget_and_lineage(tmp_path, monkeypatch):
    import time

    from agent.iteration_budget import IterationBudget
    from agent.tool_guardrails import ToolCallGuardrailConfig, ToolCallGuardrailController

    db_file = tmp_path / "ai-spend-realtime.db"
    status_file = tmp_path / "ai-cost-realtime-status.json"
    cap_file = tmp_path / "ai-budget-cap.json"
    monkeypatch.setenv("HERMES_AI_SPEND_DB_PATH", str(db_file))
    monkeypatch.setenv("HERMES_AI_SPEND_STATUS_PATH", str(status_file))
    monkeypatch.setenv("HERMES_AI_BUDGET_CAP_PATH", str(cap_file))

    # 1) Cross-compaction guardrail memory: 1x reload forgiven, 3rd unchanged reload across compactions warns
    # and clears productive progress, 4th blocks, and file mutation resets cross-compaction memory.
    ctrl = ToolCallGuardrailController(ToolCallGuardrailConfig(hard_stop_enabled=True))
    d1 = ctrl.after_call("read_file", {"path": "/repo/app.py"}, '{"content": "x = 1\\n"}', failed=False)
    assert d1.action == "allow"
    assert ctrl.is_making_productive_progress() is True

    # Compaction #1: resets _turn_productive_calls to 0; 1st post-compaction reload is forgiven
    ctrl.reset_after_compaction()
    assert ctrl.is_making_productive_progress() is False
    d2 = ctrl.after_call("read_file", {"path": "/repo/app.py"}, '{"content": "x = 1\\n"}', failed=False)
    assert d2.action == "allow"
    assert ctrl.is_making_productive_progress() is True

    # Compaction #2: 3rd unchanged read across compactions triggers idempotent_no_progress_warning
    # and flips is_making_productive_progress() to False!
    ctrl.reset_after_compaction()
    assert ctrl.is_making_productive_progress() is False
    d3 = ctrl.after_call("read_file", {"path": "/repo/app.py"}, '{"content": "x = 1\\n"}', failed=False)
    assert d3.action == "warn"
    assert d3.code == "idempotent_no_progress_warning"
    assert ctrl.is_making_productive_progress() is False

    # Compaction #3: 4th unchanged read is blocked by before_call once count reaches cross_block_after
    ctrl.reset_after_compaction()
    ctrl.after_call("read_file", {"path": "/repo/app.py"}, '{"content": "x = 1\\n"}', failed=False)
    d_block = ctrl.before_call("read_file", {"path": "/repo/app.py"})
    assert d_block.action == "block"
    assert d_block.code == "idempotent_no_progress_block"

    # Landing a file mutation clears cross-compaction read blocks so verification reads succeed
    ctrl.after_call("patch", {"path": "/repo/app.py"}, '{"success": true}', failed=False)
    assert ctrl.before_call("read_file", {"path": "/repo/app.py"}).action == "allow"
    assert ctrl.is_making_productive_progress() is True

    # 2) IterationBudget: capped execute_code refunds stop at max_refunds=20; extend_on_progress caps at 2x
    budget = IterationBudget(20)
    assert budget.consume() is True
    for _ in range(20):
        assert budget.refund(capped=True, max_refunds=20) is True
        assert budget.consume() is True
    # 21st capped refund is denied
    assert budget.refund(capped=True, max_refunds=20) is False
    # Uncapped refund (for cancelled/restarted API requests) still works
    assert budget.refund(capped=False) is True

    # extend_on_progress caps at 2x (40 for initial 20), not 4x (80)
    budget._used = 18
    for _ in range(20):
        assert budget.extend_on_progress(1) is True
        budget._used = budget.max_total - 2
    assert budget.max_total == 40
    assert budget.extend_on_progress(1) is False

    # 3) Multi-hop compaction lineage (s0 -> s1 -> s2 -> s3) sums 15m spend across all 4 segments
    # and trips tier1_runaway_autonomous_turn at >=90 calls and >=€10.00 in 15m even if productive
    now = time.time()
    for seg_idx, (sid, p_sid) in enumerate(
        [("seg_0", ""), ("seg_1", "seg_0"), ("seg_2", "seg_1"), ("seg_3", "seg_2")]
    ):
        if p_sid:
            rsb.record_session_parent(sid, p_sid)
        rsb.record_realtime_llm_call(
            session_id=sid,
            source="desktop",
            provider="vertex",
            model="google/gemini-4-argon",
            prompt_tokens=1_500_000,
            uncached_input_tokens=1_500_000,  # ~€2.69 per segment -> ~€10.78 across 4 segments
            cache_read_tokens=0,
            output_tokens=1_000,
            request_id=f"req_seg_{seg_idx}",
        )

    # At 40 calls (below 90 runaway ceiling) with making_productive_progress=True -> allowed,
    # and session_net_eur_15m reflects all 4 segments (> €10.00, not just last 2 segments €5.39)
    v_mid = rsb.evaluate_realtime_spend_breaker(
        session_id="seg_3",
        source="desktop",
        making_productive_progress=True,
        consecutive_calls_since_user=40,
        parent_session_id="seg_2",
        now=now + 5.0,
    )
    assert v_mid["allowed"] is True
    assert v_mid["session_net_eur_15m"] > 10.0

    # At 90 calls without user input and >€10.00 across the compaction chain -> halted!
    v_runaway = rsb.evaluate_realtime_spend_breaker(
        session_id="seg_3",
        source="desktop",
        making_productive_progress=True,
        consecutive_calls_since_user=90,
        parent_session_id="seg_2",
        now=now + 5.0,
    )
    assert v_runaway["allowed"] is False
    assert "tier1_runaway_autonomous_turn" in v_runaway["reason"]


def test_extract_vertex_cluster_id_aligns_22_char_borg_request_id():
    # 23-char (17-byte, raw[11]==0x0f) Borg request_id slices rid[10:16] directly
    assert rsb.extract_vertex_cluster_id("K3P8aqzEB_Cxg7QP5O6x-AI") == "Cxg7QP"
    # 22-char (16-byte, 2-byte usec LEB128 varint) Borg request_id aligns byte 10 -> 11 to recover canonical TPU pod & cell
    assert rsb.extract_vertex_cluster_id("WnX8aqJ4_7iDtA_u76WoDw") == "-4g7QP"
    assert rsb.extract_vertex_cluster_id("tqr3apZd-q_r7A_q_abgCA") == "qv6-wP"
    assert rsb.extract_vertex_cluster_id("s7T3ar4cgfSy0w_Oq6HpAg") == "H0stMP"
    # 20-char (15-byte, 1-byte or 2-byte usec LEB128 varint) Borg request_id aligns to canonical TPU pod & cell
    assert rsb.extract_vertex_cluster_id("vAr8amqdi-vsD8XjlIkI") == "2L6-wP"
    assert rsb.extract_vertex_cluster_id("u5b7arcMxry6wQ_46qgR") == "a8usEP"
    assert rsb.extract_vertex_cluster_id("7ZD7atJ9gdbgBNuDk5gC") == "HW4ATb"
    assert rsb.extract_vertex_cluster_id("n5j8asPcMJ2SmNAP-a4I") == "2SmNAP"
    # 22-char 4ATb (3-byte usec LEB128 varint) preserves rid[10:16]
    assert rsb.extract_vertex_cluster_id("pjb5auGeHoHW4ATbg5OYAg") == "HW4ATb"


def test_spend_breaker_progress_survives_compaction_and_single_diagnostic_exit(tmp_path, monkeypatch):
    from agent.tool_guardrails import ToolCallGuardrailConfig, ToolCallGuardrailController

    db_file = tmp_path / "ai-spend-realtime.db"
    status_file = tmp_path / "ai-cost-realtime-status.json"
    monkeypatch.setenv("HERMES_AI_SPEND_DB_PATH", str(db_file))
    monkeypatch.setenv("HERMES_AI_SPEND_STATUS_PATH", str(status_file))

    ctrl = ToolCallGuardrailController(ToolCallGuardrailConfig(hard_stop_enabled=True))
    ctrl.after_call("read_file", {"path": "/repo/a.py"}, '{"content": "a = 1\\n"}', failed=False)
    assert ctrl.is_making_productive_progress() is True
    assert ctrl.is_making_spend_breaker_progress() is True

    # 1) Immediately after mid-turn compaction (before first post-compaction tool call):
    #    extend_on_progress gate (is_making_productive_progress) is False, while spend-breaker
    #    progress (is_making_spend_breaker_progress) stays True so begin_iteration does not
    #    kill the turn with pending_tool_result before the first post-compaction LLM call.
    ctrl.reset_after_compaction()
    assert ctrl.is_making_productive_progress() is False
    assert ctrl.is_making_spend_breaker_progress() is True

    # 2) Single non-zero diagnostic exit (e.g. diff -u exit 1 or gate check exit 1):
    #    is_making_productive_progress is False (no +1 budget extension), but
    #    is_making_spend_breaker_progress stays True for 1 turn so the model can read the output.
    ctrl.after_call("terminal", {"command": "diff -u a.patch b.patch"}, '{"exit_code": 1, "output": "@@ -1 +1 @@"}')
    assert ctrl.is_making_productive_progress() is False
    assert ctrl.is_making_spend_breaker_progress() is True

    # Negative polarity: 2nd consecutive failure flips is_making_spend_breaker_progress to False
    ctrl.after_call("terminal", {"command": "false"}, '{"exit_code": 1, "output": "fail 2"}')
    assert ctrl.is_making_spend_breaker_progress() is False

    # Negative polarity: even a single auth-wall failure flips is_making_spend_breaker_progress to False
    ctrl.reset_for_turn()
    ctrl.after_call("read_file", {"path": "/repo/a.py"}, '{"content": "a = 1\\n"}', failed=False)
    ctrl.after_call("terminal", {"command": "bq query"}, '{"exit_code": 1, "error": "invalid_grant: rapt_required"}')
    assert ctrl.is_making_spend_breaker_progress() is False

    # 3) Parallel interactive subagents: 2 cluster-hop resets in child_a + 2 in child_b do NOT
    #    falsely trip tier1_cache_reset_storm (4 resets) on the parent Desktop session, whereas
    #    4 resets inside a single subagent still trips tier1_cache_reset_storm.
    #    Pin pre-Dec-1 Argon promo timestamp so token counts match the original €1.40/€2.65 fixtures.
    import datetime as _dt
    _pre_cliff = _dt.datetime(2026, 11, 25, 12, 0, tzinfo=rsb._STOCKHOLM_TZ).timestamp()
    monkeypatch.setattr(rsb.time, "time", lambda: _pre_cliff)
    rids = (
        "K3P8aqzEB_Cxg7QP5O6x-AI",
        "CN_3atLcDrqFg7QPgvDv8QM",
        "K3P8aqzEB_Cxg7QP5O6x-AJ",
    )
    for child_idx, child_sid in enumerate(("sub_par_a", "sub_par_b")):
        for call_idx, base_rid in enumerate(rids):
            rsb.record_realtime_llm_call(
                session_id=child_sid,
                source="subagent",
                job_name="parent:desk_parent_par",
                provider="vertex",
                model="google/gemini-4-argon",
                prompt_tokens=360_000,
                uncached_input_tokens=50_000 if call_idx == 0 else 350_000,
                cache_read_tokens=310_000 if call_idx == 0 else 10_000,
                output_tokens=400,
                request_id=f"{base_rid[:-1]}{child_idx}",
            )
    v_par_ok = rsb.evaluate_realtime_spend_breaker(
        session_id="sub_par_a",
        source="subagent",
        parent_session_id="desk_parent_par",
        parent_source="desktop",
        job_name="parent:desk_parent_par",
        making_productive_progress=True,
    )
    assert v_par_ok["allowed"] is True

    # Negative polarity: 4 resets inside a SINGLE subagent trips tier1_cache_reset_storm
    single_rids = (
        "K3P8aqzEB_Cxg7QP5O6x-B0",
        "CN_3atLcDrqFg7QPgvDv8R1",
        "K3P8aqzEB_Cxg7QP5O6x-B2",
        "CN_3atLcDrqFg7QPgvDv8R3",
        "K3P8aqzEB_Cxg7QP5O6x-B4",
    )
    for call_idx, rid in enumerate(single_rids):
        rsb.record_realtime_llm_call(
            session_id="sub_single_storm",
            source="subagent",
            job_name="parent:desk_parent_storm",
            provider="vertex",
            model="google/gemini-4-argon",
            prompt_tokens=360_000,
            uncached_input_tokens=50_000 if call_idx == 0 else 350_000,
            cache_read_tokens=310_000 if call_idx == 0 else 10_000,
            output_tokens=400,
            request_id=rid,
        )
    v_storm = rsb.evaluate_realtime_spend_breaker(
        session_id="sub_single_storm",
        source="subagent",
        parent_session_id="desk_parent_storm",
        parent_source="desktop",
        job_name="parent:desk_parent_storm",
        making_productive_progress=True,
    )
    assert v_storm["allowed"] is False
    assert "tier1_cache_reset_storm" in v_storm["reason"]


def test_monitor_rollback_on_spend_breaker_suppression(tmp_path, monkeypatch):
    import cron.jobs as cjobs
    import cron.monitor as cmon

    snap_file = tmp_path / "monitor_last_output.txt"
    saved_updates = []

    monkeypatch.setattr(cmon, "_snapshot_path", lambda jid: snap_file)
    monkeypatch.setattr(cmon, "_run_monitor_source", lambda job: (True, "line-2-changed\n"))
    monkeypatch.setattr(cjobs, "update_job", lambda jid, patch: saved_updates.append((jid, patch)))

    snap_file.write_text("line-1-old\n", encoding="utf-8")
    old_hash = cmon.hash_monitor_output("line-1-old\n")
    job = {
        "id": "job_rb_1",
        "monitor_script": "echo hi",
        "monitor_state": {"last_output_hash": old_hash, "last_changed_at": "2026-11-18T20:00:00"},
    }

    out = cmon.check_monitor(job)
    assert out.ok is True and out.changed is True
    assert snap_file.read_text(encoding="utf-8") == "line-2-changed\n"
    assert "_monitor_rollback" in job

    cmon.rollback_monitor_state(job)
    assert snap_file.read_text(encoding="utf-8") == "line-1-old\n"
    assert saved_updates[-1] == (
        "job_rb_1",
        {"monitor_state": {"last_output_hash": old_hash, "last_changed_at": "2026-11-18T20:00:00"}},
    )


def test_preserved_watchdog_keys_across_snapshot(tmp_path, monkeypatch):
    import json

    db_file = tmp_path / "ai-spend-realtime.db"
    status_file = tmp_path / "ai-cost-realtime-status.json"
    monkeypatch.setenv("HERMES_AI_SPEND_DB_PATH", str(db_file))
    monkeypatch.setenv("HERMES_AI_SPEND_STATUS_PATH", str(status_file))

    status_file.write_text(
        json.dumps({
            "bq_mtd": {"ok": True},
            "parity": {"status": "ok", "drift": 0},
            "promo_expiry_guard": {"active": True},
            "volatile_transient_key": "discard_me",
        }),
        encoding="utf-8",
    )

    snap = rsb.write_realtime_status_snapshot()
    assert snap["bq_mtd"] == {"ok": True}
    assert snap["parity"] == {"status": "ok", "drift": 0}
    assert snap["promo_expiry_guard"] == {"active": True}
    assert "volatile_transient_key" not in snap


def test_background_review_and_subagent_never_quarantine_desktop_parent_and_update_autorescue_tier0(
    tmp_path, monkeypatch
):
    import sqlite3

    db_file = tmp_path / "ai-spend-realtime.db"
    status_file = tmp_path / "ai-cost-realtime-status.json"
    monkeypatch.setenv("HERMES_AI_SPEND_DB_PATH", str(db_file))
    monkeypatch.setenv("HERMES_AI_SPEND_STATUS_PATH", str(status_file))
    # Pin pre-Dec-1 Argon promo timestamp so fixture token counts match documented €2.25/€0.28/€2.65 totals.
    import datetime as _dt
    _pre_cliff = _dt.datetime(2026, 11, 25, 12, 0, tzinfo=rsb._STOCKHOLM_TZ).timestamp()
    monkeypatch.setattr(rsb.time, "time", lambda: _pre_cliff)

    # 1) update-autorescue and checkpoints-prune are Tier-0 critical crons (exempt from tier1_cache_reset_storm)
    assert rsb.is_tier0_critical_cron("update-autorescue", "local-635eaaf0") is True
    assert rsb.is_tier0_critical_cron("checkpoints-prune", "local-fdaa091d") is True
    assert rsb.is_tier0_critical_cron("cron-failure-watch", "local-cronwatch") is True

    # 2) Desktop session with 6 resets + €2.25 spend followed by a background_review call (+€0.28, 1 reset)
    #    on the same session_id does NOT sum Desktop resets/spend into background_review or quarantine Desktop.
    desk_sid = "20261119_014245_d6c708"
    rids = (
        "K3P8aqzEB_Cxg7QP5O6x-D0",
        "CN_3atLcDrqFg7QPgvDv8D1",
        "K3P8aqzEB_Cxg7QP5O6x-D2",
        "CN_3atLcDrqFg7QPgvDv8D3",
        "K3P8aqzEB_Cxg7QP5O6x-D4",
        "CN_3atLcDrqFg7QPgvDv8D5",
        "K3P8aqzEB_Cxg7QP5O6x-D6",
    )
    for idx, rid in enumerate(rids):
        rsb.record_realtime_llm_call(
            session_id=desk_sid,
            source="desktop",
            provider="vertex",
            model="google/gemini-4-argon",
            prompt_tokens=190_000,
            uncached_input_tokens=30_000 if idx == 0 else 152_000,
            cache_read_tokens=160_000 if idx == 0 else 38_000,
            output_tokens=400,
            request_id=rid,
        )
    rsb.record_realtime_llm_call(
        session_id=desk_sid,
        source="background_review",
        provider="vertex",
        model="google/gemini-4-argon",
        prompt_tokens=188_000,
        uncached_input_tokens=150_000,
        cache_read_tokens=38_000,
        output_tokens=50,
        request_id="gen-1795050680-bg0",
    )
    v_bg = rsb.evaluate_realtime_spend_breaker(
        session_id=desk_sid,
        source="background_review",
        model="google/gemini-4-argon",
        provider="vertex",
    )
    assert v_bg["allowed"] is True
    assert v_bg["session_net_eur_15m"] < 0.60

    # 3) Subagent spawned from Desktop parent (even with parent_source="" omitted) auto-detects
    #    p_src='desktop' from llm_call_ledger and NEVER quarantines the parent Desktop session ID.
    sub_sid = "20261118_020949_bf9404"
    sub_rids = (
        "K3P8aqzEB_Cxg7QP5O6x-S0",
        "CN_3atLcDrqFg7QPgvDv8S1",
        "K3P8aqzEB_Cxg7QP5O6x-S2",
        "CN_3atLcDrqFg7QPgvDv8S3",
        "K3P8aqzEB_Cxg7QP5O6x-S4",
    )
    for idx, rid in enumerate(sub_rids):
        rsb.record_realtime_llm_call(
            session_id=sub_sid,
            source="subagent",
            job_name=f"parent:{desk_sid}",
            provider="vertex",
            model="google/gemini-4-argon",
            prompt_tokens=360_000,
            uncached_input_tokens=50_000 if idx == 0 else 350_000,
            cache_read_tokens=310_000 if idx == 0 else 10_000,
            output_tokens=400,
            request_id=rid,
        )
    v_sub = rsb.evaluate_realtime_spend_breaker(
        session_id=sub_sid,
        source="subagent",
        parent_session_id=desk_sid,
        parent_source="",  # omitted by caller — inferred from llm_call_ledger
        job_name=f"parent:{desk_sid}",
    )
    assert v_sub["allowed"] is False
    assert "tier1_cache_reset_storm" in v_sub["reason"]

    con = sqlite3.connect(str(db_file))
    q_sids = {r[0] for r in con.execute("SELECT session_id FROM quarantined_sessions").fetchall()}
    con.close()
    assert sub_sid in q_sids
    assert desk_sid not in q_sids


def test_mid_turn_spend_breaker_over_max_iterations_completes_cleanly_in_cron(tmp_path, monkeypatch):
    """Backtest for the 9 historical pending_tool_result cron runs (including 5 runs where
    execute_code refunds / extend_on_progress raised api_call_count=54..82 above max_iterations=45):
    finalize_turn must return completed=True, failed=False, final_response='[SILENT]' and
    cron.scheduler._final_response_from_result must not raise RuntimeError('[SILENT]')."""
    import json
    from agent.turn_finalizer import finalize_turn
    from cron.scheduler import _final_response_from_result

    class _DummyBudget:
        used = 54
        max_total = 57
        remaining = 3

    class _DummyCompressor:
        last_prompt_tokens = 173_057

    class _DummyAgent:
        max_iterations = 45
        iteration_budget = _DummyBudget()
        context_compressor = _DummyCompressor()
        model = "google/gemini-4-argon"
        provider = "vertex"
        base_url = "https://aiplatform.googleapis.com"
        session_id = "20261119_081812_05076e"
        quiet_mode = True
        platform = "cli"
        cron_job_name: str | None = "lager-builder-owner"
        _turn_origin: str | None = None
        _interrupt_requested = False
        _interrupt_message = None
        _tool_guardrail_halt_decision = None
        _response_was_previewed = False
        _skill_nudge_interval = 0
        _iters_since_skill = 0
        _current_streamed_assistant_text = None
        session_input_tokens = 0
        session_output_tokens = 0
        session_cache_read_tokens = 0
        session_cache_write_tokens = 0
        session_reasoning_tokens = 0
        session_prompt_tokens = 0
        session_completion_tokens = 0
        session_total_tokens = 0
        session_estimated_cost_usd = 0.0
        session_cost_status = "ok"
        session_cost_source = "stub"

        def _save_trajectory(self, *a, **k):
            pass

        def _cleanup_task_resources(self, *a, **k):
            pass

        def _drop_trailing_empty_response_scaffolding(self, messages):
            pass

        def _persist_session(self, messages, conversation_history):
            pass

        def _emit_status(self, *a, **k):
            pass

        def _safe_print(self, *a, **k):
            pass

        def _file_mutation_verifier_enabled(self):
            return False

        def _turn_completion_explainer_enabled(self):
            return False

        def _drain_pending_steer(self):
            return None

        def clear_interrupt(self):
            pass

        def _sync_external_memory_for_turn(self, **k):
            pass

    agent = _DummyAgent()
    messages = [
        {"role": "user", "content": "run builder loop"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c54", "function": {"name": "terminal", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c54", "content": "exit 0"},
    ]
    res = finalize_turn(
        agent,
        final_response=None,
        api_call_count=54,
        interrupted=False,
        failed=False,
        messages=messages,
        conversation_history=None,
        effective_task_id="t1",
        turn_id="turn1",
        user_message="run builder loop",
        original_user_message="run builder loop",
        _should_review_memory=False,
        _turn_exit_reason="realtime_spend_breaker:tier2_estate_15m_burst (€8.02/15m)",
    )
    assert res["turn_exit_reason"].startswith("realtime_spend_breaker:")
    assert res["failed"] is False
    assert res["completed"] is True
    assert res["final_response"] == "[SILENT]"
    assert messages[-1]["role"] == "assistant"
    assert _final_response_from_result(res, "job1", "lager-builder-owner", _DummyAgent) == "[SILENT]"

    # Also verify review_input_budget_exhausted on background_review with tool tail
    agent.cron_job_name = None
    agent._turn_origin = "background_review"
    messages_bg = [
        {"role": "user", "content": "review memory"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "function": {"name": "skill_view", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "skill text"},
    ]
    res_bg = finalize_turn(
        agent,
        final_response=None,
        api_call_count=1,
        interrupted=False,
        failed=False,
        messages=messages_bg,
        conversation_history=None,
        effective_task_id="t2",
        turn_id="turn2",
        user_message="review memory",
        original_user_message="review memory",
        _should_review_memory=False,
        _turn_exit_reason="review_input_budget_exhausted",
    )
    assert res_bg["turn_exit_reason"] == "review_input_budget_exhausted"
    assert res_bg["failed"] is False
    assert res_bg["completed"] is True
    assert res_bg["final_response"] == "[SILENT]"

    # Declarative jobs.json spend_tier / tier / critical support
    fake_home = tmp_path / "home"
    cron_dir = fake_home / ".hermes" / "cron"
    cron_dir.mkdir(parents=True)
    (cron_dir / "jobs.json").write_text(
        json.dumps(
            {
                "jobs": [
                    {"id": "decl0", "name": "custom-ops-sentinel", "prompt": "check", "tier": 0},
                    {"id": "decl2", "name": "evelina-bulk-backfill", "prompt": "backfill", "spend_tier": "tier2"},
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(rsb.Path, "home", staticmethod(lambda: fake_home))
    rsb._HC_JOBS_CACHE = (0.0, frozenset())
    assert rsb.is_tier0_critical_cron("custom-ops-sentinel") is True
    assert rsb.is_tier0_critical_cron("plane-triage-daily") is True
    assert rsb.is_tier0_critical_cron("italerts-triage-guard") is True


def test_tier0_critical_cache_reset_ceiling_and_flash_keepalive_pool_rotation(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from agent.turn_usage import maybe_rotate_vertex_flash_keepalive_pool

    db_file = tmp_path / "ai-spend-realtime.db"
    status_file = tmp_path / "ai-cost-realtime-status.json"
    monkeypatch.setenv("HERMES_AI_SPEND_DB_PATH", str(db_file))
    monkeypatch.setenv("HERMES_AI_SPEND_STATUS_PATH", str(status_file))

    # Prime 2 uncached Flash calls (>= 45k) so each subsequent 0-cache call registers cache_reset=1
    for seed_idx in range(2):
        rsb.record_realtime_llm_call(
            session_id="cron_tier0_loop",
            source="cron",
            job_name="newintra-chat-responder",
            provider="vertex",
            model="google/gemini-3.8-flash",
            prompt_tokens=300_000,
            uncached_input_tokens=300_000,
            cache_read_tokens=0,
            output_tokens=400,
            request_id=f"rid_t0_seed_{seed_idx}",
        )

    # Tier-0 tolerates up to 7 cache resets (normal 4-7 turn responder runs),
    # but trips at >= 8 cache resets once spend reaches TIER0_CRITICAL_CACHE_RESET_MIN_EUR (€1.50).
    for idx in range(7):
        r_call = rsb.record_realtime_llm_call(
            session_id="cron_tier0_loop",
            source="cron",
            job_name="newintra-chat-responder",
            provider="vertex",
            model="google/gemini-3.8-flash",
            prompt_tokens=600_000,
            uncached_input_tokens=600_000,
            cache_read_tokens=0,
            output_tokens=400,
            request_id=f"rid_t0_{idx + 1}",
        )
        assert r_call["cache_reset"] == 1
    ev_7 = rsb.evaluate_realtime_spend_breaker(
        session_id="cron_tier0_loop",
        source="cron",
        job_name="newintra-chat-responder",
        model="google/gemini-3.8-flash",
        provider="vertex",
    )
    assert ev_7["allowed"] is True

    rsb.record_realtime_llm_call(
        session_id="cron_tier0_loop",
        source="cron",
        job_name="newintra-chat-responder",
        provider="vertex",
        model="google/gemini-3.8-flash",
        prompt_tokens=600_000,
        uncached_input_tokens=600_000,
        cache_read_tokens=0,
        output_tokens=400,
        request_id="rid_t0_8",
    )
    ev_8 = rsb.evaluate_realtime_spend_breaker(
        session_id="cron_tier0_loop",
        source="cron",
        job_name="newintra-chat-responder",
        model="google/gemini-3.8-flash",
        provider="vertex",
    )
    assert ev_8["allowed"] is False
    assert "tier1_cache_reset_storm" in ev_8["reason"]

    # Vertex locations/global Flash keep-alive pool rotation on Turn-2+ 0-cache response
    closed_calls: list[int] = []

    class _FakePool:
        def close(self) -> None:
            closed_calls.append(1)

    dummy_agent = SimpleNamespace(
        session_api_calls=2,
        model="google/gemini-3.8-flash",
        provider="vertex",
        base_url="https://aiplatform.googleapis.com/v1beta1/projects/uop-atlas/locations/global/endpoints/openapi",
        client=SimpleNamespace(_client=SimpleNamespace(_transport=SimpleNamespace(_pool=_FakePool()))),
    )
    # Cache hit > 0 -> never rotates
    assert (
        maybe_rotate_vertex_flash_keepalive_pool(
            dummy_agent, prompt_tokens=48_000, cache_read_tokens=40_000
        )
        is False
    )
    assert len(closed_calls) == 0
    # Compaction turn -> never rotates
    assert (
        maybe_rotate_vertex_flash_keepalive_pool(
            dummy_agent,
            prompt_tokens=48_000,
            cache_read_tokens=0,
            completed_compaction_pending=True,
        )
        is False
    )
    # Turn 2 with 0 cache on global Flash -> rotates pool
    assert (
        maybe_rotate_vertex_flash_keepalive_pool(
            dummy_agent, prompt_tokens=48_000, cache_read_tokens=0
        )
        is True
    )
    assert len(closed_calls) == 1
    # Immediate next call (#3) is debounced (requires >= 2 calls spacing)
    dummy_agent.session_api_calls = 3
    assert (
        maybe_rotate_vertex_flash_keepalive_pool(
            dummy_agent, prompt_tokens=48_000, cache_read_tokens=0
        )
        is False
    )
    # Call #4 rotates again if still 0 cache
    dummy_agent.session_api_calls = 4
    assert (
        maybe_rotate_vertex_flash_keepalive_pool(
            dummy_agent, prompt_tokens=48_000, cache_read_tokens=0
        )
        is True
    )
    assert len(closed_calls) == 2

    # Streaming turns keep the active socket in _request_client_cache["client"] (shared=False)
    req_closed: list[str] = []
    streaming_agent = SimpleNamespace(
        session_api_calls=2,
        model="google/gemini-3.8-flash",
        provider="vertex",
        base_url="https://aiplatform.googleapis.com/v1beta1/projects/uop-atlas/locations/global/endpoints/openapi",
        client=None,
        _request_client_cache={
            "client": SimpleNamespace(_client=SimpleNamespace(_transport=SimpleNamespace(_pool=_FakePool())))
        },
        _close_cached_request_openai_client=lambda *, reason: req_closed.append(reason),
    )
    assert (
        maybe_rotate_vertex_flash_keepalive_pool(
            streaming_agent, prompt_tokens=48_000, cache_read_tokens=0
        )
        is True
    )
    assert len(closed_calls) == 3
    assert req_closed == ["vertex_flash_0cache_rotate"]


def test_budget_cap_daily_tier2_tier3_override_lifts_builder_owner_crons(tmp_path, monkeypatch):
    import datetime
    import json
    import time

    db_file = tmp_path / "ai-spend-realtime.db"
    status_file = tmp_path / "ai-cost-realtime-status.json"
    cap_file = tmp_path / "ai-budget-cap.json"
    monkeypatch.setenv("HERMES_AI_SPEND_DB_PATH", str(db_file))
    monkeypatch.setenv("HERMES_AI_SPEND_STATUS_PATH", str(status_file))
    monkeypatch.setenv("HERMES_AI_BUDGET_CAP_PATH", str(cap_file))

    now = datetime.datetime(2026, 11, 25, 12, 0, tzinfo=rsb._STOCKHOLM_TZ).timestamp()
    # Record €205 of non-Tier-0 cron spend earlier today, then evaluate 2 hours later so 15m/1h session window is 0
    rsb.record_realtime_llm_call(
        session_id="cron_earlier_today",
        source="cron",
        job_name="newintra-builder-owner",
        provider="vertex",
        model="google/gemini-4-argon",
        prompt_tokens=60_000_000,
        uncached_input_tokens=60_000_000,
        cache_read_tokens=0,
        output_tokens=15_000_000,
        request_id="rid_day_205",
        ts=now,
    )
    eval_now = now + 7200.0
    summary_blocked = rsb.get_realtime_spend_summary(now=eval_now)
    assert summary_blocked["net_eur_today_non_interactive"] >= 195.0
    assert summary_blocked["breaker_state"] == "TIER3_DAILY_HARD_CAP"

    v_blocked = rsb.evaluate_realtime_spend_breaker(
        session_id="cron_newintra-builder-owner",
        source="cron",
        job_name="newintra-builder-owner",
        model="google/gemini-4-argon",
        provider="vertex",
        now=eval_now,
    )
    assert v_blocked["allowed"] is False
    assert "tier3_daily_hard_cap" in v_blocked["reason"]

    # Write ai-budget-cap.json lifting daily soft/hard caps to €350/€450
    cap_file.write_text(
        json.dumps(
            {
                "active": True,
                "ts": eval_now,
                "expires_at": eval_now + 86400.0,
                "tier2_daily_soft_cap_eur": 350.0,
                "tier3_daily_hard_cap_eur": 450.0,
                "tier2_estate_15m_burst_eur": 18.0,
                "operator": "emir-go",
            }
        ),
        encoding="utf-8",
    )
    summary_lifted = rsb.get_realtime_spend_summary(now=eval_now)
    assert summary_lifted["breaker_state"] == "ARMED_OK"

    v_allowed = rsb.evaluate_realtime_spend_breaker(
        session_id="cron_newintra-builder-owner",
        source="cron",
        job_name="newintra-builder-owner",
        model="google/gemini-4-argon",
        provider="vertex",
        now=eval_now,
    )
    assert v_allowed["allowed"] is True
    assert v_allowed["reason"] == "ok"


def test_cron_tier3_decoupled_from_tier0_pool_and_respects_350_emergency_ceiling(tmp_path, monkeypatch):
    """Tier-0 critical cron spend must not starve non-Tier-0 builder-owners at €195,
    while whole-cron-fleet non-interactive spend is still hard-capped at €350/day."""
    import datetime

    db_file = tmp_path / "ai-spend-realtime.db"
    status_file = tmp_path / "ai-cost-realtime-status.json"
    cap_file = tmp_path / "ai-budget-cap.json"
    monkeypatch.setenv("HERMES_AI_SPEND_DB_PATH", str(db_file))
    monkeypatch.setenv("HERMES_AI_SPEND_STATUS_PATH", str(status_file))
    monkeypatch.setenv("HERMES_AI_BUDGET_CAP_PATH", str(cap_file))

    now = datetime.datetime(2026, 11, 25, 12, 0, tzinfo=rsb._STOCKHOLM_TZ).timestamp()
    # €150+ Tier-0 critical cron burn + €90 non-Tier-0 builder-owner burn -> total >= €240 (>= €195)
    rsb.record_realtime_llm_call(
        session_id="cron_t0_burn",
        source="cron",
        job_name="chat247-owner",
        provider="vertex",
        model="google/gemini-4-argon",
        prompt_tokens=45_000_000,
        uncached_input_tokens=45_000_000,
        cache_read_tokens=0,
        output_tokens=10_000_000,
        request_id="rid_t0_150",
        ts=now,
    )
    rsb.record_realtime_llm_call(
        session_id="cron_nt0_burn",
        source="cron",
        job_name="newintra-builder-owner",
        provider="vertex",
        model="google/gemini-4-argon",
        prompt_tokens=25_000_000,
        uncached_input_tokens=25_000_000,
        cache_read_tokens=0,
        output_tokens=5_000_000,
        request_id="rid_nt0_80",
        ts=now,
    )
    eval_now = now + 7200.0
    v_builder = rsb.evaluate_realtime_spend_breaker(
        session_id="cron_lager-builder-owner",
        source="cron",
        job_name="lager-builder-owner",
        model="google/gemini-4-argon",
        provider="vertex",
        now=eval_now,
    )
    assert v_builder["allowed"] is True, v_builder

    # background_review is still blocked at €195 on total non-interactive spend
    v_bg = rsb.evaluate_realtime_spend_breaker(
        session_id="bg_review_post_t0",
        source="background_review",
        model="google/gemini-4-argon",
        provider="vertex",
        now=eval_now,
    )
    assert v_bg["allowed"] is False, v_bg
    assert "tier3_daily_hard_cap" in v_bg["reason"]

    # Push total non-interactive spend past €350 emergency ceiling -> cron builder-owner blocked
    rsb.record_realtime_llm_call(
        session_id="cron_t0_spike",
        source="cron",
        job_name="chat247-owner",
        provider="vertex",
        model="google/gemini-4-argon",
        prompt_tokens=45_000_000,
        uncached_input_tokens=45_000_000,
        cache_read_tokens=0,
        output_tokens=10_000_000,
        request_id="rid_t0_spike_150",
        ts=now,
    )
    v_emergency = rsb.evaluate_realtime_spend_breaker(
        session_id="cron_lager-builder-owner",
        source="cron",
        job_name="lager-builder-owner",
        model="google/gemini-4-argon",
        provider="vertex",
        now=eval_now,
    )
    assert v_emergency["allowed"] is False, v_emergency
    assert "tier3_cron_emergency_daily_cap" in v_emergency["reason"]


def test_desktop_turn_usage_records_ledger_and_non_tier0_0cache_breaker_at_060_eur(tmp_path, monkeypatch):
    import ast
    from pathlib import Path
    from types import SimpleNamespace
    import agent.turn_usage as tu

    db_file = tmp_path / "ai-spend-realtime.db"
    status_file = tmp_path / "ai-cost-realtime-status.json"
    monkeypatch.setenv("HERMES_AI_SPEND_DB_PATH", str(db_file))
    monkeypatch.setenv("HERMES_AI_SPEND_STATUS_PATH", str(status_file))

    # 1) Static AST guard: _agent_session_source must never appear in agent/turn_usage.py
    tu_src = Path(tu.__file__).read_text(encoding="utf-8")
    tree = ast.parse(tu_src)
    bad_names = [
        node.id for node in ast.walk(tree)
        if isinstance(node, ast.Name) and node.id == "_agent_session_source"
    ]
    assert bad_names == []

    # 2) Live Desktop agent source resolution & breaker evaluation
    dummy_desktop = SimpleNamespace(
        session_id="20261119_183402_b50798",
        platform="desktop",
        _is_subagent=False,
        _delegate_depth=0,
        cron_job_name=None,
        _write_origin=None,
        _memory_write_origin=None,
        _turn_origin=None,
    )
    assert tu.agent_session_source(dummy_desktop) == "desktop"

    # 3) Non-Tier-0 cron cache-reset storm trips at >= 4 resets & >= €0.60 (not €2.50)
    for seed_idx in range(2):
        rsb.record_realtime_llm_call(
            session_id="cron_nont0_flash",
            source="cron",
            job_name="atlas-watchdog",
            provider="vertex",
            model="google/gemini-3.8-flash",
            prompt_tokens=60_000,
            uncached_input_tokens=60_000,
            cache_read_tokens=0,
            output_tokens=200,
            request_id=f"rid_nont0_seed_{seed_idx}",
        )
    # 4 resets with ~€0.35 total (< €0.60) -> still allowed (positive polarity)
    for idx in range(4):
        r_c = rsb.record_realtime_llm_call(
            session_id="cron_nont0_flash",
            source="cron",
            job_name="atlas-watchdog",
            provider="vertex",
            model="google/gemini-3.8-flash",
            prompt_tokens=60_000,
            uncached_input_tokens=60_000,
            cache_read_tokens=0,
            output_tokens=200,
            request_id=f"rid_nont0_low_{idx}",
        )
        assert r_c["cache_reset"] == 1
    ev_below = rsb.evaluate_realtime_spend_breaker(
        session_id="cron_nont0_flash",
        source="cron",
        job_name="atlas-watchdog",
        model="google/gemini-3.8-flash",
        provider="vertex",
    )
    assert ev_below["allowed"] is True

    # Cross €0.60 threshold with >= 4 resets -> blocked by tier1_cache_reset_storm (negative polarity)
    for idx in range(8):
        rsb.record_realtime_llm_call(
            session_id="cron_nont0_flash",
            source="cron",
            job_name="atlas-watchdog",
            provider="vertex",
            model="google/gemini-3.8-flash",
            prompt_tokens=80_000,
            uncached_input_tokens=80_000,
            cache_read_tokens=0,
            output_tokens=200,
            request_id=f"rid_nont0_high_{idx}",
        )
    ev_above = rsb.evaluate_realtime_spend_breaker(
        session_id="cron_nont0_flash",
        source="cron",
        job_name="atlas-watchdog",
        model="google/gemini-3.8-flash",
        provider="vertex",
    )
    assert ev_above["allowed"] is False
    assert "tier1_cache_reset_storm" in ev_above["reason"]
    assert ev_above["session_net_eur_15m"] < 1.20


def test_cron_job_name_aggregates_across_fresh_local_session_ids_and_caps_budget_override_ttl(tmp_path, monkeypatch):
    import datetime
    import json
    import time
    from types import SimpleNamespace
    import agent.aux_accounting as aux_acc

    db_file = tmp_path / "ai-spend-realtime.db"
    status_file = tmp_path / "ai-cost-realtime-status.json"
    cap_file = tmp_path / "ai-budget-cap.json"
    monkeypatch.setenv("HERMES_AI_SPEND_DB_PATH", str(db_file))
    monkeypatch.setenv("HERMES_AI_SPEND_STATUS_PATH", str(status_file))
    monkeypatch.setenv("HERMES_AI_BUDGET_CAP_PATH", str(cap_file))

    now = datetime.datetime(2026, 11, 25, 12, 0, tzinfo=rsb._STOCKHOLM_TZ).timestamp()
    monkeypatch.setattr(rsb.time, "time", lambda: now)

    # 1) Multi-day budget cap override (>24h from ts) is bounded to 24h max TTL
    cap_file.write_text(
        json.dumps(
            {
                "active": True,
                "ts": now - 90_000.0,
                "expires_at": now + 800_000.0,
                "tier2_daily_soft_cap_eur": 650.0,
                "tier3_daily_hard_cap_eur": 850.0,
            }
        ),
        encoding="utf-8",
    )
    assert rsb.get_active_budget_cap(now=now) is None

    # 2) Three separate local-<uuid> cron runs of the same job_name in 15m (~€1.45 each = €4.35 total)
    #    must aggregate by job_name and trip Tier 1A (€4.00/15m) on the 4th run
    for i in range(3):
        rsb.record_realtime_llm_call(
            session_id=f"local-cron-run-{i}",
            source="cron",
            job_name="newintra-builder-owner",
            provider="vertex",
            model="google/gemini-4-argon",
            prompt_tokens=850_000,
            uncached_input_tokens=850_000,
            cache_read_tokens=0,
            output_tokens=1_000,
            request_id=f"rid_cron_fam_{i}",
        )
    ev_cron_trip = rsb.evaluate_realtime_spend_breaker(
        session_id="local-cron-run-3",
        source="cron",
        job_name="newintra-builder-owner",
        model="google/gemini-4-argon",
        provider="vertex",
        now=now + 1.0,
    )
    assert ev_cron_trip["allowed"] is False
    assert "tier1_session_15m_cap" in ev_cron_trip["reason"]
    assert ev_cron_trip["session_net_eur_15m"] >= 4.00

    # Negative control: a different cron job_name with 0 spend is NOT affected by newintra-builder-owner's Tier 1A trip
    ev_other_cron = rsb.evaluate_realtime_spend_breaker(
        session_id="local-other-cron-1",
        source="cron",
        job_name="other-clean-cron",
        model="google/gemini-3.8-flash",
        provider="vertex",
        now=now + 1.0,
    )
    assert ev_other_cron["allowed"] is True

    # 3) aux:compression via record_aux_usage records into llm_call_ledger even when store is not None,
    #    and does NOT trigger a false cache_reset=1 on the parent Argon session
    fake_db = SimpleNamespace(record_auxiliary_usage=lambda *a, **k: None)
    fake_store = SimpleNamespace(usage=SimpleNamespace(record_auxiliary_usage=lambda *a, **k: None))
    tok = aux_acc._accounting.set((fake_db, fake_store, "sess-argon-parent"))
    try:
        rsb.record_realtime_llm_call(
            session_id="sess-argon-parent",
            source="desktop",
            provider="vertex",
            model="google/gemini-4-argon",
            prompt_tokens=120_000,
            uncached_input_tokens=10_000,
            cache_read_tokens=110_000,
            output_tokens=500,
            request_id="rid_argon_before_comp",
        )
        comp_resp = SimpleNamespace(
            id="rid_aux_comp_1",
            model="google/gemini-3.8-flash",
            usage=SimpleNamespace(
                prompt_tokens=60_000,
                completion_tokens=1_200,
                total_tokens=61_200,
                prompt_tokens_details=SimpleNamespace(cached_tokens=0),
                completion_tokens_details=SimpleNamespace(reasoning_tokens=0),
            ),
        )
        aux_acc.record_aux_usage(comp_resp, "compression", provider="vertex")
        r_after = rsb.record_realtime_llm_call(
            session_id="sess-argon-parent",
            source="desktop",
            provider="vertex",
            model="google/gemini-4-argon",
            prompt_tokens=125_000,
            uncached_input_tokens=5_000,
            cache_read_tokens=120_000,
            output_tokens=400,
            request_id="rid_argon_after_comp",
        )
        assert r_after["cache_reset"] == 0
    finally:
        aux_acc.reset_accounting_context(tok)

    con = rsb._connect()
    try:
        aux_row = con.execute(
            "SELECT source, job_name, model, prompt_tokens, cache_reset, net_eur FROM llm_call_ledger WHERE request_id = 'rid_aux_comp_1'"
        ).fetchone()
    finally:
        con.close()
    assert aux_row is not None
    assert aux_row[0] == "aux:compression"
    assert aux_row[1] == "compression"
    assert aux_row[4] == 0
    assert float(aux_row[5]) > 0.0


def test_desktop_background_review_does_not_starve_cron_tier2_daily_soft_cap(tmp_path, monkeypatch):
    import datetime
    import time

    db_file = tmp_path / "ai-spend-realtime.db"
    status_file = tmp_path / "ai-cost-realtime-status.json"
    cap_file = tmp_path / "ai-budget-cap.json"
    monkeypatch.setenv("HERMES_AI_SPEND_DB_PATH", str(db_file))
    monkeypatch.setenv("HERMES_AI_SPEND_STATUS_PATH", str(status_file))
    monkeypatch.setenv("HERMES_AI_BUDGET_CAP_PATH", str(cap_file))

    # Pin pre-Dec-1 midday CET so Argon promo fixtures match documented €105/€50 and now + 7200s stays on same CET day
    now = datetime.datetime(2026, 11, 25, 12, 0, tzinfo=rsb._STOCKHOLM_TZ).timestamp()
    # 1) Cron spend earlier today is ~€105 (< €150 TIER2_DAILY_SOFT_CAP_EUR)
    rsb.record_realtime_llm_call(
        session_id="local-87eb84d3cd09784835b92c88a9eb541fc13ce6fed0016072046e4fe4c4058b0e",
        source="cron",
        job_name="newintra-builder-owner",
        provider="vertex",
        model="google/gemini-4-argon",
        prompt_tokens=30_000_000,
        uncached_input_tokens=30_000_000,
        cache_read_tokens=0,
        output_tokens=8_000_000,
        request_id="rid_cron_105",
        ts=now,
    )
    # 2) Interactive Desktop background_review spend today is ~€50 (making cron + desktop bg_review > €150)
    rsb.record_realtime_llm_call(
        session_id="20261123_152435_14c822",
        source="background_review",
        job_name="",
        provider="vertex",
        model="google/gemini-4-argon",
        prompt_tokens=15_000_000,
        uncached_input_tokens=15_000_000,
        cache_read_tokens=0,
        output_tokens=4_000_000,
        request_id="rid_desk_bg_50",
        ts=now,
    )
    eval_now = now + 7200.0
    summary = rsb.get_realtime_spend_summary(now=eval_now)
    assert summary["breaker_state"] == "ARMED_OK"

    v_cron = rsb.evaluate_realtime_spend_breaker(
        session_id="local-87eb84d3-next",
        source="cron",
        job_name="newintra-builder-owner",
        model="google/gemini-4-argon",
        provider="vertex",
        now=eval_now,
    )
    assert v_cron["allowed"] is True
    assert v_cron["reason"] == "ok"

    # Negative polarity: background_review itself still sees combined cron + background_review (> €150) and is throttled
    v_bg = rsb.evaluate_realtime_spend_breaker(
        session_id="20261123_152435_14c822",
        source="background_review",
        model="google/gemini-4-argon",
        provider="vertex",
        now=eval_now,
    )
    assert v_bg["allowed"] is False
    assert "tier2_daily_soft_cap" in v_bg["reason"]


def test_tier0_critical_cron_spend_does_not_starve_tier2_builder_owner_crons(tmp_path, monkeypatch):
    """Tier-0 critical cron spend (e.g. chat247-owner €85) + non-Tier-0 cron spend (€75)
    keeps Tier-2 non-Tier-0 pool at €75 (< €150 soft cap) and total non-interactive at €160
    (< €195 Tier-3 hard cap), so newintra-builder-owner is allowed; once non-Tier-0 cron
    spend reaches >= €150, tier2_daily_soft_cap trips."""
    import datetime
    import time

    db_file = tmp_path / "ai-spend-realtime.db"
    status_file = tmp_path / "ai-cost-realtime-status.json"
    cap_file = tmp_path / "ai-budget-cap.json"
    monkeypatch.setenv("HERMES_AI_SPEND_DB_PATH", str(db_file))
    monkeypatch.setenv("HERMES_AI_SPEND_STATUS_PATH", str(status_file))
    monkeypatch.setenv("HERMES_AI_BUDGET_CAP_PATH", str(cap_file))

    now = datetime.datetime(2026, 11, 25, 12, 0, tzinfo=rsb._STOCKHOLM_TZ).timestamp()
    # Record ~€32.33 on Tier-0 critical cron chat247-owner
    rsb.record_realtime_llm_call(
        session_id="local-tier0-chat247",
        source="cron",
        job_name="chat247-owner",
        provider="vertex",
        model="google/gemini-4-argon",
        prompt_tokens=8_000_000,
        uncached_input_tokens=8_000_000,
        cache_read_tokens=0,
        output_tokens=2_000_000,
        request_id="rid_tier0_32",
        ts=now,
    )
    # Record ~€134.72 on non-Tier-0 newintra-builder-owner (total non-interactive ~€167.05: >= €150 soft cap, < €195 hard cap)
    rsb.record_realtime_llm_call(
        session_id="local-tier2-newintra",
        source="cron",
        job_name="newintra-builder-owner",
        provider="vertex",
        model="google/gemini-4-argon",
        prompt_tokens=35_000_000,
        uncached_input_tokens=35_000_000,
        cache_read_tokens=0,
        output_tokens=8_000_000,
        request_id="rid_tier2_135",
        ts=now,
    )
    eval_now = now + 3700.0
    summary = rsb.get_realtime_spend_summary(now=eval_now)
    assert summary["breaker_state"] == "ARMED_OK"
    assert summary["net_eur_today_non_interactive"] >= 150.0
    assert summary["net_eur_today_tier2_pool"] < 150.0

    v_ok = rsb.evaluate_realtime_spend_breaker(
        session_id="local-tier2-newintra-next",
        source="cron",
        job_name="newintra-builder-owner",
        model="google/gemini-4-argon",
        provider="vertex",
        now=eval_now,
    )
    assert v_ok["allowed"] is True
    assert v_ok["reason"] == "ok"

    # Negative polarity: non-Tier-0 cron spend crosses €150 soft cap (~€153.31) while total (~€185.64) stays < €195 hard cap
    rsb.record_realtime_llm_call(
        session_id="local-tier2-lager",
        source="cron",
        job_name="lager-builder-owner",
        provider="vertex",
        model="google/gemini-4-argon",
        prompt_tokens=5_000_000,
        uncached_input_tokens=5_000_000,
        cache_read_tokens=0,
        output_tokens=1_000_000,
        request_id="rid_tier2_19_more",
        ts=now,
    )
    summary_tripped = rsb.get_realtime_spend_summary(now=eval_now)
    assert summary_tripped["breaker_state"] == "TIER2_DAILY_SOFT_CAP"
    assert summary_tripped["net_eur_today_tier2_pool"] >= 150.0

    v_blocked = rsb.evaluate_realtime_spend_breaker(
        session_id="local-tier2-newintra-next2",
        source="cron",
        job_name="lager-builder-owner",
        model="google/gemini-4-argon",
        provider="vertex",
        now=eval_now,
    )
    assert v_blocked["allowed"] is False
    assert "tier2_daily_soft_cap" in v_blocked["reason"]


def test_persisted_deep_compaction_lineage_catches_split_desktop_runaway(tmp_path, monkeypatch):
    """Persisted parent-child lineage in SQLite resolves deep (>16 hops) desktop
    compaction chains across process restarts and catches 90+ call / €10+ split
    compaction runaways even when consecutive_calls_since_user resets per segment."""
    db_file = tmp_path / "ai-spend-realtime.db"
    status_file = tmp_path / "ai-cost-realtime-status.json"
    monkeypatch.setenv("HERMES_AI_SPEND_DB_PATH", str(db_file))
    monkeypatch.setenv("HERMES_AI_SPEND_STATUS_PATH", str(status_file))
    now = 1_763_650_000.0
    # Build a 20-segment desktop compaction chain (exceeding old max_depth=16):
    # 5 calls per segment * 20 segments = 100 calls in 15m, ~€0.12/call = €12.00 total.
    for seg_idx in range(20):
        sid = f"desk_chain_{seg_idx}"
        if seg_idx > 0:
            rsb.record_session_parent(sid, f"desk_chain_{seg_idx - 1}", now=now - 600 + seg_idx * 20)
        for call_idx in range(5):
            rsb.record_realtime_llm_call(
                session_id=sid,
                source="desktop",
                provider="vertex",
                model="google/gemini-4-argon",
                prompt_tokens=160_000,
                uncached_input_tokens=40_000,
                cache_read_tokens=120_000,
                output_tokens=4_000,
                request_id=f"req_chain_{seg_idx}_{call_idx}",
                ts=now - 600 + seg_idx * 20 + call_idx,
            )

    # Clear in-memory map to simulate a fresh process / synthetic turn restart on desk_chain_19
    rsb._SESSION_PARENT_MAP.clear()
    resolved = rsb._resolve_lineage_session_ids("desk_chain_19")
    assert len(resolved) == 20
    assert resolved[0] == "desk_chain_19"
    assert resolved[-1] == "desk_chain_0"

    # Immediate human message entry (consecutive_calls_since_user=1) is NEVER blocked
    v_human = rsb.evaluate_realtime_spend_breaker(
        session_id="desk_chain_19",
        source="desktop",
        model="google/gemini-4-argon",
        provider="vertex",
        making_productive_progress=True,
        consecutive_calls_since_user=1,
        now=now,
    )
    assert v_human["allowed"] is True

    # Autonomous continuation turn past grace window (consecutive_calls_since_user=12,
    # while lineage has 100 calls and >€10 in 15m) trips tier1_runaway_autonomous_turn
    v_runaway = rsb.evaluate_realtime_spend_breaker(
        session_id="desk_chain_19",
        source="desktop",
        model="google/gemini-4-argon",
        provider="vertex",
        making_productive_progress=True,
        consecutive_calls_since_user=12,
        now=now,
    )
    assert v_runaway["allowed"] is False
    assert "tier1_runaway_autonomous_turn" in v_runaway["reason"]


def test_flash_lite_rates_and_jan12_gemini4_write_surcharge():
    pre_jan12 = rsb.GEMINI4_WRITE_SURCHARGE_EPOCH_UTC - 60.0
    post_jan12 = rsb.GEMINI4_WRITE_SURCHARGE_EPOCH_UTC + 60.0

    # Neon & Hydrogen uncached input write steps up 1.25x on Jan 12, 2027 (cache read & out unchanged)
    neon_pre = rsb.resolve_vertex_rates("google/gemini-4-neon", ts=pre_jan12)
    neon_post = rsb.resolve_vertex_rates("google/gemini-4-neon", ts=post_jan12)
    assert neon_pre == (
        rsb.VERTEX_NEON_UNCACHED_IN_EUR_PER_M,
        rsb.VERTEX_NEON_CACHED_IN_EUR_PER_M,
        rsb.VERTEX_NEON_OUT_EUR_PER_M,
    )
    assert neon_post == (
        rsb.VERTEX_NEON_UNCACHED_IN_JAN12_EUR_PER_M,
        rsb.VERTEX_NEON_CACHED_IN_EUR_PER_M,
        rsb.VERTEX_NEON_OUT_EUR_PER_M,
    )
    assert abs((neon_post[0] / neon_pre[0]) - 1.25) < 1e-6

    hyd_pre = rsb.resolve_vertex_rates("google/gemini-4-hydrogen", ts=pre_jan12)
    hyd_post = rsb.resolve_vertex_rates("google/gemini-4-hydrogen", ts=post_jan12)
    assert abs((hyd_post[0] / hyd_pre[0]) - 1.25) < 1e-6
    assert hyd_pre[1:] == hyd_post[1:]

    # gemini-3.5-flash-lite must NOT fall through to post-Jan-1 Flash ($1.50/$0.15/$7.50)
    fl_post_jan1 = rsb.resolve_vertex_rates("google/gemini-3.5-flash-lite", ts=post_jan12)
    assert fl_post_jan1 == (
        rsb.VERTEX_FLASH_LITE_UNCACHED_IN_EUR_PER_M,
        rsb.VERTEX_FLASH_LITE_CACHED_IN_EUR_PER_M,
        rsb.VERTEX_FLASH_LITE_OUT_EUR_PER_M,
    )
    eur_std = rsb.compute_call_net_eur(
        provider="vertex",
        model="google/gemini-3.5-flash-lite",
        prompt_tokens=1_000_000,
        uncached_input_tokens=1_000_000,
        cache_read_tokens=0,
        output_tokens=0,
        ts=post_jan12,
    )
    eur_flex = rsb.compute_call_net_eur(
        provider="vertex",
        model="google/gemini-3.5-flash-lite",
        prompt_tokens=1_000_000,
        uncached_input_tokens=1_000_000,
        cache_read_tokens=0,
        output_tokens=0,
        service_tier="flex",
        ts=post_jan12,
    )
    assert abs(eur_std - rsb.VERTEX_FLASH_LITE_UNCACHED_IN_EUR_PER_M) < 1e-5
    assert abs(eur_flex - (rsb.VERTEX_FLASH_LITE_UNCACHED_IN_EUR_PER_M * 0.5)) < 1e-5


def test_interactive_subagent_parallel_errors_decoupled_from_tier3_and_stall_hardened(tmp_path, monkeypatch):
    from agent.tool_guardrails import ToolCallGuardrailConfig, ToolCallGuardrailController

    db_file = tmp_path / "ai-spend-realtime.db"
    status_file = tmp_path / "ai-cost-realtime-status.json"
    monkeypatch.setenv("HERMES_AI_SPEND_DB_PATH", str(db_file))
    monkeypatch.setenv("HERMES_AI_SPEND_STATUS_PATH", str(status_file))

    # Push estate spend far above €195/day via normal Desktop traffic
    rsb.record_realtime_llm_call(
        session_id="desk_heavy_parent",
        source="desktop",
        provider="vertex",
        model="google/gemini-4-neon",
        prompt_tokens=100_000_000,
        uncached_input_tokens=100_000_000,
        cache_read_tokens=0,
        output_tokens=100_000,
        request_id="rid_heavy_desktop_tier3",
    )

    # 1) Subagent config enables selective hard stops without enabling generic same-tool halts
    cfg = ToolCallGuardrailConfig.from_mapping({}, platform="subagent")
    assert cfg.hard_stop_enabled is False
    assert cfg.selective_hard_stop_enabled is True
    ctrl = ToolCallGuardrailController(cfg)

    # 2) Single parallel turn with 2 distinct failing diagnostic probes (the 2026-12-01 roq pattern)
    #    MUST NOT flip spend-breaker progress to False or trip tier3_daily_hard_cap.
    ctrl.after_call("terminal", {"command": "roq -c 'SELECT orgId FROM tender_type'"}, '{"exit_code": 1, "output": "ROQ_SQLGLOT_BLOCKED"}')
    ctrl.after_call("terminal", {"command": "roq -c 'SELECT bad_col FROM tender_type'"}, '{"exit_code": 1, "output": "column does not exist"}')
    ctrl.finish_tool_round()
    assert ctrl.is_making_spend_breaker_progress() is True

    v_ok = rsb.evaluate_realtime_spend_breaker(
        session_id="sub_par_probe_1",
        source="subagent",
        parent_session_id="desk_heavy_parent",
        parent_source="desktop",
        making_productive_progress=ctrl.is_making_spend_breaker_progress(),
        consecutive_calls_since_user=6,
    )
    assert v_ok["allowed"] is True
    assert v_ok["reason"] == "interactive_subagent_allowed"

    # 3) 4 consecutive completely-failed turns MUST trip stall progress -> tier1_interactive_subagent_stall_cap
    #    (never tier3_daily_hard_cap) and quarantine the child for 1800s.
    for turn in range(2, 5):
        ctrl.after_call("terminal", {"command": f"roq -c 'SELECT bad_{turn}'"}, '{"exit_code": 1, "output": "syntax error"}')
        ctrl.finish_tool_round()
    assert ctrl.is_making_spend_breaker_progress() is False

    v_stalled = rsb.evaluate_realtime_spend_breaker(
        session_id="sub_par_probe_1",
        source="subagent",
        parent_session_id="desk_heavy_parent",
        parent_source="desktop",
        making_productive_progress=False,
        consecutive_calls_since_user=10,
    )
    assert v_stalled["allowed"] is False
    assert v_stalled["reason"].startswith("tier1_interactive_subagent_stall_cap")
    assert "tier3_daily_hard_cap" not in v_stalled["reason"]

    # Immediate re-check is blocked by quarantine even if progress flips back
    v_q = rsb.evaluate_realtime_spend_breaker(
        session_id="sub_par_probe_1",
        source="subagent",
        parent_session_id="desk_heavy_parent",
        parent_source="desktop",
        making_productive_progress=True,
        consecutive_calls_since_user=11,
    )
    assert v_q["allowed"] is False
    assert v_q["reason"].startswith("quarantined:tier1_interactive_subagent_stall_cap")

    # 4) Mixed-batch bypass: repeating a cheap unchanged read_file alongside a failing tool across
    #    4 turns without new-info/mutation progress MUST still flip spend-breaker progress to False.
    ctrl_mix = ToolCallGuardrailController(cfg)
    ctrl_mix.after_call("read_file", {"path": "/repo/x.py"}, '{"content": "same"}', failed=False)
    ctrl_mix.finish_tool_round()
    for turn in range(4):
        ctrl_mix.after_call("read_file", {"path": "/repo/x.py"}, '{"content": "same"}', failed=False)
        ctrl_mix.after_call("terminal", {"command": f"roq -c 'SELECT mix_{turn}'"}, '{"exit_code": 1, "output": "err"}')
        ctrl_mix.finish_tool_round()
    assert ctrl_mix.is_making_spend_breaker_progress() is False

    # 5) Parent-family stall budget: after 3 distinct stalled children, parent family is quarantined
    for idx in (2, 3):
        v_s = rsb.evaluate_realtime_spend_breaker(
            session_id=f"sub_par_probe_{idx}",
            source="subagent",
            parent_session_id="desk_heavy_parent",
            parent_source="desktop",
            making_productive_progress=False,
            consecutive_calls_since_user=6,
        )
        assert v_s["allowed"] is False
        assert v_s["reason"].startswith("tier1_interactive_subagent_stall_cap")

    v_4th = rsb.evaluate_realtime_spend_breaker(
        session_id="sub_par_probe_4_fresh",
        source="subagent",
        parent_session_id="desk_heavy_parent",
        parent_source="desktop",
        making_productive_progress=True,
        consecutive_calls_since_user=1,
    )
    assert v_4th["allowed"] is False
    assert "tier1_interactive_subagent_family_stall_cap" in v_4th["reason"]

    # 6) Selective hard stops on subagent catch auth-wall loops immediately
    ctrl_auth = ToolCallGuardrailController(cfg)
    dec = None
    for attempt in range(3):
        dec = ctrl_auth.after_call("terminal", {"command": f"bq query {attempt}"}, '{"exit_code": 1, "error": "invalid_grant: rapt_required"}')
    assert dec is not None
    assert dec.action == "halt"
    assert dec.code == "auth_wall_failure_halt"


def test_google_chat_is_interactive_and_surfaces_explicit_breaker_notice(tmp_path, monkeypatch):
    from agent.turn_finalizer import finalize_turn

    db_file = tmp_path / "ai-spend-realtime.db"
    status_file = tmp_path / "ai-cost-realtime-status.json"
    monkeypatch.setenv("HERMES_AI_SPEND_DB_PATH", str(db_file))
    monkeypatch.setenv("HERMES_AI_SPEND_STATUS_PATH", str(status_file))

    # Push non-interactive daily spend above Tier-3 hard cap (€195) via cron calls.
    for i in range(260):
        rsb.record_realtime_llm_call(
            session_id=f"cron_heavy_{i}",
            source="cron",
            provider="vertex",
            model="google/gemini-4-neon",
            prompt_tokens=200_000,
            uncached_input_tokens=200_000,
            cache_read_tokens=0,
            output_tokens=25_000,
            request_id=f"rid_cron_heavy_{i}",
        )
    # Record a google_chat call and confirm it does NOT inflate non-interactive spend.
    summary_before = rsb.get_realtime_spend_summary()
    assert summary_before["net_eur_today_non_interactive"] >= rsb.TIER3_DAILY_HARD_CAP_EUR
    rsb.record_realtime_llm_call(
        session_id="gchat_dm_2quUcaAAAAE",
        source="google_chat",
        provider="vertex",
        model="google/gemini-4-neon",
        prompt_tokens=100_000,
        uncached_input_tokens=100_000,
        cache_read_tokens=0,
        output_tokens=10_000,
        request_id="rid_gchat_1",
    )
    summary_after = rsb.get_realtime_spend_summary()
    assert summary_after["net_eur_today_non_interactive"] == summary_before["net_eur_today_non_interactive"]

    # Interactive google_chat DM MUST be allowed even when Tier-3 non-interactive cap is tripped.
    v_gchat = rsb.evaluate_realtime_spend_breaker(
        session_id="gchat_dm_2quUcaAAAAE",
        source="google_chat",
        model="google/gemini-4-neon",
        provider="vertex",
    )
    assert v_gchat["allowed"] is True, f"google_chat wrongly blocked: {v_gchat}"

    # Non-interactive cron MUST still be blocked by Tier-3 daily hard cap.
    v_cron = rsb.evaluate_realtime_spend_breaker(
        session_id="cron_new_job",
        source="cron",
        job_name="atlas-watchdog",
        model="google/gemini-4-neon",
        provider="vertex",
    )
    assert v_cron["allowed"] is False
    assert "tier3_daily_hard_cap" in v_cron["reason"]

    # Interactive google_chat turn that DOES trip a breaker must return explicit copy (never empty -> "Send it again").
    class _DummyInteractiveAgent:
        platform = "google_chat"
        cron_job_name = None
        session_id = "gchat_dm_2quUcaAAAAE"
        max_iterations = 20
        iteration_budget = type("B", (), {"used": 1, "max_total": 20, "remaining": 19})()
        context_compressor = type("C", (), {"last_prompt_tokens": 1000})()
        _current_streamed_assistant_text = ""
        _preflight_display_shown = False
        _turn_origin = None
        _interrupt_requested = False
        _interrupt_message = None
        _tool_guardrail_halt_decision = None
        _response_was_previewed = False
        _skill_nudge_interval = 0
        _iters_since_skill = 0
        session_input_tokens = 0
        session_output_tokens = 0
        session_cache_read_tokens = 0
        session_cache_write_tokens = 0
        session_reasoning_tokens = 0
        session_prompt_tokens = 0
        session_completion_tokens = 0
        session_total_tokens = 0
        session_estimated_cost_usd = 0.0
        session_cost_status = "ok"
        session_cost_source = "stub"
        model = "google/gemini-4-neon"
        provider = "vertex"
        base_url = "https://aiplatform.googleapis.com"
        quiet_mode = True
        _ephemeral_system_prompt = ""
        _last_usage = {}
        _deferred_title_upgrade = None
        session_db = None

        def _save_trajectory(self, *a, **kw):
            pass

        def _cleanup_task_resources(self, *a, **kw):
            pass

        def _drop_trailing_empty_response_scaffolding(self, *a, **kw):
            pass

        def _persist_session(self, *a, **kw):
            return None

        def _emit_status(self, *a, **kw):
            pass

        def _safe_print(self, *a, **kw):
            pass

        def _file_mutation_verifier_enabled(self):
            return False

        def _turn_completion_explainer_enabled(self):
            return False

        def _drain_pending_steer(self):
            return None

        def clear_interrupt(self):
            pass

        def _sync_external_memory_for_turn(self, **kw):
            pass

    messages = [{"role": "user", "content": "status"}]
    res = finalize_turn(
        _DummyInteractiveAgent(),
        final_response=None,
        api_call_count=1,
        interrupted=False,
        failed=False,
        messages=messages,
        conversation_history=None,
        effective_task_id="t_gchat",
        turn_id="turn_gchat",
        user_message="status",
        original_user_message="status",
        _should_review_memory=False,
        _turn_exit_reason="realtime_spend_breaker:tier3_daily_hard_cap (pool today €200.00 >= €195.00)",
    )
    assert res["final_response"], "interactive spend-breaker exit must not return empty final_response"
    assert res["final_response"] != "[SILENT]"
    assert "spend breaker" in res["final_response"].lower()
    assert "tier3_daily_hard_cap" in res["final_response"]
    assert "send it again" not in res["final_response"].lower()
    assert "€" not in res["final_response"] and "200.00" not in res["final_response"] and "195.00" not in res["final_response"]


def test_single_compacted_stalled_subagent_does_not_trip_family_stall_cap(tmp_path, monkeypatch):
    """RCA 2026-12-16 (H4): one interactive subagent that compacted 7 times (8 rotated segment IDs
    + 1 logical sa-* ID = 9 quarantined_sessions rows) must count as 1 stalled child, never
    quarantining its healthy sibling. Polarity: 3 DISTINCT compacted children stalling MUST still
    trip tier1_interactive_subagent_family_stall_cap."""
    db_file = tmp_path / "ai-spend-realtime.db"
    status_file = tmp_path / "ai-cost-realtime-status.json"
    monkeypatch.setenv("HERMES_AI_SPEND_DB_PATH", str(db_file))
    monkeypatch.setenv("HERMES_AI_SPEND_STATUS_PATH", str(status_file))

    import itertools
    parent_sid = "20261216_143527_c9a3e9"
    # Child 1 (incident replay: sa-1-51f84a1b with 8 compaction segments)
    sa1_segs = [f"20261216_1444{i:02d}_seg{i}" for i in range(8)]
    rsb.record_session_parent(sa1_segs[0], parent_sid, edge_kind="spawn")
    for prev_s, next_s in itertools.pairwise(sa1_segs):
        rsb.record_session_parent(next_s, prev_s, edge_kind="compaction")

    # Child 1 stalls at segment 7 with full lineage including sa-1 handle
    v_sa1 = rsb.evaluate_realtime_spend_breaker(
        session_id=sa1_segs[-1],
        source="subagent",
        parent_session_id=parent_sid,
        parent_source="desktop",
        lineage_session_ids=(*sa1_segs[:-1], "sa-1-51f84a1b"),
        making_productive_progress=False,
        consecutive_calls_since_user=28,
    )
    assert v_sa1["allowed"] is False
    assert v_sa1["reason"].startswith("tier1_interactive_subagent_stall_cap")
    assert "child=sa-1-51f84a1b" in v_sa1["reason"]

    # Every segment of Child 1 is quarantined individually
    v_sa1_old = rsb.evaluate_realtime_spend_breaker(
        session_id=sa1_segs[0],
        source="subagent",
        parent_session_id=parent_sid,
        parent_source="desktop",
        lineage_session_ids=("sa-1-51f84a1b",),
        making_productive_progress=True,
        consecutive_calls_since_user=1,
    )
    assert v_sa1_old["allowed"] is False
    assert v_sa1_old["reason"].startswith("quarantined:tier1_interactive_subagent_stall_cap")

    # Healthy sibling Child 0 (sa-0-bb408cc3) MUST remain allowed (NOT family-quarantined!)
    v_sa0 = rsb.evaluate_realtime_spend_breaker(
        session_id="20261216_145700_healthy0",
        source="subagent",
        parent_session_id=parent_sid,
        parent_source="desktop",
        lineage_session_ids=("sa-0-bb408cc3",),
        making_productive_progress=True,
        consecutive_calls_since_user=12,
    )
    assert v_sa0["allowed"] is True, f"healthy sibling must not be killed by 1 compacted child: {v_sa0}"

    # Child 2 WITHOUT sa-* prefix (4 compaction segments linked by compaction edges) stalls -> still 2 < 3
    c2_segs = [f"sub_non_sa_c2_seg{i}" for i in range(4)]
    rsb.record_session_parent(c2_segs[0], parent_sid, edge_kind="spawn")
    for prev_s, next_s in itertools.pairwise(c2_segs):
        rsb.record_session_parent(next_s, prev_s, edge_kind="compaction")

    v_c2 = rsb.evaluate_realtime_spend_breaker(
        session_id=c2_segs[-1],
        source="subagent",
        parent_session_id=parent_sid,
        parent_source="desktop",
        lineage_session_ids=tuple(c2_segs[:-1]),
        making_productive_progress=False,
        consecutive_calls_since_user=10,
    )
    assert v_c2["allowed"] is False
    assert f"child={c2_segs[0]}" in v_c2["reason"]

    # Sibling Child 0 STILL allowed after 2 distinct stalled children
    v_sa0_after_2 = rsb.evaluate_realtime_spend_breaker(
        session_id="20261216_145700_healthy0",
        source="subagent",
        parent_session_id=parent_sid,
        parent_source="desktop",
        lineage_session_ids=("sa-0-bb408cc3",),
        making_productive_progress=True,
        consecutive_calls_since_user=13,
    )
    assert v_sa0_after_2["allowed"] is True

    # Polarity: 3rd DISTINCT child stalling MUST trigger family stall cap
    v_c3 = rsb.evaluate_realtime_spend_breaker(
        session_id="20261216_145900_c3_seg0",
        source="subagent",
        parent_session_id=parent_sid,
        parent_source="desktop",
        lineage_session_ids=("sa-2-third",),
        making_productive_progress=False,
        consecutive_calls_since_user=8,
    )
    assert v_c3["allowed"] is False
    assert "child=sa-2-third" in v_c3["reason"]

    v_4th = rsb.evaluate_realtime_spend_breaker(
        session_id="20261216_150000_c4_fresh",
        source="subagent",
        parent_session_id=parent_sid,
        parent_source="desktop",
        lineage_session_ids=("sa-3-fourth",),
        making_productive_progress=True,
        consecutive_calls_since_user=1,
    )
    assert v_4th["allowed"] is False
    assert "tier1_interactive_subagent_family_stall_cap" in v_4th["reason"]
    assert "stalled_children=3" in v_4th["reason"]


def test_legacy_untagged_compaction_rows_collapse_without_false_family_cap(tmp_path, monkeypatch):
    """During rollout overlap, pre-fix quarantined_sessions rows without child= tag must still
    collapse compaction segments via _compaction_root_id rather than counting each segment."""
    db_file = tmp_path / "ai-spend-realtime.db"
    status_file = tmp_path / "ai-cost-realtime-status.json"
    monkeypatch.setenv("HERMES_AI_SPEND_DB_PATH", str(db_file))
    monkeypatch.setenv("HERMES_AI_SPEND_STATUS_PATH", str(status_file))

    import itertools
    parent_sid = "desk_legacy_parent"
    segs = [f"legacy_seg_{i}" for i in range(5)]
    rsb.record_session_parent(segs[0], parent_sid, edge_kind="spawn")
    for prev_s, next_s in itertools.pairwise(segs):
        rsb.record_session_parent(next_s, prev_s, edge_kind="compaction")

    legacy_reason = f"tier1_interactive_subagent_stall_cap (parent={parent_sid}, calls=15, €1.20 in 15m)"
    # Deterministically straddle an even-second wall-clock boundary (Skeptic R2-F1 regression guard)
    base_ts = 1700000001.99
    for idx, s in enumerate(segs):
        rsb.quarantine_session(s, legacy_reason, 1.20, ttl_s=1800.0, now=base_ts + (0.02 if idx >= 2 else 0.0))

    # A 2nd distinct child stalls: legacy 5 rows collapse to 1 + 1 new child = 2 < 3 -> no family cap
    v_second = rsb.evaluate_realtime_spend_breaker(
        session_id="second_child_seg0",
        source="subagent",
        parent_session_id=parent_sid,
        parent_source="desktop",
        making_productive_progress=False,
        consecutive_calls_since_user=9,
        now=base_ts + 5.0,
    )
    assert v_second["allowed"] is False
    v_healthy = rsb.evaluate_realtime_spend_breaker(
        session_id="healthy_third",
        source="subagent",
        parent_session_id=parent_sid,
        parent_source="desktop",
        making_productive_progress=True,
        consecutive_calls_since_user=1,
        now=base_ts + 6.0,
    )
    assert v_healthy["allowed"] is True


def test_parent_compaction_ancestors_never_leak_into_child_quarantine_or_root(tmp_path, monkeypatch):
    """Skeptic Round 1 F1 + F3: when Desktop parent compacts (p0 -> p1) and a child spawned
    from p1 passes lineage_session_ids containing p0 (or nested sa-parent), p0 must NEVER be
    included in own_subagent_sids, canonical_child_root, or quarantined_sessions; 3 distinct
    stalled children across p0 and p1 must cleanly hit stalled_children=3 and quarantine
    subagent_family:p0 without ever quarantining p0 itself."""
    db_file = tmp_path / "ai-spend-realtime.db"
    status_file = tmp_path / "ai-cost-realtime-status.json"
    monkeypatch.setenv("HERMES_AI_SPEND_DB_PATH", str(db_file))
    monkeypatch.setenv("HERMES_AI_SPEND_STATUS_PATH", str(status_file))

    rsb.record_session_parent("p1", "p0", edge_kind="compaction")

    # Child 1 spawned from p0, compacts 4x (c1_0..c1_4), passes p0 in lineage_session_ids
    rsb.record_session_parent("c1_0", "p0", edge_kind="spawn")
    for i in range(4):
        rsb.record_session_parent(f"c1_{i+1}", f"c1_{i}", edge_kind="compaction")
    v1 = rsb.evaluate_realtime_spend_breaker(
        session_id="c1_4",
        source="subagent",
        parent_session_id="p0",
        parent_source="desktop",
        lineage_session_ids=("c1_3", "c1_2", "c1_1", "c1_0", "p0"),
        making_productive_progress=False,
        consecutive_calls_since_user=8,
    )
    assert v1["allowed"] is False
    assert "parent=p0, child=c1_0" in v1["reason"]

    # Child 2 spawned from p1, compacts 3x (c2_0..c2_3), passes BOTH p1 and p0 in lineage_session_ids
    rsb.record_session_parent("c2_0", "p1", edge_kind="spawn")
    for i in range(3):
        rsb.record_session_parent(f"c2_{i+1}", f"c2_{i}", edge_kind="compaction")
    v2 = rsb.evaluate_realtime_spend_breaker(
        session_id="c2_3",
        source="subagent",
        parent_session_id="p1",
        parent_source="desktop",
        lineage_session_ids=("c2_2", "c2_1", "c2_0", "p1", "p0"),
        making_productive_progress=False,
        consecutive_calls_since_user=8,
    )
    assert v2["allowed"] is False
    assert "parent=p0, child=c2_0" in v2["reason"]

    # Parent root p0 MUST NOT be quarantined, and Child 3 spawned from p1 MUST still be allowed before stalling
    v3_ok = rsb.evaluate_realtime_spend_breaker(
        session_id="c3_0",
        source="subagent",
        parent_session_id="p1",
        parent_source="desktop",
        lineage_session_ids=("p1", "p0"),
        making_productive_progress=True,
        consecutive_calls_since_user=1,
    )
    assert v3_ok["allowed"] is True, f"p0 leaked into quarantine and killed healthy Child 3: {v3_ok}"

    # Child 3 stalls -> family cap=3 MUST fire cleanly under subagent_family:p0
    v3_stall = rsb.evaluate_realtime_spend_breaker(
        session_id="c3_0",
        source="subagent",
        parent_session_id="p1",
        parent_source="desktop",
        lineage_session_ids=("p1", "p0"),
        making_productive_progress=False,
        consecutive_calls_since_user=8,
    )
    assert v3_stall["allowed"] is False
    assert "parent=p0, child=c3_0" in v3_stall["reason"]

    v4 = rsb.evaluate_realtime_spend_breaker(
        session_id="c4_fresh",
        source="subagent",
        parent_session_id="p1",
        parent_source="desktop",
        lineage_session_ids=("p1", "p0"),
        making_productive_progress=True,
        consecutive_calls_since_user=1,
    )
    assert v4["allowed"] is False
    assert "tier1_interactive_subagent_family_stall_cap" in v4["reason"]
    assert "stalled_children=3" in v4["reason"]


def test_unlinked_root_is_order_independent_and_legacy_sa_plus_segments_collapse_to_one(tmp_path, monkeypatch):
    """Skeptic Round 1 F2:
    (a) _canonical_subagent_child_root must be order-independent even without DB edges.
    (b) Pre-fix legacy untagged rows combining segment IDs AND sa-* handle from the same stall
        event must collapse to 1 logical child, so a 2nd child stalling yields count=2 (<3)."""
    db_file = tmp_path / "ai-spend-realtime.db"
    status_file = tmp_path / "ai-cost-realtime-status.json"
    monkeypatch.setenv("HERMES_AI_SPEND_DB_PATH", str(db_file))
    monkeypatch.setenv("HERMES_AI_SPEND_STATUS_PATH", str(status_file))

    r_a = rsb._canonical_subagent_child_root(("c1_1", "c1_0"), "c1_1")
    r_b = rsb._canonical_subagent_child_root(("c1_0", "c1_1"), "c1_0")
    assert r_a == r_b == "c1_0"

    import time
    parent_sid = "desk_legacy_sa_parent"
    now_ts = time.time()
    legacy_reason = f"tier1_interactive_subagent_stall_cap (parent={parent_sid}, calls=28, €2.38 in 15m)"
    for s in ("seg_0", "seg_1", "seg_2", "sa-1-51f84a1b"):
        rsb.quarantine_session(s, legacy_reason, 2.38, ttl_s=1800.0, now=now_ts)

    # 2nd child stalls -> total logical stalled children = 2 (<3) -> healthy sibling MUST stay allowed
    v2 = rsb.evaluate_realtime_spend_breaker(
        session_id="c2_seg0",
        source="subagent",
        parent_session_id=parent_sid,
        parent_source="desktop",
        making_productive_progress=False,
        consecutive_calls_since_user=8,
        now=now_ts + 5.0,
    )
    assert v2["allowed"] is False

    v_healthy = rsb.evaluate_realtime_spend_breaker(
        session_id="c3_healthy",
        source="subagent",
        parent_session_id=parent_sid,
        parent_source="desktop",
        making_productive_progress=True,
        consecutive_calls_since_user=1,
        now=now_ts + 6.0,
    )
    assert v_healthy["allowed"] is True, f"2 logical children false-tripped family cap: {v_healthy}"


def test_gemini_helium_vertex_rates_jan12_write_surcharge_and_flex_metering():
    """gemini-helium shares Hydrogen's Vertex rate card ($1.50/$0.075/$7.50) + Jan 12 2027 1.25x
    uncached input write surcharge, must pass _is_gemini4_vertex_model, and supports Flex 0.5x."""
    import agent.realtime_spend_breaker as rsb

    assert rsb._is_gemini4_vertex_model("google/gemini-helium") is True
    assert rsb._is_gemini4_vertex_model("gemini-4-helium") is True

    pre_ts = rsb.GEMINI4_WRITE_SURCHARGE_EPOCH_UTC - 60.0
    post_ts = rsb.GEMINI4_WRITE_SURCHARGE_EPOCH_UTC + 60.0

    pre_rates = rsb.resolve_vertex_rates("google/gemini-helium", ts=pre_ts)
    assert pre_rates == rsb.resolve_vertex_rates("google/gemini-4-hydrogen", ts=pre_ts)
    assert pre_rates[0] == rsb.VERTEX_HYDROGEN_UNCACHED_IN_EUR_PER_M

    post_rates = rsb.resolve_vertex_rates("google/gemini-helium", ts=post_ts)
    assert post_rates == rsb.resolve_vertex_rates("google/gemini-4-hydrogen", ts=post_ts)
    assert post_rates[0] == rsb.VERTEX_HYDROGEN_UNCACHED_IN_JAN12_EUR_PER_M
    assert post_rates[1] == rsb.VERTEX_HYDROGEN_CACHED_IN_EUR_PER_M
    assert post_rates[2] == rsb.VERTEX_HYDROGEN_OUT_EUR_PER_M

    std_eur = rsb.compute_call_net_eur(
        provider="vertex",
        model="google/gemini-helium",
        prompt_tokens=1_000_000,
        uncached_input_tokens=200_000,
        cache_read_tokens=800_000,
        output_tokens=100_000,
        ts=post_ts,
    )
    flex_eur = rsb.compute_call_net_eur(
        provider="vertex",
        model="google/gemini-helium",
        prompt_tokens=1_000_000,
        uncached_input_tokens=200_000,
        cache_read_tokens=800_000,
        output_tokens=100_000,
        service_tier="flex",
        ts=post_ts,
    )
    expected_std = round(
        (200_000 * rsb.VERTEX_HYDROGEN_UNCACHED_IN_JAN12_EUR_PER_M
         + 800_000 * rsb.VERTEX_HYDROGEN_CACHED_IN_EUR_PER_M
         + 100_000 * rsb.VERTEX_HYDROGEN_OUT_EUR_PER_M) / 1_000_000.0,
        6,
    )
    assert std_eur == expected_std
    assert std_eur > 0.0
    assert flex_eur == round(expected_std * 0.5, 6)












