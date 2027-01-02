"""C9 tests: decouple verify/deploy jobs from Desktop spend + config-driven desktop daily metering."""
from __future__ import annotations

import datetime
import json

from agent import realtime_spend_breaker as rsb

_MIDDAY = datetime.datetime(2026, 12, 2, 12, 0, tzinfo=rsb._STOCKHOLM_TZ).timestamp()


def _seed_ledger(tmp_path, monkeypatch, rows: list[tuple[str, str, float, float]]):
    db_path = tmp_path / "ai-spend-realtime.db"
    cap_path = tmp_path / "ai-budget-cap.json"
    flag_path = tmp_path / "brake.flag"
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_AI_SPEND_DB_PATH", str(db_path))
    monkeypatch.setenv("HERMES_AI_BUDGET_CAP_PATH", str(cap_path))
    monkeypatch.setenv("HERMES_AI_EMERGENCY_BRAKE_FLAG_PATH", str(flag_path))
    monkeypatch.setenv("HERMES_CONFIG_PATH", str(cfg_path))
    monkeypatch.delenv("HERMES_DESKTOP_DAILY_BUDGET_EUR", raising=False)
    monkeypatch.delenv("HERMES_DESKTOP_DAILY_BUDGET_MODE", raising=False)
    monkeypatch.delenv("HERMES_DESKTOP_BUDGET_OVERRIDE_DAY", raising=False)

    con = rsb._connect()
    try:
        for sid, src, net_eur, ts in rows:
            day_cet = rsb._day_cet(ts)
            con.execute(
                """
                INSERT INTO llm_call_ledger (
                    ts, day_cet, session_id, source, model, provider, job_name,
                    prompt_tokens, uncached_in, cached_in, out_tokens, net_eur, cache_reset
                ) VALUES (?, ?, ?, ?, 'google/gemini-4-neon', 'vertex', '', 1000, 0, 0, 0, ?, 0)
                """,
                (ts, day_cet, sid, src, net_eur),
            )
        con.commit()
    finally:
        con.close()
    return cap_path, cfg_path


def test_desktop_spend_does_not_block_verify_deploy_oneshot(tmp_path, monkeypatch):
    _seed_ledger(tmp_path, monkeypatch, [("desk-1", "desktop", 1200.0, _MIDDAY - 60)])

    for src in ("verify", "deploy", "oneshot", "google_chat"):
        verdict = rsb.evaluate_realtime_spend_breaker(
            session_id=f"job-{src}",
            source=src,
            model="google/gemini-4-hydrogen",
            provider="vertex",
            now=_MIDDAY,
        )
        assert verdict["allowed"] is True, f"{src} unexpectedly blocked: {verdict}"


def test_desktop_metering_default_unconfigured_never_blocks(tmp_path, monkeypatch):
    _seed_ledger(tmp_path, monkeypatch, [("desk-1", "desktop", 1200.0, _MIDDAY - 60)])
    v = rsb.evaluate_realtime_spend_breaker(
        session_id="desk-2",
        source="desktop",
        model="google/gemini-4-neon",
        provider="vertex",
        now=_MIDDAY,
    )
    assert v["allowed"] is True
    assert v["desktop_budget_status"] == "unconfigured"
    assert v["desktop_daily_budget_eur"] == 0.0
    assert v["desktop_net_eur_today"] == 1200.0


def test_desktop_budget_from_config_warn_only_at_80_and_100(tmp_path, monkeypatch):
    _, cfg_path = _seed_ledger(tmp_path, monkeypatch, [("desk-1", "desktop", 500.0, _MIDDAY - 120)])
    cfg_path.write_text(
        "spend_breaker:\n"
        "  desktop_daily_budget_eur: 600\n"
        "  desktop_daily_budget_mode: warn_only\n",
        encoding="utf-8",
    )

    v80 = rsb.evaluate_realtime_spend_breaker(
        session_id="desk-2",
        source="desktop",
        model="google/gemini-4-neon",
        provider="vertex",
        now=_MIDDAY,
    )
    assert v80["allowed"] is True
    assert v80["desktop_budget_status"] == "warn_80"
    assert v80["desktop_daily_budget_eur"] == 600.0
    assert "83%" in v80["desktop_budget_warning"]

    # Cross 100% in warn_only -> warn_100, still allowed=True
    con = rsb._connect()
    try:
        con.execute(
            """
            INSERT INTO llm_call_ledger (
                ts, day_cet, session_id, source, model, provider, job_name,
                prompt_tokens, uncached_in, cached_in, out_tokens, net_eur, cache_reset
            ) VALUES (?, ?, 'desk-2', 'desktop', 'google/gemini-4-neon', 'vertex', '', 1000, 0, 0, 0, 150.0, 0)
            """,
            (_MIDDAY - 10, rsb._day_cet(_MIDDAY)),
        )
        con.commit()
    finally:
        con.close()

    v100 = rsb.evaluate_realtime_spend_breaker(
        session_id="desk-2",
        source="desktop",
        model="google/gemini-4-neon",
        provider="vertex",
        now=_MIDDAY,
    )
    assert v100["allowed"] is True
    assert v100["desktop_budget_status"] == "warn_100"
    assert v100["desktop_budget_mode"] == "warn_only"


def test_desktop_budget_from_config_ask_at_100_and_override(tmp_path, monkeypatch):
    cap_path, cfg_path = _seed_ledger(tmp_path, monkeypatch, [("desk-1", "desktop", 650.0, _MIDDAY - 60)])
    cfg_path.write_text(
        "spend_breaker:\n"
        "  desktop_daily_budget_eur: 600\n"
        "  desktop_daily_budget_mode: ask_at_100\n",
        encoding="utf-8",
    )

    v100 = rsb.evaluate_realtime_spend_breaker(
        session_id="desk-2",
        source="desktop",
        model="google/gemini-4-neon",
        provider="vertex",
        now=_MIDDAY,
    )
    assert v100["allowed"] is False
    assert v100["requires_emir_approval"] is True
    assert v100["desktop_budget_status"] == "blocked_100"
    assert v100["reason"].startswith("desktop_daily_budget_100_ask_emir")

    # Emir same-day override resumes
    day_cet = rsb._day_cet(_MIDDAY)
    cap_path.write_text(
        json.dumps(
            {
                "active": True,
                "ts": _MIDDAY,
                "expires_at": _MIDDAY + 3600,
                "desktop_daily_budget_eur": 600.0,
                "desktop_daily_budget_mode": "ask_at_100",
                "desktop_budget_override_day_cet": day_cet,
            }
        ),
        encoding="utf-8",
    )
    v_ov = rsb.evaluate_realtime_spend_breaker(
        session_id="desk-3",
        source="desktop",
        model="google/gemini-4-neon",
        provider="vertex",
        now=_MIDDAY,
    )
    assert v_ov["allowed"] is True
    assert v_ov["desktop_budget_status"] == "override_approved"


def test_defect_b_ask_at_100_never_blocks_google_chat_or_mobile(tmp_path, monkeypatch):
    _, cfg_path = _seed_ledger(tmp_path, monkeypatch, [("desk-1", "desktop", 650.0, _MIDDAY - 60)])
    cfg_path.write_text(
        "spend_breaker:\n"
        "  desktop_daily_budget_eur: 600\n"
        "  desktop_daily_budget_mode: ask_at_100\n",
        encoding="utf-8",
    )

    for blocked_src in ("desktop", "cli", "tui"):
        v = rsb.evaluate_realtime_spend_breaker(
            session_id=f"s-{blocked_src}",
            source=blocked_src,
            model="google/gemini-4-neon",
            provider="vertex",
            now=_MIDDAY,
        )
        assert v["allowed"] is False, f"{blocked_src} should pause at 100%: {v}"
        assert v["requires_emir_approval"] is True
        assert v["desktop_budget_status"] == "blocked_100"

    for exempt_src in ("google_chat", "mobile", "verify", "deploy", "oneshot"):
        v = rsb.evaluate_realtime_spend_breaker(
            session_id=f"s-{exempt_src}",
            source=exempt_src,
            model="google/gemini-4-hydrogen",
            provider="vertex",
            now=_MIDDAY,
        )
        assert v["allowed"] is True, f"{exempt_src} must NEVER be locked out by Desktop C9: {v}"
        assert not v.get("requires_emir_approval")


def test_defect_c_override_flag_bridges_server_room_and_respects_expiry(tmp_path, monkeypatch):
    cap_path, cfg_path = _seed_ledger(tmp_path, monkeypatch, [("desk-1", "desktop", 680.0, _MIDDAY - 60)])
    cfg_path.write_text(
        "spend_breaker:\n"
        "  desktop_daily_budget_eur: 600\n"
        "  desktop_daily_budget_mode: ask_at_100\n",
        encoding="utf-8",
    )
    flag_path = cap_path.parent / "ai-budget-override.flag"

    # Negative control: expired override flag must NOT unlock Desktop
    flag_path.write_text(
        json.dumps({"active": True, "expires_at": _MIDDAY - 60, "desktop_budget_override_day_cet": "2026-12-01"}),
        encoding="utf-8",
    )
    v_exp = rsb.evaluate_realtime_spend_breaker(
        session_id="desk-exp",
        source="desktop",
        model="google/gemini-4-neon",
        provider="vertex",
        now=_MIDDAY,
    )
    assert v_exp["allowed"] is False
    assert v_exp["desktop_budget_status"] == "blocked_100"

    # Positive control: Server Room 4h override flag without ai-budget-cap.json unlocks Desktop
    flag_path.write_text(
        json.dumps({"active": True, "ts": _MIDDAY, "expires_at": _MIDDAY + 4 * 3600, "operator": "emir_mobile"}),
        encoding="utf-8",
    )
    v_ok = rsb.evaluate_realtime_spend_breaker(
        session_id="desk-ok",
        source="desktop",
        model="google/gemini-4-neon",
        provider="vertex",
        now=_MIDDAY,
    )
    assert v_ok["allowed"] is True
    assert v_ok["desktop_budget_status"] == "override_approved"
    assert v_ok["desktop_budget_override_source"] == "override_flag"


def test_defect_d_minimal_cap_json_and_expired_hourly_cap_preserve_same_day_override(tmp_path, monkeypatch):
    cap_path, cfg_path = _seed_ledger(tmp_path, monkeypatch, [("desk-1", "desktop", 700.0, _MIDDAY - 60)])
    cfg_path.write_text(
        "spend_breaker:\n"
        "  desktop_daily_budget_eur: 600\n"
        "  desktop_daily_budget_mode: ask_at_100\n",
        encoding="utf-8",
    )
    day_cet = rsb._day_cet(_MIDDAY)

    # 1) Minimal JSON without ts / expires_at / active must work for today's CET date
    cap_path.write_text(json.dumps({"desktop_budget_override_day_cet": day_cet}), encoding="utf-8")
    cap = rsb.get_active_budget_cap(now=_MIDDAY)
    assert cap is not None
    assert cap["desktop_budget_override_day_cet"] == day_cet
    assert cap["has_hourly_cap"] is False
    v_min = rsb.evaluate_realtime_spend_breaker(
        session_id="desk-min",
        source="desktop",
        model="google/gemini-4-neon",
        provider="vertex",
        now=_MIDDAY,
    )
    assert v_min["allowed"] is True
    assert v_min["desktop_budget_status"] == "override_approved"

    # 2) Expired 4h hourly cap (ts 5h ago) must NOT erase same-day CET override
    cap_path.write_text(
        json.dumps(
            {
                "active": True,
                "ts": _MIDDAY - 5 * 3600,
                "cap_usd_hr": 15.0,
                "desktop_budget_override_day_cet": day_cet,
            }
        ),
        encoding="utf-8",
    )
    cap_exp_hr = rsb.get_active_budget_cap(now=_MIDDAY)
    assert cap_exp_hr is not None
    assert cap_exp_hr["has_hourly_cap"] is False
    v_surv = rsb.evaluate_realtime_spend_breaker(
        session_id="desk-surv",
        source="desktop",
        model="google/gemini-4-neon",
        provider="vertex",
        now=_MIDDAY,
    )
    assert v_surv["allowed"] is True
    assert v_surv["desktop_budget_status"] == "override_approved"

    # 3) Negative control: yesterday's CET date with no ts/expires_at must NOT unlock today
    cap_path.write_text(json.dumps({"desktop_budget_override_day_cet": "2026-12-01"}), encoding="utf-8")
    assert rsb.get_active_budget_cap(now=_MIDDAY) is None
    v_yest = rsb.evaluate_realtime_spend_breaker(
        session_id="desk-yest",
        source="desktop",
        model="google/gemini-4-neon",
        provider="vertex",
        now=_MIDDAY,
    )
    assert v_yest["allowed"] is False
    assert v_yest["desktop_budget_status"] == "blocked_100"


def test_defect_a_ask_at_100_persists_pending_state_and_summary_telemetry(tmp_path, monkeypatch):
    cap_path, cfg_path = _seed_ledger(tmp_path, monkeypatch, [("desk-1", "desktop", 640.0, _MIDDAY - 60)])
    cfg_path.write_text(
        "spend_breaker:\n"
        "  desktop_daily_budget_eur: 600\n"
        "  desktop_daily_budget_mode: ask_at_100\n",
        encoding="utf-8",
    )
    day_cet = rsb._day_cet(_MIDDAY)

    v = rsb.evaluate_realtime_spend_breaker(
        session_id="desk-pending",
        source="desktop",
        model="google/gemini-4-neon",
        provider="vertex",
        now=_MIDDAY,
    )
    assert v["allowed"] is False
    assert v["requires_emir_approval"] is True

    ask_state = json.loads((cap_path.parent / "spend-breaker-ask-100.json").read_text(encoding="utf-8"))
    assert ask_state["status"] == "pending_approval"
    assert ask_state["day_cet"] == day_cet
    assert ask_state["desktop_net_eur_today"] == 640.0
    assert ask_state["desktop_daily_budget_eur"] == 600.0
    assert ask_state["session_id"] == "desk-pending"

    summary_blocked = rsb.get_realtime_spend_summary(now=_MIDDAY)
    assert summary_blocked["desktop_net_eur_today"] == 640.0
    assert summary_blocked["desktop_daily_budget_eur"] == 600.0
    assert summary_blocked["desktop_daily_budget_mode"] == "ask_at_100"
    assert summary_blocked["desktop_budget_status"] == "blocked_100"
    assert summary_blocked["requires_emir_approval"] is True
    assert summary_blocked["breaker_state"] == "DESKTOP_BUDGET_ASK_AT_100"

    # After same-day override, summary flips back to override_approved / ARMED_OK
    cap_path.write_text(json.dumps({"desktop_budget_override_day_cet": day_cet}), encoding="utf-8")
    summary_ov = rsb.get_realtime_spend_summary(now=_MIDDAY)
    assert summary_ov["desktop_budget_status"] == "override_approved"
    assert summary_ov["desktop_budget_override_active"] is True
    assert summary_ov["requires_emir_approval"] is False
    assert summary_ov["breaker_state"] == "ARMED_OK"


def test_turn_finalizer_renders_actionable_dual_channel_ask_at_100_copy():
    from agent.turn_finalizer import finalize_turn

    class _DummyDesktopAgent:
        platform = "desktop"
        cron_job_name = None
        session_id = "desk_c9_copy"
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

        def _fire_turn_finishing(self):
            pass

    res = finalize_turn(
        _DummyDesktopAgent(),
        final_response=None,
        api_call_count=1,
        interrupted=False,
        failed=False,
        messages=[{"role": "user", "content": "hi"}],
        conversation_history=None,
        effective_task_id="t_c9",
        turn_id="turn_c9",
        user_message="hi",
        original_user_message="hi",
        _should_review_memory=False,
        _turn_exit_reason="realtime_spend_breaker:desktop_daily_budget_100_ask_emir (desktop today €640.00 >= €600.00)",
    )
    txt = res["final_response"]
    assert "Fleet Control" in txt
    assert "Techzola App" in txt
    assert "zero model downgrade" in txt
    assert "Do not resend" not in txt
