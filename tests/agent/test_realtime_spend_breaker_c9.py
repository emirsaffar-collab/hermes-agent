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
