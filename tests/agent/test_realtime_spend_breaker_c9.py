"""C9 tests: unblock cheap verify/deploy jobs + paired desktop daily budget metering (80% warn, 100% ask Emir)."""
from __future__ import annotations

import json
import sqlite3
import time

import pytest

from agent import realtime_spend_breaker as rsb


def _seed_ledger(tmp_path, monkeypatch, rows: list[tuple[str, str, float, float]]):
    db_path = tmp_path / "ai-spend-realtime.db"
    cap_path = tmp_path / "ai-budget-cap.json"
    flag_path = tmp_path / "brake.flag"
    monkeypatch.setenv("HERMES_AI_SPEND_DB_PATH", str(db_path))
    monkeypatch.setenv("HERMES_AI_BUDGET_CAP_PATH", str(cap_path))
    monkeypatch.setenv("HERMES_AI_EMERGENCY_BRAKE_FLAG_PATH", str(flag_path))
    monkeypatch.delenv("HERMES_DESKTOP_DAILY_BUDGET_EUR", raising=False)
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
    return cap_path


def test_desktop_spend_does_not_block_verify_deploy_oneshot(tmp_path, monkeypatch):
    now = time.time()
    _seed_ledger(tmp_path, monkeypatch, [("desk-1", "desktop", 280.0, now - 60)])

    for src in ("verify", "deploy", "oneshot", "google_chat"):
        verdict = rsb.evaluate_realtime_spend_breaker(
            session_id=f"job-{src}",
            source=src,
            model="google/gemini-4-hydrogen",
            provider="vertex",
            now=now,
        )
        assert verdict["allowed"] is True, f"{src} unexpectedly blocked: {verdict}"


def test_desktop_daily_budget_warns_at_80_pct_and_asks_emir_at_100_pct(tmp_path, monkeypatch):
    now = time.time()
    # 85% of default €200/day -> allowed with warn_80
    _seed_ledger(tmp_path, monkeypatch, [("desk-1", "desktop", 170.0, now - 120)])
    v80 = rsb.evaluate_realtime_spend_breaker(
        session_id="desk-2",
        source="desktop",
        model="google/gemini-4-neon",
        provider="vertex",
        now=now,
    )
    assert v80["allowed"] is True
    assert v80["desktop_budget_status"] == "warn_80"
    assert "85%" in v80["desktop_budget_warning"]

    # Push to 105% (€210 / €200) -> blocked_100 asking Emir
    con = rsb._connect()
    try:
        con.execute(
            """
            INSERT INTO llm_call_ledger (
                ts, day_cet, session_id, source, model, provider, job_name,
                prompt_tokens, uncached_in, cached_in, out_tokens, net_eur, cache_reset
            ) VALUES (?, ?, 'desk-2', 'desktop', 'google/gemini-4-neon', 'vertex', '', 1000, 0, 0, 0, 40.0, 0)
            """,
            (now - 10, rsb._day_cet(now)),
        )
        con.commit()
    finally:
        con.close()

    v100 = rsb.evaluate_realtime_spend_breaker(
        session_id="desk-2",
        source="desktop",
        model="google/gemini-4-neon",
        provider="vertex",
        now=now,
    )
    assert v100["allowed"] is False
    assert v100["requires_emir_approval"] is True
    assert v100["desktop_budget_status"] == "blocked_100"
    assert v100["reason"].startswith("desktop_daily_budget_100_ask_emir")


def test_desktop_daily_budget_override_allows_after_emir_approval(tmp_path, monkeypatch):
    now = time.time()
    day_cet = rsb._day_cet(now)
    cap_path = _seed_ledger(tmp_path, monkeypatch, [("desk-1", "desktop", 250.0, now - 60)])
    cap_path.write_text(
        json.dumps(
            {
                "active": True,
                "ts": now,
                "expires_at": now + 3600,
                "desktop_daily_budget_eur": 200.0,
                "desktop_budget_override_day_cet": day_cet,
            }
        ),
        encoding="utf-8",
    )

    v = rsb.evaluate_realtime_spend_breaker(
        session_id="desk-3",
        source="desktop",
        model="google/gemini-4-neon",
        provider="vertex",
        now=now,
    )
    assert v["allowed"] is True
    assert v["desktop_budget_status"] == "override_approved"
