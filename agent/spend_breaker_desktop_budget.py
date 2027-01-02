"""Desktop daily budget (C9) cap parsing, unified override resolution & 1-tap ask_at_100 trigger.

Extracted from ``agent.realtime_spend_breaker`` to keep C9 desktop budget policy,
same-day CET override semantics (Defect D), unified ``ai-budget-override.flag``
bridging (Defect C), and detached dual-channel notification dispatch (Defect A)
self-contained and testable without bloating ``realtime_spend_breaker.py``.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)

_HOURLY_CAP_KEYS: tuple[str, ...] = ("cap_usd_hr", "cap_usd", "cap_eur_hr", "cap_eur_15m")
_NOTIFY_SPAWN_COOLDOWN_S: float = 300.0


def load_yaml_doc(raw_text: str) -> Any:
    """Load YAML safely via ``hermes_yaml``, ``ruamel.yaml``, or PyYAML."""
    try:
        from hermes_yaml import safe_load

        return safe_load(raw_text)
    except (ImportError, ModuleNotFoundError):
        pass
    try:
        from ruamel.yaml import YAML  # type: ignore

        return YAML(typ="safe").load(raw_text)
    except (ImportError, ModuleNotFoundError):
        pass
    import yaml  # type: ignore

    return yaml.safe_load(raw_text)


def override_flag_path_for(cap_path: Path) -> Path:
    """Return ``ai-budget-override.flag`` sibling to ``ai-budget-cap.json``."""
    return cap_path.parent / "ai-budget-override.flag"


def ask_at_100_state_path_for(cap_path: Path) -> Path:
    """Return ``spend-breaker-ask-100.json`` sibling to ``ai-budget-cap.json``."""
    return cap_path.parent / "spend-breaker-ask-100.json"


def notify_stamp_path_for(cap_path: Path) -> Path:
    """Return ``spend-breaker-1tap-notified.json`` sibling to ``ai-budget-cap.json``."""
    return cap_path.parent / "spend-breaker-1tap-notified.json"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        return None


def parse_budget_cap_payload(
    data: dict[str, Any],
    *,
    ts_now: float,
    day_cet: str,
    cfg_budget_eur: float,
    cfg_mode: str,
    env_budget_raw: str = "",
    env_mode_raw: str = "",
    default_tier2_soft_eur: float,
    default_tier3_hard_eur: float,
    default_tier2_burst_15m_eur: float,
) -> dict[str, Any] | None:
    """Parse ``ai-budget-cap.json`` with independent expiry for hourly caps vs C9 overrides.

    Defect D fix:
    - ``desktop_budget_override_day_cet == day_cet`` and ``desktop_budget_override_until > ts_now``
      remain valid even when ``ts`` / ``expires_at`` are omitted or a 4h hourly cap has expired.
    - When an hourly cap expires while a same-day desktop override is still valid, ``has_hourly_cap``
      flips to ``False`` rather than discarding the override.
    """
    if not isinstance(data, dict) or not data.get("active", True):
        return None

    desktop_override_day = str(data.get("desktop_budget_override_day_cet") or "").strip()
    desktop_override_until = float(data.get("desktop_budget_override_until") or 0.0)
    desktop_override_valid = (
        (bool(desktop_override_day) and desktop_override_day == day_cet)
        or (desktop_override_until > ts_now)
    )

    cap_ts = float(data.get("ts") or 0.0)
    raw_exp = data.get("expires_at")
    exp = float(raw_exp) if raw_exp not in (None, "") else (cap_ts + 4 * 3600.0)
    if cap_ts > 0 and exp > cap_ts + 86400.0:
        exp = cap_ts + 86400.0
    hourly_expired = bool(exp > 0 and ts_now >= exp)

    if hourly_expired and not desktop_override_valid:
        return None

    has_hourly_cap = (not hourly_expired) and any(k in data for k in _HOURLY_CAP_KEYS)
    cap_usd_hr = float(data.get("cap_usd_hr") or data.get("cap_usd") or 15.0)
    cap_eur_hr = float(data.get("cap_eur_hr") or round(cap_usd_hr * 0.90, 2))
    cap_eur_15m = float(data.get("cap_eur_15m") or round(cap_eur_hr / 4.0, 2))
    tier2_soft_eur = float(
        data.get("tier2_daily_soft_cap_eur")
        or data.get("daily_soft_cap_eur")
        or default_tier2_soft_eur
    )
    tier3_hard_eur = float(
        data.get("tier3_daily_hard_cap_eur")
        or data.get("daily_hard_cap_eur")
        or max(default_tier3_hard_eur, round(tier2_soft_eur * 1.30, 2))
    )
    tier2_burst_15m_eur = float(
        data.get("tier2_estate_15m_burst_eur")
        or data.get("non_interactive_15m_burst_eur")
        or default_tier2_burst_15m_eur
    )

    raw_cap_b = data.get("desktop_daily_budget_eur")
    if raw_cap_b is not None and str(raw_cap_b).strip() != "":
        desktop_budget_eur = max(0.0, float(raw_cap_b))
    elif env_budget_raw.strip():
        desktop_budget_eur = max(0.0, float(env_budget_raw.strip()))
    else:
        desktop_budget_eur = cfg_budget_eur

    raw_cap_m = str(
        data.get("desktop_daily_budget_mode") or env_mode_raw or cfg_mode
    ).strip().lower()
    desktop_budget_mode = "ask_at_100" if raw_cap_m in ("ask_at_100", "block") else "warn_only"

    effective_exp = max(exp, desktop_override_until) if desktop_override_valid else exp
    return {
        "has_hourly_cap": has_hourly_cap,
        "cap_usd_hr": cap_usd_hr,
        "cap_eur_hr": cap_eur_hr,
        "cap_eur_15m": cap_eur_15m,
        "tier2_daily_soft_cap_eur": tier2_soft_eur,
        "tier3_daily_hard_cap_eur": tier3_hard_eur,
        "tier2_estate_15m_burst_eur": tier2_burst_15m_eur,
        "desktop_daily_budget_eur": desktop_budget_eur,
        "desktop_daily_budget_mode": desktop_budget_mode,
        "desktop_budget_override_day_cet": desktop_override_day,
        "desktop_budget_override_until": desktop_override_until,
        "expires_at": effective_exp,
        "operator": str(data.get("operator") or "ui"),
    }


def resolve_desktop_budget_policy(
    *,
    active_cap: dict[str, Any] | None,
    cfg_budget_eur: float,
    cfg_mode: str,
    cfg_warn_ratio: float,
    env_budget_raw: str = "",
    env_mode_raw: str = "",
) -> tuple[float, str, float]:
    """Resolve effective ``(budget_eur, mode, warn_ratio)`` from cap -> env -> config.yaml."""
    env_budget = env_budget_raw.strip()
    if active_cap is not None and active_cap.get("desktop_daily_budget_eur") is not None:
        budget_eur = max(0.0, float(active_cap.get("desktop_daily_budget_eur") or 0.0))
    elif env_budget:
        budget_eur = max(0.0, float(env_budget))
    else:
        budget_eur = cfg_budget_eur

    env_mode = env_mode_raw.strip().lower()
    if active_cap is not None and active_cap.get("desktop_daily_budget_mode"):
        mode = str(active_cap.get("desktop_daily_budget_mode")).strip().lower()
    elif env_mode in ("warn_only", "ask_at_100", "block"):
        mode = "ask_at_100" if env_mode == "block" else env_mode
    else:
        mode = cfg_mode

    mode = "ask_at_100" if mode in ("ask_at_100", "block") else "warn_only"
    return budget_eur, mode, cfg_warn_ratio


def is_desktop_budget_override_active(
    *,
    cap_path: Path,
    active_cap: dict[str, Any] | None,
    ts_now: float,
    day_cet: str,
    env_override_day: str = "",
) -> tuple[bool, str]:
    """Unified check for same-day CET desktop override across env, cap JSON, and override flag."""
    if env_override_day.strip() == day_cet:
        return True, "env"

    if active_cap is not None and (
        str(active_cap.get("desktop_budget_override_day_cet") or "").strip() == day_cet
        or float(active_cap.get("desktop_budget_override_until") or 0.0) > ts_now
    ):
        return True, "cap_json"

    flag_data = _read_json_dict(override_flag_path_for(cap_path))
    if flag_data is not None and flag_data.get("active", True):
        flag_day = str(flag_data.get("desktop_budget_override_day_cet") or "").strip()
        flag_until = float(flag_data.get("desktop_budget_override_until") or 0.0)
        flag_exp = float(flag_data.get("expires_at") or 0.0)
        if flag_day == day_cet or flag_until > ts_now or flag_exp > ts_now:
            return True, "override_flag"

    return False, ""


def compute_desktop_budget_telemetry(
    *,
    desktop_today: float,
    desktop_budget_eur: float,
    desktop_budget_mode: str,
    warn_ratio: float,
    override_active: bool,
    override_source: str,
    day_cet: str,
) -> dict[str, Any]:
    """Compute canonical C9 desktop budget fields for ``get_realtime_spend_summary()``."""
    pct = round((desktop_today / desktop_budget_eur) * 100.0, 1) if desktop_budget_eur > 0 else 0.0
    requires_approval = False
    if override_active:
        status = "override_approved"
    elif desktop_budget_eur <= 0:
        status = "unconfigured"
    elif desktop_today >= desktop_budget_eur:
        if desktop_budget_mode == "ask_at_100":
            status = "blocked_100"
            requires_approval = True
        else:
            status = "warn_100"
    elif desktop_today >= desktop_budget_eur * warn_ratio:
        status = "warn_80"
    else:
        status = "ok"

    return {
        "desktop_net_eur_today": round(desktop_today, 4),
        "desktop_daily_budget_eur": round(desktop_budget_eur, 2),
        "desktop_daily_budget_mode": desktop_budget_mode,
        "desktop_budget_pct": pct,
        "desktop_budget_status": status,
        "desktop_budget_override_active": bool(override_active),
        "desktop_budget_override_day_cet": day_cet if override_active else "",
        "desktop_budget_override_source": override_source if override_active else "",
        "requires_emir_approval": requires_approval,
    }


def record_and_notify_ask_at_100(
    *,
    cap_path: Path,
    day_cet: str,
    ts_now: float,
    desktop_today: float,
    desktop_budget_eur: float,
    session_id: str,
    source: str,
) -> bool:
    """Persist ``spend-breaker-ask-100.json`` and trigger detached dual-channel 1-tap notifier.

    Returns ``True`` when a detached notifier process was spawned, ``False`` if suppressed
    (test mode, already notified for ``day_cet``, or notifier absent).
    """
    state_path = ask_at_100_state_path_for(cap_path)
    try:
        _atomic_write_json(
            state_path,
            {
                "day_cet": day_cet,
                "ts": ts_now,
                "status": "pending_approval",
                "desktop_net_eur_today": round(desktop_today, 4),
                "desktop_daily_budget_eur": round(desktop_budget_eur, 2),
                "session_id": str(session_id or "")[:120],
                "source": str(source or "")[:40],
            },
        )
    except OSError as exc:
        logger.debug("record_and_notify_ask_at_100 state write failed open: %s", exc)

    if os.environ.get("PYTEST_CURRENT_TEST"):
        return False

    stamp_path = notify_stamp_path_for(cap_path)
    stamp = _read_json_dict(stamp_path) or {}
    if str(stamp.get("sent_day_cet") or "") == day_cet:
        return False
    last_spawn_day = str(stamp.get("spawned_day_cet") or "")
    last_spawn_ts = float(stamp.get("spawned_ts") or 0.0)
    if last_spawn_day == day_cet and (ts_now - last_spawn_ts) < _NOTIFY_SPAWN_COOLDOWN_S:
        return False

    notifier = get_hermes_home() / "scripts" / "spend_breaker_budget_notify.py"
    if not notifier.is_file():
        return False

    try:
        stamp["spawned_day_cet"] = day_cet
        stamp["spawned_ts"] = ts_now
        _atomic_write_json(stamp_path, stamp)
        subprocess.Popen(
            [
                sys.executable,
                str(notifier),
                "--day-cet",
                day_cet,
                "--desktop-eur",
                f"{desktop_today:.2f}",
                "--budget-eur",
                f"{desktop_budget_eur:.2f}",
                "--session-id",
                str(session_id or "")[:120],
                "--source",
                str(source or "")[:40],
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        return True
    except (OSError, ValueError) as exc:
        logger.debug("record_and_notify_ask_at_100 spawn failed open: %s", exc)
        return False
