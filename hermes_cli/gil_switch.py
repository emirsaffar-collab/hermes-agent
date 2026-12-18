"""Opt-in global GIL switch interval (``HERMES_GIL_SWITCH_INTERVAL_S``).

CPython hands the GIL to a waiting thread only after the running thread has held it for the switch
interval (5 ms by default).  A thread that releases the GIL around every short blocking call (the
state.db writer: every sqlite3 step, the turn-lease heartbeats) must win it back each time, so with
CPU-busy sibling threads each call costs up to one interval per runnable thread (the convoy effect)
and a write transaction holds the writer lock for seconds.  A smaller interval shortens every one of
those waits.  ``mcp_startup`` already applies 0.5 ms while discovery runs, for the same reason (#60371).

Unset (the default) changes nothing.  A valid float is clamped to [0.2 ms, 5 ms]; anything else is
ignored with a warning, so a typo can never thrash the interpreter or loosen the default.
"""

from __future__ import annotations

import logging
import math
import os
import sys
from typing import Optional

logger = logging.getLogger(__name__)

ENV_VAR = "HERMES_GIL_SWITCH_INTERVAL_S"
MIN_INTERVAL_S = 0.0002
MAX_INTERVAL_S = 0.005


def configured_interval() -> Optional[float]:
    """The clamped interval requested by the environment, or None when unset or invalid."""
    raw = os.environ.get(ENV_VAR, "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        logger.warning("%s=%r is not a number; GIL switch interval left unchanged", ENV_VAR, raw)
        return None
    if not math.isfinite(value) or value <= 0:
        logger.warning("%s=%r is not a positive finite number; GIL switch interval left unchanged", ENV_VAR, raw)
        return None
    clamped = min(max(value, MIN_INTERVAL_S), MAX_INTERVAL_S)
    if clamped != value:
        logger.warning("%s=%r is outside [%g, %g] s; using %g s", ENV_VAR, raw, MIN_INTERVAL_S, MAX_INTERVAL_S, clamped)
    return clamped


def apply_global_switch_interval() -> Optional[float]:
    """Apply the configured interval process-wide; return it, or None when nothing was changed."""
    value = configured_interval()
    if value is None:
        return None
    previous = sys.getswitchinterval()
    sys.setswitchinterval(value)
    logger.info("GIL switch interval %.4f s -> %.4f s (%s)", previous, value, ENV_VAR)
    return value
