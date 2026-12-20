"""Opt-in state.db diagnostics: write-lock holds, routing saves, WAL size and pooled-reader leases.

Observer only. Each entry point returns at once unless its flag is set, so the default cost is one
``os.environ`` lookup per call. Nothing here writes to state.db, checkpoints, or changes a lock.

``HERMES_SQLITE_METRICS=1``   One INFO line per window (default 60 s, ``HERMES_SQLITE_METRICS_INTERVAL_S``)
                              with write-hold and routing-save statistics and the WAL size.
``HERMES_SQLITE_WAL_DIAG=1``  WARNING lines for a pooled-reader lease held past a threshold
                              (``HERMES_SQLITE_WAL_DIAG_LEASE_WARN_S``, default 2 s) or returned inside a
                              transaction, and for a PASSIVE checkpoint that leaves frames behind
                              (``HERMES_SQLITE_WAL_DIAG_BEHIND_FRAMES``, default 20000), naming the oldest
                              open leases. A reader that keeps an unfinished SELECT open without a
                              transaction is visible only through its lease age.
"""
from __future__ import annotations

import functools
import logging
import os
import sys
import threading
import time
from typing import Any, Callable, Optional

logger = logging.getLogger("hermes_state")

_TRUE = frozenset({"1", "true", "yes", "on"})
_MAX_SAMPLES = 20000
_WARN_EVERY_S = 30.0
_PAGE_BYTES = 4096

_lock = threading.Lock()
_window: Optional["_Window"] = None
_leases: dict[int, tuple[float, str, str]] = {}
_warned: dict[Any, float] = {}
_suppressed: dict[Any, int] = {}


def _env_on(name: str) -> bool:
    value = os.environ.get(name)
    return value is not None and value.strip().lower() in _TRUE


def _env_float(name: str, default: float, lo: float, hi: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    if value != value:  # NaN
        return default
    return min(max(value, lo), hi)


def _safe(fn: Callable[..., Any]) -> Callable[..., Any]:
    """An observer must never fail the write or read path it watches: swallow, DEBUG-log, return None."""
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except Exception:  # health: allow BLE001 -- diagnostics never break a state.db path
            logger.debug("state.db diagnostics %s failed", fn.__name__, exc_info=True)
            return None
    return wrapper


def metrics_enabled() -> bool:
    return _env_on("HERMES_SQLITE_METRICS")


def wal_diag_enabled() -> bool:
    return _env_on("HERMES_SQLITE_WAL_DIAG")


def _interval_s() -> float:
    return _env_float("HERMES_SQLITE_METRICS_INTERVAL_S", 60.0, 1.0, 3600.0)


class _Window:
    __slots__ = ("t0", "holds", "waits", "worst_fn", "worst_s", "writes", "routing")

    def __init__(self, now: float) -> None:
        self.t0 = now
        self.holds: list[float] = []
        self.waits: list[float] = []
        self.worst_fn = ""
        self.worst_s = 0.0
        self.writes = 0
        # kind -> [count, rows_max, seconds]
        self.routing: dict[str, list[Any]] = {}


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def _fn_name(fn: Any) -> str:
    return str(getattr(fn, "__qualname__", getattr(fn, "__name__", "<fn>")))


@_safe
def note_write(wait_s: float, hold_s: float, fn: Callable[..., Any] | Any, db_path: Any) -> None:
    """One committed state.db write transaction: lock wait and lock hold, in seconds."""
    if not metrics_enabled():
        return
    global _window
    now = time.monotonic()
    done: Optional[_Window] = None
    with _lock:
        win = _window
        if win is None:
            win = _window = _Window(now)
        win.writes += 1
        if len(win.holds) < _MAX_SAMPLES:
            win.holds.append(hold_s)
            win.waits.append(wait_s)
        if hold_s > win.worst_s:
            win.worst_s, win.worst_fn = hold_s, _fn_name(fn)
        if now - win.t0 >= _interval_s():
            done, _window = win, None
    if done is not None:
        _emit(done, now - done.t0, db_path)


@_safe
def note_routing_save(kind: str, rows: int, seconds: float) -> None:
    """One routing-index DB write: ``full`` (whole-index replace) or ``upsert`` (single key)."""
    if not metrics_enabled():
        return
    global _window
    with _lock:
        win = _window
        if win is None:
            win = _window = _Window(time.monotonic())
        agg = win.routing.setdefault(kind, [0, 0, 0.0])
        agg[0] += 1
        agg[1] = max(agg[1], int(rows))
        agg[2] = max(agg[2], float(seconds))


def _wal_mb(db_path: Any) -> float:
    try:
        return os.stat(f"{db_path}-wal").st_size / 1048576.0
    except (OSError, TypeError, ValueError):
        return -1.0


def _emit(win: _Window, elapsed_s: float, db_path: Any) -> None:
    try:
        routing = " ".join(
            f"routing_{kind}={agg[0]}/rows_max={agg[1]}/max_ms={agg[2] * 1000.0:.0f}"
            for kind, agg in sorted(win.routing.items())
        )
        logger.info(
            "sqlite_metrics window_s=%.0f writes=%d hold_p50_ms=%.1f hold_p99_ms=%.1f hold_max_ms=%.0f "
            "hold_gt1s=%d hold_gt5s=%d wait_p99_ms=%.1f wait_max_ms=%.0f worst=%s wal_mb=%.1f %s",
            elapsed_s, win.writes,
            _pct(win.holds, 0.50) * 1000.0, _pct(win.holds, 0.99) * 1000.0, win.worst_s * 1000.0,
            sum(1 for h in win.holds if h > 1.0), sum(1 for h in win.holds if h > 5.0),
            _pct(win.waits, 0.99) * 1000.0, max(win.waits, default=0.0) * 1000.0,
            win.worst_fn or "-", _wal_mb(db_path), routing,
        )
    except Exception:  # health: allow BLE001 -- diagnostics never break a write path
        logger.debug("sqlite_metrics emit failed", exc_info=True)


def _site(skip: int, depth: int = 3) -> str:
    parts: list[str] = []
    try:
        frame = sys._getframe(skip)
    except ValueError:
        return "?"
    while frame is not None and len(parts) < depth:
        code = frame.f_code
        parts.append(f"{os.path.basename(code.co_filename)}:{frame.f_lineno}:{code.co_name}")
        frame = frame.f_back
    return "<".join(parts)


def _warn_limited(key: Any, message: str, *args: Any) -> None:
    now = time.monotonic()
    last = _warned.get(key)
    if last is not None and now - last < _WARN_EVERY_S:
        _suppressed[key] = _suppressed.get(key, 0) + 1
        return
    if len(_warned) > 200:
        _warned.clear()
        _suppressed.clear()
    _warned[key] = now
    skipped = _suppressed.pop(key, 0)
    logger.warning(message + " (suppressed=%d)", *args, skipped)


def lease_begin() -> None:
    """A thread checked a pooled reader out (called from ``_read_ctx_gen``)."""
    if not wal_diag_enabled():
        return
    try:  # inline, not ``_safe``: a wrapper frame would shift the caller depth ``_site`` reports
        _leases[threading.get_ident()] = (time.monotonic(), threading.current_thread().name, _site(4))
    except Exception:  # health: allow BLE001 -- diagnostics never break a state.db path
        logger.debug("state.db diagnostics lease_begin failed", exc_info=True)


@_safe
def lease_end(conn: Any) -> None:
    """The thread's pooled reader goes back to the pool (called from ``_release_thread_read_conn``)."""
    if not wal_diag_enabled():
        return
    started = _leases.pop(threading.get_ident(), None)
    if started is None:
        return
    age = time.monotonic() - started[0]
    try:
        in_txn = bool(conn.in_transaction)
    except Exception:  # health: allow BLE001 -- closed connection
        in_txn = False
    if in_txn or age >= _env_float("HERMES_SQLITE_WAL_DIAG_LEASE_WARN_S", 2.0, 0.05, 3600.0):
        _warn_limited(
            ("lease", started[2], in_txn),
            "state.db pooled reader lease held %.1fs in_transaction=%s thread=%s via %s",
            age, in_txn, started[1], started[2],
        )


@_safe
def note_checkpoint(result: Any, db_path: Any) -> None:
    """Outcome row of ``PRAGMA wal_checkpoint(PASSIVE)``: (busy, log_frames, checkpointed_frames)."""
    if not wal_diag_enabled() or not result:
        return
    try:
        busy, log_frames, done = int(result[0]), int(result[1]), int(result[2])
    except (TypeError, ValueError, IndexError):
        return
    behind = log_frames - done
    if behind < _env_float("HERMES_SQLITE_WAL_DIAG_BEHIND_FRAMES", 20000.0, 1.0, 1e9):
        return
    now = time.monotonic()
    oldest = sorted(list(_leases.values()))[:3]
    summary = "; ".join(f"{now - t0:.1f}s {name} {site}" for t0, name, site in oldest) or "none"
    _warn_limited(
        ("ckpt",),
        "state.db WAL PASSIVE checkpoint left %d frames (~%.0f MB) behind busy=%d log=%d; oldest open reader leases: %s",
        behind, behind * _PAGE_BYTES / 1048576.0, busy, log_frames, summary,
    )


def _reset_for_tests() -> None:
    global _window
    with _lock:
        _window = None
    _leases.clear()
    _warned.clear()
    _suppressed.clear()
