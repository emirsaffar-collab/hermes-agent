"""Opt-in state.db diagnostics (HERMES_SQLITE_METRICS, HERMES_SQLITE_WAL_DIAG): flag-off parity, window
statistics, lease and checkpoint warnings, and the StoreHolder hooks."""
from __future__ import annotations

import contextlib
import logging
import threading
from contextlib import closing

import pytest

from persistence.core import diag


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in ("HERMES_SQLITE_METRICS", "HERMES_SQLITE_WAL_DIAG", "HERMES_SQLITE_METRICS_INTERVAL_S",
                 "HERMES_SQLITE_WAL_DIAG_LEASE_WARN_S", "HERMES_SQLITE_WAL_DIAG_BEHIND_FRAMES"):
        monkeypatch.delenv(name, raising=False)
    diag._reset_for_tests()
    yield
    diag._reset_for_tests()


@contextlib.contextmanager
def _lease_cm():
    """Same frame shape as ``_read_ctx_gen``: lease_begin <- generator <- __enter__ <- caller."""
    diag.lease_begin()
    yield


class _Conn:
    def __init__(self, in_transaction=False):
        self.in_transaction = in_transaction


def test_observer_errors_never_propagate(monkeypatch):
    monkeypatch.setenv("HERMES_SQLITE_METRICS", "1")
    monkeypatch.setenv("HERMES_SQLITE_WAL_DIAG", "1")
    monkeypatch.setenv("HERMES_SQLITE_METRICS_INTERVAL_S", "1")

    def boom(*args, **kwargs):
        raise RuntimeError("observer bug")

    monkeypatch.setattr(diag, "_emit", boom)
    monkeypatch.setattr(diag, "_site", boom)
    diag.note_write(0.0, 0.1, print, "x.db")
    diag._window.t0 -= 5
    assert diag.note_write(0.0, 0.1, print, "x.db") is None  # flush path raises inside, swallowed
    assert diag.lease_begin() is None
    assert diag.lease_end(object()) is None  # no lease recorded: nothing to report
    assert diag.note_checkpoint((1, 99999, 0), "x.db") is None
    assert diag.note_routing_save("full", 1, 0.1) is None


def test_flags_off_record_nothing(caplog):
    caplog.set_level(logging.DEBUG, logger="hermes_state")
    diag.note_write(0.0, 9.0, lambda: None, "x.db")
    diag.note_routing_save("full", 10, 1.0)
    diag.lease_begin()
    diag.lease_end(_Conn(True))
    diag.note_checkpoint((1, 99999, 0), "x.db")
    assert diag._window is None and not diag._leases and caplog.text == ""


@pytest.mark.parametrize("raw", ["", "abc", "nan", "0", "no"])
def test_flag_values_that_are_off(monkeypatch, raw):
    monkeypatch.setenv("HERMES_SQLITE_METRICS", raw)
    assert diag.metrics_enabled() is False


def test_metrics_window_flushes_one_info_line(monkeypatch, caplog, tmp_path):
    monkeypatch.setenv("HERMES_SQLITE_METRICS", "1")
    monkeypatch.setenv("HERMES_SQLITE_METRICS_INTERVAL_S", "1")
    caplog.set_level(logging.INFO, logger="hermes_state")
    db = tmp_path / "state.db"
    (tmp_path / "state.db-wal").write_bytes(b"x" * 2097152)

    def fn_a():
        pass

    diag.note_write(0.01, 0.2, fn_a, db)
    diag.note_write(0.02, 6.0, fn_a, db)
    diag.note_routing_save("full", 103000, 4.5)
    diag.note_routing_save("upsert", 1, 0.002)
    assert "sqlite_metrics" not in caplog.text
    diag._window.t0 -= 5
    diag.note_write(0.0, 0.01, fn_a, db)
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("sqlite_metrics")]
    assert len(lines) == 1
    line = lines[0]
    assert "writes=3" in line and "hold_gt1s=1" in line and "hold_gt5s=1" in line
    assert "hold_max_ms=6000" in line and "fn_a" in line and "wal_mb=2.0" in line
    assert "routing_full=1/rows_max=103000/max_ms=4500" in line and "routing_upsert=1/rows_max=1" in line
    assert diag._window is None


def test_metrics_missing_wal_reports_negative(monkeypatch, caplog, tmp_path):
    monkeypatch.setenv("HERMES_SQLITE_METRICS", "1")
    monkeypatch.setenv("HERMES_SQLITE_METRICS_INTERVAL_S", "1")
    caplog.set_level(logging.INFO, logger="hermes_state")
    diag.note_write(0.0, 0.1, print, tmp_path / "none.db")
    diag._window.t0 -= 5
    diag.note_write(0.0, 0.1, print, tmp_path / "none.db")
    assert "wal_mb=-1.0" in caplog.text


def test_lease_in_transaction_warns_with_site(monkeypatch, caplog):
    monkeypatch.setenv("HERMES_SQLITE_WAL_DIAG", "1")
    caplog.set_level(logging.WARNING, logger="hermes_state")

    def borrow():
        diag.lease_begin()

    borrow()
    assert len(diag._leases) == 1
    diag.lease_end(_Conn(in_transaction=True))
    assert not diag._leases
    assert "in_transaction=True" in caplog.text and "pooled reader lease" in caplog.text


def test_lease_age_over_threshold_warns_and_short_lease_does_not(monkeypatch, caplog):
    monkeypatch.setenv("HERMES_SQLITE_WAL_DIAG", "1")
    monkeypatch.setenv("HERMES_SQLITE_WAL_DIAG_LEASE_WARN_S", "0.05")
    caplog.set_level(logging.WARNING, logger="hermes_state")
    diag.lease_begin()
    diag.lease_end(_Conn())
    assert caplog.text == ""
    diag.lease_begin()
    ident = threading.get_ident()
    started, name, site = diag._leases[ident]
    diag._leases[ident] = (started - 10.0, name, site)  # an old lease, without waiting for the clock
    diag.lease_end(_Conn())
    assert "in_transaction=False" in caplog.text


def test_warning_is_rate_limited(monkeypatch, caplog):
    monkeypatch.setenv("HERMES_SQLITE_WAL_DIAG", "1")
    caplog.set_level(logging.WARNING, logger="hermes_state")
    for _ in range(3):
        diag.lease_begin()
        diag.lease_end(_Conn(True))
    assert caplog.text.count("pooled reader lease") == 1


def test_checkpoint_behind_names_oldest_leases(monkeypatch, caplog):
    monkeypatch.setenv("HERMES_SQLITE_WAL_DIAG", "1")
    caplog.set_level(logging.WARNING, logger="hermes_state")
    diag.note_checkpoint((0, 100, 100), "x.db")
    diag.note_checkpoint((1, 10, 0), "x.db")  # under the frame threshold
    assert caplog.text == ""
    with _lease_cm():
        diag.note_checkpoint((1, 30000, 100), "x.db")
    assert "left 29900 frames" in caplog.text and "oldest open reader leases" in caplog.text
    assert "test_state_diag.py" in caplog.text


@pytest.mark.parametrize("result", [None, (), ("a", "b", "c"), (1,)])
def test_checkpoint_garbage_is_ignored(monkeypatch, caplog, result):
    monkeypatch.setenv("HERMES_SQLITE_WAL_DIAG", "1")
    diag.note_checkpoint(result, "x.db")
    assert caplog.text == ""


def test_env_float_clamps_and_rejects(monkeypatch):
    monkeypatch.setenv("HERMES_SQLITE_METRICS_INTERVAL_S", "0.001")
    assert diag._interval_s() == 1.0
    monkeypatch.setenv("HERMES_SQLITE_METRICS_INTERVAL_S", "nan")
    assert diag._interval_s() == 60.0
    monkeypatch.setenv("HERMES_SQLITE_METRICS_INTERVAL_S", "x")
    assert diag._interval_s() == 60.0
    monkeypatch.setenv("HERMES_SQLITE_METRICS_INTERVAL_S", "99999")
    assert diag._interval_s() == 3600.0


def _holder(tmp_path):
    from persistence.sqlite._holder import StoreHolder
    return closing(StoreHolder(tmp_path / "state.db"))


def test_holder_write_path_emits_metrics(monkeypatch, caplog, tmp_path):
    monkeypatch.setenv("HERMES_SQLITE_METRICS", "1")
    monkeypatch.setenv("HERMES_SQLITE_METRICS_INTERVAL_S", "1")
    caplog.set_level(logging.INFO, logger="hermes_state")
    with _holder(tmp_path) as db:
        db._execute_write(lambda c: c.execute("CREATE TABLE IF NOT EXISTS diag_t (x)"))
        assert diag._window is not None
        diag._window.t0 -= 5
        db._execute_write(lambda c: c.execute("INSERT INTO diag_t VALUES (1)"))
    assert any(r.getMessage().startswith("sqlite_metrics") for r in caplog.records)


def test_holder_reader_returned_in_transaction_is_reported(monkeypatch, caplog, tmp_path):
    monkeypatch.setenv("HERMES_SQLITE_WAL_DIAG", "1")
    caplog.set_level(logging.WARNING, logger="hermes_state")
    with _holder(tmp_path) as db:
        with db._read_ctx(pooled_only=True) as conn:
            if conn is None:
                pytest.skip("no pooled reader on this store")
            conn.execute("BEGIN")
            conn.execute("SELECT 1").fetchall()
        assert not diag._leases
    assert "in_transaction=True" in caplog.text


def test_holder_checkpoint_reports_to_diag(monkeypatch, tmp_path):
    import persistence.sqlite._holder as holder_mod
    seen = []
    monkeypatch.setattr(holder_mod._diag, "note_checkpoint", lambda result, path: seen.append(result))
    with _holder(tmp_path) as db:
        db._execute_write(lambda c: c.execute("CREATE TABLE IF NOT EXISTS diag_t (x)"))
        db._try_wal_checkpoint()
    assert seen and len(tuple(seen[-1])) == 3


def test_holder_default_path_has_no_diag_state(tmp_path):
    with _holder(tmp_path) as db:
        db._execute_write(lambda c: c.execute("CREATE TABLE IF NOT EXISTS diag_t (x)"))
        with db._read_ctx():
            pass
    assert diag._window is None and not diag._leases
