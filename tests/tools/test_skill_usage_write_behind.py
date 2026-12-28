"""HERMES_SKILL_USAGE_WRITE_BEHIND_S: flag-off parity, ordered additive flush, failure retention, hooks."""
from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

TS_FIELDS = ("last_used_at", "last_viewed_at", "created_at", "last_patched_at", "first_seen_at")


@pytest.fixture
def su(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "skills").mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_SKILL_USAGE_WRITE_BEHIND_S", raising=False)
    import tools.skill_usage as mod
    importlib.reload(mod)
    monkeypatch.setattr(mod, "_prune_builtins_enabled", lambda: False)
    mod._reset_write_behind_for_tests()
    yield mod
    mod._reset_write_behind_for_tests()


def _norm(rec):
    return {k: (None if k in TS_FIELDS else v) for k, v in rec.items()}


def _file(mod):
    p = mod._usage_file()
    return json.loads(p.read_text()) if p.exists() else {}


@pytest.mark.parametrize("raw", ["", "abc", "0", "-3", "nan"])
def test_invalid_values_leave_it_off(su, monkeypatch, raw):
    monkeypatch.setenv("HERMES_SKILL_USAGE_WRITE_BEHIND_S", raw)
    assert su._write_behind_s() == 0.0


def test_value_is_clamped(su, monkeypatch):
    monkeypatch.setenv("HERMES_SKILL_USAGE_WRITE_BEHIND_S", "1")
    assert su._write_behind_s() == 5.0
    monkeypatch.setenv("HERMES_SKILL_USAGE_WRITE_BEHIND_S", "99999")
    assert su._write_behind_s() == 600.0


def test_flag_off_writes_immediately_and_starts_no_timer(su):
    su.bump_view("s1")
    su.bump_use("s1")
    rec = _file(su)["s1"]
    assert rec["view_count"] == 1 and rec["use_count"] == 1
    assert su._wb_timer is None and not su._wb_pending


def test_flag_on_buffers_then_flush_applies_in_order(su, monkeypatch):
    monkeypatch.setenv("HERMES_SKILL_USAGE_WRITE_BEHIND_S", "60")
    seen = []
    monkeypatch.setattr(su, "_emit_skill_lifecycle",
                        lambda name, action, record=None, **kw: seen.append((name, action, dict(record or {}), kw)))
    for _ in range(3):
        su.bump_view("s1")
    su.bump_use("s1", task_id="t1", session_id="x1")
    su.bump_use("s1", task_id="t2", session_id="x2")
    assert _file(su) == {} and su._wb_timer is not None
    assert su.flush_write_behind() == 1
    rec = _file(su)["s1"]
    assert rec["view_count"] == 3 and rec["use_count"] == 2
    assert rec["last_viewed_at"] and rec["last_used_at"]
    assert [(e[2]["use_count"], e[2]["reused"]) for e in seen] == [(1, False), (2, True)]
    assert [e[3]["task_id"] for e in seen] == ["t1", "t2"]
    assert su.flush_write_behind() == 0


def test_sequence_matches_flag_off_with_a_patch_in_between(su, monkeypatch):
    def run():
        su.bump_use("s1")
        su.bump_view("s1")
        su.bump_patch("s1")
        su.bump_use("s1")
        su.bump_use("s1")
        su.bump_view("s1")
        su.flush_write_behind()
        return _norm(_file(su)["s1"])

    off = run()
    (su._usage_file()).unlink()
    su._reset_write_behind_for_tests()
    monkeypatch.setenv("HERMES_SKILL_USAGE_WRITE_BEHIND_S", "60")
    on = run()
    assert on == off
    assert on["use_count"] == 3 and on["view_count"] == 2 and on["patch_count"] == 1


def test_merge_is_additive_with_an_external_writer(su, monkeypatch):
    monkeypatch.setenv("HERMES_SKILL_USAGE_WRITE_BEHIND_S", "60")
    su.bump_view("s1")
    su.bump_view("s1")
    su._usage_file().write_text(json.dumps({"s1": {"view_count": 10, "use_count": 4}, "other": {"view_count": 1}}))
    su.flush_write_behind()
    data = _file(su)
    assert data["s1"]["view_count"] == 12 and data["s1"]["use_count"] == 4 and data["other"]["view_count"] == 1


def test_failed_save_keeps_the_counts_and_retries_once(su, monkeypatch):
    monkeypatch.setenv("HERMES_SKILL_USAGE_WRITE_BEHIND_S", "60")
    su.bump_view("s1")
    su.bump_use("s1")
    real = su.save_usage
    monkeypatch.setattr(su, "save_usage", lambda data: False)
    assert su.flush_write_behind() == 0
    assert "s1" in su._wb_pending and _file(su) == {}
    su.bump_view("s1")  # arrives while the failed batch is back in the buffer
    monkeypatch.setattr(su, "save_usage", real)
    assert su.flush_write_behind() == 1
    rec = _file(su)["s1"]
    assert rec["view_count"] == 2 and rec["use_count"] == 1
    assert su.flush_write_behind() == 0


def test_damaged_sidecar_is_not_overwritten(su, monkeypatch):
    monkeypatch.setenv("HERMES_SKILL_USAGE_WRITE_BEHIND_S", "60")
    su._usage_file().write_text("{not json")
    su.bump_view("s1")
    assert su.flush_write_behind() == 0
    assert su._usage_file().read_text() == "{not json" and "s1" in su._wb_pending


def test_lifecycle_write_flushes_that_skill_first(su, monkeypatch):
    monkeypatch.setenv("HERMES_SKILL_USAGE_WRITE_BEHIND_S", "60")
    su.bump_view("s1")
    su.bump_use("s1")
    su.bump_patch("s1")
    assert "s1" not in su._wb_pending
    rec = _file(su)["s1"]
    assert rec["view_count"] == 1 and rec["use_count"] == 1 and rec["patch_count"] == 1


def test_overflow_events_still_count(su, monkeypatch):
    monkeypatch.setenv("HERMES_SKILL_USAGE_WRITE_BEHIND_S", "60")
    monkeypatch.setattr(su, "_WB_MAX_USE_EVENTS", 3)
    monkeypatch.setattr(su, "_emit_skill_lifecycle", lambda *a, **k: None)
    for _ in range(7):
        su.bump_use("s1")
    su.flush_write_behind()
    assert _file(su)["s1"]["use_count"] == 7


def test_empty_name_is_ignored(su, monkeypatch):
    monkeypatch.setenv("HERMES_SKILL_USAGE_WRITE_BEHIND_S", "60")
    su.bump_view("")
    su.bump_use("")
    assert not su._wb_pending and su._wb_timer is None


# --- Hermes review 60, Q3 ---------------------------------------------------------------------------------------

def test_forget_drops_buffered_counts_so_a_flush_cannot_resurrect_the_row(su, monkeypatch):
    monkeypatch.setenv("HERMES_SKILL_USAGE_WRITE_BEHIND_S", "60")
    su.bump_view("gone")
    su.bump_use("gone")
    su.bump_view("kept")
    su.forget("gone")
    assert "gone" not in su._wb_pending and "kept" in su._wb_pending
    su.flush_write_behind()
    data = _file(su)
    assert "gone" not in data and data["kept"]["view_count"] == 1


def test_forget_deletes_a_row_that_was_already_flushed(su, monkeypatch):
    monkeypatch.setenv("HERMES_SKILL_USAGE_WRITE_BEHIND_S", "60")
    su.bump_view("gone")
    su.flush_write_behind()
    assert "gone" in _file(su)
    su.forget("gone")
    assert "gone" not in _file(su)


def test_forget_waits_for_an_inflight_flush_then_deletes(su, monkeypatch):
    """A flush that already took the batch must finish before forget() deletes, so the row stays deleted."""
    import threading
    monkeypatch.setenv("HERMES_SKILL_USAGE_WRITE_BEHIND_S", "60")
    su.bump_view("gone")
    entered, release = threading.Event(), threading.Event()
    real = su.save_usage

    def slow_save(data):
        entered.set()
        assert release.wait(5)
        return real(data)

    monkeypatch.setattr(su, "save_usage", slow_save)
    flusher = threading.Thread(target=su.flush_write_behind)
    flusher.start()
    assert entered.wait(5)  # the batch is popped and the save is in flight
    forgetter = threading.Thread(target=su.forget, args=("gone",))
    forgetter.start()
    forgetter.join(0.2)
    assert forgetter.is_alive()  # blocked behind the in-flight flush
    release.set()
    flusher.join(5)
    forgetter.join(5)
    assert not flusher.is_alive() and not forgetter.is_alive()
    assert "gone" not in _file(su)


def test_requeue_keeps_the_count_of_uses_squeezed_out_by_the_cap(su, monkeypatch):
    monkeypatch.setenv("HERMES_SKILL_USAGE_WRITE_BEHIND_S", "60")
    cap = su._WB_MAX_USE_EVENTS
    for _ in range(cap):
        su.bump_use("s1")
    real = su.save_usage
    monkeypatch.setattr(su, "save_usage", lambda data: False)
    assert su.flush_write_behind() == 0  # the whole batch goes back
    for _ in range(10):
        su.bump_use("s1")  # arrives while the failed batch was out
    monkeypatch.setattr(su, "save_usage", real)
    assert su.flush_write_behind() == 1
    assert _file(su)["s1"]["use_count"] == cap + 10


def test_timer_is_started_outside_the_buffer_lock(su, monkeypatch):
    import threading
    monkeypatch.setenv("HERMES_SKILL_USAGE_WRITE_BEHIND_S", "60")
    seen = []
    real_start = threading.Timer.start

    def spy(self):
        seen.append(su._wb_lock.locked())
        return real_start(self)

    monkeypatch.setattr(threading.Timer, "start", spy)
    su.bump_view("s1")
    assert seen == [False]


def test_timer_that_cannot_start_never_breaks_the_caller_and_is_retried(su, monkeypatch):
    import threading
    monkeypatch.setenv("HERMES_SKILL_USAGE_WRITE_BEHIND_S", "60")
    real_start = threading.Timer.start

    def boom(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Timer, "start", boom)
    su.bump_view("s1")  # must not raise into skill_view
    assert su._wb_timer is None and su._wb_pending["s1"]["views"] == 1
    monkeypatch.setattr(threading.Timer, "start", real_start)
    su.bump_view("s1")  # the next event arms a timer again
    assert su._wb_timer is not None and su._wb_pending["s1"]["views"] == 2


def test_write_behind_pending_reports_the_buffer(su, monkeypatch):
    assert su.write_behind_pending() is False
    su.bump_view("s1")  # flag off: written straight through
    assert su.write_behind_pending() is False
    monkeypatch.setenv("HERMES_SKILL_USAGE_WRITE_BEHIND_S", "60")
    su.bump_view("s1")
    assert su.write_behind_pending() is True


def test_hard_exit_flush_writes_the_buffer(su, monkeypatch):
    """os._exit skips atexit, so flush_before_hard_exit (called by the gateway's graceful stop) must write the counts."""
    from hermes_cli.observability import shared_metrics_process as smp
    monkeypatch.setenv("HERMES_SKILL_USAGE_WRITE_BEHIND_S", "60")
    su.bump_view("s1")
    su.bump_use("s1")
    assert smp.flush_before_hard_exit(timeout_s=3.0) is True
    rec = _file(su)["s1"]
    assert rec["view_count"] == 1 and rec["use_count"] == 1
    assert su.write_behind_pending() is False


def test_hard_exit_flush_leaves_the_usage_module_alone_when_nothing_is_buffered(su, monkeypatch):
    from hermes_cli.observability import shared_metrics_process as smp
    calls = []
    monkeypatch.setattr(su, "flush_write_behind", lambda *a, **k: calls.append(1))
    assert smp.flush_before_hard_exit(timeout_s=3.0) is True
    assert calls == []
