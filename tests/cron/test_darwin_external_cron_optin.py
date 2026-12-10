"""CF-DARWIN-EXT-CRON: opt-in external cron workers on macOS (default unchanged)."""
import inspect

import cron.scheduler as sched


def test_patch_marker_present():
    src = inspect.getsource(sched._launch_external_cron_worker)
    assert "CF-DARWIN-EXT-CRON" in src
    assert "external_workers_darwin" in src


def test_default_allowlist_keeps_in_process(monkeypatch):
    # Empty/missing allowlist must fall through to upstream dispatch (in_process on darwin).
    from gateway import systemd_scope
    d = systemd_scope.restart_safe_gateway_child_argv(
        ["x"], unit_suffix="t", require_restart_safe_scope=False)
    if not systemd_scope._IS_LINUX:
        assert d.mode == "in_process"
