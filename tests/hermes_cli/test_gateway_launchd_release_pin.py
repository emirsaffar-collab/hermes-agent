"""Boundary-1 release-pin protection tests for hermes_cli.gateway_launchd."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import pytest

from hermes_cli import gateway_launchd


RELEASE_SHA = "a" * 40


def _fake_gw(tmp_path: Path, project_root: Path, plist_path: Path):
    return SimpleNamespace(
        PROJECT_ROOT=project_root,
        get_hermes_home=lambda: tmp_path,
        get_launchd_plist_path=lambda: plist_path,
        get_launchd_label=lambda: "ai.hermes.gateway",
        launchd_plist_is_current=lambda: False,
        generate_launchd_plist=lambda: "<plist>WORKSPACE_REVERTED</plist>",
        _prepare_service_launcher=lambda: None,
        _launchd_domain=lambda: "gui/501",
        _launchctl_label_supervising_process=lambda label: False,
        print_error=lambda msg: None,
    )


def _write_release_plist(tmp_path: Path) -> Path:
    rel_dir = tmp_path / "releases" / RELEASE_SHA / ".hermes" / "bin"
    rel_dir.mkdir(parents=True, exist_ok=True)
    plist = tmp_path / "ai.hermes.gateway.plist"
    plist.write_text(
        f"<plist><string>{tmp_path.resolve()}/releases/{RELEASE_SHA}/.hermes/bin/hermes gateway run</string></plist>",
        encoding="utf-8",
    )
    return plist


def test_workspace_cli_refuses_rewrite_of_release_pinned_plist(tmp_path, monkeypatch):
    plist = _write_release_plist(tmp_path)
    original = plist.read_text(encoding="utf-8")
    ws_root = tmp_path / "hermes-agent"
    ws_root.mkdir()
    monkeypatch.delenv("HERMES_ALLOW_WORKSPACE_REVERT", raising=False)
    monkeypatch.setattr(gateway_launchd, "_gw", lambda: _fake_gw(tmp_path, ws_root, plist))

    assert gateway_launchd._installed_plist_pins_active_release() is True
    assert gateway_launchd._rewrite_stale_launchd_plist() is False
    assert plist.read_text(encoding="utf-8") == original


def test_workspace_cli_install_force_refuses_overwrite_of_release_pinned_plist(tmp_path, monkeypatch):
    plist = _write_release_plist(tmp_path)
    original = plist.read_text(encoding="utf-8")
    ws_root = tmp_path / "hermes-agent"
    ws_root.mkdir()
    monkeypatch.delenv("HERMES_ALLOW_WORKSPACE_REVERT", raising=False)
    monkeypatch.setattr(gateway_launchd, "_gw", lambda: _fake_gw(tmp_path, ws_root, plist))
    from hermes_cli import gateway_service_owner
    monkeypatch.setattr(gateway_service_owner, "definition_belongs_to_home", lambda *a, **kw: True)

    with pytest.raises(SystemExit) as exc:
        gateway_launchd.launchd_install(force=True, start_now=False)
    assert exc.value.code == 1
    assert plist.read_text(encoding="utf-8") == original


def test_release_cli_is_allowed_to_update_release_pinned_plist(tmp_path, monkeypatch):
    plist = _write_release_plist(tmp_path)
    next_rel = tmp_path / "releases" / ("b" * 40)
    next_rel.mkdir(parents=True)
    monkeypatch.delenv("HERMES_ALLOW_WORKSPACE_REVERT", raising=False)
    gw = _fake_gw(tmp_path, next_rel, plist)
    gw.generate_launchd_plist = lambda: f"<plist>{next_rel.resolve()}/.hermes/bin/hermes</plist>"
    monkeypatch.setattr(gateway_launchd, "_gw", lambda: gw)
    from hermes_cli import gateway_service_owner
    monkeypatch.setattr(gateway_service_owner, "definition_belongs_to_home", lambda *a, **kw: True)
    monkeypatch.setattr(gateway_service_owner, "refuse_temp_home_service_write", lambda *a, **kw: False)

    assert gateway_launchd._installed_plist_pins_active_release() is False
    assert gateway_launchd._rewrite_stale_launchd_plist() is True
    assert str(next_rel.resolve()) in plist.read_text(encoding="utf-8")
