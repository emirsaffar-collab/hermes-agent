"""Regression tests for snapshotting and cleaning up read-only sealed releases (RCA 2026-12-16)."""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from pm.environment import _fresh_build, _make_tree_removable
from pm.workspace import _ensure_tree_writable, _generate_pyproject


def _seal_tree(root: Path) -> None:
    """Apply hermes-release.sh-style read-only sealing (0555 dirs, 0444 files)."""
    for dirpath, dirnames, filenames in os.walk(root, topdown=False, followlinks=False):
        dp = Path(dirpath)
        for name in filenames:
            p = dp / name
            if not p.is_symlink():
                os.chmod(p, 0o444)
        for name in dirnames:
            p = dp / name
            if not p.is_symlink():
                os.chmod(p, 0o555)
    os.chmod(root, 0o555)


def _unseal_tree(root: Path) -> None:
    if not root.exists():
        return
    os.chmod(root, 0o755)
    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        dp = Path(dirpath)
        for name in dirnames:
            p = dp / name
            if not p.is_symlink():
                os.chmod(p, 0o755)
        for name in filenames:
            p = dp / name
            if not p.is_symlink():
                os.chmod(p, 0o644)


def test_generate_pyproject_succeeds_from_sealed_readonly_core_and_plugin(tmp_path: Path) -> None:
    core = tmp_path / "sealed-core"
    (core / "pkg").mkdir(parents=True)
    (core / "pkg" / "__init__.py").write_text("X = 1\n", encoding="utf-8")
    (core / "pyproject.toml").write_text(
        '[build-system]\nrequires = ["setuptools"]\nbuild-backend = "setuptools.build_meta"\n'
        '[project]\nname = "hermes-agent"\nversion = "0.1.0"\nrequires-python = ">=3.11"\n'
        '[tool.setuptools.packages.find]\nwhere = ["."]\ninclude = ["pkg*"]\n',
        encoding="utf-8",
    )

    plugin = tmp_path / "sealed-plugin"
    (plugin / "mod").mkdir(parents=True)
    (plugin / "mod" / "__init__.py").write_text("Y = 2\n", encoding="utf-8")
    (plugin / "plugin.yaml").write_text("name: sealed-plugin\nversion: 0.1.0\n", encoding="utf-8")
    (plugin / "pyproject.toml").write_text(
        '[project]\nname = "sealed-plugin"\nversion = "0.1.0"\ndependencies = ["typing-extensions>=4.0"]\n',
        encoding="utf-8",
    )

    _seal_tree(core)
    _seal_tree(plugin)
    try:
        ws = tmp_path / "workspace"
        _generate_pyproject([plugin], ws, source=core, python=Path(sys.executable), extras=())

        ws_pyproject = ws / "pyproject.toml"
        assert ws_pyproject.is_file()
        assert os.stat(ws_pyproject).st_mode & stat.S_IWUSR
        assert os.stat(ws / "pkg").st_mode & stat.S_IWUSR
        assert os.stat(ws / "pkg" / "__init__.py").st_mode & stat.S_IWUSR

        # Sealed source must remain untouched (0444 / 0555)
        assert stat.S_IMODE(os.stat(core / "pyproject.toml").st_mode) == 0o444
        assert stat.S_IMODE(os.stat(core / "pkg").st_mode) == 0o555
    finally:
        _unseal_tree(core)
        _unseal_tree(plugin)


def test_ensure_tree_writable_does_not_follow_symlinks(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("keep-readonly\n", encoding="utf-8")
    os.chmod(outside, 0o444)

    outside_dir = tmp_path / "outside-dir"
    outside_dir.mkdir()
    outside_nested = outside_dir / "nested.txt"
    outside_nested.write_text("keep-readonly-dir\n", encoding="utf-8")
    os.chmod(outside_nested, 0o444)
    os.chmod(outside_dir, 0o555)

    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "link_file").symlink_to(outside)
    (snap / "link_dir").symlink_to(outside_dir)

    try:
        _ensure_tree_writable(snap)
        assert stat.S_IMODE(os.lstat(outside).st_mode) == 0o444
        assert stat.S_IMODE(os.lstat(outside_dir).st_mode) == 0o555
        _make_tree_removable(snap)
        assert stat.S_IMODE(os.lstat(outside).st_mode) == 0o444
        assert stat.S_IMODE(os.lstat(outside_dir).st_mode) == 0o555
    finally:
        os.chmod(outside, 0o644)
        os.chmod(outside_dir, 0o755)
        os.chmod(outside_nested, 0o644)


def test_fresh_build_cleanup_removes_readonly_subdirs_completely(tmp_path: Path) -> None:
    dest = tmp_path / "env-out"
    fake_env = SimpleNamespace(
        destination=dest,
        create=lambda: None,
        check=lambda _lock: None,
    )

    with pytest.raises(RuntimeError, match="boom"):
        with _fresh_build(fake_env, sealed=False):  # type: ignore[arg-type]
            sub = dest / "workspace" / "nested" / "deep"
            sub.mkdir(parents=True)
            f = sub / "file.py"
            f.write_text("pass\n", encoding="utf-8")
            os.chmod(f, 0o444)
            os.chmod(sub, 0o555)
            os.chmod(dest / "workspace" / "nested", 0o555)
            os.chmod(dest / "workspace", 0o555)
            raise RuntimeError("boom")

    assert not dest.exists(), f"stale read-only build dir remained: {list(dest.rglob('*'))}"
