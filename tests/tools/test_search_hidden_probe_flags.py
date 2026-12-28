"""CF-120: the completeness probe must honour .rgignore/.ignore (use --no-ignore-vcs, not --no-ignore)
and be time-bounded, so one content search does not pay a second unbounded full-tree walk."""
import inspect
import shutil
import subprocess

import pytest

from tools.builtin.files import search as search_mod


def test_probe_flags_and_bound_in_source():
    src = inspect.getsource(search_mod)
    assert "--hidden --no-ignore-vcs --count --with-filename" in src
    assert "--hidden --no-ignore --count" not in src
    assert "timeout=30, shell_prefix" not in src


@pytest.mark.skipif(shutil.which("rg") is None, reason="rg not installed")
def test_no_ignore_vcs_keeps_gitignored_but_honours_rgignore(tmp_path):
    (tmp_path / "keep.txt").write_text("needle\n")
    (tmp_path / ".gitignore").write_text("gi.txt\n")
    (tmp_path / "gi.txt").write_text("needle\n")
    (tmp_path / "heavy").mkdir()
    (tmp_path / "heavy" / "big.txt").write_text("needle\n")
    (tmp_path / ".rgignore").write_text("/heavy/\n")
    out = subprocess.run(
        ["rg", "--hidden", "--no-ignore-vcs", "--count", "--with-filename", "-e", "needle", "--", str(tmp_path)],
        capture_output=True, text=True,
    ).stdout
    assert "keep.txt" in out and "gi.txt" in out  # gitignored files are still checked
    assert "big.txt" not in out                    # .rgignore is honoured
