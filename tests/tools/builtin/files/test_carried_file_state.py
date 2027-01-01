"""Regression tests for locally carried file-tool invariants after upstream's
tools/builtin/files/* relocation."""

from __future__ import annotations

import importlib
import json
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tools.builtin.files import state as file_state
from tools.builtin.files import tracking as ftrt
from tools.builtin.files.models import SearchResult
from tools.builtin.files.tool import (
    _get_file_ops,
    _redact_mutation_result_dict,
    migrate_file_ops_state,
    patch_tool,
    read_file_tool,
    write_file_tool,
)


def test_migrate_task_transfers_reads_and_writer_claims_without_self_sibling_block(tmp_path):
    p = tmp_path / "rotated.txt"
    p.write_text("v1\n", encoding="utf-8")
    rp = os.path.realpath(p)
    assert "error" not in json.loads(read_file_tool(path=str(p), task_id="sess_parent"))
    assert "error" not in json.loads(write_file_tool(path=str(p), content="v2\n", task_id="sess_parent"))

    migrate_file_ops_state("sess_parent", "sess_child")
    assert file_state.check_stale("sess_child", rp) is None
    assert file_state.check_stale("sess_parent", rp) is None

    w_mid = json.loads(write_file_tool(path=str(p), content="v2_mid\n", task_id="sess_parent"))
    assert "error" not in w_mid
    assert "_warning" not in w_mid
    assert file_state.check_stale("sess_child", rp) is None

    w_child = json.loads(write_file_tool(path=str(p), content="v3\n", task_id="sess_child"))
    assert "error" not in w_child
    assert "_warning" not in w_child


def test_terminal_lifecycle_cache_invalidation_preserves_write_baselines(tmp_path):
    from terminal_backends.lifecycle import _clear_file_ops_cache

    p = tmp_path / "survive_reap.txt"
    p.write_text("initial\n", encoding="utf-8")
    assert "error" not in json.loads(read_file_tool(path=str(p), task_id="sess_active"))
    _clear_file_ops_cache("sess_active")

    w_after = json.loads(write_file_tool(path=str(p), content="updated after reap\n", task_id="sess_active"))
    assert "error" not in w_after


def test_persist_disabled_fork_cleans_up_without_polluting_parent(tmp_path):
    from agent.chat_completion_helpers import cleanup_task_resources

    p = tmp_path / "fork_read.txt"
    p.write_text("hello\n", encoding="utf-8")
    assert "error" not in json.loads(read_file_tool(path=str(p), task_id="fork_uuid_1"))
    fork = SimpleNamespace(
        session_id="parent_sess_1",
        _persist_disabled=True,
        verbose_logging=False,
    )
    with patch("agent.chat_completion_helpers.cleanup_vm"), patch("agent.chat_completion_helpers.cleanup_browser"):
        cleanup_task_resources(fork, "fork_uuid_1")

    assert file_state.known_reads("fork_uuid_1") == []
    assert file_state.known_reads("parent_sess_1") == []


def test_module_reload_preserves_ledger_and_read_tracker_identity(tmp_path):
    p = tmp_path / "reload_keep.py"
    p.write_text("x = 1\n", encoding="utf-8")
    assert "error" not in json.loads(read_file_tool(path=str(p), task_id="reload_sess"))
    ledger_before = file_state.get_ledger()
    tracker_before = ftrt._read_tracker

    importlib.reload(file_state)
    importlib.reload(ftrt)

    assert file_state.get_ledger() is ledger_before
    assert ftrt._read_tracker is tracker_before
    rp = os.path.realpath(p)
    assert rp in file_state.known_reads("reload_sess")


def test_patch_and_write_redact_diff_error_and_lint(tmp_path, monkeypatch):
    hermes_home = tmp_path / "home"
    hermes_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    synth = "tok_test_" + ("X" * 32)
    gkey = "AI" + "za" + ("A" * 35)
    php_file = tmp_path / "profile.php"
    php_file.write_text(
        f"<?php\nif ($ok) {{\n    $g = new Googl('{gkey}');\n    echo 1;\n}}\n",
        encoding="utf-8",
    )
    patched = json.loads(
        patch_tool(
            mode="replace",
            path=str(php_file),
            old_string="if ($ok) {\n    $g = new Googl('placeholder');\n    echo 1;\n}",
            new_string="if ($ok) {\n    echo 1;\n}",
            task_id="secret-patch",
        )
    )
    assert patched["success"] is True
    assert gkey not in patched["diff"]
    assert "«redacted:AIza…»" in patched["diff"]

    php_file.write_text(
        f"<?php\nfunction connect_db() {{\n    $k = '{gkey}';\n    return $k;\n}}\n",
        encoding="utf-8",
    )
    failed = json.loads(
        patch_tool(
            mode="replace",
            path=str(php_file),
            old_string="function connect_db($arg) {\n    $k = 'wrong_literal';\n    return $k;\n}",
            new_string="function connect_db($arg) {\n    return null;\n}",
            task_id="secret-patch-err",
        )
    )
    assert failed.get("success") is not True
    assert "Did you mean" in failed.get("error", "")
    assert gkey not in failed.get("error", "")
    assert "«redacted:AIza…»" in failed.get("error", "")

    bad_yaml = tmp_path / "broken.yaml"
    refused = json.loads(
        write_file_tool(
            path=str(bad_yaml),
            content=f"key: '{gkey}\n  broken: [\n",
            task_id="secret-write-err",
        )
    )
    assert gkey not in json.dumps(refused)

    aux = {"warning": f"warn {gkey}", "note": f"note {synth}"}
    _redact_mutation_result_dict(aux, secret_file=True)
    assert gkey not in aux["warning"] and "«redacted:AIza…»" in aux["warning"]


def test_cf58_patch_recovery_hints_for_redaction_partial_read_and_second_miss(tmp_path):
    path = tmp_path / "partial.txt"
    path.write_text("".join(f"line_{i} = {i}\n" for i in range(1, 21)), encoding="utf-8")
    task = "cf58-hints-task"
    read_file_tool(path=str(path), offset=1, limit=5, task_id=task)

    miss1 = json.loads(
        patch_tool(
            mode="replace",
            path=str(path),
            old_string="token = [CREDIT_CARD]\n",
            new_string="token = 1\n",
            task_id=task,
        )
    )
    assert "view-layer redaction placeholder" in miss1.get("_redaction_warning", "")
    assert "1-5" in miss1.get("_coverage_hint", "")

    miss2 = json.loads(
        patch_tool(
            mode="replace",
            path=str(path),
            old_string="line_15 = 999\n",
            new_string="line_15 = 150\n",
            task_id=task,
        )
    )
    assert "failure #2" in miss2.get("_hint", "")


def test_dash_prefixed_pattern_and_timeout_skips_hint(tmp_path, monkeypatch):
    (tmp_path / "flags.txt").write_text("run --check now\n", encoding="utf-8")
    ops = _get_file_ops(task_id="t-carried-search")
    res = ops.search("--check|healthcheck|HEALTHCHECK", path=str(tmp_path), target="content")
    assert res.error is None, f"dash-prefixed pattern failed as flag: {res.error}"
    assert len(res.matches) == 1

    called = []
    monkeypatch.setattr(
        ops.searcher,
        "_search_with_rg",
        lambda *a, **k: SearchResult(total_count=0, truncated=True, limit_reason="search_timeout"),
    )
    monkeypatch.setattr(ops.searcher, "_zero_match_probe", lambda *a, **k: (called.append(True) or "SENTINEL_HINT"))
    r = ops.search("token_alpha", path=str(tmp_path), target="content")
    assert r.limit_reason == "search_timeout"
    assert not called, "zero-match probe must not run after primary search timeout"
