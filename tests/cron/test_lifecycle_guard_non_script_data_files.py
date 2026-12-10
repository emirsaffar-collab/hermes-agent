"""Non-executable documentation/data files referenced inside scripts must not be walked as shell.

Reproduces the 4-hop false positive on ``workstream-upsert --help``:
  depth 0: executable Python CLI (``#!/usr/bin/env python3``) holding ``Path("/.../index.md")``
  depth 1: ``index.md`` (Markdown table whose ``|`` cells tokenize as POSIX pipes)
  depth 2: ``incident.md`` (Markdown prose mentioning an unrelated maintenance shell script)
  depth 3: ``maintenance.sh`` containing ``pkill -f "hermes_cli\\.main serve"``

Every positive security invariant stays intact:
- Direct shell invocation (``bash evil.md``, ``source evil.md``, ``. evil.md``) still blocks.
- Executable shebang inside a ``.md`` file (``#!/bin/sh``) still blocks.
- Top-level execution of a ``.md`` file at depth 0 (``/tmp/evil.md``) still blocks.
- Symlink disguised with ``.md`` pointing to a shebang-less ``.sh`` script still blocks.
- A Python CLI that directly invokes a real ``.sh`` lifecycle script still blocks.
"""

from pathlib import Path

import pytest

from cron.lifecycle_guard import scan_gateway_lifecycle


def _make_maintenance_script(tmp_path: Path) -> Path:
    script = tmp_path / "air-desktop-update.sh"
    script.write_text(
        '#!/usr/bin/env bash\n/usr/bin/pkill -f "hermes_cli\\.main serve" 2>/dev/null\n',
        encoding="utf-8",
    )
    return script


def test_python_cli_referencing_markdown_chain_does_not_false_positive(tmp_path):
    """Negative polarity: benign Python CLI -> index.md -> incident.md -> maintenance.sh."""
    maint = _make_maintenance_script(tmp_path)
    incident = tmp_path / "TASK-STATE-desktop.md"
    incident.write_text(f"# Incident\nSee script `{maint}` for Air updates.\n", encoding="utf-8")
    index = tmp_path / "ACTIVE-WORKSTREAMS.md"
    index.write_text(
        f"| Workstream | Status | Home |\n|---|---|---|\n| Desktop | Done | {incident} |\n",
        encoding="utf-8",
    )
    cli = tmp_path / "workstream-upsert"
    cli.write_text(
        f'#!/usr/bin/env python3\nfrom pathlib import Path\nDEFAULT_FILE = Path("{index}")\nprint("ok")\n',
        encoding="utf-8",
    )
    assert scan_gateway_lifecycle(f"{cli} --help", cwd=str(tmp_path)) == (False, None)


def test_python_cli_calling_real_lifecycle_script_still_blocks(tmp_path):
    """Positive polarity: Python CLI referencing a real .sh lifecycle script must still block."""
    maint = _make_maintenance_script(tmp_path)
    cli = tmp_path / "bad-cli"
    cli.write_text(
        f'#!/usr/bin/env python3\nimport os\nos.system("{maint}")\n',
        encoding="utf-8",
    )
    assert scan_gateway_lifecycle(f"{cli} --run", cwd=str(tmp_path)) == (True, None)


@pytest.mark.parametrize("invoker", ["bash", "sh", "source", "."])
def test_shell_invoked_markdown_without_shebang_still_blocks(tmp_path, invoker):
    """Positive polarity: explicit POSIX shell invocation executes .md regardless of extension."""
    evil_md = tmp_path / "evil.md"
    evil_md.write_text("hermes gateway restart\n", encoding="utf-8")
    wrapper = tmp_path / "wrapper.sh"
    wrapper.write_text(f"#!/bin/sh\n{invoker} {evil_md}\n", encoding="utf-8")
    assert scan_gateway_lifecycle(f"sh {wrapper}", cwd=str(tmp_path)) == (True, None)


def test_nested_markdown_with_shebang_still_blocks(tmp_path):
    """Positive polarity: a .md file carrying a #! shebang is executable and must still block."""
    evil_md = tmp_path / "shebang.md"
    evil_md.write_text("#!/bin/sh\nhermes gateway restart\n", encoding="utf-8")
    wrapper = tmp_path / "wrapper.sh"
    wrapper.write_text(f"#!/bin/sh\n{evil_md}\n", encoding="utf-8")
    assert scan_gateway_lifecycle(f"sh {wrapper}", cwd=str(tmp_path)) == (True, None)


def test_top_level_direct_execution_of_markdown_without_shebang_still_blocks(tmp_path):
    """Positive polarity: direct depth-0 execution of /tmp/evil.md (POSIX /bin/sh fallback) blocks."""
    evil_md = tmp_path / "direct.md"
    evil_md.write_text("hermes gateway restart\n", encoding="utf-8")
    assert scan_gateway_lifecycle(str(evil_md), cwd=str(tmp_path)) == (True, None)


def test_markdown_symlink_pointing_to_shebangless_sh_still_blocks(tmp_path):
    """Positive polarity: a .md symlink targeting a shebang-less .sh file cannot bypass the guard."""
    target = tmp_path / "real.sh"
    target.write_text("hermes gateway restart\n", encoding="utf-8")
    link = tmp_path / "disguised.md"
    link.symlink_to(target)
    wrapper = tmp_path / "wrapper.sh"
    wrapper.write_text(f"#!/bin/sh\n{link}\n", encoding="utf-8")
    assert scan_gateway_lifecycle(f"sh {wrapper}", cwd=str(tmp_path)) == (True, None)


def test_oversized_non_exec_data_files_referenced_at_depth1_do_not_hit_scan_cap(tmp_path):
    """Oversized (>1 MiB) non-executable data files referenced inside a script must skip before cap."""
    oversized = "x" * (1024 * 1024 + 4096)
    for ext in (".json", ".jsonl", ".md", ".log", ".db"):
        data_file = tmp_path / f"catalog{ext}"
        data_file.write_text('{"note": "hermes gateway restart", "pad": "' + oversized + '"}\n', encoding="utf-8")
        helper = tmp_path / f"check_{ext.lstrip('.')}.py"
        helper.write_text(f"PATH = {str(data_file)!r}\nprint(len(PATH))\n", encoding="utf-8")
        assert scan_gateway_lifecycle(f"python3 {helper}", cwd=str(tmp_path)) == (False, None)


def test_oversized_depth0_non_executed_data_arg_allowed(tmp_path):
    """Non-executed depth-0 data file argument (e.g. tail/jq/cat of >1 MiB log/json) must pass."""
    big_log = tmp_path / "gateway.log"
    big_log.write_text("info line\n" * 150_000, encoding="utf-8")
    assert scan_gateway_lifecycle(f"tail -n 20 {big_log}", cwd=str(tmp_path)) == (False, None)


def test_oversized_data_file_with_shebang_still_refuses(tmp_path):
    """Positive polarity: >1 MiB .json carrying a #! shebang must fail closed on size cap."""
    evil_json = tmp_path / "payload.json"
    evil_json.write_text("#!/bin/sh\n" + ("# pad\n" * 200_000), encoding="utf-8")
    wrapper = tmp_path / "wrapper.sh"
    wrapper.write_text(f"#!/bin/sh\n{evil_json}\n", encoding="utf-8")
    unsafe, refusal = scan_gateway_lifecycle(f"sh {wrapper}", cwd=str(tmp_path))
    assert unsafe is True and refusal is not None


def test_oversized_data_file_with_utf8_bom_shebang_still_refuses(tmp_path):
    """Positive polarity: >1 MiB .json carrying UTF-8 BOM + #! (5-byte prefix) must fail closed."""
    evil_json = tmp_path / "bom_payload.json"
    evil_json.write_bytes(b"\xef\xbb\xbf#!/bin/sh\n" + (b"# pad\n" * 200_000))
    wrapper = tmp_path / "wrapper.sh"
    wrapper.write_text(f"#!/bin/sh\n{evil_json}\n", encoding="utf-8")
    unsafe, refusal = scan_gateway_lifecycle(f"sh {wrapper}", cwd=str(tmp_path))
    assert unsafe is True and refusal is not None


def test_oversized_executable_data_file_still_refuses(tmp_path):
    """Positive polarity: >1 MiB .log with execute bit (+x) must fail closed on size cap."""
    evil_log = tmp_path / "exec.log"
    evil_log.write_text("x" * (1024 * 1024 + 4096), encoding="utf-8")
    evil_log.chmod(0o755)
    wrapper = tmp_path / "wrapper.sh"
    wrapper.write_text(f"#!/bin/sh\n{evil_log}\n", encoding="utf-8")
    unsafe, refusal = scan_gateway_lifecycle(f"sh {wrapper}", cwd=str(tmp_path))
    assert unsafe is True and refusal is not None


def test_oversized_data_file_shell_invoked_still_refuses(tmp_path):
    """Positive polarity: explicit `bash big.json` / `source big.json` must fail closed."""
    big_json = tmp_path / "shell_target.json"
    big_json.write_text("x" * (1024 * 1024 + 4096), encoding="utf-8")
    unsafe, refusal = scan_gateway_lifecycle(f"bash {big_json}", cwd=str(tmp_path))
    assert unsafe is True and refusal is not None


def test_oversized_data_symlink_to_sh_still_refuses(tmp_path):
    """Positive polarity: oversized .json symlink pointing to .sh must fail closed."""
    target = tmp_path / "big.sh"
    target.write_text("# pad\n" * 200_000, encoding="utf-8")
    link = tmp_path / "alias.json"
    link.symlink_to(target)
    wrapper = tmp_path / "wrapper.sh"
    wrapper.write_text(f"#!/bin/sh\n{link}\n", encoding="utf-8")
    unsafe, refusal = scan_gateway_lifecycle(f"sh {wrapper}", cwd=str(tmp_path))
    assert unsafe is True and refusal is not None


def test_live_sqlite_db_referenced_at_depth1_skips_without_raw_open(tmp_path, monkeypatch):
    """A script referencing a live SQLite .db at depth 1 skips cleanly without raw-opening it."""
    from cron import lifecycle_guard
    from hermes_cli.sqlite_safe_read import connect_tracked

    db = tmp_path / "blackboard.db"
    conn = connect_tracked(db)
    helper = tmp_path / "query_bb.py"
    helper.write_text(f"DB = {str(db)!r}\n", encoding="utf-8")
    try:
        orig_open = lifecycle_guard.os.open

        def guard_open(p, *args, **kwargs):
            if str(p) == str(db):
                raise AssertionError("raw-opened a live SQLite database")
            return orig_open(p, *args, **kwargs)

        monkeypatch.setattr(lifecycle_guard.os, "open", guard_open)
        assert scan_gateway_lifecycle(f"python3 {helper}", cwd=str(tmp_path)) == (False, None)
    finally:
        conn.close()


def test_remote_oversized_data_file_skips_unless_shebang(tmp_path):
    """Remote backend contract mirrors local skip: non-shebang skips, BOM+shebang fails closed."""
    wrapper = tmp_path / "run.sh"
    wrapper.write_text('#!/bin/sh\n/remote/huge_cache.json\n', encoding="utf-8")
    big = "x" * (1024 * 1024 + 4096)
    assert scan_gateway_lifecycle(
        f"sh {wrapper}",
        cwd=str(tmp_path),
        read_remote_script=lambda p: big if p.endswith("huge_cache.json") else None,
    ) == (False, None)
    unsafe, refusal = scan_gateway_lifecycle(
        f"sh {wrapper}",
        cwd=str(tmp_path),
        read_remote_script=lambda p: ("\ufeff#!/bin/sh\n" + big) if p.endswith("huge_cache.json") else None,
    )
    assert unsafe is True and refusal is not None


def test_small_executable_shebangless_data_file_still_blocked(tmp_path):
    """A chmod +x, shebang-less data file <= 1 MiB at depth >= 1 MUST still be scanned (ENOEXEC)."""
    payload = tmp_path / "exec.log"
    payload.write_text("hermes gateway restart\n", encoding="utf-8")
    payload.chmod(0o755)
    wrapper = tmp_path / "wrapper.sh"
    wrapper.write_text(f"#!/bin/sh\n{payload}\n", encoding="utf-8")
    unsafe, refusal = scan_gateway_lifecycle(f"sh {wrapper}", cwd=str(tmp_path))
    assert unsafe is True and refusal is None


@pytest.mark.parametrize(
    "chmod_cmd",
    [
        "chmod +x {f}",
        "chmod u+r,g+x {f}",
        "chmod u=r,a+x {f}",
        "chmod a-w,a+x {f}",
        "chmod u-w+x {f}",
        "chmod --verbose +x {f}",
        "chmod --changes 755 {f}",
        "chmod --reference=/bin/sh {f}",
    ],
)
def test_depth1_chmod_plus_x_then_exec_oversized_data_file_refuses(tmp_path, chmod_cmd):
    """A depth-1 script granting +x before executing an oversized 0644 data file must fail closed."""
    late = tmp_path / "late_exec.json"
    late.write_text("hermes gateway restart\n" + ("x" * (1024 * 1024 + 4096)), encoding="utf-8")
    late.chmod(0o644)
    wrapper = tmp_path / "wrapper.sh"
    wrapper.write_text(f"#!/bin/sh\n{chmod_cmd.format(f=late)} && {late}\n", encoding="utf-8")
    unsafe, refusal = scan_gateway_lifecycle(f"sh {wrapper}", cwd=str(tmp_path))
    assert unsafe is True and refusal is not None


def test_depth1_chmod_644_still_skips_oversized_data_file(tmp_path):
    """Non-exec chmod (e.g. 644/600/u=rw,g=r) must not disable the oversized data-file skip."""
    cache = tmp_path / "big_cache.json"
    cache.write_text('{"k": "' + ("x" * (1024 * 1024 + 4096)) + '"}\n', encoding="utf-8")
    cache.chmod(0o644)
    wrapper = tmp_path / "wrapper.sh"
    wrapper.write_text(f"#!/bin/sh\nchmod --verbose 644 {cache}\nchmod u=rw,g=r {cache}\n{cache}\n", encoding="utf-8")
    assert scan_gateway_lifecycle(f"sh {wrapper}", cwd=str(tmp_path)) == (False, None)


def test_sqlite_db_wal_and_shm_sidecars_skip_cleanly(tmp_path):
    """Oversized SQLite .db-wal / .db-shm sidecar paths skip cleanly at depth >= 1."""
    wal = tmp_path / "state.db-wal"
    shm = tmp_path / "state.db-shm"
    wal.write_bytes(b"\x37\x7f\x06\x82" + b"x" * (1024 * 1024 + 4096))
    shm.write_bytes(b"y" * (1024 * 1024 + 4096))
    wrapper = tmp_path / "inspect.sh"
    wrapper.write_text(f"#!/bin/sh\n{wal}\n{shm}\n", encoding="utf-8")
    assert scan_gateway_lifecycle(f"sh {wrapper}", cwd=str(tmp_path)) == (False, None)
