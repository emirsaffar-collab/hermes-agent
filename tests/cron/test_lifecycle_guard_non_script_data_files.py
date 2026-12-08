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
