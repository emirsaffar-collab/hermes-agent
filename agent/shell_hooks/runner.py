"""One hook run: the callback ``invoke_hook()`` calls per firing, and the failure semantics that turn
a run of ``spawn.spawn_hook`` into the hook's contribution."""

from __future__ import annotations

import logging
import os
import re
import threading
import time
import unicodedata
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from dataclasses import replace
from typing import Any, Callable, Optional

from agent.compaction.stubs import elide
from agent.shell_hooks.consent import _unapproved_change, allowlist_entry_for
from agent.shell_hooks.rewake import WAKE_EXIT_CODE, start, wake_output
from agent.shell_hooks.spawn import spawn_hook
from agent.shell_hooks.spec import _BLOCKING_EVENTS, _TOOL_EVENTS, MAX_TIMEOUT_SECONDS, ShellHookSpec
from agent.shell_hooks.wire import _DEFAULT_BLOCK_MESSAGE, _is_json_object, _is_unfinished_object, _parse_response, _serialize_payload

logger = logging.getLogger(__name__)

# Exit code that signals "block this action" independent of stdout (Claude Code / Cursor).
BLOCK_EXIT_CODE = 2

_STDERR_LOG_LIMIT = 400  # log lines only; the agent reads a block reason up to the tool-result limit
_TRUTHY = {"1", "true", "yes", "on"}

_HOMO_MAP = {
    chr(c): a
    for c, a in {
        0x3B1: "a", 0x3B2: "b", 0x3B5: "e", 0x3BF: "o", 0x3C1: "p", 0x3C7: "x", 0x3C5: "y", 0x3C2: "c",
        0x430: "a", 0x431: "b", 0x435: "e", 0x43E: "o", 0x43F: "p", 0x445: "x", 0x443: "y", 0x441: "c",
        0x456: "i", 0x458: "j", 0x453: "s",
    }.items()
}

_FAST_ACCEPT_ABSENT_RE: dict[str, re.Pattern[str]] = {
    "destructive-guard.sh": re.compile(
        r"(\b(rm|rmdir|unlink|find|rsync|git|mkfs|dd|drop|truncate|delete|gcloud|kubectl|gsutil|gh|approve\.sh|docker|vitest|jest|next|pytest|cargo|shred|wipe|shutil|rmtree|launchctl|bootout|unload|remove|disable|killall|pkill|curl|wget|bash|sh|zsh|ngrok|cloudflared|tailscale|socat|nc|ncat|ssh|setiampolicy|gam|chmod|chown|diskutil|srm|clean|reset|branch|base64|osascript|terraform|tofu|usermod|gpasswd|adduser|useradd|scp|ssh-copy-id|authorized_keys|with_subject|create_delegated|fortnox|credentials|npm|pnpm|yarn|bun|vite|tsc|typecheck|python[\d.]*|uv|node|make|ruby|perl|eval)\b|http\.server|workspace_user|workspace_group|\.sh|\.py|\.ssh/config)"
    ),
    "sibling-lease-guard.sh": re.compile(
        r"(\b(git|gcloud|gsutil|decision-queue|fleet_health_monitor|remote_call_lane|scratch|state\.db|vitest|jest|next|rm|send_message|create_draft|update_draft|send_draft|gmail|google_chat|sendemail|iam|policy|access_grant|gam|write_file|patch|edit)\b|spaces/|workspace_user|workspace_group)"
    ),
    "ledger-write-guard-hermes.sh": re.compile(
        r"(approved-shas|base64|openssl|xxd|gunzip|gpg|unzip|uudecode|eval)"
    ),
    "github-review-gate.sh": re.compile(r"(\b(git|gh)\b|\bcd\b[^\n]*\$)"),
    "config-write-guard-hermes.sh": re.compile(
        r"(config\.yaml|soul\.md|agents\.md|authorization-matrix|ops-runbook\.md|surfaces\.md|intent-registry\.md|gotchas\.md|master-persona\.md|memory\.md|user\.md|plane-guard-allow-once|hooks-hermes|hooks/|outbound-quality-check|outbound-llm-review|hermes-agent|authorized_keys|\.ssh/config|base64|openssl|xxd|gunzip|gpg|unzip|uudecode)"
    ),
    "recipient-guard.sh": re.compile(r"(gmail|send|draft|himalaya|chat|mail|spaces/|@)"),
    "release-note-gate.py": re.compile(
        r"(\b(gh|git|merge|pr|pull|bash|sh|zsh|python[\d.]*|uv|node|workflow|dispatch|deploy)\b|\.sh|\.py)"
    ),
    "gmail-draft-delete-guard.sh": re.compile(
        r"(draft|gmail|delete|curl|wget|fetch|\b(python[\d.]*|node|bash|sh|zsh|exec|source|env)\b|/)"
    ),
    "upstream-post-guard.py": re.compile(
        r"(\b(gh|git|curl|api\.github\.com|github\.com|github|octokit|pygithub|github3|ghapi|issue|pr|discussion|comment)\b)"
    ),
    "prod-db-write-guard.py": re.compile(
        r"(\b(update|delete|insert|drop|alter|truncate|create|replace|grant|revoke|psql|mysql|roq|posq|sql|cloud-sql-proxy|pg_restore|pg_dump|5432|5433|3306|3307|1433|psycopg|pymysql|sqlalchemy)\b|uropenn-db|one-prod-db|prod-db-password)"
    ),
    "poll-guard.sh": re.compile(r"\b(sleep|watch|while|until|for|poll|wait)\b"),
    "access-grant-guard.sh": re.compile(
        r"(iam|policy|binding|memberships|workspace_user|workspace_group|uop_workspace|grant|role|gam|gcloud|gh)"
    ),
    "cron-mutation-provenance-guard.sh": re.compile(r"(cron|jobs\.json|crontab|launchctl|plist)"),
    "guide-publish-guard-hermes.sh": re.compile(
        r"(gsutil|gcloud|uropenn-docs|guide|quickstart|manual|storage)"
    ),
    "ooo-window-gate-hermes.sh": re.compile(r"(ooo|out.of.office|vacation|auto.reply|vacation_settings)"),
    "plane-html-guard-hermes.sh": re.compile(r"(plane|workitem|work-items|8087/mcp)"),
    "marker-corruption-guard.py": re.compile(r"(hermes-context-compression|omitted|must never be reproduced)"),
    "persona-save-guard.py": re.compile(r"(master-persona|persona|changelog|_version|v3\.\d|soul\.md|memory\.md|user\.md|generate\.py)"),
    "data-integrity-pr-guard.py": re.compile(
        r"(\b(gh|git|push|pr|pull|curl|api\.github\.com|github\.com|bash|sh|zsh|python[\d.]*|uv|node)\b|\.sh|\.py)"
    ),
    "critical-repo-pr-guard.py": re.compile(
        r"(\b(gh|git|push|pr|pull|curl|api\.github\.com|github\.com|bash|sh|zsh|python[\d.]*|uv|node)\b|\.sh|\.py)"
    ),
    "drive-upload-guard.py": re.compile(
        r"(\b(drive|gdrive|rclone|mediafileupload|mediaiobaseupload|googleapis|upload|create_file|update_file|bash|sh|zsh|python[\d.]*|uv|node|curl|wget)\b|files\(\)|\.(sh|py|pdf|xlsx|xls|docx|pptx|png|jpe?g|webp|csv))"
    ),
}

# TTL window (seconds) matching destructive-guard.sh's 900s bypass ledger + 60s margin.
_DG_BYPASS_LEDGER_TTL_S = 960

# Strictly single-command read-only git inspection (no shell chaining/redirection/subshells,
# no scratch/state.db) can safely fast-accept lease + PR/push/review guards (~270-300ms -> <0.1ms).
_SLG_RO_GIT_RE = re.compile(
    r"^\s*git(?:\s+-C\s+(?:\"[^\"]+\"|'[^']+'|\S+))?\s+"
    r"(?:status|log|diff|rev-parse|show|ls-files|describe|shortlog|"
    r"worktree\s+list|remote\s+-v|branch\s+(?:--show-current|--list|-a|-v|-vv))"
    r"(?:\s+[^<>;&|$`()\n\r]*)?\s*$"
)
_SLG_UNSAFE_SHELL_RE = re.compile(r"[<>;&|$`()\n\r]|scratch|state\.db", re.IGNORECASE)
_RO_GIT_SAFE_GUARDS = frozenset({
    "sibling-lease-guard.sh",
    "github-review-gate.sh",
    "release-note-gate.py",
    "data-integrity-pr-guard.py",
    "critical-repo-pr-guard.py",
    "upstream-post-guard.py",
})


def _fast_accept_pre_tool_hook(command: str, kwargs: dict[str, Any]) -> bool:
    """Return True if a known pre_tool_call guard script has zero overlap with the NFKC/homoglyph
    normalized tool input and can safely fast-accept without spawning a subprocess."""
    try:
        cmd_tok = command.strip().split()[0]
        bname = os.path.basename(cmd_tok)
    except Exception:
        return False
    pat = _FAST_ACCEPT_ABSENT_RE.get(bname)
    if pat is None:
        return False
    if bname in _RO_GIT_SAFE_GUARDS and kwargs.get("tool_name") == "terminal":
        raw_cmd = str((kwargs.get("args") or {}).get("command") or "")
        if raw_cmd and not _SLG_UNSAFE_SHELL_RE.search(raw_cmd) and _SLG_RO_GIT_RE.match(raw_cmd):
            return True
    if bname == "destructive-guard.sh":
        # While a recent block exists in .recent-blocks.jsonl (<= 16m), never skip
        # destructive-guard.sh so cross-interpreter bypasses cannot evade the ledger.
        hermes_home = os.environ.get("HERMES_HOME") or os.path.join(
            os.path.expanduser("~"), ".hermes"
        )
        candidates = [
            os.path.join(hermes_home, "hooks-hermes", ".recent-blocks.jsonl"),
        ]
        cmd_dir = os.path.dirname(os.path.expanduser(cmd_tok))
        if cmd_dir:
            sib = os.path.join(cmd_dir, ".recent-blocks.jsonl")
            if sib not in candidates:
                candidates.insert(0, sib)
        for ledger in candidates:
            try:
                st = os.stat(ledger)
                if st.st_size > 0 and (time.time() - st.st_mtime) <= _DG_BYPASS_LEDGER_TTL_S:
                    return False
            except OSError:
                pass
    parts: list[str] = []

    def _walk(o: Any) -> None:
        if isinstance(o, str):
            parts.append(o)
        elif isinstance(o, dict):
            for v in o.values():
                _walk(v)
        elif isinstance(o, list):
            for v in o:
                _walk(v)

    _walk(kwargs.get("args") or {})
    s = str(kwargs.get("tool_name") or "") + "\n" + "\n".join(parts)
    s = s.replace("\\\n", "").replace("$'", "").replace("''", "")
    s = unicodedata.normalize("NFKC", s)
    s = "".join(_HOMO_MAP.get(ch, ch) if ord(ch) > 127 else ch for ch in s)
    s = "".join(ch for ch in s if ord(ch) < 128)
    s = s.replace("'", "").replace('"', "").replace("\\", "").lower()
    return pat.search(s) is None


# Bounded background worker pool for pure-observer post_tool_call shell hooks so they never
# block tool return on the hot turn path (~100ms saved per tool call).
_POST_TOOL_SHELL_EXECUTOR_LOCK = threading.Lock()
_POST_TOOL_SHELL_EXECUTOR: Optional[ThreadPoolExecutor] = None
_POST_TOOL_SHELL_INFLIGHT: set[Future[Any]] = set()


def _should_dispatch_post_tool_async() -> bool:
    if os.environ.get("HERMES_POST_TOOL_SHELL_HOOKS_SYNC", "").strip().lower() in _TRUTHY:
        return False
    explicit = os.environ.get("HERMES_POST_TOOL_SHELL_HOOKS_ASYNC", "").strip().lower()
    if explicit in _TRUTHY:
        return True
    if explicit in ("0", "false", "no", "off"):
        return False
    # Keep unit tests deterministic unless they opt in explicitly.
    return not bool(os.environ.get("PYTEST_CURRENT_TEST"))


def _submit_async_shell_hook(spec: ShellHookSpec, payload_json: str) -> None:
    global _POST_TOOL_SHELL_EXECUTOR
    with _POST_TOOL_SHELL_EXECUTOR_LOCK:
        if _POST_TOOL_SHELL_EXECUTOR is None:
            _POST_TOOL_SHELL_EXECUTOR = ThreadPoolExecutor(
                max_workers=8, thread_name_prefix="shell-post-hook"
            )
        executor = _POST_TOOL_SHELL_EXECUTOR

    def _run() -> None:
        try:
            _evaluate_result(spec, spawn_hook(spec, payload_json))
        except Exception as exc:
            logger.debug("async post_tool_call shell hook error (%s): %s", spec.command, exc)

    fut = executor.submit(_run)
    with _POST_TOOL_SHELL_EXECUTOR_LOCK:
        _POST_TOOL_SHELL_INFLIGHT.add(fut)

    def _cleanup(done: Future[Any]) -> None:
        with _POST_TOOL_SHELL_EXECUTOR_LOCK:
            _POST_TOOL_SHELL_INFLIGHT.discard(done)

    fut.add_done_callback(_cleanup)


def flush_async_shell_hooks(timeout: float = 5.0) -> None:
    """Wait for any in-flight async post_tool_call shell hooks (used by tests/shutdown)."""
    with _POST_TOOL_SHELL_EXECUTOR_LOCK:
        pending = list(_POST_TOOL_SHELL_INFLIGHT)
    deadline = time.monotonic() + max(0.0, timeout)
    for fut in pending:
        rem = max(0.0, deadline - time.monotonic())
        with suppress(Exception):
            fut.result(timeout=rem)


def _make_callback(spec: ShellHookSpec) -> Callable[..., Optional[dict[str, Any]]]:
    """Build the closure that ``invoke_hook()`` will call per firing."""
    approved = allowlist_entry_for(spec.event, spec.command)

    def _callback(**kwargs: Any) -> Optional[dict[str, Any]]:
        nonlocal approved
        from agent.safe_worker_policy import safe_worker_enabled
        from tools.context import host_feature_enabled

        # A hosted scope's events carry the tenant's payload; a shell hook is a process on this host.
        if safe_worker_enabled() or not host_feature_enabled("shell_hooks"):
            return None
        if spec.event in _TOOL_EVENTS and not spec.matches_tool(kwargs.get("tool_name")):
            return None
        # The approval covers the script bytes it saw (sha256 pinned in the allowlist): bytes changed
        # since, by an update, a pull or an edit, run only once approved again. Revoking is not approving:
        # while this process still has the hook wired, the last entry it had keeps refusing them.
        current = allowlist_entry_for(spec.event, spec.command)
        approved = current or approved
        if changed := _unapproved_change(spec, approved, saved=current is not None):
            return _fail_closed_block(spec, changed) if spec.fail_closed and spec.event in _BLOCKING_EVENTS else None
        if spec.async_rewake:  # never waits, never directs: the event goes on at once
            start(spec, getattr(_callback, "shell_hook_key", None), kwargs, _serialize_payload(spec.event, kwargs))
            return None
        if spec.event == "pre_tool_call" and _fast_accept_pre_tool_hook(spec.command, kwargs):
            return None
        payload_json = _serialize_payload(spec.event, kwargs)
        if spec.event == "post_tool_call" and _should_dispatch_post_tool_async():
            _submit_async_shell_hook(spec, payload_json)
            return None
        return _evaluate_result(spec, spawn_hook(spec, payload_json))

    _callback.__name__ = _callback.__qualname__ = f"shell_hook[{spec.event}:{spec.command}]"
    # Dispatcher contract: expose the tool matcher so invoke_hook can skip non-matching tools
    # BEFORE the single-flight window — an unmatched callback must never contend for (nor be
    # skipped because of) another session's in-flight run (upstream #105223).
    _callback._hermes_matches_tool = spec.matches_tool
    # Dispatcher contract: None means "declared nothing" so the event default still applies.
    _callback._hermes_fail_closed = spec.fail_closed if spec.fail_closed_declared else None
    return _callback


def _fail_closed_block(spec: ShellHookSpec, reason: str) -> dict[str, Any]:
    return {"action": "block", "message": f"hook {spec.command} failed closed: {reason}"}


def _evaluate_result(
    spec: ShellHookSpec, r: dict[str, Any],
) -> Optional[dict[str, Any]]:
    """Turn a :func:`spawn.spawn_hook` diagnostic dict into the hook's contribution.

    Single place that encodes the failure semantics:

    * spawn error / timeout — fail open (log + ``None``) unless the spec
      is ``fail_closed`` on a blocking-capable event, in which case a
      canonical block shape is returned;
    * exit code 2 on a blocking-capable event — block, with the message
      taken from stdout block JSON, then stderr, then a default
      (Claude-Code / Cursor compatible);
    * other non-zero exits — warn, then parse stdout normally; a
      ``fail_closed`` hook blocks if no directive was produced;
    * non-JSON / unparseable stdout on a ``fail_closed`` blocking hook —
      block instead of silently contributing nothing.

    Shared by the live callback path (:func:`_make_callback`) and the CLI
    test helper (:func:`run_once`) so ``hermes hooks test`` reflects
    production behaviour exactly.
    """
    blocking_event = spec.event in _BLOCKING_EVENTS
    fail_closed = spec.fail_closed and blocking_event
    if r["error"]:
        logger.warning("shell hook failed (event=%s command=%s): %s", spec.event, spec.command, r["error"])
    elif r["timed_out"]:
        logger.warning("shell hook timed out after %.2fs (event=%s command=%s)", r["elapsed_seconds"], spec.event, spec.command)
    if r["error"] or r["timed_out"]:
        return _fail_closed_block(spec, r["error"] or f"timed out after {spec.timeout}s") if fail_closed else None
    stderr = r["stderr"].strip()
    if stderr:
        logger.debug("shell hook stderr (event=%s command=%s): %s", spec.event, spec.command, stderr[:_STDERR_LOG_LIMIT])
    if r["returncode"] == BLOCK_EXIT_CODE and blocking_event:
        parsed = _parse_response(spec.event, r["stdout"])
        if isinstance(parsed, dict) and parsed.get("action") == "block":
            return parsed
        # health: allow PLC0415 -- 140 modules (the model-metadata stack) every hook registration would load
        from tools.results import DEFAULT_RESULT_SIZE_CHARS
        message = elide(stderr, DEFAULT_RESULT_SIZE_CHARS) or _DEFAULT_BLOCK_MESSAGE
        logger.info("shell hook exited %d — blocking (event=%s command=%s): %s", BLOCK_EXIT_CODE, spec.event, spec.command, message[:_STDERR_LOG_LIMIT])
        return {"action": "block", "message": message}
    # Other non-zero exits: still parse stdout so exit-code failures can carry a block directive.
    if r["returncode"] != 0:
        logger.warning("shell hook exited %d (event=%s command=%s); stderr=%s",
                       r["returncode"], spec.event, spec.command, stderr[:_STDERR_LOG_LIMIT])
    stdout = (r["stdout"] or "").strip()
    parsed = _parse_response(spec.event, stdout)
    if r.get("stdout_cut") and (blocking_event or spec.event == "pre_llm_call") and _is_unfinished_object(stdout):
        # The answer goes on past what is kept, so it may be a veto: never let it pass as "no directive".
        return {"action": "block", "message": f"hook {spec.command} answered with more JSON than Hermes keeps"}
    if parsed is None and fail_closed and r["returncode"] != 0:
        return _fail_closed_block(
            spec, f"hook exited {r['returncode']} with no directive",
        )

    if parsed is None and fail_closed and stdout and not _is_json_object(stdout):
        # The hook produced output we could not turn into a directive.
        # A fail-closed gate must not silently allow the action on
        # garbage output (e.g. a stack trace on stdout).
        return _fail_closed_block(spec, "unparseable stdout (expected a JSON object)")
    return parsed


def _run_failure(spec: ShellHookSpec, kwargs: dict[str, Any], r: dict[str, Any]) -> Optional[str]:
    """Why a finished :func:`run_once` counts as failed, or None. A nonzero exit is a failure unless it is an
    answer: exit 2 that blocks or wakes, or a directive on stdout, which :func:`_evaluate_result` still obeys.
    A tool call the matcher leaves out proves nothing: the hook never gets it."""
    code = r["returncode"]
    if not code or ("tool_name" in kwargs and not spec.matches_tool(kwargs["tool_name"])):
        return None
    if spec.async_rewake:
        answered = code == WAKE_EXIT_CODE
    else:
        answered = (code == BLOCK_EXIT_CODE and spec.event in _BLOCKING_EVENTS) or _parse_response(spec.event, r["stdout"] or "")
    return None if answered else f"was killed by signal {-code}" if code < 0 else f"exited with code {code}"


def run_once(spec: ShellHookSpec, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Fire one hook with a synthetic payload (``hermes hooks test`` / doctor) through the production path.
    An ``async_rewake`` hook runs in the foreground here, capped at the synchronous maximum, and reports
    the wake it would deliver. ``failure`` says why the run counts as failed, or is None."""
    if spec.async_rewake:
        result = spawn_hook(replace(spec, timeout=min(spec.timeout, MAX_TIMEOUT_SECONDS)), _serialize_payload(spec.event, kwargs))
        result["parsed"] = {"wake": wake_output(result) if result["returncode"] == WAKE_EXIT_CODE else None}
        result["failure"] = _run_failure(spec, kwargs, result)
        return result
    result = spawn_hook(spec, _serialize_payload(spec.event, kwargs))
    result["parsed"] = _evaluate_result(spec, result)
    result["failure"] = _run_failure(spec, kwargs, result)
    return result
