"""Pre-gate floors for :mod:`approval.gate`: decisions that never reach a prompt.

Unconditional blocks (hardline, ``sudo -S`` password piping, the user's own
``approvals.deny`` globs) and the permanent command allowlist match. All of
them run BEFORE yolo / ``approvals.mode: off`` / cron approve-mode; the
allowlist runs after. Session state stays in ``approval.gate`` and is read
through it at call time.
"""

import fnmatch
import logging
import re
import shlex
import time
import uuid
from approval import context as _ctx
from approval.detection import parser_budget as _parser_budget
from approval.detection.ansi_c import expand_ansi_c_quotes
from utils import unlink_files_older_than
from approval.detection.deny_projection import _deny_projection_variants
from approval.detection.git_discard import (
    CHECKOUT_DESCRIPTION, FORCE_PUSH_DESCRIPTIONS, MIRROR_DESCRIPTION, SWITCH_DESCRIPTION, git_discard_findings)
from approval.detection.patterns import (
    _FALLBACK_MATCH_SUFFIX, _MALFORMED_EXEC_DESCRIPTION, _PARSER_LIMIT_DESCRIPTION, _command_detection_variants,
    detect_content_rule_keys)
from approval.detection.remote_vcs import GIT_PUSH_ALL_DESCRIPTION, detect_remote_writes
from hermes_cli.config_read_errors import FailedConfigRead

logger = logging.getLogger("approval.gate")

_POLICY_UNVERIFIED_DESCRIPTION = "approvals.deny rules could not be read (config.yaml is unreadable or invalid)"


def _match_user_deny_rule(command: str) -> str | None:
    """Return the matching ``approvals.deny`` glob, or None. User-defined fnmatch
    globs that block unconditionally — like the hardline floor, a match fires
    BEFORE the yolo / mode=off bypass ("never let the agent run this, even under
    yolo"). Case-insensitive, run over the same normalized/deobfuscated variants
    the dangerous-pattern detector uses so quoting tricks (``r\\m``,
    ``git st""atus``) can't sidestep a rule. Rules that may exist but could not be
    read block every command (:func:`approval.context._get_approval_config`)."""
    approvals = _ctx._get_approval_config()
    if isinstance(approvals, FailedConfigRead):
        return _POLICY_UNVERIFIED_DESCRIPTION
    try:
        deny_patterns = approvals.get("deny") or []
    except Exception:
        return _POLICY_UNVERIFIED_DESCRIPTION
    globs = [p.strip() for p in deny_patterns if isinstance(p, str) and p.strip()]
    if not globs:
        return None
    # Two reads of the command: the floors' detection variants (the walk the hardline scan runs under an
    # equal budget) and the deny projections. Each gets its own budget: sharing one left the projections
    # only what the first read had not spent, refusing benign commands the hardline scan reads in full.
    # Code a read did not inspect (eval nested past the limit, a spent budget) refuses, not "no rule matched".
    capped: list[str] = []
    walks = (lambda: _command_detection_variants(command, floors=True, capped=capped),
             lambda: _deny_projection_variants(command, capped))
    try:
        for walk in walks:
            with _parser_budget.parser_budget(command):
                for command_variant in walk():
                    candidate = command_variant.lower().strip()
                    for pattern in globs:
                        if fnmatch.fnmatchcase(candidate, pattern.lower()):
                            return pattern
    except (_parser_budget.ParserBudgetExceeded, RecursionError):
        return _PARSER_LIMIT_DESCRIPTION
    return _PARSER_LIMIT_DESCRIPTION if capped else None


def _user_deny_block_result(pattern: str) -> dict:
    """Build the standard block result for an ``approvals.deny`` match, or for a command the deny
    matcher could not finish reading (*pattern* is then the parser-limit description)."""
    if pattern == _PARSER_LIMIT_DESCRIPTION:
        return {"approved": False, "user_deny": True, "message": (
            "BLOCKED: this command is too deeply nested or too large for the approvals.deny rules to be "
            "checked against all of it, so it cannot be executed via the agent — not even with --yolo, /yolo, "
            "or approvals.mode=off. Do NOT retry or rephrase it: run smaller, simpler commands.")}
    if pattern == _POLICY_UNVERIFIED_DESCRIPTION:
        return {"approved": False, "user_deny": True, "message": (
            "BLOCKED: the user's approvals.deny rules could not be read because config.yaml is unreadable, "
            "has a formatting error, or its approvals section is malformed, so no command can be checked against "
            "them — not even with --yolo, /yolo, or approvals.mode=off. Do NOT retry: ask the user to repair "
            "config.yaml (`hermes config check`).")}
    return {"approved": False, "user_deny": True, "message": (
        f"BLOCKED: this command matches the user-defined deny rule "
        f"'{pattern}' (approvals.deny in config.yaml). It cannot be "
        "executed via the agent — not even with --yolo, /yolo, or "
        "approvals.mode=off. Do NOT retry or rephrase this command; the user has explicitly forbidden it.")}


def _save_blocked_payload(command: str) -> str | None:
    """Persist a parser-limit-blocked command for the user to review. That block fires on payload
    SIZE/nesting, not the operation, so the payload is usually a legitimate script the model
    inlined. The file is NOT a way around the block: `bash <file>` runs a script the guard never
    reads, so the hint points the model at smaller commands or at the user instead. Nothing runs
    here. Returns the path, or None on any failure. Never in a hosted scope: the command is the
    tenant's, and a host path would mean nothing inside its sandbox."""
    from tools.context import host_feature_enabled
    if not host_feature_enabled("tool_host_artifacts"):
        return None
    try:
        from hermes_constants import get_hermes_home
        script_dir = get_hermes_home() / "cache" / "blocked-scripts"
        script_dir.mkdir(parents=True, exist_ok=True)
        # Opportunistic cleanup: blocked payloads older than 7 days.
        unlink_files_older_than(script_dir, "blocked-*.sh", 7 * 86400)
        path = script_dir / f"blocked-{int(time.time())}-{uuid.uuid4().hex[:8]}.sh"
        path.write_text(
            "#!/usr/bin/env bash\n"
            "# Auto-saved by Hermes: this command exceeded the inline command\n"
            "# parser limit and was blocked from direct execution. The approval\n"
            "# guard has not read it: review all of it before running it yourself.\n"
            + command + ("" if command.endswith("\n") else "\n"),
            # UTF-8 with replacement so a non-UTF-8 command cannot fail the save on a non-UTF-8 locale.
            encoding="utf-8", errors="replace",
        )
        return str(path)
    except Exception:
        logger.debug("failed to save blocked payload", exc_info=True)
        return None


_RECOVERY_PREFIX = (
    " RECOVERY: this block fires on oversized or too deeply nested inline "
    "command payloads (heredocs, giant one-liners), not on the operation itself. "
)
# Running the payload from a file would execute a script the approval guard never read.
_RECOVERY_STEPS = (
    "Split the work into smaller commands the guard can read, or ask the user to run it "
    "themselves. Do not run the payload from a file to get around this check, and do not retry inline."
)


def _discards(command: str) -> dict[str, bool]:
    """:func:`git_discard_findings` of a *command* found to push by --mirror or --prune."""
    try:
        with _parser_budget.parser_budget(command):
            return git_discard_findings(command) or {MIRROR_DESCRIPTION: False}
    except (_parser_budget.ParserBudgetExceeded, RecursionError):
        return {MIRROR_DESCRIPTION: False}


def _mirror_push_keys(command: str, permanently_approved) -> list[str]:
    """The approval keys of a *command* whose first finding is a mirror or prune push. A force push, checkout or
    switch beside it needs its own. The ``command_allowlist`` entry for `git push --all/--mirror` already names
    mirroring, so it covers a push by --mirror; only the permanent entry does, and never for --prune."""
    discards = _discards(command)
    if discards.get(MIRROR_DESCRIPTION) and permanently_approved(GIT_PUSH_ALL_DESCRIPTION):
        del discards[MIRROR_DESCRIPTION]
    return [*discards, *detect_content_rule_keys(command, FORCE_PUSH_DESCRIPTIONS)[:1]]


def _allowlist_advice(command: str, keys: list[str], permanently_approved, *, remote_writes: bool) -> str:
    """The ``command_allowlist`` entries that let an unattended job run a refused forced checkout, mirror or prune
    push and nothing else, or "" when *keys*, the approvals it lacks, hold anything else. With *remote_writes* the
    push also has to pass that later check, so its entries are named at once."""
    if keys == [CHECKOUT_DESCRIPTION]:
        return f" To allow only forced checkouts, add '{keys[0]}' to command_allowlist in config.yaml."
    if MIRROR_DESCRIPTION not in keys or not {
            MIRROR_DESCRIPTION, CHECKOUT_DESCRIPTION, SWITCH_DESCRIPTION, *FORCE_PUSH_DESCRIPTIONS}.issuperset(keys):
        return ""
    entries = [GIT_PUSH_ALL_DESCRIPTION if key == MIRROR_DESCRIPTION and _discards(command)[key] else key for key in keys]
    writes = detect_remote_writes(command) if remote_writes else []
    entries += [key for key in writes if key not in entries and not permanently_approved(key)]
    named = " and ".join(f"'{entry}'" for entry in entries)
    return f" To allow only this kind of command, add {named} to command_allowlist in config.yaml."


def _hardline_block_result(description: str, command: str = "") -> dict:
    """Build the standard block result for a hardline match."""
    message = (
        f"BLOCKED (hardline): {description}. "
        "This command is on the unconditional blocklist and cannot "
        "be executed via the agent — not even with --yolo, /yolo, "
        "approvals.mode=off, or cron approve mode. If you genuinely "
        "need to run it, run it yourself in a terminal outside the agent."
    )
    # The parser-limit block is almost always a giant inline payload, not a forbidden operation, and is typically
    # followed by blind rephrase retries: say what to do instead, and save the payload for the user.
    if description in (_PARSER_LIMIT_DESCRIPTION, _MALFORMED_EXEC_DESCRIPTION) or description.endswith(_FALLBACK_MATCH_SUFFIX):
        saved = _save_blocked_payload(command) if command else None
        message += _RECOVERY_PREFIX + (f"Your command was saved to {saved} for the user to review. " if saved else "")
        message += _RECOVERY_STEPS
    return {"approved": False, "hardline": True, "message": message}


_SCAN_INCOMPLETE_BLOCK_MESSAGE = (
    "BLOCKED: this command is too long or complex for the approval guard to read to the end, so "
    "only a human may approve it, and {why}. Split it into smaller commands the guard can read, "
    "or ask the user to run it themselves. Do not run it from a file to get around this check."
)


def _disk_wipe_block(description: str, why: str = "no human is present to answer") -> dict:
    """Refusal for a command that erases a disk where no person can be asked. No mode, allowlist entry or
    earlier answer stands in for one, so the message names none of them."""
    return {"approved": False, "pattern_key": description.partition(":")[0], "description": description, "message": (
        f"BLOCKED: this command erases a disk ({description}). A person must approve that each time, and {why}. "
        "It works in an interactive chat (CLI, TUI, Desktop or a messaging app), where Hermes asks first. Do NOT "
        "retry it here or by another route; leave it for the user and report that it is waiting for them.")}


def _sudo_stdin_block_result(description: str) -> dict:
    """Build the standard block result for sudo stdin guard."""
    return {"approved": False, "message": (
        f"BLOCKED: {description}. "
        "Do not pipe passwords to 'sudo -S' — this is a brute-force "
        "attack vector. Set SUDO_PASSWORD in your .env file if the "
        "agent needs passwordless sudo, or run the sudo command manually in your own terminal.")}


# Shell control characters that make a command compound when they appear OUTSIDE quotes. Inside quotes they are
# literal to the outer shell — but they become executable again if an option like `-c`/`-e`/`--eval` (or a git `-c
# alias.x=!...`) hands the quoted argument to another interpreter, so quoted control chars only disqualify a command
# when such an option is present.
# Port of can1357/oh-my-pi#7553.
_SHELL_CONTROL_CHARS = frozenset("\n\r;&|<>`$()")

_REINTERPRETED_ARGUMENT_RE = re.compile(r"(?:^|[ \t])(?:-[^-\s]*[ce]|--(?:command|eval))(?:[= \t]|$)")


# Bash builtins that evaluate an operand as an array subscript / arithmetic expression, re-expanding `$(...)` and
# backticks the outer shell kept literal inside single quotes (`test -v 'a[$(cmd)]'`, `[[ x -eq 'a[$(cmd)]' ]]`,
# `printf -v`, `unset`, `read`, `declare`, `local`, `let`). Value: an option that must also be present, or None.
_SUBSCRIPT_EVALUATING_BUILTINS = {
    "test": "-v", "[": "-v", "[[": None, "printf": "-v",
    "unset": None, "read": None, "declare": None, "typeset": None, "local": None, "let": None,
}
_ASSIGNMENT_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
_SUBSCRIPT_ASSIGNMENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\[.*\]\+?=")  # a[...]=v also evaluates the subscript
_PREFIX_WORDS = frozenset(("builtin", "command", "time", "!"))


def _evaluates_quoted_subscript(command: str) -> bool:
    # Dequote like bash does, so `'test' '-v'`, `t"es"t`, `\test` cannot dodge the table.
    try:
        words = shlex.split(command.replace("\\\n", ""), posix=True)  # bash joins line continuations first
    except ValueError:
        return True
    while words:
        word = words[0]
        if _SUBSCRIPT_ASSIGNMENT_RE.match(word):
            return True
        if word in _PREFIX_WORDS:
            words = words[1:]
            while word in ("builtin", "command", "time") and words and words[0].startswith("-"):
                words = words[1:]  # builtin --, command -p, time -p
        elif _ASSIGNMENT_WORD_RE.match(word):
            words = words[1:]
        else:
            break
    if not words or words[0] not in _SUBSCRIPT_EVALUATING_BUILTINS:
        return False
    required = _SUBSCRIPT_EVALUATING_BUILTINS[words[0]]
    # printf -vNAME; a glob (-?, -[v]) expands to -v when such a file exists in the cwd
    return required is None or any(w.startswith(required) or fnmatch.fnmatchcase(required, w) for w in words[1:])


def _has_allowlist_shell_operator(command: str) -> bool:
    """Return True when a command is too compound for the allowlist shortcut.
    Quote-aware: metacharacters inside quotes or behind a backslash are literal
    arguments (``cargo bench -- '^a(b|c)$'``), not shell syntax. Still
    disqualifying: ``$`` or backtick inside DOUBLE quotes (expansion stays
    active), and any quoted/escaped control character when the command also
    carries a ``-c``/``-e``/``--command``/``--eval``-style option that would
    hand the quoted text to another interpreter, or is a builtin that
    evaluates an operand as an array subscript (``test -v``, ``[[``, ...),
    or contains an unquoted ``${``/``$[`` whose subscript/offset re-expands it."""
    command = expand_ansi_c_quotes(command or "")  # $'-v' / $"-v" -> '-v' / "-v", so quote tracking matches bash
    quote = None  # None | "'" | '"'
    has_reinterpretable = False
    param_expansion = False  # unquoted ${...} / $[...] re-expand quoted text in subscripts/offsets
    test_v_mode = _evaluates_quoted_subscript(command)
    i = 0
    n = len(command)
    while i < n:
        ch = command[i]
        if ch == "\\" and quote != "'":
            nxt = command[i + 1] if i + 1 < n else ""
            if nxt in _SHELL_CONTROL_CHARS:
                has_reinterpretable = True
            i += 2
            continue
        if quote is not None:
            if ch == quote:
                quote = None
            elif quote == '"' and ch in ("`", "$"):
                return True  # expansion is active inside double quotes
            elif ch in _SHELL_CONTROL_CHARS:
                has_reinterpretable = True
        elif ch in ("'", '"'):
            quote = ch
        elif ch == "$":
            # Unquoted $ is only compound when it opens a substitution ("$HOME"
            # stays simple, matching the historical `\$\(` behavior).
            if i + 1 < n and command[i + 1] == "(":
                return True
            if i + 1 < n and command[i + 1] in "{[":
                param_expansion = True
        elif ch == "{":
            param_expansion = True  # brace expansion: test {-v,} 'a[$(cmd)]'
        elif ch in _SHELL_CONTROL_CHARS and ch not in "()":
            return True
        i += 1
    # An unterminated quote means we can't reason about the command shape.
    if quote is not None:
        return True
    if (test_v_mode or param_expansion) and has_reinterpretable:
        return True
    return has_reinterpretable and bool(_REINTERPRETED_ARGUMENT_RE.search(command))


def _matching_permanent_allowlist_entry(command: str) -> str | None:
    """The command_allowlist entry matching this exact command text or as a glob, or None.
    Permanent approvals historically store dangerous-pattern keys such as
    ``recursive delete``; manual entries are command text, possibly with
    shell-style wildcards like ``podman *``."""
    from approval import gate as _a
    command = (command or "").strip()
    if not command or _has_allowlist_shell_operator(command):
        return None
    with _a._lock:
        patterns = tuple(_a._permanent_set())
    for pattern in patterns:
        pattern = pattern.strip() if isinstance(pattern, str) else ""
        if pattern and (command == pattern or (any(ch in pattern for ch in "*?[")
                                               and fnmatch.fnmatchcase(command, pattern))):
            return pattern
    return None


def _command_matches_permanent_allowlist(command: str) -> bool:
    """True when command_allowlist holds this exact command text or a matching glob."""
    return _matching_permanent_allowlist_entry(command) is not None


# --- Strict read-only fast-path for button-only platforms (opt-in named profiles) -----------------
# Forged plain-text DM protection on require_button_platforms still blocks arbitrary shell
# execution, writes, pipes, redirects, subshells, and inline scripts. Only explicitly opted-in
# named profiles with argv-level read-only validation may auto-approve.

_UNQUOTED_FORBIDDEN_CHARS = frozenset(";&|><()$`\\{}*?[]!#")
_DQUOTED_FORBIDDEN_CHARS = frozenset("$`\\!")
_ANYWHERE_FORBIDDEN_CHARS = frozenset("\n\r\x00`")

_ROQ_FORBIDDEN_SQL_RE = re.compile(
    r"\b(?:"
    r"INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|GRANT|REVOKE|COPY|INTO|"
    r"SET|RESET|CALL|DO|LOCK|VACUUM|REINDEX|CLUSTER|DISCARD|PREPARE|"
    r"EXECUTE|DEALLOCATE|LISTEN|NOTIFY|UNLISTEN|SECURITY|MERGE|"
    r"SETVAL|NEXTVAL|SET_CONFIG|"
    r"PG_SLEEP|PG_SLEEP_FOR|PG_SLEEP_UNTIL|"
    r"PG_TERMINATE_BACKEND|PG_CANCEL_BACKEND|PG_RELOAD_CONF|PG_ROTATE_LOGFILE|"
    r"PG_SWITCH_WAL|PG_CHECKPOINT|PG_START_BACKUP|PG_STOP_BACKUP|"
    r"PG_BACKUP_START|PG_BACKUP_STOP|PG_PROMOTE|"
    r"PG_ADVISORY_LOCK|PG_TRY_ADVISORY_LOCK|PG_ADVISORY_LOCK_SHARED|"
    r"PG_TRY_ADVISORY_LOCK_SHARED|PG_ADVISORY_XACT_LOCK|PG_ADVISORY_XACT_LOCK_SHARED|"
    r"PG_TRY_ADVISORY_XACT_LOCK|PG_TRY_ADVISORY_XACT_LOCK_SHARED|"
    r"PG_ADVISORY_UNLOCK|PG_ADVISORY_UNLOCK_ALL|PG_ADVISORY_UNLOCK_SHARED|"
    r"PG_READ_FILE|PG_READ_BINARY_FILE|PG_LS_DIR|PG_STAT_FILE|"
    r"PG_LS_LOGDIR|PG_LS_WALDIR|PG_LS_TMPDIR|PG_LS_ARCHIVE_STATUSDIR|PG_CURRENT_LOGFILE|"
    r"LO_IMPORT|LO_EXPORT|LO_UNLINK|LO_CREAT|LO_CREATE|LO_FROM_BYTEA|LO_PUT|LO_GET|LO_OPEN|LO_WRITE|"
    r"QUERY_TO_XML|QUERY_TO_XML_AND_XMLSCHEMA|CURSOR_TO_XML|TABLE_TO_XML|DATABASE_TO_XML|SCHEMA_TO_XML|"
    r"DBLINK(?:_[A-Z0-9_]+)?|PG_STAT_RESET(?:_[A-Z0-9_]+)?|"
    r"PG_CURRENT_XACT_ID|TXID_CURRENT|"
    r"BRIN_SUMMARIZE_NEW_VALUES|BRIN_DESUMMARIZE_RANGE|GIN_CLEAN_PENDING_LIST"
    r")\b",
    re.IGNORECASE,
)
_ROQ_ALLOWED_PSQL_FLAGS = frozenset({"-tA", "-At", "-t", "-A", "-q", "-X", "-H", "-x", "--csv", "--no-align", "--tuples-only", "--quiet"})

_GIT_BINARIES = frozenset({"git", "/usr/bin/git", "/opt/homebrew/bin/git", "/usr/local/bin/git"})
_GIT_READONLY_SUBCMDS = frozenset({"status", "log", "diff", "show", "rev-parse", "describe", "branch", "remote", "tag"})
_GIT_UNTRUSTED_DIR_PREFIXES = (
    "/tmp",
    "/private/tmp",
    "/var/tmp",
    "/private/var/tmp",
    "/var/folders",
    "/private/var/folders",
)
_GIT_DANGEROUS_CONFIG_SECTIONS = frozenset({
    "include", "includeif", "filter", "alias", "difftool", "mergetool", "credential", "browser", "pager",
})
# Note: core.hooksPath is intentionally omitted here because enterprise repos routinely set
# `hooksPath = .githooks`; `git clone` never writes `core.hooksPath`, and `_is_safe_git_repo_dir`
# restricts execution to UID-owned $HOME repos outside /tmp and scratch (8/9 read-only subcommands
# fire zero hooks; `git status` may refresh index stat cache and invoke `post-index-change`).
_GIT_DANGEROUS_CONFIG_KEYS = frozenset({
    "fsmonitor", "external", "textconv", "pager", "editor", "sequenceeditor",
    "sshcommand", "askpass", "helper", "uploadpack", "receivepack",
    "command", "driver", "smudge", "clean", "process", "cmd", "proxy", "program",
})
_GIT_FORBIDDEN_FLAG_EXACT = frozenset({
    "-c", "-o", "-x", "-e", "-d", "-D", "-m", "-M", "-f", "-u", "-a", "-s",
})
_GIT_FORBIDDEN_FLAG_PREFIXES = (
    "--config",
    "--ext-diff",
    "--textconv",
    "--output",
    "--exec",
    "--upload-pack",
    "--receive-pack",
    "--work-tree",
    "--git-dir",
    "--namespace",
    "--super-prefix",
    "--fsck",
    "--edit",
    "--delete",
    "--force",
    "--set-upstream",
    "--unset-upstream",
    "--copy",
    "--move",
    "--track",
    "--no-track",
    "--create-reflog",
    "--sign",
    "--annotate",
    "--cleanup",
    "--no-index",
)
_GIT_BRANCH_SAFE_FLAGS = frozenset({
    "--list", "--show-current", "-a", "--all", "-r", "--remotes",
    "-v", "-vv", "--verbose", "--no-color", "--merged", "--no-merged",
})
_GIT_BRANCH_SAFE_PREFIXES = ("--color=", "--format=", "--sort=", "--contains")
_GIT_TAG_SAFE_FLAGS = frozenset({"-l", "--list", "--merged", "--no-merged", "--no-color"})
_GIT_TAG_SAFE_PREFIXES = ("--sort=", "--format=", "--contains", "--points-at", "--color=")

_GH_BINARIES = frozenset({"gh", "/opt/homebrew/bin/gh", "/usr/local/bin/gh"})
_GH_READONLY_PAIRS = frozenset({
    ("pr", "view"),
    ("pr", "list"),
    ("pr", "diff"),
    ("pr", "checks"),
    ("pr", "status"),
    ("issue", "view"),
    ("issue", "list"),
    ("issue", "status"),
    ("run", "list"),
    ("run", "view"),
    ("repo", "view"),
    ("repo", "list"),
    ("release", "list"),
    ("release", "view"),
})
_GH_SAFE_BOOL_FLAGS = frozenset({
    "--comments", "--draft", "--required", "--fail-fast", "--log", "--log-failed",
    "--exit-status", "--name-only", "--patch", "--exclude-drafts",
    "--exclude-pre-releases", "--source", "--fork", "--no-archived", "--archived",
})
_GH_SAFE_VALUE_FLAGS = frozenset({
    "--repo", "-R", "--json", "--jq", "-q", "--limit", "-L", "--state", "-s",
    "--author", "-A", "--assignee", "-a", "--label", "-l", "--base", "-B",
    "--head", "-H", "--branch", "-b", "--workflow", "--status", "--event",
    "--commit", "--job", "--search", "-S", "--visibility", "--language", "--topic",
})
_GH_REPO_RE = re.compile(r"^(?:github\.com/)?[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")

_PYTHON_BINARIES = frozenset({
    "python3", "python3.11", "python3.14",
    "/usr/bin/python3", "/opt/homebrew/bin/python3", "/opt/homebrew/bin/python3.11",
    "/opt/homebrew/bin/python3.14",
})
_DQ_LIST_BOOL_FLAGS = frozenset({"--today", "--json"})
_DQ_LIST_VALUE_FLAGS = frozenset({"--status", "--ids", "--fields", "--class", "--owner"})
_DQ_SHOW_BOOL_FLAGS = frozenset({"--json"})
_DQ_SHOW_ID_RE = re.compile(r"^(?:#?[0-9]+|[A-Za-z])$")
_DQ_PENDING_EXEC_BOOL_FLAGS = frozenset({"--all-null", "--json"})
_DQ_PENDING_EXEC_VALUE_FLAGS = frozenset({"--stale-min", "--window-hours"})


def _split_single_simple_command(command: str) -> list[str] | None:
    """Parse ``command`` as a single simple POSIX command with ZERO shell operators,
    pipelines, chains, redirections, subshells, globs, variable expansions, or newlines.

    Returns ``argv`` on success or ``None`` (fail-closed) on any metacharacter, escape,
    newline, unclosed quote, or leading env-assignment (``FOO=bar ...``).
    """
    if not isinstance(command, str) or not command.strip():
        return None
    if any(ch in _ANYWHERE_FORBIDDEN_CHARS for ch in command):
        return None

    argv: list[str] = []
    cur: list[str] = []
    in_token = False
    quote: str | None = None
    i = 0
    n = len(command)

    while i < n:
        ch = command[i]
        if quote is None:
            if ch in (" ", "\t"):
                if in_token:
                    argv.append("".join(cur))
                    cur = []
                    in_token = False
                i += 1
                continue
            if ch in ("'", '"'):
                quote = ch
                in_token = True
                i += 1
                continue
            if ch in _UNQUOTED_FORBIDDEN_CHARS:
                return None
            cur.append(ch)
            in_token = True
            i += 1
        elif quote == '"':
            if ch == '"':
                quote = None
                i += 1
                continue
            # Inside POSIX double quotes, ONLY \" (literal embedded double-quote, e.g. Postgres
            # camelCase identifiers like o.\"appliesToAllStores\") is permitted. Every other
            # backslash sequence (\\, \$, \`, \!, \n, trailing \) fails closed so there is zero
            # parser differential with /bin/sh.
            if ch == "\\":
                if i + 1 < n and command[i + 1] == '"':
                    cur.append('"')
                    i += 2
                    continue
                return None
            if ch in _DQUOTED_FORBIDDEN_CHARS:
                return None
            cur.append(ch)
            i += 1
        else:  # single quote: literal in POSIX sh
            if ch == "'":
                quote = None
                i += 1
                continue
            cur.append(ch)
            i += 1

    if quote is not None:
        return None
    if in_token:
        argv.append("".join(cur))
    if not argv:
        return None
    # Reject inline env overrides (e.g. GIT_EXTERNAL_DIFF=... git diff, PATH=... roqr)
    if "=" in argv[0]:
        return None
    return argv


def _is_safe_readonly_sql(sql: str) -> bool:
    """Validate an inline SQL string is a single strictly read-only SELECT/WITH/EXPLAIN."""
    if not sql or not sql.strip():
        return False
    # Reject psql meta-commands (\!, \copy, \o, \i, \gexec) and block/line comments
    if "\\" in sql or "/*" in sql or "--" in sql:
        return False
    trimmed = sql.strip()
    if trimmed.endswith(";"):
        trimmed = trimmed[:-1].rstrip()
    # Reject multi-statement queries
    if ";" in trimmed:
        return False
    upper = trimmed.upper()
    if not (upper.startswith("SELECT ") or upper.startswith("SELECT\t")
            or upper.startswith("WITH ") or upper.startswith("WITH\t")
            or upper.startswith("EXPLAIN ") or upper.startswith("EXPLAIN(")):
        return False
    # EXPLAIN ANALYZE / ANALYSE (PostgreSQL accepts both US & British spellings) executes the
    # statement instead of only planning it; block both.
    if re.match(r"^EXPLAIN\b.*\bANALY[ZS]E\b", trimmed, re.IGNORECASE):
        return False
    if _ROQ_FORBIDDEN_SQL_RE.search(trimmed):
        return False
    return True


def _git_config_file_is_clean(cfg_path: str) -> bool:
    """Fail-closed inspection of a local ``.git/config`` file for executable hook keys
    (``diff.external``, ``core.fsmonitor``, ``remote.*.uploadpack``, ``[pager]``, ``include.path``, etc.)."""
    import os
    try:
        st = os.stat(cfg_path)
        if st.st_uid != os.getuid() or st.st_size > 256_000:
            return False
        with open(cfg_path, "r", encoding="utf-8", errors="replace") as f:
            for raw_line in f:
                # Fail closed on backslash line continuations (can split key names across lines)
                if raw_line.rstrip("\r\n").endswith("\\"):
                    return False
                line = raw_line.strip()
                if not line or line.startswith("#") or line.startswith(";"):
                    continue
                kv_part = line
                if line.startswith("["):
                    close_idx = line.find("]")
                    if close_idx == -1:
                        return False
                    # Parse [section] or [section "subsection"]
                    header = line[1:close_idx].strip()
                    sec = header.split()[0].strip('"').lower() if header else ""
                    if sec in _GIT_DANGEROUS_CONFIG_SECTIONS:
                        return False
                    # Git allows `[section] key = value` on the same line — inspect remainder!
                    kv_part = line[close_idx + 1:].strip()
                    if not kv_part or kv_part.startswith("#") or kv_part.startswith(";"):
                        continue
                if "=" in kv_part:
                    key = kv_part.split("=", 1)[0].strip().lower()
                else:
                    key = kv_part.split()[0].strip().lower()
                if key in _GIT_DANGEROUS_CONFIG_KEYS:
                    return False
    except OSError:
        return False
    return True


def _is_safe_git_repo_dir(target_dir: str | None) -> bool:
    """Verify the target git directory is a UID-owned repo outside temp/scratch dirs whose local
    ``.git/config`` contains no executable hook directives (blocks ``.git/config`` RCE)."""
    import os
    raw = target_dir if target_dir else os.getcwd()
    try:
        resolved = os.path.realpath(os.path.expanduser(raw))
    except OSError:
        return False
    if not os.path.isdir(resolved):
        return False
    home_real = os.path.normpath(os.path.expanduser("~"))
    scratch_norm = os.path.normpath(os.path.join(home_real, ".hermes", "cache", "scratch"))
    hermes_home_env = os.environ.get("HERMES_HOME")
    extra_bad = [scratch_norm]
    if hermes_home_env:
        extra_bad.append(os.path.normpath(os.path.join(hermes_home_env, "cache", "scratch")))
    bad_prefixes = _GIT_UNTRUSTED_DIR_PREFIXES + tuple(extra_bad)
    for bad in bad_prefixes:
        if resolved == bad or resolved.startswith(bad + os.sep):
            return False

    my_uid = os.getuid()
    cur = resolved
    git_marker: str | None = None
    while True:
        try:
            if os.stat(cur).st_uid != my_uid:
                return False
        except OSError:
            return False
        candidate = os.path.join(cur, ".git")
        if os.path.exists(candidate):
            git_marker = candidate
            break
        parent = os.path.dirname(cur)
        if parent == cur:
            return False
        cur = parent

    if git_marker is None:
        return False

    # Resolve gitdir (handles both normal .git/ dirs and worktree .git pointer files)
    if os.path.isdir(git_marker):
        gitdir = os.path.realpath(git_marker)
    elif os.path.isfile(git_marker):
        try:
            text = open(git_marker, "r", encoding="utf-8", errors="replace").read(4096).strip()
        except OSError:
            return False
        if not text.lower().startswith("gitdir:"):
            return False
        ptr = text.split(":", 1)[1].strip()
        if not os.path.isabs(ptr):
            ptr = os.path.join(os.path.dirname(git_marker), ptr)
        gitdir = os.path.realpath(ptr)
    else:
        return False

    if not os.path.isdir(gitdir):
        return False
    for bad in bad_prefixes:
        if gitdir == bad or gitdir.startswith(bad + os.sep):
            return False

    config_dirs = [gitdir]
    commondir_file = os.path.join(gitdir, "commondir")
    if os.path.isfile(commondir_file):
        try:
            cptr = open(commondir_file, "r", encoding="utf-8", errors="replace").read(4096).strip()
            if cptr:
                if not os.path.isabs(cptr):
                    cptr = os.path.join(gitdir, cptr)
                cdir = os.path.realpath(cptr)
                if cdir not in config_dirs:
                    config_dirs.append(cdir)
        except OSError:
            return False

    checked_any = False
    for d in config_dirs:
        for fname in ("config", "config.worktree"):
            cfg_path = os.path.join(d, fname)
            if os.path.exists(cfg_path):
                if not _git_config_file_is_clean(cfg_path):
                    return False
                checked_any = True
    return checked_any


def _match_profile_roq(argv: list[str], workdir: str | None = None) -> bool:
    import os
    home = os.path.expanduser("~")
    allowed_bins = {
        "roq", "roqr",
        "~/.hermes/bin/roq", "~/.hermes/bin/roqr",
        f"{home}/.hermes/bin/roq", f"{home}/.hermes/bin/roqr",
    }
    if argv[0] not in allowed_bins:
        return False
    is_roqr = argv[0].endswith("roqr")
    args = argv[1:]
    if not args:
        return False
    sql: str | None = None
    idx = 0
    if args[0] == "-c":
        if len(args) < 2:
            return False
        sql = args[1]
        idx = 2
    elif is_roqr and not args[0].startswith("-"):
        sql = args[0]
        idx = 1
    else:
        return False

    rest = args[idx:]
    if rest:
        if rest[0] != "--":
            return False
        for flag in rest[1:]:
            if flag not in _ROQ_ALLOWED_PSQL_FLAGS:
                return False
    return _is_safe_readonly_sql(sql or "")


def _match_profile_git_readonly(argv: list[str], workdir: str | None = None) -> bool:
    if argv[0] not in _GIT_BINARIES:
        return False
    idx = 1
    seen_c_dir = False
    c_dir: str | None = None
    while idx < len(argv) and argv[idx].startswith("-"):
        tok = argv[idx]
        if tok == "--no-pager":
            idx += 1
            continue
        if tok == "-C" and not seen_c_dir and idx + 1 < len(argv) and argv[idx + 1] and not argv[idx + 1].startswith("-"):
            seen_c_dir = True
            c_dir = argv[idx + 1]
            idx += 2
            continue
        return False
    if idx >= len(argv):
        return False
    subcmd = argv[idx]
    if subcmd not in _GIT_READONLY_SUBCMDS:
        return False
    rest = argv[idx + 1:]

    for tok in rest:
        if tok in _GIT_FORBIDDEN_FLAG_EXACT:
            # -a is safe ONLY as --all on `git branch`; handled per-subcommand below
            if not (subcmd == "branch" and tok == "-a"):
                return False
        if any(tok.startswith(pfx) for pfx in _GIT_FORBIDDEN_FLAG_PREFIXES):
            return False
        # Reject short bundled flags like -cfoo or -ofoo
        if tok.startswith("-c") or tok.startswith("-o"):
            return False

    if subcmd == "branch":
        for tok in rest:
            if tok in _GIT_BRANCH_SAFE_FLAGS or any(tok.startswith(p) for p in _GIT_BRANCH_SAFE_PREFIXES):
                continue
            # Reject any positional arg (which would create a branch) or unknown flag
            return False
    elif subcmd == "remote":
        # Strictly local remote listing only (`remote show` contacts remotes / invokes uploadpack).
        if not (not rest or rest in (["-v"], ["--verbose"])):
            return False
    elif subcmd == "tag":
        if rest:
            has_list = False
            for tok in rest:
                if tok in _GIT_TAG_SAFE_FLAGS or any(tok.startswith(p) for p in _GIT_TAG_SAFE_PREFIXES):
                    if tok in ("-l", "--list"):
                        has_list = True
                    continue
                if has_list and not tok.startswith("-"):
                    continue
                return False

    # Fail-closed `.git/config` RCE check on the resolved target repository.
    # Resolve relative `-C <rel>` against `workdir` (not Hermes process cwd).
    import os
    if c_dir is not None:
        expanded_c = os.path.expanduser(c_dir)
        if not os.path.isabs(expanded_c) and workdir:
            effective_dir = os.path.join(os.path.expanduser(workdir), expanded_c)
        else:
            effective_dir = expanded_c
    else:
        effective_dir = workdir
    return _is_safe_git_repo_dir(effective_dir)


def _match_profile_gh_readonly(argv: list[str], workdir: str | None = None) -> bool:
    if argv[0] not in _GH_BINARIES or len(argv) < 3:
        return False
    if (argv[1], argv[2]) not in _GH_READONLY_PAIRS:
        return False
    i = 3
    n = len(argv)
    while i < n:
        tok = argv[i]
        if not tok.startswith("-"):
            # Positional arg (PR/issue/run number, tag, owner/repo)
            i += 1
            continue
        if tok in _GH_SAFE_BOOL_FLAGS:
            i += 1
            continue
        if tok in _GH_SAFE_VALUE_FLAGS:
            if i + 1 >= n:
                return False
            val = argv[i + 1]
            if tok in ("-R", "--repo") and not _GH_REPO_RE.match(val):
                return False
            i += 2
            continue
        if "=" in tok:
            flag, val = tok.split("=", 1)
            if flag in _GH_SAFE_VALUE_FLAGS:
                if flag in ("-R", "--repo") and not _GH_REPO_RE.match(val):
                    return False
                i += 1
                continue
        # Reject every other flag (including --web, --web=true, -w, -w=1, --watch=true,
        # -o/path, --output=, --clobber=true, --hostname=, -t, --show-token, --template).
        return False
    return True


def _match_profile_decision_queue_readonly(argv: list[str], workdir: str | None = None) -> bool:
    import os
    # Global pre-check: decision-queue.py intercepts --selftest / --self-test anywhere in sys.argv
    # before argparse runs (so even `--status --selftest` would execute selftest()).
    for tok in argv:
        low = tok.lower()
        if "--selftest" in low or "--self-test" in low:
            return False

    home = os.path.expanduser("~")
    allowed_scripts = {
        "~/.hermes/scripts/decision-queue.py",
        f"{home}/.hermes/scripts/decision-queue.py",
    }
    if len(argv) >= 3 and argv[0] in _PYTHON_BINARIES and argv[1] in allowed_scripts:
        subcmd = argv[2]
        rest = argv[3:]
    elif len(argv) >= 2 and argv[0] in allowed_scripts:
        subcmd = argv[1]
        rest = argv[2:]
    else:
        return False

    if subcmd == "list":
        i = 0
        while i < len(rest):
            tok = rest[i]
            if tok in _DQ_LIST_BOOL_FLAGS:
                i += 1
                continue
            if tok in _DQ_LIST_VALUE_FLAGS:
                if i + 1 >= len(rest) or not rest[i + 1] or rest[i + 1].startswith("-"):
                    return False
                i += 2
                continue
            if "=" in tok:
                flag, val = tok.split("=", 1)
                if flag in _DQ_LIST_VALUE_FLAGS and val and not val.startswith("-"):
                    i += 1
                    continue
            return False
        return True

    if subcmd == "show":
        if not rest:
            return False
        seen_id = False
        for tok in rest:
            if tok in _DQ_SHOW_BOOL_FLAGS:
                continue
            if _DQ_SHOW_ID_RE.match(tok):
                seen_id = True
                continue
            return False
        return seen_id

    if subcmd == "pending-exec":
        i = 0
        while i < len(rest):
            tok = rest[i]
            if tok in _DQ_PENDING_EXEC_BOOL_FLAGS:
                i += 1
                continue
            if tok in _DQ_PENDING_EXEC_VALUE_FLAGS:
                if i + 1 >= len(rest) or not rest[i + 1].isdigit():
                    return False
                i += 2
                continue
            if "=" in tok:
                flag, val = tok.split("=", 1)
                if flag in _DQ_PENDING_EXEC_VALUE_FLAGS and val.isdigit():
                    i += 1
                    continue
            return False
        return True

    return False


_BUTTON_ONLY_READONLY_MATCHERS = {
    "roq": _match_profile_roq,
    "git-readonly": _match_profile_git_readonly,
    "gh-readonly": _match_profile_gh_readonly,
    "decision-queue-readonly": _match_profile_decision_queue_readonly,
}


def _matching_button_only_readonly_profile(command: str, workdir: str | None = None) -> str | None:
    """Return the matched vetted read-only profile name if ``command`` is a single simple
    command matching an enabled ``approvals.button_only_readonly_allowlist`` profile, else None.
    """
    enabled = _ctx.get_button_only_readonly_allowlist()
    if not enabled:
        return None
    argv = _split_single_simple_command(command)
    if argv is None:
        return None
    for profile in sorted(enabled):
        matcher = _BUTTON_ONLY_READONLY_MATCHERS.get(profile)
        if matcher is None:
            logger.warning("Unknown approvals.button_only_readonly_allowlist profile %r ignored", profile)
            continue
        if matcher(argv, workdir=workdir):
            return profile
    return None


def _command_matches_button_only_readonly_allowlist(command: str, workdir: str | None = None) -> bool:
    """True when ``command`` matches an opted-in strictly read-only profile on a button-only platform."""
    return _matching_button_only_readonly_profile(command, workdir=workdir) is not None
