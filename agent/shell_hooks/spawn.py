"""The single subprocess site: ``spawn_hook`` runs a hook command with its JSON payload on stdin, in
its own process group, and reports every outcome (exit, timeout, spawn failure) in one result shape."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from contextlib import suppress
from typing import Any, Callable, Optional

# split_command_line, not shlex: shlex eats Windows path backslashes.
from hermes_cli._subprocess_compat import IS_WINDOWS, kill_process_tree, split_command_line, windows_hide_flags

from agent.memory_provider import spawn_context_thread
from agent.shell_hooks.spec import ShellHookSpec

# Popen failure -> diagnostic; WinError 193 gets its own below, everything else is str(exc).
_POPEN_ERRORS = ((FileNotFoundError, "command not found"), (PermissionError, "command not executable"))

# A hook configured as a bare script path runs on POSIX because the kernel reads its shebang.
# CreateProcess has no such mechanism and answers WinError 193 ("%1 is not a valid Win32
# application") for a text file, so every ``command: "~/.hermes/agent-hooks/x.sh"`` example in
# the hooks docs — the canonical shape — fails on Windows while the same config works everywhere
# else. Map the suffixes that shape uses to their interpreter; unmapped suffixes keep the OS
# failure so a typo still reads as "command not found" rather than a mystery interpreter error.
_WINDOWS_SCRIPT_INTERPRETERS = {".sh": "bash", ".bash": "bash", ".py": "python"}

# WinError 193 raised for a suffix we deliberately do not map.
_NOT_DIRECTLY_EXECUTABLE = "cannot be run directly on Windows (there is no shebang support): start it with its interpreter, e.g. 'bash <path>'"


def _windows_script_argv(argv: list[str]) -> list[str]:
    """``argv`` with the interpreter prepended when element 0 is an existing script we can name an
    interpreter for; unchanged otherwise, including on POSIX, where the shebang already works."""
    suffix = os.path.splitext(argv[0])[1].lower()
    kind = _WINDOWS_SCRIPT_INTERPRETERS.get(suffix)
    if kind is None or not os.path.isfile(argv[0]):
        return argv
    if kind == "python":
        return [sys.executable, *argv]
    # Resolved inside the caller's try: no Git for Windows raises RuntimeError carrying the
    # installer's own actionable guidance, which is a better diagnostic than any we could add.
    from terminal_backends.local import _find_bash
    return [_find_bash(), *argv]


def _darwin_shebang_argv(argv: list[str], env: dict[str, str]) -> list[str]:
    """Bypass macOS XNU kernel ``#!`` execution for hook scripts (``data.kalloc.1024`` wired leak).

    On macOS 26.x/27.x, kernel-resolved nested ``#!`` executions leak 1 KiB per spawn into wired
    zone ``data.kalloc.1024`` (never freed until reboot). Parsing the shebang in userspace and
    exec'ing the Mach-O interpreter directly preserves exact POSIX semantics (including
    ``PermissionError`` on non-executable scripts) while dropping kernel zone growth to 0.
    """
    exe = argv[0]
    if not os.path.isfile(exe) or not os.access(exe, os.X_OK):
        return argv
    try:
        with open(exe, "rb") as fh:
            head = fh.read(256)
    except OSError:
        return argv
    if not head.startswith(b"#!"):
        return argv
    first_line = head.splitlines()[0][2:].decode("utf-8", "replace").strip()
    if not first_line:
        return argv
    parts = first_line.split(None, 1)
    interp = parts[0]
    arg = parts[1].strip() if len(parts) == 2 else ""

    resolved: Optional[str] = None
    extra: list[str] = []
    if interp == "/usr/bin/env":
        if not arg:
            return argv
        env_parts = arg.split()
        # Preserve kernel handling for ``env -S ...`` / flag forms rather than emulating env flags.
        if not env_parts or env_parts[0].startswith("-"):
            return argv
        resolved = shutil.which(env_parts[0], path=env.get("PATH"))
        extra = env_parts[1:]
    else:
        if os.path.isfile(interp) and os.access(interp, os.X_OK):
            resolved = interp
            if arg:
                extra = [arg]
    if not resolved or not os.path.isfile(resolved) or not os.access(resolved, os.X_OK):
        return argv
    # Never replace one shebang with another shebang (avoid nested #! leak).
    try:
        with open(resolved, "rb") as fh:
            if fh.read(2) == b"#!":
                return argv
    except OSError:
        return argv
    return [resolved, *extra, *argv]


def _posix_spawn_enabled() -> bool:
    """True when HERMES_POSIX_SPAWN_HOOKS is explicitly enabled on a POSIX host with os.posix_spawn."""
    if IS_WINDOWS or not hasattr(os, "posix_spawn"):
        return False
    return os.environ.get("HERMES_POSIX_SPAWN_HOOKS", "").strip().lower() in ("1", "true", "yes", "on")


def _spawn_via_posix_spawn(
    argv: list[str], stdin_json: str, sub_env: dict[str, str], timeout: float, t0: float,
) -> tuple[int, str, str, bool]:
    """Run ``argv`` via ``os.posix_spawn`` (no Python fork/GIL hold) with its own process group.

    Returns ``(returncode, stdout, stderr, timed_out)``. Raises OSError subclasses matching
    ``subprocess.Popen`` on executable lookup / spawn failures so callers map ``_POPEN_ERRORS``
    identically.
    """
    import errno as _errno
    import select as _select
    import shutil as _shutil
    import signal as _signal

    exe = argv[0]
    if "/" not in exe:
        resolved = _shutil.which(exe, path=sub_env.get("PATH"))
        if not resolved:
            raise FileNotFoundError(_errno.ENOENT, os.strerror(_errno.ENOENT), exe)
        exe = resolved
    elif not os.path.exists(exe):
        raise FileNotFoundError(_errno.ENOENT, os.strerror(_errno.ENOENT), exe)
    elif os.path.isdir(exe):
        raise IsADirectoryError(_errno.EISDIR, os.strerror(_errno.EISDIR), exe)
    elif not os.access(exe, os.X_OK):
        raise PermissionError(_errno.EACCES, os.strerror(_errno.EACCES), exe)

    in_r, in_w = os.pipe()
    out_r, out_w = os.pipe()
    err_r, err_w = os.pipe()
    child_fds = [in_r, out_w, err_w]
    parent_fds = [in_w, out_r, err_r]
    pid: int | None = None
    try:
        file_actions = [
            (os.POSIX_SPAWN_DUP2, in_r, 0),
            (os.POSIX_SPAWN_DUP2, out_w, 1),
            (os.POSIX_SPAWN_DUP2, err_w, 2),
            (os.POSIX_SPAWN_CLOSE, in_r),
            (os.POSIX_SPAWN_CLOSE, in_w),
            (os.POSIX_SPAWN_CLOSE, out_r),
            (os.POSIX_SPAWN_CLOSE, out_w),
            (os.POSIX_SPAWN_CLOSE, err_r),
            (os.POSIX_SPAWN_CLOSE, err_w),
        ]
        pid = os.posix_spawn(exe, argv, sub_env, file_actions=file_actions, setpgroup=0)
    except BaseException:
        for fd in child_fds + parent_fds:
            with suppress(OSError):
                os.close(fd)
        raise
    for fd in child_fds:
        with suppress(OSError):
            os.close(fd)

    in_buf = memoryview(stdin_json.encode("utf-8", errors="replace"))
    in_off = 0
    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    os.set_blocking(in_w, False)
    os.set_blocking(out_r, False)
    os.set_blocking(err_r, False)
    open_w: int | None = in_w
    open_out: int | None = out_r
    open_err: int | None = err_r
    if len(in_buf) == 0:
        with suppress(OSError):
            os.close(in_w)
        open_w = None

    def _kill_group_and_reap() -> None:
        if pid is None:
            return
        with suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(pid, _signal.SIGTERM)
        grace_end = time.monotonic() + 0.2
        while time.monotonic() < grace_end:
            try:
                wpid, _ = os.waitpid(pid, os.WNOHANG)
                if wpid == pid:
                    return
            except ChildProcessError:
                return
            time.sleep(0.01)
        with suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(pid, _signal.SIGKILL)
        with suppress(ChildProcessError, OSError):
            os.waitpid(pid, 0)

    deadline = t0 + max(0.0, float(timeout))
    try:
        while open_w is not None or open_out is not None or open_err is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                _kill_group_and_reap()
                return (0, "", "", True)
            rlist = [fd for fd in (open_out, open_err) if fd is not None]
            wlist = [open_w] if open_w is not None else []
            try:
                rready, wready, _ = _select.select(rlist, wlist, [], min(remaining, 0.25))
            except InterruptedError:
                continue
            if open_w is not None and open_w in wready:
                try:
                    written = os.write(open_w, in_buf[in_off:])
                    in_off += written
                    if in_off >= len(in_buf):
                        with suppress(OSError):
                            os.close(open_w)
                        open_w = None
                except (BrokenPipeError, OSError):
                    with suppress(OSError):
                        os.close(open_w)
                    open_w = None
            for fd_kind, fd in (("out", open_out), ("err", open_err)):
                if fd is not None and fd in rready:
                    try:
                        chunk = os.read(fd, 65536)
                    except BlockingIOError:
                        continue
                    except OSError:
                        chunk = b""
                    if not chunk:
                        with suppress(OSError):
                            os.close(fd)
                        if fd_kind == "out":
                            open_out = None
                        else:
                            open_err = None
                    else:
                        (out_chunks if fd_kind == "out" else err_chunks).append(chunk)
        # Pipes closed; wait for process exit within remaining deadline.
        while True:
            try:
                wpid, status = os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                status = 0
                break
            if wpid == pid:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                _kill_group_and_reap()
                return (0, "", "", True)
            time.sleep(min(remaining, 0.005))
        returncode = -os.WTERMSIG(status) if os.WIFSIGNALED(status) else os.WEXITSTATUS(status)
        stdout = b"".join(out_chunks).decode("utf-8", errors="replace").replace("\r\n", "\n")
        stderr = b"".join(err_chunks).decode("utf-8", errors="replace").replace("\r\n", "\n")
        return (returncode, stdout, stderr, False)
    except BaseException:
        _kill_group_and_reap()
        raise
    finally:
        for fd in (open_w, open_out, open_err):
            if fd is not None:
                with suppress(OSError):
                    os.close(fd)


def spawn_hook(spec: ShellHookSpec, stdin_json: str, on_spawn: Optional[Callable[[subprocess.Popen], None]] = None,
               output_limit: Optional[int] = None) -> dict[str, Any]:
    """The single subprocess site: run ``spec.command`` with ``stdin_json`` on stdin. Same result keys for every outcome.
    ``on_spawn`` receives the live process (an ``async_rewake`` run keeps it to stop the hook early);
    ``output_limit`` keeps only the newest characters of each stream (a background hook may print for hours)."""
    result: dict[str, Any] = {"returncode": None, "stdout": "", "stderr": "", "timed_out": False, "elapsed_seconds": 0.0, "error": None}

    def failed(error: str) -> dict[str, Any]:
        result["error"] = error
        return result

    try:
        argv = split_command_line(os.path.expanduser(spec.command))
    except ValueError as exc:
        return failed(f"command {spec.command!r} cannot be parsed: {exc}")
    if not argv:
        return failed("empty command")
    from tools.context import host_feature_refusal
    if refusal := host_feature_refusal("shell_hooks", "A shell hook"):  # the one subprocess site
        return failed(refusal)
    t0 = time.monotonic()
    # Own process group on POSIX so a timed-out hook's descendants are reaped with it (Windows: kill_process_tree
    # / taskkill /T). Hooks that finish in time keep detached helpers alive.
    # detached-spawn: ok — awaited hook; its timeout kills the whole group (kill_process_tree)
    popen_kwargs: dict[str, Any] = {"creationflags": windows_hide_flags()} if IS_WINDOWS else {"process_group": 0}
    # HERMES_HOME follows the routed profile (the import-time environ holds the launch profile's), and
    # under multiplexing os.environ carries the DEFAULT profile's secrets, which a secondary's hook
    # script must not inherit; single-profile runs keep the process env byte-for-byte as before.
    from agent.secret_scope import is_multiplex_active
    from terminal_backends.local import build_subprocess_env
    sub_env = build_subprocess_env(scrub_secrets=is_multiplex_active())
    # p47-01 (flag HERMES_POSIX_SPAWN_HOOKS, default off): awaited hooks only. on_spawn needs the live Popen
    # (async_rewake) and output_limit needs the tail readers, so those runs keep the Popen path below.
    if on_spawn is None and output_limit is None and _posix_spawn_enabled():
        try:
            if sys.platform == "darwin":
                argv = _darwin_shebang_argv(argv, sub_env)
            rc, stdout, stderr, timed_out = _spawn_via_posix_spawn(argv, stdin_json, sub_env, spec.timeout, t0)
        except Exception as exc:  # health: allow BLE001 -- every spawn failure becomes the run's error result
            for cls, msg in _POPEN_ERRORS:
                if isinstance(exc, cls):
                    return failed(msg)
            return failed(str(exc))
        if timed_out:
            result.update(timed_out=True, elapsed_seconds=round(time.monotonic() - t0, 3))
            return result
        result.update(returncode=rc, stdout=stdout, stderr=stderr, elapsed_seconds=round(time.monotonic() - t0, 3))
        return result
    try:
        if IS_WINDOWS:
            argv = _windows_script_argv(argv)
        elif sys.platform == "darwin":
            argv = _darwin_shebang_argv(argv, sub_env)
        proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, encoding='utf-8', errors='replace', shell=False,
                                env=sub_env, **popen_kwargs)
    except Exception as exc:  # health: allow BLE001 -- every Popen failure becomes the run's error result
        for cls, msg in _POPEN_ERRORS:
            if isinstance(exc, cls):
                return failed(msg)
        if getattr(exc, "winerror", None) == 193:
            # Unmapped suffix (.zsh, .fish, .rb, …) — the raw WinError text is localized, so an
            # operator on a non-English Windows could not act on it at all.
            return failed(f"{argv[0]!r} {_NOT_DIRECTLY_EXECUTABLE}")
        return failed(str(exc))
    if on_spawn is not None:
        on_spawn(proc)
    try:
        if output_limit is None:
            stdout, stderr = proc.communicate(input=stdin_json, timeout=spec.timeout)
        else:
            stdout, stderr = _communicate_tail(proc, stdin_json, spec.timeout, output_limit)
    except BaseException as exc:
        # BaseException: the hook leads its own process group, so Ctrl+C's SIGINT never reaches it — only we can.
        kill_process_tree(proc)  # the whole tree — forked helpers holding the pipes would stall the drain
        with suppress(Exception):  # the tail readers drain on their own: only wait for the exit
            if output_limit is None:
                proc.communicate(timeout=1)
            else:
                proc.wait(timeout=1)
        if not isinstance(exc, Exception):
            raise
        if not isinstance(exc, subprocess.TimeoutExpired):  # pragma: no cover — defensive
            return failed(str(exc))
        result.update(timed_out=True, elapsed_seconds=round(time.monotonic() - t0, 3))
        return result
    result.update(returncode=proc.returncode, stdout=stdout or "", stderr=stderr or "", elapsed_seconds=round(time.monotonic() - t0, 3))
    return result


def _communicate_tail(proc: subprocess.Popen, stdin_json: str, timeout: float, limit: int) -> tuple[str, str]:
    """``communicate()`` that keeps only the newest ``limit`` characters of stdout and stderr. Raises
    ``TimeoutExpired`` like ``communicate``; the caller kills the tree, which ends the readers. Reads
    raw bytes as they arrive (a text ``read(n)`` waits for n characters, so a short last message
    would still sit in it when a helper the hook started keeps the pipe open)."""
    tails = {"stdout": b"", "stderr": b""}
    keep = limit * 4  # bytes: enough for ``limit`` characters of UTF-8

    def feed() -> None:
        with suppress(OSError):  # a hook that never reads its payload closes the pipe on exit
            if proc.stdin is not None:
                proc.stdin.write(stdin_json)
                proc.stdin.close()

    def drain(name: str) -> None:
        fd = getattr(proc, name).fileno()
        for chunk in iter(lambda: os.read(fd, 65536), b""):
            tails[name] = (tails[name] + chunk)[-keep:]

    threads = [spawn_context_thread(feed, name="shell-hook-stdin"),
               *(spawn_context_thread(drain, name=f"shell-hook-{n}", args=(n,)) for n in ("stdout", "stderr"))]
    for thread in threads:
        thread.start()
    proc.wait(timeout=timeout)
    for thread in threads:
        thread.join(timeout=1)
    out, err = (tails[n].decode("utf-8", errors="replace")[-limit:] for n in ("stdout", "stderr"))
    return out, err
