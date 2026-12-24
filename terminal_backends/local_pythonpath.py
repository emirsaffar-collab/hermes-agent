"""Hermes-owned PYTHONPATH stripping for child processes. Launchers prepend the repo
root and the Hermes venv's site-packages so the backend can ``import tools``; leaked
into a child Python of a DIFFERENT version they load the backend's C extensions and
crash. Only entries proven Hermes-owned by *path provenance* are removed — never by a
cross-version heuristic. Module state (``_hermes_repo_root_aliases``, ``_in_venv``,
``_hermes_site_packages``) lives in ``terminal_backends.local`` (via :func:`_state`)
so tests monkeypatching it there keep working."""

import logging
import os
import platform
import re
import sys
from pathlib import Path

from hermes_constants import profile_layout_root
from terminal_backends.local_env_policy import _ACTIVE_VENV_MARKER_VARS

_IS_WINDOWS = platform.system() == "Windows"
_POSIX_PYVER_DIR_RE = re.compile(r"^python\d+\.\d+$")

logger = logging.getLogger("terminal_backends.local")


def _state():
    """Return the ``terminal_backends.local`` module (owner of the caches)."""
    from terminal_backends import local

    return local


def _same_path(left: Path, right: Path) -> bool:
    """Compare path spellings with host filesystem case semantics."""
    return [os.path.normcase(p) for p in left.parts] == [os.path.normcase(p) for p in right.parts]


def _build_hermes_repo_root_aliases(
    resolved_root: Path, lexical_root: Path, configured_home: Path,
) -> tuple[Path, ...]:
    """Exact repo-root spellings emitted by Hermes launchers. Mirrors
    ``gateway_windows._preserve_hermes_home_path`` (physical path under the resolved
    HERMES_HOME -> configured spelling) so a junction-backed install matches without
    treating arbitrary HERMES_HOME descendants as Hermes-owned. A repo-level junction
    (possibly cross-drive) is accepted only when a strict resolve proves
    <root>/<repo dirname> is the physical root (fail-closed)."""
    candidates = [resolved_root, lexical_root]
    # Profile re-home: with --profile the configured home is <root>/profiles/<name>
    # and the repo lives beside the profiles dir (as get_default_hermes_root() does).
    home_candidates = [configured_home]
    if (root := profile_layout_root(configured_home)) != configured_home:
        home_candidates.append(root)
    for home in home_candidates:
        try:
            resolved_home = home.resolve()
            home_key = os.path.normcase(str(resolved_home))
            if os.path.commonpath([home_key, os.path.normcase(str(resolved_root))]) == home_key:
                candidates.append(home / os.path.relpath(str(resolved_root), str(resolved_home)))
        except (OSError, ValueError):
            pass
    # Repo-level junction recovery (commonpath raises across drives, so the
    # home-relative mapping above cannot express a cross-drive link).
    for home in home_candidates:
        repo_candidate = home / resolved_root.name
        try:
            if repo_candidate.resolve(strict=True) == resolved_root.resolve(strict=True):
                candidates.append(repo_candidate)
        except OSError:
            pass
    aliases: list[Path] = []
    for candidate in candidates:
        if not any(_same_path(candidate, existing) for existing in aliases):
            aliases.append(candidate)
    return tuple(aliases)


def _validated_runtime_venv(env: dict) -> Path | None:
    """Producer-owned runtime venv, or None: PM's committed generation, else a sealed
    payload's shipped venv (its interpreter is not a venv, so ``_in_venv`` misses it),
    else VIRTUAL_ENV. The variable alone is not provenance (users carry unrelated
    venvs): require the legacy Windows base-Python producer's exact ``<repo>/venv``
    layout AND a real ``pyvenv.cfg``."""
    from pm.environments import payload_venv, runtime_facts_path, selected_venv

    from hermes_cli._startup_fast import project_root_str
    root = Path(project_root_str())
    if runtime_facts_path(root).is_file():
        return selected_venv(root)
    try:
        shipped = payload_venv(root)
    except (RuntimeError, OSError):  # a manifest that escapes its root reads as "not a payload"
        shipped = None
    # Require the real venv, as the VIRTUAL_ENV branch does: a stray manifest.json beside a
    # checkout must not hand back a phantom path that shadows the user's own venv.
    if shipped is not None and (shipped / "pyvenv.cfg").is_file():
        return shipped
    candidate = Path(env.get("VIRTUAL_ENV") or "")
    if not env.get("VIRTUAL_ENV") or not any(
            _same_path(candidate, root / "venv") for root in _state()._hermes_repo_root_aliases):
        return None
    try:
        return candidate if (candidate / "pyvenv.cfg").is_file() else None
    except OSError:
        return None


def _get_hermes_site_packages(env: dict) -> list[Path]:
    """Exact site-packages dirs owned by the Hermes runtime (cached):
    ``site.getsitepackages()`` with a ``sys.prefix`` fallback, plus a validated
    Windows base-interpreter launch's ``VIRTUAL_ENV/Lib/site-packages``."""
    local = _state()
    if local._hermes_site_packages is None:
        result: list[Path] = []
        if local._in_venv:
            try:
                import site
                result.extend(Path(sp) for sp in site.getsitepackages())
            except Exception:
                pass
            if not result:
                pyver = f"python{sys.version_info[0]}.{sys.version_info[1]}"
                result.append(Path(sys.prefix) / "Lib" / "site-packages" if _IS_WINDOWS
                              else Path(sys.prefix) / "lib" / pyver / "site-packages")
        local._hermes_site_packages = list(result)
    result = list(local._hermes_site_packages)

    runtime_venv = _validated_runtime_venv(env)
    if runtime_venv is not None:
        from pm.environments import site_packages
        runtime_site_packages = site_packages(runtime_venv)
        if not any(_same_path(runtime_site_packages, existing) for existing in result):
            result.append(runtime_site_packages)
    return result


def _strip_hermes_owned_pythonpath_and_runtime_markers(env: dict) -> None:
    """Strip Hermes-owned PYTHONPATH entries, then the runtime marker vars. Order is
    load-bearing: PYTHONPATH filtering runs BEFORE the markers go so a validated Windows
    base-interpreter launch (VIRTUAL_ENV -> <repo>/venv) can still prove ownership."""
    _strip_hermes_owned_pythonpath(env)
    for _marker in _ACTIVE_VENV_MARKER_VARS:
        env.pop(_marker, None)


def _pm_environments_roots() -> tuple[Path, ...]:
    """Hermes-owned PM dependency-generation parent dirs (``<install_state>/environments``).

    When PM rotates ``facts.json`` to a new generation while a long-lived bare-store-Python
    daemon (gateway / serve) stays running, the daemon's own ``os.environ['PYTHONPATH']``
    still carries the PREVIOUS generation's ``site-packages``. Matching only ``selected_venv``
    leaves that stale generation unstripped and leaks Hermes's Python 3.14 C-extensions into
    child Python 3.11 processes. Checking the install's ``environments`` root preserves strict
    path provenance (never user paths, never descendants) across generation rotations and GC.
    """
    from pm.environments import (
        install_key,
        install_state_dir,
        owning_home_root,
        runtime_facts_path,
    )
    from hermes_cli._startup_fast import project_root_str

    root = Path(project_root_str())
    candidates: list[Path] = []
    if runtime_facts_path(root).is_file():
        candidates.append(install_state_dir(root) / "environments")
    try:
        owner = owning_home_root(root)
    except Exception:
        owner = None
    if owner is not None:
        owner_state = owner / "installs" / install_key(root)
        if (owner_state / "facts.json").is_file():
            candidates.append(owner_state / "environments")

    roots: list[Path] = []
    for cand in candidates:
        if not any(_same_path(cand, existing) for existing in roots):
            roots.append(cand)
        try:
            resolved = cand.resolve()
            if not any(_same_path(resolved, existing) for existing in roots):
                roots.append(resolved)
        except OSError:
            pass
    return tuple(roots)


def _is_pm_generation_site_packages(candidate: Path, env_roots: tuple[Path, ...]) -> bool:
    """True iff *candidate* is an exact PM generation ``site-packages`` dir beneath *env_roots*."""
    if not env_roots:
        return False
    variants = [candidate]
    try:
        resolved = candidate.resolve()
        if resolved != candidate:
            variants.append(resolved)
    except OSError:
        pass
    for var in variants:
        cand_parts = [os.path.normcase(p) for p in var.parts]
        for root in env_roots:
            root_parts = [os.path.normcase(p) for p in root.parts]
            if len(cand_parts) <= len(root_parts) or cand_parts[:len(root_parts)] != root_parts:
                continue
            rel = cand_parts[len(root_parts):]
            # Windows: <gen>/venv/Lib/site-packages ; POSIX: <gen>/venv/lib/pythonX.Y/site-packages
            if len(rel) == 4 and rel[0] and rel[1] == "venv" and rel[2].lower() == "lib" and rel[3] == "site-packages":
                return True
            if (
                len(rel) == 5
                and rel[0]
                and rel[1] == "venv"
                and rel[2] == "lib"
                and _POSIX_PYVER_DIR_RE.match(rel[3])
                and rel[4] == "site-packages"
            ):
                return True
    return False


def _strip_hermes_owned_pythonpath(env: dict) -> None:
    """Remove Hermes-owned PYTHONPATH entries: only exact matches of the repo root
    (any launcher spelling) and runtime site-packages (including prior PM dependency
    generations under this install's ``environments/`` root) — never descendants, which are
    user paths. Empty components (= cwd) and everything else are preserved.

    Everything else -- user libs, Nix plugin paths, a pythonX.Y/site-packages entry meant for a DIFFERENT
    child version -- is preserved byte-for-byte: ownership is decided by path provenance, never by a
    cross-version heuristic (#74817 follow-up).
    """
    pp = env.get("PYTHONPATH")
    if not pp:
        return
    owned_paths = [*_get_hermes_site_packages(env), *_state()._hermes_repo_root_aliases]
    env_roots = _pm_environments_roots()
    entries = pp.split(os.pathsep)
    stripped = [
        e for e in entries
        if e and (
            any(_same_path(Path(e), p) for p in owned_paths)
            or _is_pm_generation_site_packages(Path(e), env_roots)
        )
    ]
    kept = [e for e in entries if e not in stripped]
    if kept:
        env["PYTHONPATH"] = os.pathsep.join(kept)
    else:
        env.pop("PYTHONPATH", None)
    if stripped:
        logger.debug("Stripped Hermes-owned entries from PYTHONPATH: %s", stripped)
