"""Debug guard: flag ``SessionDB`` storage calls made on a thread that is running an asyncio loop.

A synchronous SQLite read or write inside a coroutine blocks its whole event loop for as long as the
storage takes: on slow storage (a network filesystem holding WAL ``-shm`` locks) one call stops every
socket, timer, Stop and liveness probe the gateway serves. Async code reaches the store through a
worker (``asyncio.to_thread``, ``gateway.session_runtime_workers.tracked_write``) instead.

Off by default and free when off: nothing is wrapped until :func:`install` runs. The gateway installs
it at startup when config.yaml sets ``gateway.sessiondb_loop_guard`` (``warn`` logs each call site once with its
stack; ``raise`` raises :class:`LoopSessionDBCall` at the call). Tests call ``install('record')`` and
read :func:`recorded`. Only the store holder's two storage choke points are wrapped
(``StoreHolder._read_ctx`` and ``_execute_write``); every read and write, through ``SessionDB`` or a
backend repository, goes through one of them.
"""
import asyncio
import logging
import os
import sys
import threading
import traceback

logger = logging.getLogger(__name__)

CONFIG_KEY = 'gateway.sessiondb_loop_guard'
_MODES = ('warn', 'raise', 'record')
_RECORD_MAX = 2000

_state = {'mode': None}
_records: list = []
_warned: set = set()
_lock = threading.Lock()
_folder_internal_cache: dict[str, bool] = {}
_root_cache: dict[str, str] = {}


class LoopSessionDBCall(RuntimeError):
    """A SessionDB storage call ran on an event-loop thread (``gateway.sessiondb_loop_guard: raise``)."""


def _on_event_loop():
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _is_internal_frame(filename: str) -> bool:
    """Return True if ``filename`` belongs to the store, contextlib, or this guard.

    Caches ``os.path.realpath`` per directory so hot paths avoid repeated lstat walks.
    """
    name = os.path.basename(filename)
    if name == 'contextlib.py':
        return True
    dirname = os.path.dirname(filename)
    here = _root_cache.get('here')
    if here is None:
        from hermes_cli._startup_fast import project_root_str
        here = os.path.normcase(project_root_str())
        _root_cache['here'] = here
        _root_cache['backend'] = os.path.join(here, 'persistence', 'sqlite')
    backend = _root_cache['backend']
    cache_key = f'{dirname}\0{name.startswith("hermes_state")}'
    cached = _folder_internal_cache.get(cache_key)
    if cached is not None:
        return cached
    folder = os.path.normcase(os.path.realpath(dirname))
    is_internal = (
        (folder == here and name.startswith('hermes_state'))
        or folder == backend
        or folder.startswith(backend + os.sep)
    )
    if len(_folder_internal_cache) < 4096:
        _folder_internal_cache[cache_key] = is_internal
    return is_internal


def _caller(stack):
    """The innermost frame outside the store and this guard: the code that made the call."""
    for frame in reversed(stack):
        if _is_internal_frame(frame.filename):
            continue
        return frame
    return stack[-1]


def _caller_site_fast():
    """Resolve ``filename:lineno`` from live C frames without ``traceback.extract_stack``/``linecache`` I/O."""
    try:
        frame = sys._getframe(2)
    except (AttributeError, ValueError):
        return None
    last = frame
    while frame is not None:
        fn = frame.f_code.co_filename
        if not _is_internal_frame(fn):
            return f'{fn}:{frame.f_lineno}'
        last = frame
        frame = frame.f_back
    if last is None:
        return None
    return f'{last.f_code.co_filename}:{last.f_lineno}'


def _check(kind):
    mode = _state['mode']
    if mode is None or not _on_event_loop():
        return
    if mode == 'warn':
        # Fast path: skip traceback.extract_stack() (and its linecache.checkcache() stat storm)
        # whenever this call site has already been logged once.
        fast_site = _caller_site_fast()
        if fast_site is not None:
            with _lock:
                if fast_site in _warned:
                    return
    stack = traceback.extract_stack()[:-2]
    caller = _caller(stack)
    site = f'{caller.filename}:{caller.lineno}'
    if mode == 'raise':
        raise LoopSessionDBCall(f'SessionDB {kind} on the event-loop thread from {site}')
    with _lock:
        if mode == 'record':
            if len(_records) < _RECORD_MAX:
                _records.append({'kind': kind, 'site': site, 'function': caller.name,
                                 'thread': threading.current_thread().name, 'stack': stack})
            return
        if site in _warned:
            return
        _warned.add(site)
    logger.warning('SessionDB %s on the event-loop thread from %s (%s):\n%s', kind, site, caller.name,
                   ''.join(traceback.format_list(stack[-12:])))


def install(mode):
    """Wrap ``StoreHolder``'s storage choke points in ``mode``. Idempotent: a second call only
    changes the mode. Returns the active mode (None: not installed)."""
    if mode not in _MODES:
        logger.warning('%s=%r is not one of %s; guard not installed', CONFIG_KEY, mode, '/'.join(_MODES))
        return _state['mode']
    from persistence.sqlite._holder import StoreHolder
    if not getattr(StoreHolder, '_loop_guard_installed', False):
        read, write = StoreHolder._read_ctx, StoreHolder._execute_write

        def _read_ctx(self, *args, **kwargs):
            _check('read')
            return read(self, *args, **kwargs)

        def _execute_write(self, *args, **kwargs):
            _check('write')
            return write(self, *args, **kwargs)
        _read_ctx.__wrapped__, _execute_write.__wrapped__ = read, write
        StoreHolder._read_ctx, StoreHolder._execute_write = _read_ctx, _execute_write
        StoreHolder._loop_guard_installed = True
    _state['mode'] = mode
    return mode


def uninstall():
    """Restore the unwrapped methods (tests)."""
    from persistence.sqlite._holder import StoreHolder
    if getattr(StoreHolder, '_loop_guard_installed', False):
        StoreHolder._read_ctx = StoreHolder._read_ctx.__wrapped__
        StoreHolder._execute_write = StoreHolder._execute_write.__wrapped__
        StoreHolder._loop_guard_installed = False
    _state['mode'] = None
    clear()


def recorded():
    with _lock:
        return list(_records)


def clear():
    with _lock:
        _records.clear()
        _warned.clear()


def install_from_config(cfg):
    """Gateway startup hook: install in the mode ``gateway.sessiondb_loop_guard`` names in the raw
    config.yaml mapping *cfg*; unset, empty, ``off`` or false does nothing."""
    gateway = cfg.get('gateway') if isinstance(cfg, dict) else None
    value = gateway.get('sessiondb_loop_guard') if isinstance(gateway, dict) else None
    mode = str(value).strip().lower() if value not in (None, False) else ''
    if mode in ('', 'off', 'false', 'none'):
        return None
    mode = install(mode)
    if mode is not None:
        print(f'[gateway] {CONFIG_KEY}={mode}: SessionDB calls on the event loop are flagged', file=sys.stderr)
    return mode
