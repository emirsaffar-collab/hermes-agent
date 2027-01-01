"""``gateway.sessiondb_loop_guard`` (config.yaml): SessionDB storage calls made on an event-loop thread are flagged.

The guard is off (nothing wrapped) unless installed; ``raise`` fails the call on a loop thread and
leaves worker threads alone. The composed test runs a real owner through a cron fire and an inbound
messaging turn with the guard recording, and pins the loop-side population: the per-poll and
per-claim reads moved off the loop never come back, and any on-loop call site not named below fails
the test, so a new one is a reviewed decision, not a silent regression.
"""
import asyncio
import os
import threading

import pytest

import hermes_state_loop_guard as guard

# Loop-side reads that stay on the loop on purpose (``(module, function)`` of the caller), each because
# it is paired, in one loop step, with loop-only state:
KEPT_ON_LOOP = {
    # The pending/handle snapshot published under ``event_stream.lock`` with the stream's own state.
    ('gateway/session_authority.py', '_handle_and_rows'), ('gateway/session_authority.py', '_pending_rows'),
    # Restores mutate ``authority.sessions`` and the SessionStore's entries, which only the loop mutates.
    ('gateway/session_local_recovery.py', 'owned_receipt'), ('gateway/session_local_recovery.py', '_stored_receipt'),
    ('gateway/session_local_recovery.py', '_checked_entry'),
    ('gateway/session_local_recovery.py', '_with_untracked_compression'),
    ('gateway/session_local_recovery.py', 'restore_local_session'),
    # On-demand restore validates then publishes without yielding; startup calls this helper in a worker.
    ('gateway/session_local_recovery.py', 'prepare_local_session'),
    # Compression-lineage lookups used by the synchronous route helpers.
    ('gateway/session_authority.py', 'logical_owner'), ('gateway/session_authority.py', 'physical_target'),
    # Registered in the same step as the delivery waiter: an await here lets a settled drain hand the
    # reply to that waiter and the read then drop it (``admit_message``).
    ('gateway/session_ingress.py', 'admit_message'),
    # A cron fire's exact-retry check before its off-loop creation commit (``_create``).
    ('gateway/session_cron.py', '_create'),
    # The routing index's one-time load in a fresh process.
    ('gateway/session_persistence.py', '_load_routing_rows_into'),
}
# The hot paths: a running cron job's poll (every <= 2 s per job) and the FIFO claim's reads (every
# turn). Their direct reads (the innermost caller of the store) must never be on the loop again.
MOVED_OFF_LOOP = {('gateway/session_cron.py', 'operation'), ('gateway/session_cron.py', '_read_admission'),
                  ('gateway/session_authority.py', '_claim_next'), ('gateway/session_results.py', 'admission_result')}
HOT_READS = {('persistence/sqlite/authority/_admission_store.py', 'get_session_admission'),
             ('persistence/sqlite/authority/_admission_store.py', 'list_session_admissions'),
             ('gateway/session_results.py', 'admission_result')}


@pytest.fixture
def recording():
    guard.install('record')
    guard.clear()
    try:
        yield guard
    finally:
        guard.uninstall()


def _site(record):
    root = os.path.dirname(os.path.abspath(guard.__file__)) + os.sep
    path = record['site'].rsplit(':', 1)[0]
    return path.removeprefix(root), record['function']


def test_guard_is_inert_until_installed(tmp_path):
    from hermes_state import SessionDB
    from persistence.sqlite._holder import StoreHolder
    guard.uninstall()
    assert not getattr(StoreHolder, '_loop_guard_installed', False)
    db = SessionDB(tmp_path / 'state.db')

    async def on_loop():
        return db.get_session('missing')
    try:
        assert asyncio.run(on_loop()) is None
        assert guard.recorded() == []
    finally:
        db.close()


def test_raise_mode_refuses_on_the_loop_thread_and_allows_workers(tmp_path):
    from hermes_state import SessionDB
    db = SessionDB(tmp_path / 'state.db')
    guard.install('raise')

    async def probe():
        with pytest.raises(guard.LoopSessionDBCall, match='event-loop thread'):
            db.get_session('missing')
        with pytest.raises(guard.LoopSessionDBCall):
            db.create_session('s', source='cli')
        assert await asyncio.to_thread(db.get_session, 'missing') is None  # a worker is fine
        await asyncio.to_thread(db.create_session, 's', source='cli')
    try:
        asyncio.run(probe())
        assert db.get_session('s') is not None  # no loop on this thread: allowed
    finally:
        guard.uninstall()
        db.close()


def test_a_backend_repository_call_on_the_loop_is_flagged_at_its_caller(tmp_path, recording):
    from persistence import ProfileScope
    from persistence.sqlite import SQLiteBackend
    scope = ProfileScope(profile_dir=tmp_path, name='default')
    backend = SQLiteBackend({scope.hermes_home_key: tmp_path / 'state.db'})
    store = backend.open(scope)

    async def repository_calls_on_loop():
        assert store.sessions.get('missing') is None
        store.runtime.begin_epoch(instance_id='owner')
    try:
        asyncio.run(repository_calls_on_loop())
        records = recording.recorded()
        assert asyncio.run(asyncio.to_thread(store.sessions.get, 'missing')) is None  # a worker is fine
        assert len(recording.recorded()) == len(records)
    finally:
        backend.close()
    assert {record['kind'] for record in records} == {'read', 'write'}
    assert {_site(record) for record in records} == {
        ('tests/gateway/test_sessiondb_loop_guard.py', 'repository_calls_on_loop')}


def test_uninstall_leaves_the_session_db_members_forwarding_to_the_holder():
    from persistence.sqlite._holder import StoreHolder
    guard.uninstall()
    before = StoreHolder.__dict__['_read_ctx'], StoreHolder.__dict__['_execute_write']
    guard.install('record')
    try:
        assert StoreHolder.__dict__['_read_ctx'] is not before[0]
    finally:
        guard.uninstall()
    assert (StoreHolder.__dict__['_read_ctx'], StoreHolder.__dict__['_execute_write']) == before


def test_gateway_startup_installs_the_guard_from_config_yaml(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from gateway import run
    from gateway.run_startup_liveness import start_loop_liveness_guards
    (tmp_path / 'config.yaml').write_text('gateway:\n  sessiondb_loop_guard: warn\n', encoding='utf-8')
    monkeypatch.setattr(run, '_hermes_home', tmp_path)
    owner = SimpleNamespace(config=SimpleNamespace(loop_watchdog=False))
    loop = asyncio.new_event_loop()
    try:
        start_loop_liveness_guards(owner, loop)
        from persistence.sqlite._holder import StoreHolder
        assert StoreHolder._loop_guard_installed and guard._state['mode'] == 'warn'
        guard.uninstall()
        (tmp_path / 'config.yaml').write_text('gateway: {}\n', encoding='utf-8')
        start_loop_liveness_guards(owner, loop)
        assert not getattr(StoreHolder, '_loop_guard_installed', False)  # unset: nothing wrapped
    finally:
        guard.uninstall()
        loop.close()


@pytest.mark.asyncio
async def test_cron_run_and_inbound_turn_touch_sessiondb_on_the_loop_only_where_named(
        tmp_path, monkeypatch, recording):
    from cron import jobs, scheduler
    from cron.scheduler_authority import run_canonical_job
    from gateway import run
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.platforms.base import SendResult
    from gateway.platforms.event import MessageEvent
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_ingress_context import register_transport_home
    from tests.gateway.test_command_bypass_active_session import _StubAdapter

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', '42')
    monkeypatch.setattr('gateway.run._hermes_home', tmp_path)
    monkeypatch.setattr('hermes_state.DEFAULT_DB_PATH', tmp_path / 'state.db')
    monkeypatch.setattr(run, '_load_gateway_config', lambda *a: {'model': {}, 'platform_toolsets': {'cli': []}})
    monkeypatch.setattr(jobs, 'get_job', lambda jid: {'id': jid, 'prompt': 'p', 'model': 'm', 'name': 'job'})
    release = threading.Event()

    def run_job(job, *, extra_prompt, execution_id, cancel_event):
        release.wait(20)
        return (True, 'doc', 'answer', None)
    monkeypatch.setattr(scheduler, 'run_job', run_job)
    runner = GatewayRunner(GatewayConfig(multiplex_profiles=False, sessions_dir=tmp_path / 'sessions'))
    adapter = _StubAdapter(PlatformConfig(enabled=True, token='fixture', typing_indicator=False), Platform.TELEGRAM)
    sent = []

    async def send(chat_id, content, **kwargs):
        sent.append(content)
        return SendResult(success=True, message_id=str(len(sent)))
    monkeypatch.setattr(adapter, 'send', send)

    async def run_agent(**kwargs):
        return {'final_response': 'pong', 'messages': [], 'tools': [], 'history_offset': 0, 'last_prompt_tokens': 0}
    runner._run_agent = run_agent
    adapter.gateway_runner = runner
    runner.adapters = {Platform.TELEGRAM: adapter}
    register_transport_home(runner, None, tmp_path)
    await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='owner')
    runner._wire_adapter_handlers(adapter)
    recording.clear()  # boot is not under test
    try:
        firer = asyncio.create_task(asyncio.to_thread(run_canonical_job, {'id': 'job'}, execution_id='fire'))
        await asyncio.sleep(1.5)  # health: allow HX013 -- the firer polls the running job's status meanwhile
        source = adapter.build_source(chat_id='42', chat_type='dm', user_id='42')
        await adapter.handle_message(MessageEvent(text='ping', source=source, message_id='m1'))
        for _ in range(200):
            if 'pong' in sent:
                break
            await asyncio.sleep(0.05)  # health: allow HX013 -- waits for the turn's reply
        release.set()
        assert await asyncio.wait_for(firer, 20) == (True, 'doc', 'answer', None)
        records = recording.recorded()
    finally:
        release.set()
        await asyncio.to_thread(runner.session_store.close_all_db_handles)
    assert 'pong' in sent, sent
    sites = {_site(record) for record in records}

    def hot_caller(record):
        """The frame that called a moved ledger read, if this record is one."""
        frames = [_site({'site': f'{f.filename}:{f.lineno}', 'function': f.name}) for f in record['stack']]
        for inner, outer in zip(reversed(frames), list(reversed(frames))[1:]):
            if inner in HOT_READS:
                return outer
        return None
    regressed = sorted({caller for caller in map(hot_caller, records) if caller in MOVED_OFF_LOOP})
    assert not regressed, f'a cron poll or FIFO claim read SessionDB on the owner loop again from {regressed}'
    unexpected = sorted(sites - KEPT_ON_LOOP)
    assert not unexpected, f'new SessionDB call sites on the owner loop: {unexpected}'


@pytest.mark.asyncio
async def test_warn_mode_skips_extract_stack_on_repeat_site(tmp_path, monkeypatch, caplog):
    """Positive + negative polarity: repeat warn hits must skip traceback.extract_stack/linecache I/O,
    while a brand-new unwarned call site still captures its full warning stack once."""
    import logging
    import traceback as tb_mod
    from hermes_state import SessionDB

    db = SessionDB(tmp_path / 'state.db')
    guard.install('warn')
    try:
        def _repeat_reader():
            return db.get_session('missing-repeat')

        with caplog.at_level(logging.WARNING, logger='hermes_state_loop_guard'):
            _repeat_reader()
        first_warn_count = len([r for r in caplog.records if 'SessionDB read on the event-loop thread' in r.message])
        assert first_warn_count == 1

        # Positive control: repeat hits from the already-warned site must NOT invoke extract_stack()
        extract_calls = []
        orig_extract = tb_mod.extract_stack

        def _counting_extract(*args, **kwargs):
            extract_calls.append(1)
            return orig_extract(*args, **kwargs)

        monkeypatch.setattr(tb_mod, 'extract_stack', _counting_extract)
        for _ in range(10):
            _repeat_reader()
        assert extract_calls == [], f'repeat warn hits still called traceback.extract_stack ({len(extract_calls)}x)'

        # Negative control: a new distinct unwarned line MUST still call extract_stack and emit one warning
        with caplog.at_level(logging.WARNING, logger='hermes_state_loop_guard'):
            db.get_session('missing-second-site')
        assert len(extract_calls) == 1, f'expected 1 extract_stack call for new site, got {len(extract_calls)}'
        second_warn_count = len([r for r in caplog.records if 'SessionDB read on the event-loop thread' in r.message])
        assert second_warn_count == 2
    finally:
        guard.uninstall()
        db.close()


@pytest.mark.asyncio
async def test_completion_admission_offloaded_off_event_loop(monkeypatch):
    """Positive + negative polarity: run_notifications completion_admission calls execute in a worker
    thread (via asyncio.to_thread), never blocking the asyncio event-loop thread."""
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    import gateway.run_notifications as rn
    import gateway.session_automation as sa
    from gateway.run_notifications import GatewayNotificationsMixin

    loop_thread = threading.current_thread()
    observed_threads: list[threading.Thread] = []

    def _spy_completion_admission(runner, evt, route=None):
        observed_threads.append(threading.current_thread())
        return 'admitted-id'

    monkeypatch.setattr(sa, 'completion_admission', _spy_completion_admission)

    @asynccontextmanager
    async def _noop_scope():
        yield

    async def _fake_scope_or_refuse(runner, evt, label):
        return _noop_scope()

    async def _fake_batch_route(runner, evt, n):
        return ('owner-1', None)

    monkeypatch.setattr(rn, 'completion_event_scope_or_refuse', _fake_scope_or_refuse)
    monkeypatch.setattr(rn, 'batch_admission_route', _fake_batch_route)

    class _StubRunner(GatewayNotificationsMixin):
        def __init__(self):
            self.session_authority = object()
            self._completion_notification_batch_window = 0
            self._completion_notification_batches = {}
            self._completion_notification_batch_tasks = {}

        def _completion_delivery_identity(self, evt):
            return 'id-1'

        async def _preflight_completion_delivery(self, evt, claim):
            return SimpleNamespace(proceed=True, early_result=None, owner_session_id=None,
                                   proven_session_id=None, delegation_id=None, claim_id=None)

        @asynccontextmanager
        async def _completion_event_scope(self, evt):
            yield

    runner = _StubRunner()

    # Positive control 1: _deliver_completion_notification offloads completion_admission off the loop thread
    res = await runner._deliver_completion_notification('done', {'session_id': 's1'})
    assert res is True
    assert len(observed_threads) == 1
    assert observed_threads[0] is not loop_thread, 'completion_admission ran on the asyncio event-loop thread!'

    # Positive control 2: _flush_process_completion_batch (exact 2026-12-28 crash frame) offloads off loop thread
    fut = asyncio.get_running_loop().create_future()
    runner._completion_notification_batches['k1'] = [('text', {'session_id': 's1'}, fut)]
    await runner._flush_process_completion_batch('k1')
    assert fut.done() and fut.result() is True
    assert len(observed_threads) == 2
    assert observed_threads[1] is not loop_thread, 'batch completion_admission ran on the asyncio event-loop thread!'

    # Negative control: direct synchronous call runs on loop_thread (proves the assertion catches regressions)
    _spy_completion_admission(runner, {'session_id': 's1'})
    assert observed_threads[-1] is loop_thread


@pytest.mark.asyncio
async def test_session_automation_async_reads_offloaded_off_event_loop(monkeypatch):
    """CF-124 positive + negative polarity: async session_automation entry points offload
    synchronous route/owner/admission/envelope reads to worker threads via asyncio.to_thread."""
    from types import SimpleNamespace
    import gateway.run as gw_run
    import gateway.session_authorities as sa_auth
    import gateway.session_automation as sa
    import gateway.session_detached as sd
    import gateway.session_local_recovery as slr

    loop_thread = threading.current_thread()
    observed: dict[str, list[threading.Thread]] = {
        'replaced': [],
        'route_owner': [],
        'list_admissions': [],
        'logical_owner': [],
        'route_entry': [],
        'envelope': [],
    }

    fake_entry = SimpleNamespace(session_id='sess-1', session_key='k1', origin=None)

    class _FakeAuthority:
        profile_id = 'default'
        sessions = {}

        def logical_owner(self, sid):
            observed['logical_owner'].append(threading.current_thread())
            return f'root:{sid}'

    authority = _FakeAuthority()
    monkeypatch.setattr(sa_auth, 'active_authority', lambda runner: authority)
    monkeypatch.setattr(slr, 'restore_completion_route', lambda runner, key: None)
    monkeypatch.setattr(gw_run, '_format_gateway_process_notification', lambda evt: 'tick text')
    async def _fake_follow_pin(runner, event):
        return event
    monkeypatch.setattr(sd, 'follow_detached_pin', _fake_follow_pin)

    def _spy_replaced(runner, prepared):
        observed['replaced'].append(threading.current_thread())
        return False

    def _spy_route_and_owner(auth, key):
        observed['route_owner'].append(threading.current_thread())
        return (None, None)

    def _spy_list_admissions(auth, key):
        observed['list_admissions'].append(threading.current_thread())
        return (None, ())

    def _spy_route_entry(auth, key):
        observed['route_entry'].append(threading.current_thread())
        return fake_entry

    def _spy_envelope(auth, entry):
        observed['envelope'].append(threading.current_thread())
        return None

    monkeypatch.setattr(sa, '_replaced_tick_claimed', _spy_replaced)
    monkeypatch.setattr(sa, '_resolve_route_and_owner', _spy_route_and_owner)
    monkeypatch.setattr(sa, '_list_route_admissions', _spy_list_admissions)
    monkeypatch.setattr(sd, 'route_entry', _spy_route_entry)
    monkeypatch.setattr(sa, 'committed_route_envelope', _spy_envelope)

    class _StubRunner:
        def __init__(self):
            self.session_store = SimpleNamespace(
                get_entry=lambda key: fake_entry,
                lookup_by_session_key=lambda key: fake_entry,
            )
            self.async_session_store = SimpleNamespace(reset_session=self._reset_session)

        async def _reset_session(self, key):
            return None

        async def _inject_watch_notification(self, text, prepared):
            return False

        def _session_key_for_source(self, source):
            return 'k1'

    runner = _StubRunner()

    # 1. deliver_heartbeat -> _replaced_tick_claimed offloaded
    evt = {'session_key': 'k1', 'session_id': 'p1'}
    assert await sa.deliver_heartbeat(runner, evt) is False
    assert observed['replaced'] and observed['replaced'][-1] is not loop_thread

    # 2. prepare_heartbeat -> _resolve_route_and_owner offloaded
    assert await sa.prepare_heartbeat(runner, evt) is evt
    assert observed['route_owner'] and observed['route_owner'][-1] is not loop_thread

    # 3. withdraw_process_ticks -> _list_route_admissions offloaded
    await sa.withdraw_process_ticks(runner, evt)
    assert observed['list_admissions'] and observed['list_admissions'][-1] is not loop_thread

    # 4. move_route_wakes -> _resolve_logical_owners (logical_owner x2) offloaded
    await sa.move_route_wakes(runner, 'k1', 'old-sess')
    assert len(observed['logical_owner']) == 2
    assert all(t is not loop_thread for t in observed['logical_owner'])

    # 5. reset_and_rehome_messages -> logical_owner offloaded
    await sa.reset_and_rehome_messages(runner, 'k1', 'old-sess')
    assert len(observed['logical_owner']) == 3
    assert observed['logical_owner'][-1] is not loop_thread

    # 6. admit_route_wake -> route_entry + committed_route_envelope offloaded
    src = SimpleNamespace(platform=SimpleNamespace(value='google_chat'), chat_id='c1', user_id='u1')
    assert await sa.admit_route_wake(runner, object(), src, 'wake', 'test') is False
    assert observed['route_entry'] and observed['route_entry'][-1] is not loop_thread
    assert observed['envelope'] and observed['envelope'][-1] is not loop_thread

    # Negative control: direct synchronous calls run on loop_thread
    _spy_replaced(runner, evt)
    _spy_route_and_owner(authority, 'k1')
    _spy_envelope(authority, fake_entry)
    assert observed['replaced'][-1] is loop_thread
    assert observed['route_owner'][-1] is loop_thread
    assert observed['envelope'][-1] is loop_thread
