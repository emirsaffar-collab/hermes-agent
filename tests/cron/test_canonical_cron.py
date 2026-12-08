"""Agent cron must enter the owner before importing any agent-side storage."""
import asyncio
from contextlib import asynccontextmanager

from cron import scheduler
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


def test_agent_cron_is_transport_only_and_refuses_without_owner(monkeypatch):
    from hermes_cli import gateway_client
    calls = []

    @asynccontextmanager
    async def unavailable():
        calls.append('connect')
        raise gateway_client.GatewayClientError('owner_unavailable')
        yield

    monkeypatch.setattr(gateway_client, 'connect_gateway', unavailable)
    monkeypatch.setattr(scheduler, '_prepare_job_prompt', lambda *a: (_ for _ in ()).throw(
        AssertionError('agent prompt preparation belongs to the owner')))
    result = scheduler.run_job({'id': 'job', 'prompt': 'test'}, execution_id='fire')
    assert calls == ['connect']
    assert result[0] is False and 'owner_unavailable' in result[3]


def test_owner_ticker_uses_direct_admission_without_loopback(monkeypatch):
    from gateway import session_cron
    from types import SimpleNamespace
    from hermes_constants import get_hermes_home
    import threading

    async def probe():
        authority = SimpleNamespace(db=SimpleNamespace(db_path=str(get_hermes_home() / 'state.db')),
                                    persistence=storage_handle(get_hermes_home()))
        session_cron.bind_owner(authority)
        calls = []

        async def request(owner, operation, params, actor=None):
            assert owner is authority
            calls.append((operation, threading.get_ident()))
            if operation == 'submit':
                return {'session_id': 'cron-fire', 'admission_id': 'admit'}
            return {'status': 'terminal', 'result': [True, 'document', 'answer', None]}

        monkeypatch.setattr(session_cron, 'operation', request)
        # A nested job must not inherit its parent's execution authorization.
        token = session_cron._execution.set((authority, 'parent-session', 'parent-job', 'parent-fire'))
        try:
            result = await asyncio.to_thread(scheduler.run_job, {'id': 'job'}, execution_id='fire')
        finally:
            session_cron._execution.reset(token)
        assert result == (True, 'document', 'answer', None)
        assert [op for op, _ in calls] == ['submit', 'status']
        assert all(tid == threading.get_ident() for _, tid in calls)
        session_cron.unbind_owner(authority)

    asyncio.run(probe())


def test_lost_cron_ack_retains_identity_instead_of_reporting_failure(tmp_path, monkeypatch):
    from cron.scheduler_authority import run_canonical_job, CronExecutionUnknown
    from hermes_cli import gateway_client
    from hermes_constants import get_hermes_home
    import json
    import pytest

    class Peer:
        async def rpc(self, method, **params):
            raise gateway_client.GatewayClientError('Gateway disconnected')

    @asynccontextmanager
    async def connected():
        yield Peer()

    monkeypatch.setattr(gateway_client, 'connect_gateway', connected)
    with pytest.raises(CronExecutionUnknown):
        run_canonical_job({'id': 'job'}, execution_id='fire')
    records = list((get_hermes_home() / 'cron' / 'admissions').glob('*.json'))
    assert len(records) == 1
    assert json.loads(records[0].read_text())['params']['request_id'] == 'fire'


def test_pre_submit_journal_save_failure_returns_failed_not_unknown(tmp_path, monkeypatch):
    """If persisting the admission journal fails before ``submit`` is ever invoked
    (e.g. ``RuntimeError: Executor shutdown has been called`` during gateway teardown),
    the owner never received this fire and no journal exists on disk to reconcile a pause.
    ``run_canonical_job`` must return a plain failure instead of raising ``CronExecutionUnknown``."""
    from cron.scheduler_authority import run_canonical_job
    from hermes_cli import gateway_client
    from hermes_constants import get_hermes_home

    submit_called = []

    class Peer:
        async def rpc(self, method, **params):
            submit_called.append(method)
            return {'session_id': 's', 'admission_id': 'a'}

    @asynccontextmanager
    async def connected():
        yield Peer()

    async def broken_to_thread(func, /, *args, **kwargs):
        raise RuntimeError('Executor shutdown has been called')

    monkeypatch.setattr(gateway_client, 'connect_gateway', connected)
    monkeypatch.setattr(asyncio, 'to_thread', broken_to_thread)

    result = run_canonical_job({'id': 'job'}, execution_id='fire-shutdown')
    assert submit_called == []
    assert result[0] is False
    assert 'Executor shutdown has been called' in result[3]
    records = list((get_hermes_home() / 'cron' / 'admissions').glob('*.json'))
    assert records == []


def test_owner_pre_submit_executor_shutdown_returns_failed_not_unknown(monkeypatch):
    """Exact in-process owner reproduction of gateway teardown racing a cron fire:
    ``owner_for_home()`` returns the live authority, ``save()`` hits ``Executor shutdown has been called``
    before ``operation(authority, 'submit', ...)`` runs -> must return plain failure, never
    ``CronExecutionUnknown``, and write 0 admission journals."""
    import concurrent.futures
    from types import SimpleNamespace
    from cron.scheduler_authority import run_canonical_job
    from gateway import session_cron
    from hermes_constants import get_hermes_home

    async def probe():
        authority = SimpleNamespace(db=SimpleNamespace(db_path=str(get_hermes_home() / 'state.db')),
                                    persistence=storage_handle(get_hermes_home()))
        session_cron.bind_owner(authority)
        ops = []

        async def fake_op(owner, op, data, actor=None):
            ops.append(op)
            return {'session_id': 's', 'admission_id': 'a'}

        async def broken_to_thread(func, /, *args, **kwargs):
            raise RuntimeError('Executor shutdown has been called')

        monkeypatch.setattr(session_cron, 'operation', fake_op)
        monkeypatch.setattr(asyncio, 'to_thread', broken_to_thread)
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                fut = pool.submit(run_canonical_job, {'id': 'job'}, execution_id='owner-shutdown')
                result = await asyncio.wrap_future(fut)
        finally:
            session_cron.unbind_owner(authority)
        assert ops == []
        assert result[0] is False
        assert 'Executor shutdown has been called' in result[3]
        records = list((get_hermes_home() / 'cron' / 'admissions').glob('*.json'))
        assert records == []

    asyncio.run(probe())


def test_stop_begin_teardown_halts_cron_before_adapter_teardown():
    """Gateway shutdown must signal cron_stop and stop cron_provider at the start of teardown
    before adapters and executors are torn down, preventing shutdown-window cron fires."""
    import threading
    from gateway.run import GatewayRunner
    from gateway.run_shutdown import GatewayShutdownMixin

    events = []

    class FakeProvider:
        def stop(self):
            events.append('cron_provider.stop')

    runner = object.__new__(GatewayRunner)
    runner._restart_requested = False
    runner._running = True
    runner._draining = False
    runner._clear_plugin_message_injector = lambda: None
    runner._mark_api_runs_shutdown_requested = lambda: (events.append('mark_api_shutdown'), 0)[1]
    runner._cron_stop = threading.Event()
    runner._cron_provider = FakeProvider()

    async def _noop():
        events.append('notify_sessions')

    async def _noop_cancel():
        events.append('cancel_reconnect')

    runner._cancel_secondary_profile_reconnect_tasks = _noop_cancel
    runner._notify_active_sessions_of_shutdown = _noop

    ctx = GatewayShutdownMixin._StopContext(deferred_count=lambda: 0)
    asyncio.run(GatewayRunner._stop_begin_teardown(runner, ctx))

    assert runner._cron_stop.is_set() is True
    assert 'cron_provider.stop' in events
    assert events.index('cron_provider.stop') < events.index('mark_api_shutdown')
    assert events.index('cron_provider.stop') < events.index('notify_sessions')


def test_pause_for_unknown_logs_error_when_journal_missing(tmp_path, monkeypatch, caplog):
    """pause_for_unknown must emit an ERROR log if called without an admission journal on disk
    (since reconcile_pending cannot auto-resume an unjournaled pause), and stay silent when
    the admission journal exists."""
    import json
    import logging
    from cron import jobs, scheduler_authority

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    with jobs.use_cron_store(tmp_path / 'cron'):
        job_a = jobs.create_job(prompt='unjournaled', schedule='every 1h', deliver='local')
        job_b = jobs.create_job(prompt='journaled', schedule='every 1h', deliver='local')

        # Negative case: missing journal -> ERROR logged
        with caplog.at_level(logging.ERROR, logger='cron.scheduler_authority'):
            scheduler_authority.pause_for_unknown(job_a['id'], 'exec-missing', 'reason-a')
        assert any('without an admission journal' in r.message for r in caplog.records)

        # Positive case: journal exists -> pause_recorded persisted, no ERROR logged
        caplog.clear()
        jp = scheduler_authority.journal_path(job_b['id'], 'exec-present')
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps({'params': {'job_id': job_b['id']}, 'receipt': None}), encoding='utf-8')
        with caplog.at_level(logging.ERROR, logger='cron.scheduler_authority'):
            scheduler_authority.pause_for_unknown(job_b['id'], 'exec-present', 'reason-b')
        assert not any('without an admission journal' in r.message for r in caplog.records)
        saved = json.loads(jp.read_text(encoding='utf-8'))
        assert isinstance(saved.get('pause_recorded'), dict)
