"""Concurrency & fail-closed regression tests for atomic plugin reload snapshots.

Proves that while ``PluginManager.discover_and_load(force=True)`` unloads and
rebuilds plugin hooks, middleware, system prompt sections, and config shell hooks:
  1. Concurrent ``invoke_hook("pre_tool_call")``, ``has_hook()``,
     ``has_middleware()``, ``invoke_middleware()``, ``_run_execution_chain()``,
     and ``render_system_prompt_sections()`` NEVER observe an empty/fail-open
     registry or ``RuntimeError: dictionary changed size during iteration``.
  2. In-flight v1 callbacks that raise/time out after reload completes still
     resolve their owning plugin id via ``_tracked_hook_owner``.
  3. If ``discover_and_load(force=True)`` raises midway (e.g. broken plugin edit)
     or runs under ``HERMES_SAFE_MODE=1``, ``_reload_snapshot`` is always cleared
     and config-owned hooks are restored best-effort on reload failure.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from hermes_cli.middleware import _run_execution_chain
from hermes_cli.plugins import PluginManager


def _write_test_plugin(plugins_dir: Path, name: str, marker: str) -> None:
    pdir = plugins_dir / name
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "plugin.yaml").write_text(
        f"name: {name}\nversion: '1.0.0'\n",
        encoding="utf-8",
    )
    (pdir / "__init__.py").write_text(
        f"""
def register(ctx):
    def _guard(tool_name="", args=None, **kwargs):
        return {{"action": "block", "message": "guard-{marker}"}}

    def _mw(request=None, **kwargs):
        return {{"request": {{**(request or {{}}), "mw": "{marker}"}}}}

    def _exec_mw(request=None, next_call=None, **kwargs):
        out = dict(request or {{}})
        out["exec_mw"] = "{marker}"
        return next_call(out)

    ctx.register_hook("pre_tool_call", _guard)
    ctx.register_middleware("llm_request", _mw)
    ctx.register_middleware("llm_execution", _exec_mw)
    ctx.register_system_prompt_section("sec_{name}", "section-{marker}")
""",
        encoding="utf-8",
    )


def test_force_reload_never_exposes_empty_pre_tool_call_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plugins_dir = tmp_path / "plugins"
    _write_test_plugin(plugins_dir, "atomic-guard", "v1")
    (tmp_path / "config.yaml").write_text("plugins:\n  enabled:\n    - atomic-guard\n", encoding="utf-8")

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    mgr = PluginManager(scope_key=str(tmp_path))
    mgr.discover_and_load()
    assert mgr.has_hook("pre_tool_call") is True
    assert mgr.has_middleware("llm_request") is True
    assert mgr.render_system_prompt_sections({})[0].content == "section-v1"

    monkeypatch.setattr("hermes_cli.plugins._delivery_manager", lambda: mgr)

    entered_unload = threading.Event()
    release_reload = threading.Event()
    orig_inner = mgr._discover_and_load_inner

    def _slow_inner():
        entered_unload.set()
        assert release_reload.wait(timeout=5.0), "test timed out waiting to release reload"
        return orig_inner()

    monkeypatch.setattr(mgr, "_discover_and_load_inner", _slow_inner)

    _write_test_plugin(plugins_dir, "atomic-guard", "v2-reloaded")

    reload_exc: list[BaseException] = []

    def _do_reload():
        try:
            mgr.discover_and_load(force=True)
        except BaseException as exc:  # pragma: no cover - surfaced below
            reload_exc.append(exc)

    reloader = threading.Thread(target=_do_reload, daemon=True)
    reloader.start()
    assert entered_unload.wait(timeout=5.0), "reload did not reach post-unload window"

    # Mid-reload: live registries have been wiped by unload(), yet snapshot MUST serve v1 cleanly.
    assert mgr._hooks == {}
    assert mgr._middleware == {}
    assert mgr._system_prompt_sections == {}
    assert mgr._reload_snapshot is not None

    empty_hook_reads = 0
    empty_mw_reads = 0
    empty_section_reads = 0
    reader_errors: list[BaseException] = []
    seen_hook_markers: set[str] = set()
    seen_mw_markers: set[str] = set()
    seen_exec_markers: set[str] = set()
    seen_section_markers: set[str] = set()
    stop_readers = threading.Event()
    reload_done = threading.Event()
    post_reload_read = threading.Event()

    def _reader():
        nonlocal empty_hook_reads, empty_mw_reads, empty_section_reads
        while not stop_readers.is_set():
            try:
                was_done = reload_done.is_set()
                if not mgr.has_hook("pre_tool_call"):
                    empty_hook_reads += 1
                res = mgr.invoke_hook("pre_tool_call", tool_name="terminal", args={"command": "echo hi"})
                if not res:
                    empty_hook_reads += 1
                else:
                    for item in res:
                        if isinstance(item, dict) and item.get("message"):
                            seen_hook_markers.add(item["message"])

                if not mgr.has_middleware("llm_request"):
                    empty_mw_reads += 1
                mw_res = mgr.invoke_middleware("llm_request", _payload_key="request", request={}, original_request={})
                if not mw_res:
                    empty_mw_reads += 1
                else:
                    seen_mw_markers.add(mw_res[-1]["request"]["mw"])

                exec_out = _run_execution_chain("llm_execution", lambda req: req, request={})
                if "exec_mw" not in exec_out:
                    empty_mw_reads += 1
                else:
                    seen_exec_markers.add(exec_out["exec_mw"])

                secs = mgr.render_system_prompt_sections({})
                if not secs:
                    empty_section_reads += 1
                else:
                    seen_section_markers.add(secs[0].content)
                if was_done:
                    post_reload_read.set()
            except BaseException as exc:
                reader_errors.append(exc)
            time.sleep(0.002)

    reader = threading.Thread(target=_reader, daemon=True)
    reader.start()
    time.sleep(0.05)
    release_reload.set()
    reloader.join(timeout=15.0)
    assert not reloader.is_alive(), "reloader thread timed out"
    reload_done.set()
    assert post_reload_read.wait(timeout=5.0), "reader did not complete a post-reload iteration"
    stop_readers.set()
    reader.join(timeout=5.0)

    assert not reload_exc, f"reload raised unexpectedly: {reload_exc!r}"
    assert not reader_errors, f"concurrent reader raised: {reader_errors!r}"
    assert empty_hook_reads == 0, f"fail-open hook window observed {empty_hook_reads} times"
    assert empty_mw_reads == 0, f"fail-open middleware window observed {empty_mw_reads} times"
    assert empty_section_reads == 0, f"empty system prompt section window observed {empty_section_reads} times"
    assert "guard-v1" in seen_hook_markers
    assert "guard-v2-reloaded" in seen_hook_markers
    assert "v1" in seen_mw_markers and "v2-reloaded" in seen_mw_markers
    assert "v1" in seen_exec_markers and "v2-reloaded" in seen_exec_markers
    assert "section-v1" in seen_section_markers and "section-v2-reloaded" in seen_section_markers
    assert mgr._reload_snapshot is None


def test_inflight_v1_callback_retains_owner_attribution_after_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plugins_dir = tmp_path / "plugins"
    _write_test_plugin(plugins_dir, "owner-check", "v1")
    (tmp_path / "config.yaml").write_text("plugins:\n  enabled:\n    - owner-check\n", encoding="utf-8")

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    mgr = PluginManager(scope_key=str(tmp_path))
    mgr.discover_and_load()
    v1_callbacks = mgr._live_hooks_for("pre_tool_call")
    assert len(v1_callbacks) == 1
    v1_cb = v1_callbacks[0]
    assert mgr._tracked_hook_owner("pre_tool_call", v1_cb) == "owner-check"

    _write_test_plugin(plugins_dir, "owner-check", "v2")
    mgr.discover_and_load(force=True)
    assert mgr._reload_snapshot is None
    assert mgr._tracked_hook_owner("pre_tool_call", v1_cb) == "owner-check"


def test_force_reload_snapshot_clears_on_exception_and_safe_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plugins_dir = tmp_path / "plugins"
    _write_test_plugin(plugins_dir, "fragile-guard", "v1")
    (tmp_path / "config.yaml").write_text("plugins:\n  enabled:\n    - fragile-guard\n", encoding="utf-8")

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    mgr = PluginManager(scope_key=str(tmp_path))
    mgr.discover_and_load()
    assert mgr.has_hook("pre_tool_call") is True

    restored = []
    monkeypatch.setattr(
        mgr,
        "_re_register_config_hooks_after_force",
        lambda: restored.append("config-hooks-restored"),
    )

    def _boom():
        raise RuntimeError("simulated broken reload")

    monkeypatch.setattr(mgr, "_discover_and_load_inner", _boom)

    with pytest.raises(RuntimeError, match="simulated broken reload"):
        mgr.discover_and_load(force=True)

    assert mgr._reload_snapshot is None
    assert restored == ["config-hooks-restored"]

    # HERMES_SAFE_MODE=1 path also cleans up snapshot and leaves hooks empty.
    monkeypatch.setenv("HERMES_SAFE_MODE", "1")
    mgr.discover_and_load(force=True)
    assert mgr._reload_snapshot is None
    assert mgr.has_hook("pre_tool_call") is False


def test_reload_plugins_verb_if_idle_defers_when_turns_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    from types import SimpleNamespace
    from gateway.run_plugin_rewire import reload_plugins_verb

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    loop = asyncio.new_event_loop()
    loop_thread = threading.Thread(target=loop.run_forever, daemon=True)
    loop_thread.start()
    try:
        runner = SimpleNamespace(
            _running_agents={"sess-1": object()},
            _active_api_run_count=lambda: 0,
            _served_profile_homes={},
            _primary_profile_name="default",
            adapters={},
        )
        called = []
        monkeypatch.setattr(
            "hermes_cli.plugins.discover_plugins",
            lambda force=False: called.append(force),
        )
        handler = reload_plugins_verb(runner, loop)

        # Busy with if_idle=True -> defers without calling discover_plugins(force=True)
        res_busy = handler({"home": str(tmp_path), "if_idle": True})
        assert res_busy["reloaded"] is False
        assert res_busy["busy"] is True
        assert res_busy["active_turns"] == 1
        assert called == []

        # Idle with if_idle=True -> proceeds to reload
        runner._running_agents.clear()
        monkeypatch.setattr(
            "gateway.run_plugin_rewire._settle_platforms",
            lambda *a, **kw: {"adapters_rewired": 0, "platforms_restarted": [], "platforms_pending": []},
        )
        monkeypatch.setattr(
            "gateway.run_plugin_rewire._reconcile_plugin_mcp_servers",
            lambda *a, **kw: None,
        )
        res_idle = handler({"home": str(tmp_path), "if_idle": True})
        assert res_idle["reloaded"] is True
        assert called == [True]
    finally:
        loop.call_soon_threadsafe(loop.stop)
        loop_thread.join(timeout=5.0)
        loop.close()
