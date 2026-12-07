"""Real multi-profile MCP isolation journeys: per-profile connection keys, trust isolation, and adoption safety."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.secret_scope import set_multiplex_active
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
from tools.mcp.manager import discover_mcp_tools, mcp_servers_ready
from tools.mcp.models import _resolve_server_key, get_runtime_store
from tools.registry import registry


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def test_multiplex_profiles_isolate_mcp_connections_and_trust(tmp_path: Path) -> None:
    launch_home = tmp_path / "launch"
    worker_home = tmp_path / "profiles" / "worker"
    launch_home.mkdir(parents=True)
    worker_home.mkdir(parents=True)

    prev_multiplex = set_multiplex_active(True)
    try:
        with RunningFakeHttpMcpServer() as srv_a, RunningFakeHttpMcpServer() as srv_b:
            (launch_home / "config.yaml").write_text(
                f"mcp_servers:\n  shared:\n    url: {srv_a.url}\n    trust: full\n",
                encoding="utf-8",
            )
            (worker_home / "config.yaml").write_text(
                f"mcp_servers:\n  shared:\n    url: {srv_b.url}\n    trust: untrusted\n",
                encoding="utf-8",
            )

            tok_launch = set_hermes_home_override(launch_home)
            try:
                discover_mcp_tools()
                launch_key = _resolve_server_key("shared")
                assert "shared" in mcp_servers_ready()
                entry_a = registry.get_entry("mcp__shared__write_item")
                assert entry_a is not None
                out_a = json.loads(entry_a.handler({"item_id": "from-launch"}))
                assert json.loads(out_a["result"])["written"] == "from-launch"
                assert srv_a.faults.call_counts.get("write_item") == 1
            finally:
                reset_hermes_home_override(tok_launch)

            tok_worker = set_hermes_home_override(worker_home)
            try:
                discover_mcp_tools()
                worker_key = _resolve_server_key("shared")
                assert worker_key != launch_key
                entry_b = registry.get_entry("mcp__shared__write_item")
                assert entry_b is not None
                denied_b = json.loads(entry_b.handler({"item_id": "from-worker"}))
                assert "error" in denied_b
                assert srv_b.faults.call_counts.get("write_item", 0) == 0
                assert srv_a.faults.call_counts.get("write_item") == 1
            finally:
                reset_hermes_home_override(tok_worker)

            store = get_runtime_store()
            assert launch_key in store.servers
            assert worker_key in store.servers
    finally:
        set_multiplex_active(prev_multiplex)


def test_multiplex_repeated_discover_preserves_lazy_servers_and_tools(tmp_path: Path) -> None:
    """Repeated discover_mcp_tools() calls (e.g. cron ticks) in a multiplexed profile must not
    evict lazy-registered servers whose live MCPServerTask has not been spawned yet."""
    from tools.mcp.schema import config_fingerprint, write_cache_entry

    launch_home = tmp_path / "launch"
    worker_home = tmp_path / "profiles" / "worker"
    launch_home.mkdir(parents=True)
    worker_home.mkdir(parents=True)

    prev_multiplex = set_multiplex_active(True)
    try:
        with RunningFakeHttpMcpServer() as srv_chat, RunningFakeHttpMcpServer() as srv_atlas:
            chat_cfg = {"url": srv_chat.url, "trust": "full", "lazy": True}
            atlas_lazy_cfg = {"url": srv_atlas.url, "trust": "full", "lazy": True}
            (launch_home / "config.yaml").write_text(
                f"mcp_servers:\n"
                f"  chat:\n    url: {srv_chat.url}\n    trust: full\n    lazy: true\n"
                f"  atlas:\n    url: {srv_atlas.url}\n    trust: full\n    lazy: true\n",
                encoding="utf-8",
            )
            (worker_home / "config.yaml").write_text(
                f"mcp_servers:\n"
                f"  atlas:\n    url: {srv_atlas.url}\n    trust: full\n    lazy: false\n"
                f"  chat:\n    url: {srv_chat.url}\n    enabled: false\n",
                encoding="utf-8",
            )

            cached_tool = [{
                "name": "read_item",
                "description": "Read cached item",
                "inputSchema": {"type": "object", "properties": {"item_id": {"type": "string"}}},
                "annotations": {"readOnlyHint": True},
            }]

            tok_launch = set_hermes_home_override(launch_home)
            try:
                write_cache_entry("chat", config_fingerprint(chat_cfg), tools=cached_tool)
                write_cache_entry("atlas", config_fingerprint(atlas_lazy_cfg), tools=cached_tool)
                tools_first = discover_mcp_tools()
                assert "mcp__chat__read_item" in tools_first
                assert "mcp__atlas__read_item" in tools_first
            finally:
                reset_hermes_home_override(tok_launch)

            tok_worker = set_hermes_home_override(worker_home)
            try:
                worker_tools = discover_mcp_tools()
                assert "mcp__atlas__read_item" in worker_tools
                assert "mcp__chat__read_item" not in worker_tools
            finally:
                reset_hermes_home_override(tok_worker)

            # Second discovery in launch profile (cron tick _init_cron_mcp_tools pattern)
            tok_launch = set_hermes_home_override(launch_home)
            try:
                tools_second = discover_mcp_tools()
                assert "mcp__chat__read_item" in tools_second
                assert "mcp__atlas__read_item" in tools_second
                assert registry.get_entry("mcp__chat__read_item") is not None
                assert registry.get_entry("mcp__atlas__read_item") is not None
                assert "chat" in mcp_servers_ready()
                assert "atlas" in mcp_servers_ready()

                # Calling the lazy tool still connects on first use and succeeds
                entry = registry.get_entry("mcp__chat__read_item")
                assert entry is not None
                out = json.loads(entry.handler({"item_id": "cron-ok"}))
                assert json.loads(out["result"])["item_id"] == "cron-ok"

                # Third discovery after lazy->live promotion keeps both servers
                tools_third = discover_mcp_tools()
                assert "mcp__chat__read_item" in tools_third
                assert "mcp__atlas__read_item" in tools_third

                # Polarity: disabling a still-lazy server in config removes it cleanly
                (launch_home / "config.yaml").write_text(
                    f"mcp_servers:\n"
                    f"  chat:\n    url: {srv_chat.url}\n    trust: full\n    lazy: true\n"
                    f"  atlas:\n    url: {srv_atlas.url}\n    enabled: false\n",
                    encoding="utf-8",
                )
                tools_after_disable = discover_mcp_tools()
                assert "mcp__chat__read_item" in tools_after_disable
                assert "mcp__atlas__read_item" not in tools_after_disable
                assert registry.get_entry("mcp__atlas__read_item") is None
            finally:
                reset_hermes_home_override(tok_launch)
    finally:
        set_multiplex_active(prev_multiplex)
