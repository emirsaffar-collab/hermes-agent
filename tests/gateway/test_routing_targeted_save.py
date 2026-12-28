"""HERMES_ROUTING_TARGETED_SAVE: a compression split persists one routing row, not the whole index."""
from __future__ import annotations

import contextlib
import json

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.session import SessionSource, SessionStore


_MADE: list[SessionStore] = []


@pytest.fixture(autouse=True)
def _flag_unset_and_close(monkeypatch):
    """Close every store this test opened: a leaked one holds process-wide read permits that starve later tests."""
    monkeypatch.delenv("HERMES_ROUTING_TARGETED_SAVE", raising=False)
    yield
    from persistence_assembly import close_stores_under
    for made in _MADE:
        with contextlib.suppress(Exception):
            close_stores_under(made.persistence.scope.profile_dir)
    _MADE.clear()


def _store(tmp_path) -> SessionStore:
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    store = SessionStore(sessions_dir, GatewayConfig())
    _MADE.append(store)
    return store


def _entry(store, chat="1"):
    return store.get_or_create_session(
        SessionSource(platform=Platform.TELEGRAM, chat_id=chat, user_id="u1", chat_type="dm"))


def _count(monkeypatch, store):
    calls = {"full": 0, "upsert": []}
    real_full = store._persist_routing_data

    def full(*args, **kwargs):
        calls["full"] += 1
        return real_full(*args, **kwargs)

    monkeypatch.setattr(store, "_persist_routing_data", full)
    routing = store._routing_persistence.routing
    real_up = routing.upsert_routing_entry

    def upsert(key, entry_json, **kwargs):
        calls["upsert"].append((key, json.loads(entry_json)["session_id"]))
        return real_up(key, entry_json, **kwargs)

    monkeypatch.setattr(routing, "upsert_routing_entry", upsert)
    return calls


def test_flag_off_keeps_the_whole_index_write(tmp_path, monkeypatch):
    store = _store(tmp_path)
    entry = _entry(store)
    calls = _count(monkeypatch, store)
    assert store.adopt_compression_child(entry.session_key, entry.session_id, "sid-child")
    assert calls["full"] == 1 and calls["upsert"] == []


def test_flag_on_writes_one_row_and_a_restart_sees_it(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_ROUTING_TARGETED_SAVE", "1")
    store = _store(tmp_path)
    entry = _entry(store)
    other = _entry(store, chat="2")
    key = entry.session_key
    calls = _count(monkeypatch, store)
    assert store.adopt_compression_child(key, entry.session_id, "sid-child")
    assert calls["full"] == 0 and calls["upsert"] == [(key, "sid-child")]
    assert store.peek_session_id(key) == "sid-child"
    reopened = _store(tmp_path)
    assert reopened.peek_session_id(key) == "sid-child"
    assert reopened.peek_session_id(other.session_key) == other.session_id


def test_flag_on_lost_cas_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_ROUTING_TARGETED_SAVE", "1")
    store = _store(tmp_path)
    entry = _entry(store)
    calls = _count(monkeypatch, store)
    assert store.adopt_compression_child(entry.session_key, "not-the-parent", "sid-child") is False
    assert calls["full"] == 0 and calls["upsert"] == []
    assert store.peek_session_id(entry.session_key) == entry.session_id


def test_flag_on_upsert_failure_falls_back_to_the_full_write(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_ROUTING_TARGETED_SAVE", "1")
    store = _store(tmp_path)
    entry = _entry(store)
    calls = _count(monkeypatch, store)
    routing = store._routing_persistence.routing

    def boom(*args, **kwargs):
        raise RuntimeError("disk")

    monkeypatch.setattr(routing, "upsert_routing_entry", boom)
    assert store.adopt_compression_child(entry.session_key, entry.session_id, "sid-child")
    assert calls["full"] == 1
    assert _store(tmp_path).peek_session_id(entry.session_key) == "sid-child"


def test_flag_on_reroute_repoints_every_route_with_per_key_writes(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_ROUTING_TARGETED_SAVE", "1")
    store = _store(tmp_path)
    first = _entry(store, chat="1")
    second = _entry(store, chat="2")
    third = _entry(store, chat="3")
    with store._lock:
        store._entries[second.session_key].session_id = first.session_id
    calls = _count(monkeypatch, store)
    store._publish_transcript_reroute(first.session_id, "sid-child")
    assert calls["full"] == 0
    assert sorted(k for k, _ in calls["upsert"]) == sorted([first.session_key, second.session_key])
    assert {sid for _, sid in calls["upsert"]} == {"sid-child"}
    assert store.peek_session_id(third.session_key) == third.session_id


def test_flag_on_reroute_with_no_matching_route_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_ROUTING_TARGETED_SAVE", "1")
    store = _store(tmp_path)
    _entry(store)
    calls = _count(monkeypatch, store)
    store._publish_transcript_reroute("no-such-session", "sid-child")
    assert calls["full"] == 0 and calls["upsert"] == []


def test_flag_on_does_no_storage_io_under_the_session_store_lock(tmp_path, monkeypatch):
    from persistence.core import io_guard

    monkeypatch.setenv("HERMES_ROUTING_TARGETED_SAVE", "1")
    store = _store(tmp_path)
    entry = _entry(store)
    monkeypatch.setattr(io_guard, "_mode", "raise")
    monkeypatch.setattr(io_guard, "allowlist", frozenset)
    assert store.adopt_compression_child(entry.session_key, entry.session_id, "sid-child")
