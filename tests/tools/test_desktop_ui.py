"""Tests for the desktop-only renderer-event bridge."""

import pytest

from tools import desktop_ui


@pytest.fixture(autouse=True)
def _reset_emitter():
    desktop_ui.set_emitter(None)
    yield
    desktop_ui.set_emitter(None)


def test_unavailable_without_emitter():
    assert desktop_ui.emit("preview.open", {"url": "x"}) is False


def test_routes_event_to_owning_window(monkeypatch):
    monkeypatch.setattr(
        desktop_ui, "get_session_env",
        lambda name, default="": "win-7" if name == "HERMES_UI_SESSION_ID" else default,
    )
    seen = []
    desktop_ui.set_emitter(lambda sid, event, payload: seen.append((sid, event, payload)))

    assert desktop_ui.emit("pane.reveal", {"pane": "terminal"}) is True
    assert seen == [("win-7", "pane.reveal", {"pane": "terminal"})]


def test_session_scoped_event_uses_session_id(monkeypatch):
    """message.reaction (and future session-scoped events) route by
    HERMES_SESSION_ID, not HERMES_UI_SESSION_ID (#80678)."""
    monkeypatch.setattr(
        desktop_ui, "get_session_env",
        lambda name, default="": {
            "HERMES_UI_SESSION_ID": "win-3",
            "HERMES_SESSION_ID": "sess-9",
        }.get(name, default),
    )
    seen = []
    desktop_ui.set_emitter(lambda sid, event, payload: seen.append((sid, event, payload)))

    assert desktop_ui.emit("message.reaction", {"row_id": 42, "reactions": ["❤️"]}) is True
    assert seen == [("sess-9", "message.reaction", {"row_id": 42, "reactions": ["❤️"]})]


def test_session_scoped_falls_back_to_ui_session_id(monkeypatch):
    """When HERMES_SESSION_ID is empty, fall back to the window id
    so legacy sessions without a chat-session env var still work."""
    monkeypatch.setattr(
        desktop_ui, "get_session_env",
        lambda name, default="": "win-5" if name == "HERMES_UI_SESSION_ID" else default,
    )
    seen = []
    desktop_ui.set_emitter(lambda sid, event, payload: seen.append((sid, event, payload)))

    assert desktop_ui.emit("message.reaction", {"row_id": 1, "reactions": ["👍"]}) is True
    assert seen == [("win-5", "message.reaction", {"row_id": 1, "reactions": ["👍"]})]


def test_get_and_has_emitter():
    assert desktop_ui.get_emitter() is None
    assert desktop_ui.has_emitter() is False
    fn = lambda sid, event, payload: None
    desktop_ui.set_emitter(fn)
    assert desktop_ui.get_emitter() is fn
    assert desktop_ui.has_emitter() is True


def test_wire_desktop_sinks_self_heals_when_emitter_wiped(monkeypatch):
    """Even when _desktop_ui_wired is True, clearing tools.desktop_ui._emit
    must cause _wire_desktop_sinks() to re-install the live sink."""
    import tui_gateway.server as srv

    emitted = []
    monkeypatch.setattr(srv, "_emit", lambda event, sid, payload: emitted.append((event, sid, payload)))
    monkeypatch.setattr(srv, "_desktop_ui_wired", True)
    desktop_ui.set_emitter(None)

    srv._wire_desktop_sinks()

    assert desktop_ui.has_emitter() is True
    assert srv._desktop_ui_wired is True
    monkeypatch.setattr(
        desktop_ui, "get_session_env",
        lambda name, default="": "win-heal" if name == "HERMES_UI_SESSION_ID" else default,
    )
    assert desktop_ui.emit("preview.open", {"url": "http://example.test"}) is True
    assert emitted == [("preview.open", "win-heal", {"url": "http://example.test"})]


def test_reload_split_modules_does_not_preserve_stale_desktop_ui_wired(monkeypatch):
    """reload_split_modules() must only preserve _desktop_ui_wired=True if
    tools.desktop_ui._emit is actually non-None."""
    import tui_gateway.method_ctx as mctx
    import tui_gateway.server as srv

    monkeypatch.setattr(srv, "_desktop_ui_wired", True)
    desktop_ui.set_emitter(None)
    mctx.reload_split_modules()
    assert srv._desktop_ui_wired is False

    # And when _emit IS live, reload_split_modules() preserves True.
    desktop_ui.set_emitter(lambda sid, event, payload: None)
    srv._desktop_ui_wired = True
    mctx.reload_split_modules()
    assert srv._desktop_ui_wired is True


def test_local_desktop_ui_chains_and_recovers_after_wipe(monkeypatch):
    """gateway.local_desktop_ui._install_emitter() chains onto an existing
    tui_gateway emitter without clobbering it, re-installs after _emit=None,
    and still raises RuntimeError when there is no previous emitter."""
    from gateway import local_desktop_ui

    # 1) Standalone (previous=None): raises outside an active local-viewer turn.
    monkeypatch.setattr(local_desktop_ui, "_emitter_installed", True)
    desktop_ui.set_emitter(None)
    local_desktop_ui._install_emitter()
    assert desktop_ui.has_emitter() is True
    with pytest.raises(RuntimeError, match="no Hermes desktop window"):
        desktop_ui.get_emitter()("sid-1", "preview.open", {})

    # 2) Chained onto tui_gateway emitter: falls back to tui_gateway outside local-viewer turns.
    tui_seen = []
    desktop_ui.set_emitter(lambda sid, event, payload: tui_seen.append((sid, event, payload)))
    local_desktop_ui._install_emitter()
    desktop_ui.get_emitter()("win-chain", "preview.open", {"url": "a"})
    assert tui_seen == [("win-chain", "preview.open", {"url": "a"})]

    # 3) Reverse order: local_desktop_ui installed first, then tui_gateway._wire_desktop_sinks().
    import tui_gateway.server as srv

    rev_seen = []
    monkeypatch.setattr(srv, "_emit", lambda event, sid, payload: rev_seen.append((event, sid, payload)))
    monkeypatch.setattr(srv, "_desktop_ui_wired", False)
    desktop_ui.set_emitter(None)
    local_desktop_ui._install_emitter()
    srv._wire_desktop_sinks()
    desktop_ui.get_emitter()("win-rev", "preview.open", {"url": "b"})
    assert rev_seen == [("preview.open", "win-rev", {"url": "b"})]
