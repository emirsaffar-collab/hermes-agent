"""End-to-end & unit tests for Architecture A (Self-Contained Replace + Conditional
Write-Time M3 Supersession + Anti-Total-Amnesia Gate) for ``pre_verify`` retries.

Covers:
1. First-continue-wins short-circuit in ``PluginManager.invoke_hook("pre_verify", ...)``.
2. Universal replacement contract footer in ``apply_stop_gates`` (without mutating
   ``_pre_verify_nudge`` return values).
3. Chained N>=2 ``verify_hook_continue`` retries (modeled on session
   ``20261207_182524_069de6``: 6,642-char Draft 1 -> 2,706-char Draft 2 -> 2,138-char Final):
   both drafts marked ``display_kind="hidden"`` with ``model_only=True`` in memory & SQLite,
   final stays visible, and replay produces exactly one clean assistant turn.
4. Anti-total-amnesia gate: short addendum after a substantive draft keeps the draft visible
   in SQLite AND folds draft+addendum in ``repair_message_sequence`` instead of dropping draft.
5. Identical-text replacement safety: hiding runs BEFORE final flush so the final row stays
   visible even when final text equals draft text.
6. Non-streaming gateway (``google_chat``, ``telegram``) interim emission suppression vs
   ``desktop`` live emission.
7. Interior ``_pre_verify_synthetic`` stripping prior to compaction.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.conversation_compression import _strip_interior_ephemeral_scaffolding
from agent.turn_final_response import _supersede_pending_verify_interims, finish_text_response
from agent.turn_stop_gates import _with_replace_contract, apply_stop_gates
from hermes_cli.plugins_dispatch import PluginDispatchMixin
from hermes_state import SessionDB
from session_rules.turns import is_superseding_replacement, repair_message_sequence


# ---------------------------------------------------------------------------
# 1. is_superseding_replacement polarity (both directions)
# ---------------------------------------------------------------------------

def test_is_superseding_replacement_real_chained_session_sizes():
    draft1 = "A" * 6642
    draft2 = "B" * 2706
    final = "C" * 2138
    assert is_superseding_replacement(draft1, final) is True
    assert is_superseding_replacement(draft2, final) is True


def test_is_superseding_replacement_blocks_short_addendum_and_empty_final():
    long_draft = "Substantive engineering report. " * 60  # ~1,920 chars
    assert is_superseding_replacement(long_draft, "") is False
    assert is_superseding_replacement(long_draft, "   ") is False
    assert is_superseding_replacement(long_draft, "Verified — all 12 tests pass.") is False
    assert is_superseding_replacement(
        long_draft,
        "Correction to my previous answer: the timeout is 30s and retries are capped at 2 across all worker lanes in production.",
    ) is False
    assert is_superseding_replacement(
        long_draft,
        "Rättelse till ovan: gränsvärdet är 30 sekunder och inte 15 sekunder som jag angav i utkastet.",
    ) is False


def test_is_superseding_replacement_allows_short_draft_replacement():
    assert is_superseding_replacement("provisional", "ok") is True
    assert is_superseding_replacement("Draft short reply.", "Final concise reply.") is True


# ---------------------------------------------------------------------------
# 2. First-continue-wins short-circuit in PluginDispatchMixin.invoke_hook
# ---------------------------------------------------------------------------

class _DummyDispatcher(PluginDispatchMixin):
    def __init__(self, callbacks):
        self._hooks = {"pre_verify": list(callbacks)}
        self._hook_failures_reported = set()
        self._hook_timeout_suppressed = {}

    def _run_single_hook_callback(self, hook_name, cb, kwargs, timeout, use_timeout):
        return cb(**kwargs), False


def test_pre_verify_dispatch_short_circuits_after_first_continue():
    calls = []

    def hook_a(**kwargs):
        calls.append("a")
        return {"action": "continue", "message": "Fix missing receipt."}

    def hook_b(**kwargs):
        calls.append("b")
        return {"action": "continue", "message": "Second hook should never run."}

    dispatcher = _DummyDispatcher([hook_a, hook_b])
    results = dispatcher.invoke_hook("pre_verify", session_id="s1", final_response="draft")
    assert calls == ["a"]
    assert len(results) == 1
    assert results[0]["message"] == "Fix missing receipt."


def test_pre_verify_dispatch_continues_when_first_hook_allows():
    calls = []

    def hook_a(**kwargs):
        calls.append("a")
        return None

    def hook_b(**kwargs):
        calls.append("b")
        return {"decision": "block", "reason": "Tag your open items."}

    def hook_c(**kwargs):
        calls.append("c")
        return {"action": "continue", "message": "Third should not run."}

    dispatcher = _DummyDispatcher([hook_a, hook_b, hook_c])
    results = dispatcher.invoke_hook("pre_verify", session_id="s1", final_response="draft")
    assert calls == ["a", "b"]
    assert len(results) == 1
    assert results[0]["reason"] == "Tag your open items."


# ---------------------------------------------------------------------------
# 3. Universal replace contract + gateway interim suppression
# ---------------------------------------------------------------------------

def test_with_replace_contract_idempotent():
    nudge = _with_replace_contract("Re-verify claim X.")
    assert "REPLACES your previous draft" in nudge
    assert _with_replace_contract(nudge) == nudge


def _make_fake_agent(db: SessionDB, session_id: str, platform: str = "desktop"):
    emitted = []
    flushed = []

    def _flush(messages, conversation_history=None):
        for msg in messages:
            if msg.get("_db_persisted") or msg.get("_pre_verify_synthetic"):
                continue
            db.append_message(
                session_id=session_id,
                role=msg["role"],
                content=msg.get("content"),
                finish_reason=msg.get("finish_reason"),
                display_kind=msg.get("display_kind"),
                display_metadata=msg.get("display_metadata"),
            )
            msg["_db_persisted"] = True
            flushed.append(msg)

    return SimpleNamespace(
        session_id=session_id,
        platform=platform,
        model="google/gemini-4-neon",
        persistence=None,
        _session_db=db,
        _turn_file_mutation_paths={"foo.py"},
        _turn_exec_tool_ran=False,
        _pending_verify_interims=[],
        _pre_verify_nudges=0,
        _verification_stop_nudges=0,
        _kanban_stop_nudges=0,
        _lsp_turn_end_notes=0,
        _incomplete_turn_nudges=0,
        _resolved_is_coding=True,
        _session_messages=[],
        _interrupt_requested=False,
        _current_turn_id="turn-1",
        quiet_mode=True,
        _emit_interim_assistant_message=lambda msg: emitted.append(msg),
        _interim_content_was_streamed=lambda text: False,
        _flush_messages_to_session_db=_flush,
        _drop_trailing_empty_response_scaffolding=lambda _m: None,
        _safe_print=lambda *a, **kw: None,
        _emitted=emitted,
        _flushed=flushed,
    )


def test_apply_stop_gates_suppresses_interim_on_google_chat_but_emits_on_desktop(tmp_path):
    db = SessionDB(db_path=tmp_path / "state.db")
    db.create_session("s-gchat", source="google_chat", model="m")
    db.create_session("s-desk", source="desktop", model="m")

    for sid, plat, expect_emit in [("s-gchat", "google_chat", 0), ("s-desk", "desktop", 1)]:
        agent = _make_fake_agent(db, sid, platform=plat)
        messages = [{"role": "user", "content": "Check X", "_db_persisted": True}]
        final_msg = {"role": "assistant", "content": "Draft answer " * 40}
        with patch("agent.turn_stop_gates._pre_verify_nudge", return_value="Check receipt."):
            verdict = apply_stop_gates(
                agent, final_msg, final_response=final_msg["content"],
                messages=messages, conversation_history=None,
                pending_verification_response=None,
                pending_verification_response_previewed=False,
            )
        assert verdict.continue_turn is True
        assert len(agent._emitted) == expect_emit
        assert len(agent._pending_verify_interims) == 1
        assert "REPLACES your previous draft" in messages[-1]["content"]


# ---------------------------------------------------------------------------
# 4. Chained 2-retry regression (20261207_182524_069de6) + SQLite + replay
# ---------------------------------------------------------------------------

def test_chained_two_vhc_retries_hide_both_drafts_and_preserve_clean_final(tmp_path):
    db = SessionDB(db_path=tmp_path / "state.db")
    sid = "20261207_182524_069de6_regression"
    db.create_session(sid, source="desktop", model="google/gemini-4-neon")
    db.append_message(session_id=sid, role="user", content="Run the audit.")

    agent = _make_fake_agent(db, sid, platform="desktop")
    messages = [{"role": "user", "content": "Run the audit.", "_db_persisted": True}]

    draft1_text = ("Draft 1 (untagged open items). " * 180).strip()  # ~5,580 chars
    draft2_text = ("Draft 2 (M7 vacuous). " * 110).strip()           # ~2,420 chars
    final_text = ("Complete final self-contained audit report. " * 45).strip()  # ~1,980 chars

    # Attempt 0 -> VHC #1
    draft1 = {"role": "assistant", "content": draft1_text}
    with patch("agent.turn_stop_gates._pre_verify_nudge", return_value="Fix untagged open items."):
        v1 = apply_stop_gates(
            agent, draft1, final_response=draft1_text, messages=messages,
            conversation_history=None, pending_verification_response=None,
            pending_verification_response_previewed=False,
        )
    assert v1.continue_turn is True

    # Attempt 1 -> VHC #2
    draft2 = {"role": "assistant", "content": draft2_text}
    with patch("agent.turn_stop_gates._pre_verify_nudge", return_value="Fix vacuous tag."):
        v2 = apply_stop_gates(
            agent, draft2, final_response=draft2_text, messages=messages,
            conversation_history=None, pending_verification_response=draft1_text,
            pending_verification_response_previewed=False,
        )
    assert v2.continue_turn is True
    assert len(agent._pending_verify_interims) == 2

    # Attempt 2 -> clean final commit via _supersede_pending_verify_interims + flush
    hidden_count, eff_final = _supersede_pending_verify_interims(agent, final_text)
    assert hidden_count == 2
    assert eff_final == final_text
    assert agent._pending_verify_interims == []
    final_msg = {"role": "assistant", "content": final_text, "finish_reason": "stop"}
    messages.append(final_msg)
    agent._flush_messages_to_session_db(messages)

    rows = db.get_messages(sid)
    assistant_rows = [r for r in rows if r["role"] == "assistant"]
    assert len(assistant_rows) == 3

    # Both VHC drafts are hidden + model_only; final is visible!
    for idx in (0, 1):
        assert assistant_rows[idx]["finish_reason"] == "verify_hook_continue"
        assert assistant_rows[idx]["display_kind"] == "hidden"
        meta = assistant_rows[idx]["display_metadata"]
        if isinstance(meta, str):
            meta = json.loads(meta)
        assert meta["model_only"] is True
        assert meta["superseded_by"] == "verify_hook_continue"

    assert assistant_rows[2]["finish_reason"] == "stop"
    assert assistant_rows[2]["display_kind"] is None

    # Replay sees ONLY the final answer (100% UI == Model parity)
    replayed = db.get_messages_as_conversation(sid, repair_alternation=True)
    replayed_assistants = [m for m in replayed if m["role"] == "assistant"]
    assert len(replayed_assistants) == 1
    assert replayed_assistants[0]["content"] == final_text


# ---------------------------------------------------------------------------
# 5. Anti-total-amnesia gate (hostile short addendum)
# ---------------------------------------------------------------------------

def test_short_addendum_keeps_draft_visible_and_folds_in_model_replay(tmp_path):
    db = SessionDB(db_path=tmp_path / "state.db")
    sid = "s-addendum"
    db.create_session(sid, source="desktop", model="google/gemini-4-neon")
    db.append_message(session_id=sid, role="user", content="Analyze.")

    agent = _make_fake_agent(db, sid, platform="desktop")
    messages = [{"role": "user", "content": "Analyze.", "_db_persisted": True}]

    draft_text = "Detailed findings about the database schema and migration steps. " * 30
    addendum_text = "Verified — re-ran pytest, 14 passed."

    draft = {"role": "assistant", "content": draft_text}
    with patch("agent.turn_stop_gates._pre_verify_nudge", return_value="Run pytest."):
        apply_stop_gates(
            agent, draft, final_response=draft_text, messages=messages,
            conversation_history=None, pending_verification_response=None,
            pending_verification_response_previewed=False,
        )

    hidden_count, eff_final = _supersede_pending_verify_interims(agent, addendum_text)
    assert hidden_count == 0
    assert eff_final == addendum_text
    final_msg = {"role": "assistant", "content": addendum_text, "finish_reason": "stop"}
    messages.append(final_msg)
    agent._flush_messages_to_session_db(messages)

    rows = [r for r in db.get_messages(sid) if r["role"] == "assistant"]
    assert rows[0]["display_kind"] is None  # Draft stays visible!
    assert rows[1]["display_kind"] is None

    # Model replay FOLDS both instead of discarding draft (zero amnesia!)
    replayed = db.get_messages_as_conversation(sid, repair_alternation=True)
    replayed_assistants = [m for m in replayed if m["role"] == "assistant"]
    assert len(replayed_assistants) == 1
    assert "Detailed findings about the database schema" in replayed_assistants[0]["content"]
    assert "Verified — re-ran pytest, 14 passed." in replayed_assistants[0]["content"]


# ---------------------------------------------------------------------------
# 6. Identical-text replacement safety
# ---------------------------------------------------------------------------

def test_identical_text_final_stays_visible_while_draft_hidden(tmp_path):
    db = SessionDB(db_path=tmp_path / "state.db")
    sid = "s-identical"
    db.create_session(sid, source="desktop", model="google/gemini-4-neon")
    db.append_message(session_id=sid, role="user", content="Explain.")

    agent = _make_fake_agent(db, sid, platform="desktop")
    messages = [{"role": "user", "content": "Explain.", "_db_persisted": True}]
    same_text = "Complete answer body that happens to be identical after retry. " * 10

    draft = {"role": "assistant", "content": same_text}
    with patch("agent.turn_stop_gates._pre_verify_nudge", return_value="Confirm."):
        apply_stop_gates(
            agent, draft, final_response=same_text, messages=messages,
            conversation_history=None, pending_verification_response=None,
            pending_verification_response_previewed=False,
        )

    hidden_count, eff_final = _supersede_pending_verify_interims(agent, same_text)
    assert hidden_count == 1
    assert eff_final == same_text
    final_msg = {"role": "assistant", "content": same_text, "finish_reason": "stop"}
    messages.append(final_msg)
    agent._flush_messages_to_session_db(messages)

    rows = [r for r in db.get_messages(sid) if r["role"] == "assistant"]
    assert rows[0]["display_kind"] == "hidden"
    assert rows[1]["display_kind"] is None


# ---------------------------------------------------------------------------
# 7. Interior _pre_verify_synthetic stripping before compaction
# ---------------------------------------------------------------------------

def test_strip_interior_ephemeral_scaffolding_drops_synthetic_nudges_only():
    msgs = [
        {"role": "user", "content": "Real ask"},
        {"role": "assistant", "content": "Draft 1", "finish_reason": "verify_hook_continue"},
        {"role": "user", "content": "Hook nudge 1", "_pre_verify_synthetic": True},
        {"role": "assistant", "content": "Tool step"},
        {"role": "user", "content": "Verify-on-stop nudge", "_verification_stop_synthetic": True},
        {"role": "assistant", "content": "Final answer"},
    ]
    cleaned = _strip_interior_ephemeral_scaffolding(msgs)
    assert len(cleaned) == 4
    assert all(not m.get("_pre_verify_synthetic") and not m.get("_verification_stop_synthetic") for m in cleaned)
    assert cleaned[0]["content"] == "Real ask"
    assert cleaned[-1]["content"] == "Final answer"


# ---------------------------------------------------------------------------
# 8. Modern persistence handle (Desktop/Gateway ``agent.persistence``) parity
# ---------------------------------------------------------------------------

def test_supersede_works_with_modern_persistence_handle(tmp_path):
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope

    scope = profile_scope(home=tmp_path)
    pers = open_persistence(scope)
    try:
        sid = "s-modern"
        pers.sessions.create(NewSession(session_id=sid, source="desktop", model="google/gemini-4-neon"))
        pers.messages.append(sid, NewMessage(role="user", content="Ask."))
        draft_text = ("Draft modern answer. " * 30).strip()
        final_text = ("Complete replacement modern answer. " * 30).strip()
        pers.messages.append(
            sid, NewMessage(role="assistant", content=draft_text, finish_reason="verify_hook_continue"),
        )
        draft_msg = {
            "role": "assistant",
            "content": draft_text,
            "finish_reason": "verify_hook_continue",
            "_db_persisted": True,
        }
        agent = SimpleNamespace(
            session_id=sid,
            persistence=pers,
            _session_db=None,  # works purely via agent.persistence without legacy _session_db
            _pending_verify_interims=[draft_msg],
        )
        hidden_count, eff_final = _supersede_pending_verify_interims(agent, final_text)
        assert hidden_count == 1
        assert eff_final == final_text
        pers.messages.append(sid, NewMessage(role="assistant", content=final_text, finish_reason="stop"))

        rows = [r for r in pers.messages.read_transcript(sid) if r.role == "assistant"]
        assert rows[0].display_kind == "hidden"
        meta = rows[0].display_metadata
        assert isinstance(meta, dict)
        assert meta["model_only"] is True
        assert meta["superseded_by"] == "verify_hook_continue"
        assert rows[1].display_kind is None
    finally:
        pers.close()


# ---------------------------------------------------------------------------
# 9. Review-hardening regressions (identical chained retries, unflushed drafts,
#    detached forks, non-streaming withheld short addendum)
# ---------------------------------------------------------------------------

def test_identical_text_chained_retries_hide_both_drafts_in_sqlite(tmp_path):
    db = SessionDB(db_path=tmp_path / "state.db")
    sid = "s-ident-chain"
    db.create_session(sid, source="desktop", model="google/gemini-4-neon")
    db.append_message(session_id=sid, role="user", content="Run.")

    agent = _make_fake_agent(db, sid, platform="desktop")
    messages = [{"role": "user", "content": "Run.", "_db_persisted": True}]
    same_draft = ("Repeated identical draft text across two retries. " * 12).strip()
    final_text = ("Repeated identical draft text across two retries. " * 12 + "Done.").strip()

    for nudge in ("Nudge 1", "Nudge 2"):
        draft = {"role": "assistant", "content": same_draft}
        with patch("agent.turn_stop_gates._pre_verify_nudge", return_value=nudge):
            apply_stop_gates(
                agent, draft, final_response=same_draft, messages=messages,
                conversation_history=None, pending_verification_response=None,
                pending_verification_response_previewed=False,
            )

    hidden_count, _ = _supersede_pending_verify_interims(agent, final_text)
    assert hidden_count == 2
    messages.append({"role": "assistant", "content": final_text, "finish_reason": "stop"})
    agent._flush_messages_to_session_db(messages)

    rows = [r for r in db.get_messages(sid) if r["role"] == "assistant"]
    assert len(rows) == 3
    assert rows[0]["display_kind"] == "hidden"
    assert rows[1]["display_kind"] == "hidden"
    assert rows[2]["display_kind"] is None


def test_unflushed_interim_never_hides_earlier_turns_real_answer(tmp_path):
    db = SessionDB(db_path=tmp_path / "state.db")
    sid = "s-unflushed"
    db.create_session(sid, source="desktop", model="google/gemini-4-neon")
    earlier_reply = ("Earlier completed turn answer that must never be hidden. " * 10).strip()
    db.append_message(session_id=sid, role="user", content="Turn 1")
    db.append_message(session_id=sid, role="assistant", content=earlier_reply, finish_reason="stop")
    db.append_message(session_id=sid, role="user", content="Turn 2")

    # Interim draft failed to flush to SQLite (_db_persisted absent) yet has identical text!
    unflushed_draft = {
        "role": "assistant",
        "content": earlier_reply,
        "finish_reason": "verify_hook_continue",
    }
    agent = _make_fake_agent(db, sid, platform="desktop")
    agent._pending_verify_interims = [unflushed_draft]

    hidden_count, _ = _supersede_pending_verify_interims(agent, earlier_reply + " Extra.")
    assert hidden_count == 1
    assert unflushed_draft["display_kind"] == "hidden"

    # Earlier turn's persisted row MUST stay visible!
    rows = [r for r in db.get_messages(sid) if r["role"] == "assistant"]
    assert len(rows) == 1
    assert rows[0]["display_kind"] is None


def test_persist_disabled_detached_fork_never_mutates_parent_sqlite(tmp_path):
    db = SessionDB(db_path=tmp_path / "state.db")
    sid = "s-parent"
    db.create_session(sid, source="desktop", model="google/gemini-4-neon")
    draft_text = ("Parent session draft text. " * 15).strip()
    db.append_message(session_id=sid, role="user", content="Parent ask")
    db.append_message(session_id=sid, role="assistant", content=draft_text, finish_reason="verify_hook_continue")

    fork_draft = {
        "role": "assistant",
        "content": draft_text,
        "finish_reason": "verify_hook_continue",
        "_db_persisted": True,
    }
    fork_agent = _make_fake_agent(db, sid, platform="desktop")
    fork_agent._persist_disabled = True
    fork_agent._pending_verify_interims = [fork_draft]

    hidden_count, _ = _supersede_pending_verify_interims(fork_agent, draft_text + " Fork final.")
    assert hidden_count == 1
    assert fork_draft["display_kind"] == "hidden"

    # Parent SQLite row MUST remain untouched!
    rows = [r for r in db.get_messages(sid) if r["role"] == "assistant"]
    assert rows[0]["display_kind"] is None


def test_non_streaming_gateway_withheld_draft_folds_short_addendum_to_prevent_data_loss(tmp_path):
    db = SessionDB(db_path=tmp_path / "state.db")
    sid = "s-gchat-addendum"
    db.create_session(sid, source="google_chat", model="google/gemini-4-neon")
    db.append_message(session_id=sid, role="user", content="Status?")

    agent = _make_fake_agent(db, sid, platform="google_chat")
    messages = [{"role": "user", "content": "Status?", "_db_persisted": True}]

    draft_text = ("Detailed order status report with all 5 invoice rows. " * 20).strip()
    addendum = "Verified — re-ran ERP query, all 5 rows match."
    draft = {"role": "assistant", "content": draft_text}
    with patch("agent.turn_stop_gates._pre_verify_nudge", return_value="Re-verify ERP."):
        apply_stop_gates(
            agent, draft, final_response=draft_text, messages=messages,
            conversation_history=None, pending_verification_response=None,
            pending_verification_response_previewed=False,
        )
    assert agent._emitted == []
    assert draft["_verify_interim_withheld"] is True

    hidden_count, eff_final = _supersede_pending_verify_interims(agent, addendum)
    assert hidden_count == 1
    assert draft_text in eff_final
    assert addendum in eff_final
    assert draft["display_kind"] == "hidden"

    rows = [r for r in db.get_messages(sid) if r["role"] == "assistant"]
    assert rows[0]["display_kind"] == "hidden"


def test_meet_bot_external_guest_dom_probe_blocks_even_before_brief_sharing(monkeypatch, tmp_path):
    from plugins.google_meet import meet_bot
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("UOP_MEETINGS_API_KEY", "test-brief-key")

    cfg = SimpleNamespace(
        meet_url="https://meet.google.com/abc-defg-hij",
        out_dir="/tmp",
        brief_url="https://meetings.uropenn.se/brief/123",
        brief_title="",
        is_external=False,
    )
    state = SimpleNamespace(
        brief_url="",
        brief_sharing=False,
        external_latched=True,
    )
    # _refresh_brief_canvas must block an internal brief when external_latched is True
    # even if cfg.is_external was still False.
    class _FakeResp:
        status = 200

    routed_headers = {}

    class _FakeBPage:
        def __init__(self):
            self.closed = False
            self._route_cb = None
        def is_closed(self): return self.closed
        def set_viewport_size(self, *_a, **_kw): pass
        def route(self, _pat, cb): self._route_cb = cb
        def goto(self, url, **_kw):
            assert self._route_cb is not None
            # Exercise the origin-scoped route callback on both same-origin and 3rd-party URLs
            for test_url, key in ((url, "same"), ("https://fonts.googleapis.com/css2", "third")):
                captured = {}
                class _Req:
                    def __init__(self, u):
                        self.url = u
                        self.headers = {"accept": "*/*"}
                class _Route:
                    request = _Req(test_url)
                    def continue_(self, headers=None):
                        captured["headers"] = headers
                self._route_cb(_Route())
                routed_headers[key] = captured.get("headers")
            return _FakeResp()
        def evaluate(self, _js, *_a):
            return {"title": "Internal", "h1": "Internal", "audience": "internal", "hasInternalOnly": False}
        def close(self): self.closed = True

    fake_bpage = _FakeBPage()
    class _FakeContext:
        def new_page(self): return fake_bpage
    class _FakePage:
        context = _FakeContext()
        def bring_to_front(self): pass

    brief_state = {}
    ok = meet_bot._refresh_brief_canvas(_FakePage(), brief_state, cfg, state)
    assert ok is False
    assert fake_bpage.closed is True
    # Origin-scoped auth: same origin receives x-api-key; third-party font CDN does NOT!
    assert routed_headers["same"] is not None and "x-api-key" in routed_headers["same"]
    assert routed_headers["third"] is None


def test_budget_exhaustion_after_pre_verify_preserves_surviving_tail_visible(tmp_path):
    from agent.turn_finalizer import _close_transcript_tail, _drop_transcript_scaffolding

    # Case A: immediate budget exhaustion after 1 pre_verify draft -> 1 visible row (never 0!)
    db = SessionDB(db_path=tmp_path / "state.db")
    sid = "s-budget-1"
    db.create_session(sid, source="desktop", model="google/gemini-4-neon")
    db.append_message(session_id=sid, role="user", content="Check.")

    agent = _make_fake_agent(db, sid, platform="desktop")
    messages = [{"role": "user", "content": "Check.", "_db_persisted": True}]
    draft1_text = ("Budget fallback draft one with full details. " * 20).strip()
    draft1 = {"role": "assistant", "content": draft1_text}
    with patch("agent.turn_stop_gates._pre_verify_nudge", return_value="Verify."):
        apply_stop_gates(
            agent, draft1, final_response=draft1_text, messages=messages,
            conversation_history=None, pending_verification_response=None,
            pending_verification_response_previewed=False,
        )
    _drop_transcript_scaffolding(agent, messages)
    eff = _close_transcript_tail(agent, messages, draft1_text, False, False)
    assert eff == draft1_text
    agent._flush_messages_to_session_db(messages)

    rows = [r for r in db.get_messages(sid) if r["role"] == "assistant"]
    assert len(rows) == 1
    assert rows[0]["display_kind"] is None  # Surviving tail MUST stay visible!

    # Case B: 2 chained pre_verify drafts then immediate budget exhaustion -> draft1 hidden, draft2 visible!
    sid2 = "s-budget-2"
    db.create_session(sid2, source="desktop", model="google/gemini-4-neon")
    db.append_message(session_id=sid2, role="user", content="Check 2.")
    agent2 = _make_fake_agent(db, sid2, platform="desktop")
    messages2 = [{"role": "user", "content": "Check 2.", "_db_persisted": True}]
    draft2_text = ("Budget fallback draft two superseding draft one completely. " * 20).strip()
    for d_text, nudge in ((draft1_text, "Nudge 1"), (draft2_text, "Nudge 2")):
        d_msg = {"role": "assistant", "content": d_text}
        with patch("agent.turn_stop_gates._pre_verify_nudge", return_value=nudge):
            apply_stop_gates(
                agent2, d_msg, final_response=d_text, messages=messages2,
                conversation_history=None, pending_verification_response=None,
                pending_verification_response_previewed=False,
            )
    _drop_transcript_scaffolding(agent2, messages2)
    eff2 = _close_transcript_tail(agent2, messages2, draft2_text, False, False)
    assert eff2 == draft2_text
    agent2._flush_messages_to_session_db(messages2)

    rows2 = [r for r in db.get_messages(sid2) if r["role"] == "assistant"]
    assert len(rows2) == 2
    assert rows2[0]["display_kind"] == "hidden"
    assert rows2[1]["display_kind"] is None
