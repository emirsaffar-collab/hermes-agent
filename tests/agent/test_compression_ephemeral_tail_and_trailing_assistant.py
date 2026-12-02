"""Regression tests for:
1. Pre-API compaction dropping trailing ephemeral continuation nudges (e.g.
   ``_pre_verify_synthetic`` / ``_verification_stop_synthetic``) across
   ``_adopt_grown_durable_parent`` — leaving compacted history ending on a
   completed ``role="assistant"`` turn and causing Vertex AI ``HTTP 400:
   Requests ending with a model turn are not supported.``
2. Compaction committing ephemeral continuation scaffolding into ``state.db``
   when adoption did not fire (permanently leaking synthetic stop-gate prompts
   as durable user rows).
3. Defense-in-depth post-compaction guard in ``turn_preflight`` /
   ``turn_iteration_prep`` refusing to dispatch a model call when compacted
   history still ends on a completed non-tool-call ``role="assistant"`` row.
"""

from __future__ import annotations

import itertools
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.context_compressor import _DB_PERSISTED_MARKER
from agent.turn_preflight import PreflightGateVerdict, compress_after_tool_results, run_preflight_compression
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


def _build_agent(db, session_id: str, *, in_place: bool = False, compressed_tail=None):
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent

        agent = AIAgent(
            api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
            model="test/model",
            quiet_mode=True,
            persistence=db,
            session_id=session_id,
            skip_context_files=True,
            skip_memory=True,
        )

    compressor = MagicMock()

    def _compress(msgs, *_a, **_kw):
        if compressed_tail is not None:
            return [dict(m) for m in compressed_tail]
        # Mirror production compaction where the summary carrier precedes the
        # just-delivered interim assistant reply (and never includes ephemeral rows).
        last_assistant = next(
            (dict(m) for m in reversed(msgs) if isinstance(m, dict) and m.get("role") == "assistant"),
            {"role": "assistant", "content": "Interim answer", "finish_reason": "verify_hook_continue"},
        )
        last_assistant.pop(_DB_PERSISTED_MARKER, None)
        last_assistant.pop("_row_id", None)
        return [
            {"role": "user", "content": "[CONTEXT COMPACTION] summary"},
            last_assistant,
        ]

    compressor.compress.side_effect = _compress
    compressor.compression_count = 1
    compressor.last_prompt_tokens = 0
    compressor.last_completion_tokens = 0
    compressor._last_summary_error = None
    compressor._last_compress_aborted = False
    compressor._last_aux_model_failure_model = None
    compressor._last_aux_model_failure_error = None
    compressor._last_compression_made_progress = True
    compressor._last_summary_fallback_used = False
    compressor._last_feasibility_skip = False
    agent.context_compressor = compressor
    agent._compression_feasibility_checked = True
    agent.compression_in_place = in_place
    return agent


def test_adoption_preserves_trailing_ephemeral_stop_gate_nudge_without_db_leak(tmp_path: Path):
    """Production crash repro (20261202_172902_b0c1a1 / 20261201_182419_aa2131):
    durable parent outgrows in-memory snapshot while an ephemeral _pre_verify_synthetic
    user nudge sits at the tail of in-memory messages."""
    db = storage_handle(tmp_path)
    parent_sid = "parent_verify_adopt"
    seed_session(db, parent_sid, "desktop")
    seed_messages(
        db,
        parent_sid,
        {"role": "user", "content": "Earlier user prompt 1"},
        {"role": "assistant", "content": "Earlier reply 1"},
        {"role": "user", "content": "Earlier user prompt 2"},
        {"role": "assistant", "content": "Earlier reply 2"},
        {"role": "user", "content": "Investigate AskDiverge"},
        {
            "role": "assistant",
            "content": "### Recommendation\nAskDiverge findings.\n### What Is NOT Verified\n- Rate limit",
            "finish_reason": "verify_hook_continue",
        },
    )

    agent = _build_agent(db, parent_sid, in_place=False)
    nudge_text = "Open-items gate (deterministic): verify open items before finishing."
    live_messages = [
        {"role": "user", "content": "Investigate AskDiverge", _DB_PERSISTED_MARKER: True},
        {
            "role": "assistant",
            "content": "### Recommendation\nAskDiverge findings.\n### What Is NOT Verified\n- Rate limit",
            "finish_reason": "verify_hook_continue",
            _DB_PERSISTED_MARKER: True,
        },
        {
            "role": "user",
            "content": nudge_text,
            "_pre_verify_synthetic": True,
            "_synthetic_origin": "stop_gate",
        },
    ]
    agent._persist_user_message_idx = 0

    compressed, _ = agent._compress_context(
        live_messages, system_message="sys", approx_tokens=200_000, trigger="pre_api"
    )

    assert compressed[-1]["role"] == "user"
    assert compressed[-1]["content"] == nudge_text
    assert compressed[-1].get("_pre_verify_synthetic") is True
    assert not compressed[-1].get(_DB_PERSISTED_MARKER)
    assert compressed[-2]["role"] == "assistant"

    child_sid = agent.session_id
    assert child_sid != parent_sid
    child_rows = conversation(db, child_sid)
    assert all(nudge_text not in str(r.get("content") or "") for r in child_rows)
    assert child_rows[-1]["role"] == "assistant"


@pytest.mark.parametrize("in_place", [False, True])
def test_compaction_without_adoption_never_leaks_ephemeral_nudge_to_db(tmp_path: Path, in_place: bool):
    """Production DB leak repro (20261202_172043_75e363 row 9211128):
    even when durable parent did NOT grow, ephemeral stop-gate nudges must survive
    in-memory across compaction while staying completely absent from state.db."""
    db = storage_handle(tmp_path)
    sid = f"sid_no_adopt_{'inplace' if in_place else 'rotate'}"
    seed_session(db, sid, "desktop")
    seed_messages(
        db,
        sid,
        {"role": "user", "content": "Run full verification"},
        {"role": "assistant", "content": "Draft answer", "finish_reason": "verify_hook_continue"},
    )

    nudge_text = "Open-items gate (deterministic): 6 of 6 items unverified."

    def _keep_tail_compressor(msgs, *_a, **_kw):
        # Mirrors real ContextCompressor keeping recent tail rows verbatim.
        out = [{"role": "user", "content": "[CONTEXT COMPACTION] summary"}]
        for m in msgs[-2:]:
            c = dict(m)
            c.pop(_DB_PERSISTED_MARKER, None)
            c.pop("_row_id", None)
            out.append(c)
        return out

    agent = _build_agent(db, sid, in_place=in_place)
    agent.context_compressor.compress.side_effect = _keep_tail_compressor
    live_messages = [
        {"role": "user", "content": "Run full verification", _DB_PERSISTED_MARKER: True},
        {
            "role": "assistant",
            "content": "Draft answer",
            "finish_reason": "verify_hook_continue",
            _DB_PERSISTED_MARKER: True,
        },
        {
            "role": "user",
            "content": nudge_text,
            "_pre_verify_synthetic": True,
            "_synthetic_origin": "stop_gate",
        },
    ]
    agent._persist_user_message_idx = 0

    compressed, _ = agent._compress_context(
        live_messages, system_message="sys", approx_tokens=200_000, trigger="pre_api"
    )

    assert compressed[-1]["role"] == "user"
    assert compressed[-1]["content"] == nudge_text
    assert compressed[-1].get("_pre_verify_synthetic") is True
    assert not compressed[-1].get(_DB_PERSISTED_MARKER)

    stored_rows = conversation(db, agent.session_id)
    assert all(nudge_text not in str(r.get("content") or "") for r in stored_rows)


def test_aborted_compaction_returns_original_messages_with_ephemeral_tail_intact(tmp_path: Path):
    """If compression aborts, the caller gets the exact original list back with its
    trailing ephemeral nudge still intact."""
    db = storage_handle(tmp_path)
    sid = "sid_abort_ephemeral"
    seed_session(db, sid, "desktop")
    seed_messages(
        db,
        sid,
        {"role": "user", "content": "Check status"},
        {"role": "assistant", "content": "Interim", "finish_reason": "verify_hook_continue"},
    )
    agent = _build_agent(db, sid, in_place=False)

    def _abort_compress(msgs, *_a, **_kw):
        agent.context_compressor._last_compress_aborted = True
        agent.context_compressor._last_summary_error = "simulated abort"
        return msgs

    agent.context_compressor.compress.side_effect = _abort_compress
    nudge_text = "Verify open items."
    live_messages = [
        {"role": "user", "content": "Check status", _DB_PERSISTED_MARKER: True},
        {
            "role": "assistant",
            "content": "Interim",
            "finish_reason": "verify_hook_continue",
            _DB_PERSISTED_MARKER: True,
        },
        {"role": "user", "content": nudge_text, "_pre_verify_synthetic": True},
    ]

    returned, _ = agent._compress_context(
        live_messages, system_message="sys", approx_tokens=200_000, trigger="pre_api"
    )
    assert returned is live_messages
    assert returned[-1]["content"] == nudge_text
    assert returned[-1].get("_pre_verify_synthetic") is True


def test_dropped_toolcall_nudge_pair_stays_ephemeral_and_valid_alternation(tmp_path: Path):
    """Both halves of _dropped_toolcall_nudge ([assistant, user]) stay out of state.db
    and re-attach without creating assistant->assistant adjacency."""
    db = storage_handle(tmp_path)
    sid = "sid_dropped_tc"
    seed_session(db, sid, "desktop")
    seed_messages(
        db,
        sid,
        {"role": "user", "content": "Run deploy check"},
        {"role": "assistant", "content": "Earlier completed answer"},
    )
    agent = _build_agent(db, sid, in_place=False)
    live_messages = [
        {"role": "user", "content": "Run deploy check", _DB_PERSISTED_MARKER: True},
        {"role": "assistant", "content": "Earlier completed answer", _DB_PERSISTED_MARKER: True},
        {"role": "assistant", "content": "I will call terminal now.", "_dropped_toolcall_nudge": True},
        {"role": "user", "content": "Emit the actual tool call.", "_dropped_toolcall_nudge": True},
    ]

    compressed, _ = agent._compress_context(
        live_messages, system_message="sys", approx_tokens=200_000, trigger="pre_api"
    )

    assert compressed[-1]["role"] == "user"
    assert compressed[-1]["content"] == "Emit the actual tool call."
    for prev, curr in itertools.pairwise(compressed):
        assert not (prev.get("role") == "assistant" and curr.get("role") == "assistant")
    stored_rows = conversation(db, agent.session_id)
    assert all("Emit the actual tool call." not in str(r.get("content") or "") for r in stored_rows)
    assert all("I will call terminal now." not in str(r.get("content") or "") for r in stored_rows)


def _make_preflight_agent(compressed_output: list[dict]):
    compressor = SimpleNamespace(
        should_compress=lambda _t: True,
        threshold_tokens=100_000,
        context_length=200_000,
        proactive_prune_tokens=0,
        get_active_compression_failure_cooldown=lambda: None,
        last_prompt_tokens=150_000,
        last_total_tokens=150_000,
    )
    budget = SimpleNamespace(refund=MagicMock())
    agent = SimpleNamespace(
        compression_enabled=True,
        context_compressor=compressor,
        model="google/gemini-4-neon",
        provider="vertex",
        iteration_budget=budget,
        _api_call_count=2,
        _last_compaction_in_place=False,
        _last_compression_attempt_recorded=True,
        _last_compression_attempt_in_place=False,
        _compression_feasibility_checked=True,
        _hold_stream=False,
        _response_was_previewed=False,
        _reused_response_text=None,
        quiet_mode=True,
        _safe_print=MagicMock(),
        _emit_status=MagicMock(),
        _persist_session=MagicMock(),
        _compress_context=MagicMock(return_value=(compressed_output, "sys")),
    )
    return agent


def test_preflight_breaks_cleanly_when_compacted_transcript_ends_on_completed_assistant():
    """Defense-in-depth Layer 2: even if a compressor/plugin ever returns a transcript
    ending on a completed non-tool-call assistant row, preflight breaks cleanly instead
    of sending a doomed HTTP 400 request to Vertex AI."""
    completed_text = "### Recommendation\nAll findings complete."
    compacted = [
        {"role": "user", "content": "[CONTEXT COMPACTION — REFERENCE ONLY]\nsummary"},
        {"role": "assistant", "content": completed_text, "finish_reason": "stop"},
    ]
    agent = _make_preflight_agent(compacted)
    verdict_in = PreflightGateVerdict(
        action="fallthrough",
        pending_moa_prepared_request=None,
        messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "x"}],
        active_system_prompt="sys",
        conversation_history=None,
        api_call_count=2,
        compression_attempts=0,
        final_response=None,
        failed=False,
        _turn_exit_reason="unknown",
        _compression_timeout_exhausted=False,
        _preflight_compression_blocked=False,
        _provider_overflow_recovery_pending=False,
        _last_preflight_pressure=None,
    )

    out = run_preflight_compression(
        agent,
        verdict_in,
        compressor=agent.context_compressor,
        request_pressure_tokens=150_000,
        provider_overflow_preflight=False,
        defer_preflight=lambda _t: False,
        moa_prepared_request=None,
        system_message="sys",
        user_message="Investigate AskDiverge",
        max_compression_attempts=3,
        effective_task_id="task-1",
    )

    assert out.action == "break"
    assert out._turn_exit_reason == "compaction_trailing_assistant_complete"
    assert out.final_response == completed_text
    assert out.api_call_count == 1
    assert agent._response_was_previewed is True
    assert agent._reused_response_text == completed_text


def test_post_tool_compression_does_not_end_mid_tool_turn_on_summary_ack():  # proveit: intended replaced over-broad post-tool break test after test_compression_concurrent_fork proved mid-tool summary acks must continue
    """Negative control (regression from test_compression_concurrent_fork):
    compress_after_tool_results runs mid-turn right after tool execution; a
    mock/engine summary ack must NOT prematurely end the turn before the
    follow-up model call."""
    compacted = [
        {"role": "user", "content": "[CONTEXT COMPACTION] review summary"},
        {"role": "assistant", "content": "summary acknowledged"},
    ]
    agent = _make_preflight_agent(compacted)
    out = compress_after_tool_results(
        agent,
        messages=[{"role": "user", "content": "hi"}, {"role": "tool", "tool_call_id": "c1", "content": "ok"}],
        system_message="sys",
        user_message="hi",
        active_system_prompt="sys",
        conversation_history=None,
        compression_attempts=0,
        max_compression_attempts=3,
        effective_task_id="task-1",
        final_response=None,
        turn_exit_reason="unknown",
        current_turn_user_idx=0,
    )

    assert out.end_turn is False
    assert out.turn_exit_reason == "unknown"


def test_preflight_continues_normally_when_compacted_transcript_ends_on_user_or_tool():
    """Polarity / negative control: valid user-ending or tool-ending compacted
    transcripts must still continue normally into the model call."""
    for compacted in (
        [
            {"role": "user", "content": "[CONTEXT COMPACTION — REFERENCE ONLY]\nsummary"},
            {"role": "assistant", "content": "Interim", "finish_reason": "verify_hook_continue"},
            {"role": "user", "content": "Verify open items", "_pre_verify_synthetic": True},
        ],
        [
            {"role": "user", "content": "[CONTEXT COMPACTION — REFERENCE ONLY]\nsummary"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "c1", "function": {"name": "read_file", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "file contents"},
        ],
    ):
        agent = _make_preflight_agent(compacted)
        verdict_in = PreflightGateVerdict(
            action="fallthrough",
            pending_moa_prepared_request=None,
            messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "x"}],
            active_system_prompt="sys",
            conversation_history=None,
            api_call_count=2,
            compression_attempts=0,
            final_response=None,
            failed=False,
            _turn_exit_reason="unknown",
            _compression_timeout_exhausted=False,
            _preflight_compression_blocked=False,
            _provider_overflow_recovery_pending=False,
            _last_preflight_pressure=None,
        )
        out = run_preflight_compression(
            agent,
            verdict_in,
            compressor=agent.context_compressor,
            request_pressure_tokens=150_000,
            provider_overflow_preflight=False,
            defer_preflight=lambda _t: False,
            moa_prepared_request=None,
            system_message="sys",
            user_message="Investigate AskDiverge",
            max_compression_attempts=3,
            effective_task_id="task-1",
        )
        assert out.action == "continue"


def test_preflight_does_not_skip_on_first_call_or_provider_overflow_retry():  # proveit: intended replaced apply_retry_restarts break test after test_413_compression proved 413/429 retries must re-enter preflight
    """Negative controls (regression from test_413_compression): a brand-new turn
    (api_call_count=0) or a provider-overflow retry (provider_overflow_preflight=True)
    must never be short-circuited as a completed assistant response."""
    compacted = [
        {"role": "user", "content": "summary 1"},
        {"role": "assistant", "content": "summary acknowledged"},
    ]
    for api_calls, overflow in ((0, False), (1, True)):
        agent = _make_preflight_agent(compacted)
        verdict_in = PreflightGateVerdict(
            action="fallthrough",
            pending_moa_prepared_request=None,
            messages=[
                {"role": "user", "content": "earlier"},
                {"role": "assistant", "content": "earlier reply"},
                {"role": "user", "content": "continue"},
            ],
            active_system_prompt="sys",
            conversation_history=None,
            api_call_count=api_calls,
            compression_attempts=0,
            final_response=None,
            failed=False,
            _turn_exit_reason="unknown",
            _compression_timeout_exhausted=False,
            _preflight_compression_blocked=False,
            _provider_overflow_recovery_pending=overflow,
            _last_preflight_pressure=None,
        )
        out = run_preflight_compression(
            agent,
            verdict_in,
            compressor=agent.context_compressor,
            request_pressure_tokens=150_000,
            provider_overflow_preflight=overflow,
            defer_preflight=lambda _t: False,
            moa_prepared_request=None,
            system_message="sys",
            user_message="continue",
            max_compression_attempts=3,
            effective_task_id="task-1",
        )
        assert out.action == "continue"
        assert out._turn_exit_reason != "compaction_trailing_assistant_complete"


def test_trailing_assistant_helper_polarity():
    from agent.conversation_loop import _should_skip_model_call_for_trailing_assistant

    assert _should_skip_model_call_for_trailing_assistant([]) is None
    assert _should_skip_model_call_for_trailing_assistant([{"role": "user", "content": "hi"}]) is None
    assert _should_skip_model_call_for_trailing_assistant([
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1"}]},
    ]) is None
    row = {"role": "assistant", "content": "Done.", "finish_reason": "stop"}
    assert _should_skip_model_call_for_trailing_assistant([row], api_call_count=0) is None
    assert _should_skip_model_call_for_trailing_assistant([row], api_call_count=1, provider_overflow_preflight=True) is None
    assert _should_skip_model_call_for_trailing_assistant([row], api_call_count=1) is row
