"""Behavioral regression tests for the post-tool compression attempt cap.

The pre-API pressure gate, the overflow/413 error handlers, and the post-tool
compaction gate all share ``compression_attempts`` as a per-turn backstop,
bounded by the resolved ``compression.max_attempts`` cap (default 3).  Before
the fix the post-tool path neither checked nor incremented the counter, so a
long tool loop could compact after every tool response for the lifetime of
the turn.

These tests drive ``run_conversation()`` through real tool iterations with a
compressor that always demands compression and assert ``_compress_context``
fires at most ``max_compression_attempts`` times per turn — no source
inspection, only observable behavior.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from run_agent import AIAgent


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _tool_call(i: int):
    return SimpleNamespace(
        id=f"call_{i}",
        type="function",
        function=SimpleNamespace(name="web_search", arguments='{"query": "x"}'),
    )


def _tool_response(i: int):
    msg = SimpleNamespace(
        content=None,
        reasoning_content=None,
        reasoning=None,
        tool_calls=[_tool_call(i)],
    )
    choice = SimpleNamespace(message=msg, finish_reason="tool_calls")
    return SimpleNamespace(choices=[choice], model="test/model", usage=None)


def _stop_response():
    msg = SimpleNamespace(
        content="done",
        reasoning_content=None,
        reasoning=None,
        tool_calls=None,
    )
    choice = SimpleNamespace(message=msg, finish_reason="stop")
    return SimpleNamespace(choices=[choice], model="test/model", usage=None)


def _make_tool_defs(*names: str) -> list:
    return [
        {
            "type": "function",
            "function": {
                "name": n,
                "description": f"{n} tool",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        for n in names
    ]


def _pressured_compressor() -> MagicMock:
    """A compressor that always reports context pressure after tools run.

    ``should_defer_preflight_to_real_usage`` returns True so the turn-start
    preflight and the pre-API pressure gate stand down — isolating the
    post-tool gate as the only compression site under test.
    """
    compressor = MagicMock()
    compressor.protect_first_n = 3
    compressor.protect_last_n = 20
    compressor.threshold_tokens = 10_000
    compressor.context_length = 200_000
    compressor.last_prompt_tokens = 150_000
    compressor.awaiting_real_usage_after_compression = False
    compressor.should_compress.return_value = True
    compressor.should_defer_preflight_to_real_usage.return_value = True
    compressor.get_active_compression_failure_cooldown.return_value = None
    return compressor


@pytest.fixture()
def agent():
    with (
        patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs("web_search")),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        a = AIAgent(
            api_key="test-key-1234567890",
            base_url="https://openrouter.ai/api/v1",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            max_iterations=10,
        )
    a.client = MagicMock()
    a._cached_system_prompt = "You are helpful."
    a._use_prompt_caching = False
    a._disable_streaming = True
    a.tool_delay = 0
    a.save_trajectories = False
    a.compression_enabled = True
    a.context_compressor = _pressured_compressor()
    return a


def _run_tool_loop(agent, n_tool_iterations: int):
    """Drive one turn: ``n_tool_iterations`` tool calls, then a stop."""
    responses = [_tool_response(i) for i in range(n_tool_iterations)]
    responses.append(_stop_response())
    agent.client.chat.completions.create.side_effect = responses

    compress_calls = []

    def _fake_compress(messages, system_message, **_kwargs):
        compress_calls.append(len(messages))
        return messages, "compressed prompt"

    with (
        patch.object(agent, "_compress_context", side_effect=_fake_compress),
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
        patch(
            "tools.calls.handle_function_call",
            lambda name, args, task_id=None, **kwargs: json.dumps({"ok": True}),
        ),
    ):
        result = agent.run_conversation("do a lot of tool work")

    return result, compress_calls


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestPostToolCompressionAttemptCap:
    def test_post_tool_gate_waits_for_usage_after_native_checkpoint(self, agent):
        agent.context_compressor.awaiting_real_usage_after_compression = True

        result, compress_calls = _run_tool_loop(agent, n_tool_iterations=1)

        assert result["completed"] is True
        assert compress_calls == []

    def test_post_tool_compression_capped_at_default_three(self, agent):
        """7 tool iterations under constant pressure → exactly 3 compactions.

        Before the fix the post-tool gate re-fired after every tool response
        (7 compactions here); the shared per-turn counter caps it at the
        resolved default of 3.
        """
        cap = agent.max_compression_attempts
        assert 0 < cap < 7
        result, compress_calls = _run_tool_loop(agent, n_tool_iterations=7)

        assert result["completed"] is True
        assert len(compress_calls) == cap, (
            f"post-tool compression must stop at the per-turn cap ({cap}), "
            f"got {len(compress_calls)} compactions"
        )


    def test_post_tool_compression_shares_counter_with_pre_api_gate(self, agent):
        """Pre-API compactions consume the same per-turn budget.

        Let the pre-API pressure gate fire once (defer disabled for the first
        check), then keep the pressure on through tool iterations: the
        combined total must still respect the cap.
        """
        # First pre-API check does not defer → pre-API gate fires once;
        # afterwards defer again so only the post-tool gate keeps firing.
        defers = iter([False])
        agent.context_compressor.should_defer_preflight_to_real_usage.side_effect = (
            lambda _t: next(defers, True)
        )
        result, compress_calls = _run_tool_loop(agent, n_tool_iterations=7)

        assert result["completed"] is True
        assert len(compress_calls) == agent.max_compression_attempts, (
            "pre-API and post-tool compactions must share one per-turn "
            f"attempt budget, got {len(compress_calls)} total compactions"
        )

    def test_cap_is_per_turn_not_per_session(self, agent):
        """A fresh turn gets a fresh attempt budget."""
        _result, first = _run_tool_loop(agent, n_tool_iterations=5)
        agent.client.chat.completions.create.side_effect = None
        _result, second = _run_tool_loop(agent, n_tool_iterations=5)

        assert len(first) == agent.max_compression_attempts
        assert len(second) == agent.max_compression_attempts

    def test_child_session_rotation_capped_per_turn(self, agent):
        """Even when _compress_context rotates agent.session_id (compression.in_place=false),
        a single user turn cannot rotate more than max_compression_attempts times."""
        agent.max_iterations = 25
        responses = [_tool_response(i) for i in range(15)] + [_stop_response()]
        agent.client.chat.completions.create.side_effect = responses

        rotated_sids = []

        def _fake_rotating_compress(messages, system_message, **_kwargs):
            new_sid = f"child_seg_{len(rotated_sids) + 1}"
            agent.session_id = new_sid
            rotated_sids.append(new_sid)
            return messages, "compressed prompt"

        with (
            patch.object(agent, "_compress_context", side_effect=_fake_rotating_compress),
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
            patch(
                "model_tools.handle_function_call",
                lambda name, args, task_id=None, **kwargs: json.dumps({"ok": True}),
            ),
        ):
            agent.run_conversation("deep research with child session rotation")

        assert len(rotated_sids) == agent.max_compression_attempts
        assert agent._turn_compaction_rotations == agent.max_compression_attempts
        assert agent._compaction_rotation_clamped is True

    def test_productive_progress_allows_rotations_past_base_cap_up_to_bounded_ceiling(self, agent, caplog):
        """Distinct productive tool calls must not be aborted at rotation #3, while still
        respecting the bounded productive ceiling (base * 3 = 9) with an explicit warning
        and annotated exit reason."""
        import logging

        agent.max_iterations = 40

        def _distinct_tool_response(idx: int):
            msg = SimpleNamespace(
                content=f"step {idx}",
                reasoning_content=None,
                reasoning=None,
                tool_calls=[
                    SimpleNamespace(
                        id=f"call_prod_{idx}",
                        type="function",
                        function=SimpleNamespace(
                            name="web_search",
                            arguments=json.dumps({"query": f"distinct_topic_{idx}"}),
                        ),
                    )
                ],
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=msg, finish_reason="tool_calls")],
                model="test/model",
                usage=None,
            )

        # 5 distinct productive tool calls + stop: must complete all 5 without clamping!
        responses = [_distinct_tool_response(i) for i in range(5)] + [_stop_response()]
        agent.client.chat.completions.create.side_effect = responses
        rotated_sids = []

        def _fake_rotating_compress(messages, system_message, **_kwargs):
            new_sid = f"prod_seg_{len(rotated_sids) + 1}"
            agent.session_id = new_sid
            rotated_sids.append(new_sid)
            return messages, "compressed prompt"

        with (
            patch.object(agent, "_compress_context", side_effect=_fake_rotating_compress),
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
            patch(
                "tools.calls.handle_function_call",
                lambda name, args, task_id=None, **kwargs: json.dumps({"ok": True, "q": args.get("query")}),
            ),
        ):
            res = agent.run_conversation("legitimate multi-file merge work")

        assert res["completed"] is True
        assert len(rotated_sids) == 5
        assert agent._turn_compaction_rotations == 5
        assert agent._compaction_rotation_clamped is False

        # Negative polarity on productive ceiling: 25 rotating productive calls STILL cap at 9
        # and log an explicit warning + annotate turn_exit_reason with compaction_rotation_cap=9.
        agent.client.chat.completions.create.side_effect = [
            _distinct_tool_response(100 + i) for i in range(25)
        ] + [_stop_response()]
        rotated_sids_cap = []

        def _fake_rotating_compress_cap(messages, system_message, **_kwargs):
            new_sid = f"prod_cap_seg_{len(rotated_sids_cap) + 1}"
            agent.session_id = new_sid
            rotated_sids_cap.append(new_sid)
            return messages, "compressed prompt"

        with (
            caplog.at_level(logging.WARNING, logger="agent.conversation_loop"),
            patch.object(agent, "_compress_context", side_effect=_fake_rotating_compress_cap),
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
            patch(
                "tools.calls.handle_function_call",
                lambda name, args, task_id=None, **kwargs: json.dumps({"ok": True, "q": args.get("query")}),
            ),
        ):
            res_cap = agent.run_conversation("extremely long productive work hitting bounded cap")

        assert len(rotated_sids_cap) == agent.max_compression_attempts * 3
        assert agent._turn_compaction_rotations == agent.max_compression_attempts * 3
        assert agent._compaction_rotation_clamped is True
        assert "compaction_rotation_cap=9" in str(res_cap.get("turn_exit_reason", ""))
        assert str(res_cap.get("turn_exit_reason", "")).startswith("max_iterations_reached(")
        assert any("Compaction rotation cap reached" in r.message for r in caplog.records)

    def test_shallow_repeat_antithrash_active_at_0095_threshold(self):
        """0.095 * 1,048,576 = 99,614 tokens must NOT silently disable shallow_repeat anti-thrash."""
        from agent.context_compressor import ContextCompressor

        cc = ContextCompressor(model="google/gemini-4-neon", threshold_percent=0.095, quiet_mode=True)
        cc.context_length = 1_048_576
        cc.threshold_tokens = 99_614  # 386 tokens below 100_000

        # Compaction #1 lands at 96,000 (< 99,614, within top 5% shallow band >= 94,634)
        cc._verify_compaction_cleared_threshold = True
        cc.update_from_response({"prompt_tokens": 96_000})
        assert cc._ineffective_compression_count == 0

        # Compaction #2 lands shallow again at 96,500 -> strike 1
        cc._verify_compaction_cleared_threshold = True
        cc.update_from_response({"prompt_tokens": 96_500})
        assert cc._ineffective_compression_count == 1

        # Compaction #3 lands shallow again at 97,000 -> strike 2 trips anti-thrash breaker
        cc._verify_compaction_cleared_threshold = True
        cc.update_from_response({"prompt_tokens": 97_000})
        assert cc._ineffective_compression_count == 2
        assert cc._tripped() is True
        should_now, reason = cc.should_compress_info(130_000)
        assert should_now is False
        assert reason == "ineffective"

    def test_clamped_turn_cannot_bypass_wrapup_budget_via_progress_or_execute_code(self, agent):
        """Regression (2026-12-25 RCA): once _compaction_rotation_clamped is True (e.g. 3/3
        with productive=False clamping iteration_budget.max_total to used+4), a later distinct
        tool call flipping is_making_productive_progress() back to True — or an execute_code
        call — must NOT extend or refund iteration_budget past the +4 wrap-up clamp while
        compression remains disabled."""
        agent.max_iterations = 40

        def _distinct_tool_response(idx: int, name: str = "web_search"):
            args = {"code": f"print({idx})"} if name == "execute_code" else {"query": f"distinct_post_clamp_{idx}"}
            msg = SimpleNamespace(
                content=f"step {idx}",
                reasoning_content=None,
                reasoning=None,
                tool_calls=[
                    SimpleNamespace(
                        id=f"call_clamp_{idx}",
                        type="function",
                        function=SimpleNamespace(name=name, arguments=json.dumps(args)),
                    )
                ],
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=msg, finish_reason="tool_calls")],
                model="test/model",
                usage=None,
            )

        # First 3 identical tool calls trigger productive=False rotation clamp (3/3 -> used+4 = 7).
        # Next 15 distinct tool calls (plus 5 execute_code calls) flip is_making_productive_progress()
        # back to True so _effective_turn_rotation_cap returns 9 > 3.
        responses = (
            [_tool_response(i) for i in range(3)]
            + [_distinct_tool_response(i, "web_search") for i in range(15)]
            + [_distinct_tool_response(i, "execute_code") for i in range(5)]
            + [_stop_response()]
        )
        agent.client.chat.completions.create.side_effect = responses
        rotated_sids = []

        def _fake_rotating_compress(messages, system_message, **_kwargs):
            new_sid = f"clamp_bypass_seg_{len(rotated_sids) + 1}"
            agent.session_id = new_sid
            rotated_sids.append(new_sid)
            return messages, "compressed prompt"

        with (
            patch.object(agent, "_compress_context", side_effect=_fake_rotating_compress),
            patch.object(agent, "_persist_session"),
            patch.object(agent, "_save_trajectory"),
            patch.object(agent, "_cleanup_task_resources"),
            patch(
                "tools.calls.handle_function_call",
                lambda name, args, task_id=None, **kwargs: json.dumps({"ok": True, "a": args}),
            ),
        ):
            agent.run_conversation("stalled then distinct tool calls after rotation clamp")

        assert len(rotated_sids) == agent.max_compression_attempts
        assert agent._compaction_rotation_clamped is True
        # 3 calls to reach clamp + at most 4 wrap-up calls = 7 total calls (never 20+)
        assert agent.iteration_budget.used <= agent.max_compression_attempts + 4
        assert agent.iteration_budget.max_total <= agent.max_compression_attempts + 4


class TestClampedWrapupOverflowWarningSuppression:
    """CF-125: Suppress false 'The model may stop responding' panic during intentional
    rotation-clamped +4 wrap-up when tokens are safely below 80% of context_length,
    while staying fail-closed on unclamped turns, non-attempts_exhausted reasons,
    unknown context_length, or genuine >=80% provider-window pressure."""

    @staticmethod
    def _make_agent(context_length: int, clamped: bool):
        agent = AIAgent.__new__(AIAgent)
        agent._compaction_rotation_clamped = clamped
        agent._last_ctx_overflow_warn = None
        agent.suppress_status_output = False
        agent.platform = "google_chat"
        agent.context_compressor = SimpleNamespace(context_length=context_length)
        emitted = []
        agent._emit_warning = lambda msg: emitted.append(msg)
        agent._touch_activity = lambda *_a, **_kw: None
        return agent, emitted

    def test_clamped_attempts_exhausted_below_80pct_suppressed(self):
        # Exact 2026-12-28 fleet-control incident numbers: 100,855 / 1,048,576 (9.6%)
        agent, emitted = self._make_agent(context_length=1_048_576, clamped=True)
        agent._warn_context_overflow_blocked("attempts_exhausted:3", 100_855, 99_614)
        assert emitted == []
        assert agent._last_ctx_overflow_warn is None

    def test_unclamped_attempts_exhausted_still_warns(self):
        agent, emitted = self._make_agent(context_length=1_048_576, clamped=False)
        agent._warn_context_overflow_blocked("attempts_exhausted:3", 100_855, 99_614)
        assert len(emitted) == 1
        assert "attempts_exhausted:3" in str(emitted[0])

    def test_clamped_attempts_exhausted_at_or_above_80pct_still_warns(self):
        agent, emitted = self._make_agent(context_length=1_048_576, clamped=True)
        agent._warn_context_overflow_blocked("attempts_exhausted:3", 840_000, 99_614)
        assert len(emitted) == 1
        assert "attempts_exhausted:3" in str(emitted[0])

    def test_clamped_non_attempts_reason_still_warns(self):
        agent, emitted = self._make_agent(context_length=1_048_576, clamped=True)
        agent._warn_context_overflow_blocked("cooldown:42s", 100_855, 99_614)
        assert len(emitted) == 1
        assert "cooldown:42s" in str(emitted[0])

    def test_clamped_unknown_context_length_fails_closed_and_warns(self):
        agent, emitted = self._make_agent(context_length=0, clamped=True)
        agent._warn_context_overflow_blocked("attempts_exhausted:3", 100_855, 99_614)
        assert len(emitted) == 1
        assert "attempts_exhausted:3" in str(emitted[0])




