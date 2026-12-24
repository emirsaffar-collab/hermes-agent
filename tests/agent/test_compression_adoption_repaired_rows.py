"""Regression tests for false-positive durable-snapshot adoption after in-memory repair.

Production RCA (2026-12-22): ``repair_message_sequence`` merges consecutive turns and drops
orphaned tool rows in memory without deleting rows from append-only ``state.db``.
``_adopt_grown_durable_parent()`` previously compared only ``len(durable_parent) > len(messages)``,
causing 245 false-positive adoptions/day that overwrote repaired transcripts with raw DB rows and
caused 83.7% (200/239) of all ``prepared_compaction`` splice misses (``message N changed shape`` /
``running pass does not fit`` / ``superseded``).
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from unittest.mock import patch

from agent import prepared_compaction as pc
from agent.conversation_compression_archive import durable_parent_has_uncovered_rows
from persistence.conversation.messages import ConversationRequest
from session_rules.turns import repair_message_sequence
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import storage_handle


def _build_agent(db, session_id: str):
    from run_agent import AIAgent

    Path(os.environ["HERMES_HOME"], "config.yaml").write_text(
        "compression:\n  prepare_ahead: true\n", encoding="utf-8"
    )
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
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
    agent._compression_feasibility_checked = True
    agent.compression_in_place = False
    cc = agent.context_compressor
    cc.context_length, cc.threshold_tokens, cc.tail_token_budget = 40960, 20000, 1200
    cc.protect_first_n, cc.protect_last_n = 1, 4
    cc.last_prompt_tokens = 19500
    return agent


def test_repaired_transcript_skips_false_adoption_and_preserves_prepared_splice(tmp_path: Path) -> None:
    """Negative polarity (no concurrent writer): DB has extra raw rows that were merged/retired by
    ``repair_message_sequence`` in memory. ``_adopt_grown_durable_parent`` must NOT adopt raw rows,
    and ``prepared_compaction`` must splice-hit without paying for a second inline summary call."""
    db = storage_handle(tmp_path)
    sid = "REPAIRED_NO_FALSE_ADOPT"
    seed_session(db, sid, "desktop")

    # Seed raw append-only rows that contain BOTH an orphaned tool row AND consecutive assistant
    # rows — the exact production shape from subagent/desktop transcripts.
    raw_seed = [
        {"role": "user", "content": "Initial task " + "x" * 600},
        {"role": "assistant", "content": "Part A " + "a" * 600},
        {"role": "assistant", "content": "Part B " + "b" * 600},
        {"role": "tool", "tool_call_id": "orphan_call_1", "content": "stale orphan tool output"},
    ]
    for i in range(14):
        raw_seed.append({"role": "user", "content": f"User turn {i} " + "u" * 700})
        raw_seed.append({"role": "assistant", "content": f"Assistant turn {i} " + "r" * 700})
    seed_messages(db, sid, *raw_seed)

    durable = conversation(db, sid, ConversationRequest(include_row_ids=True))
    in_mem = copy.deepcopy(durable)
    repairs = repair_message_sequence(None, in_mem)
    assert repairs > 0
    assert len(durable) > len(in_mem)
    assert durable_parent_has_uncovered_rows(durable, in_mem) is False

    agent = _build_agent(db, sid)
    cc = agent.context_compressor
    summary_calls = []

    def summarise(turns, focus_topic=None, **_):
        summary_calls.append(len(turns))
        return cc._with_summary_prefix("CONCISE PREPARED SUMMARY")

    cc._generate_summary = summarise
    events = []
    with patch.object(pc, "_record", side_effect=lambda event, **dims: events.append((event, dims.get("reason")))):
        thread = pc.maybe_prepare(agent, in_mem, origin="tool-batch")
        assert thread is not None
        thread.join(5.0)
        assert cc.prepared_compaction._entry is not None

        compressed, _ = agent._compress_context(in_mem, "sys", approx_tokens=21_000, task_id=sid)

    assert len(summary_calls) == 1, f"expected 1 prepared summary call (zero duplicate inline), got {len(summary_calls)}"
    assert ("used", None) in events, f"expected prepared splice hit, got events={events}"
    assert not any(ev == "discarded" for ev, _ in events)
    assert any("CONCISE PREPARED SUMMARY" in str(m.get("content") or "") for m in compressed)


def test_real_concurrent_writer_still_adopts_even_when_in_memory_has_repairs(tmp_path: Path) -> None:
    """Positive polarity (genuine concurrent writer): even when in-memory messages carry row ids
    and repair markers, a new row appended by another writer has an uncovered _row_id and MUST
    still trigger durable-snapshot adoption end-to-end through _compress_context."""
    db = storage_handle(tmp_path)
    sid = "REPAIRED_WITH_CONCURRENT_WRITER"
    seed_session(db, sid, "desktop")

    seed_messages(
        db,
        sid,
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1 part 1"},
        {"role": "assistant", "content": "a1 part 2"},
    )
    loaded = conversation(db, sid, ConversationRequest(include_row_ids=True))
    in_mem = copy.deepcopy(loaded)
    assert repair_message_sequence(None, in_mem) > 0
    assert durable_parent_has_uncovered_rows(loaded, in_mem) is False

    # Concurrent writer appends a genuine new turn.
    seed_messages(
        db,
        sid,
        {"role": "user", "content": "CONCURRENT WRITER TURN"},
        {"role": "assistant", "content": "CONCURRENT WRITER REPLY"},
    )
    durable_after = conversation(db, sid, ConversationRequest(include_row_ids=True))
    assert durable_parent_has_uncovered_rows(durable_after, in_mem) is True

    agent = _build_agent(db, sid)
    seen_texts: list[str] = []

    def _capture_compress(msgs, *_a, **_kw):
        seen_texts.extend(str(m.get("content") or "") for m in msgs)
        return [
            {"role": "user", "content": "[CONTEXT COMPACTION] summary"},
            {"role": "user", "content": "tail"},
        ]

    agent.context_compressor.compress = _capture_compress
    agent._compress_context(in_mem, "sys", approx_tokens=21_000, task_id=sid)
    assert any("CONCURRENT WRITER TURN" in t for t in seen_texts), (
        f"expected adopted concurrent writer turn in compress() input, got {seen_texts}"
    )
