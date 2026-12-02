"""Wave A token, cache, Vertex-region, and prompt overhaul regression tests."""

from __future__ import annotations

from types import SimpleNamespace

from agent import prompt_builder, skill_commands, system_prompt, vertex_adapter
from agent.context_compressor import ContextCompressor
from tools import tool_result_storage


# ---------------------------------------------------------------------------
# A1b: Non-EU regional Vertex routing disabled
# ---------------------------------------------------------------------------


def test_vertex_non_eu_regional_endpoints_disabled(monkeypatch):
    monkeypatch.delenv("HERMES_VERTEX_ALLOW_NON_EU_REGIONAL", raising=False)
    assert "asia-southeast1" in vertex_adapter._DISABLED_NON_EU_REGIONAL_REGIONS
    assert "us-central1" in vertex_adapter._DISABLED_NON_EU_REGIONAL_REGIONS
    assert vertex_adapter._resolve_region("asia-southeast1") == "global"
    assert vertex_adapter._resolve_region("us-central1") == "global"
    assert vertex_adapter._resolve_region("eu") == "eu"


def test_vertex_regional_fallback_chain_contains_no_asia_or_us(monkeypatch):
    monkeypatch.delenv("HERMES_VERTEX_ALLOW_NON_EU_REGIONAL", raising=False)
    policy = vertex_adapter._resolve_multi_region_policy()
    assert "asia-southeast1" not in str(policy)
    assert "us-central1" not in str(policy)
    assert "asia-southeast1" not in vertex_adapter.REGIONAL_VERTEX_REGIONS or "asia-southeast1" in vertex_adapter._DISABLED_NON_EU_REGIONAL_REGIONS
    assert "us-central1" not in vertex_adapter.REGIONAL_VERTEX_REGIONS or "us-central1" in vertex_adapter._DISABLED_NON_EU_REGIONAL_REGIONS


def test_vertex_non_eu_env_override_rejected_unless_explicitly_opted_in(monkeypatch):
    monkeypatch.setenv("VERTEX_REGION", "asia-southeast1")
    monkeypatch.delenv("HERMES_VERTEX_ALLOW_NON_EU_REGIONAL", raising=False)
    assert vertex_adapter._resolve_region(None) == "global"
    monkeypatch.setenv("VERTEX_REGION", "us-central1")
    assert vertex_adapter._resolve_region(None) == "global"


# ---------------------------------------------------------------------------
# A1a: Short-core inline skill injection & post-compaction restate cap
# ---------------------------------------------------------------------------


def test_compact_inline_skill_body_preserves_head_headings_and_pointer(tmp_path):
    body = (
        "# My Skill\n\n"
        + ("Core rule line.\n" * 60)
        + "\n## Deep Section One\n"
        + ("Verbose example text.\n" * 200)
        + "\n## Deep Section Two\n"
        + ("More verbose text.\n" * 200)
    )
    out = skill_commands._compact_inline_skill_body(
        body, 1000, skill_name="my-skill", skill_dir=tmp_path
    )
    assert len(out) < len(body)
    assert "# My Skill" in out
    assert "## Deep Section One" in out
    assert "## Deep Section Two" in out
    assert 'skill_view(name="my-skill")' in out
    assert str(tmp_path / "SKILL.md") in out


def test_compact_inline_skill_body_noop_when_disabled_or_under_cap(tmp_path):
    body = "# Small Skill\nHello world."
    assert skill_commands._compact_inline_skill_body(
        body, 0, skill_name="small", skill_dir=tmp_path
    ) == body
    assert skill_commands._compact_inline_skill_body(
        body, 5000, skill_name="small", skill_dir=tmp_path
    ) == body


def test_post_compaction_restate_caps_massive_inflight_prompt(monkeypatch):
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly",
        lambda: {"compression": {"inflight_replay_max_chars": 1200}},
    )
    comp = ContextCompressor(model="google/gemini-4-neon", quiet_mode=True)
    comp._session_id = "test_sess_123"
    huge_user = (
        "HEADER_KEEP_ME: Start of cron brief.\n"
        + ("filler line for testing inflation\n" * 600)
        + "\nTAIL_KEEP_ME: Final urgent instruction."
    )
    from agent.context_compressor import LEGACY_SUMMARY_PREFIX, _SUMMARY_END_MARKER
    inflight = {"role": "user", "content": huge_user}
    compressed = [
        {"role": "user", "content": f"{LEGACY_SUMMARY_PREFIX}\nSummary body.\n{_SUMMARY_END_MARKER}"},
    ]
    result = comp._reappend_inflight_user_task(compressed, inflight)
    replayed = result[-1]["content"]
    assert len(replayed) < 2000
    assert "HEADER_KEEP_ME" in replayed
    assert "TAIL_KEEP_ME" in replayed
    assert "elided after compaction" in replayed
    assert "session_search(query='<keywords>', session_id='test_sess_123')" in replayed


# ---------------------------------------------------------------------------
# A2: Ingress head+tail capping on tool results (no retroactive masking)
# ---------------------------------------------------------------------------


def test_tool_result_preview_uses_head_and_tail_for_all_tools():
    head_marker = "START_OF_FILE_MARKER_001"
    mid_error = "AssertionError: expected 200 got 500 in checkout.py:42"
    tail_marker = "END_OF_FILE_MARKER_999"
    big = (
        f"{head_marker}\n"
        + ("normal line of output\n" * 600)
        + f"\n{mid_error}\n"
        + ("more normal lines\n" * 600)
        + f"\n{tail_marker}\n"
    )
    preview, truncated = tool_result_storage.generate_preview(big, max_chars=2500)
    assert truncated is True
    assert len(preview) <= 2800
    assert head_marker in preview
    assert tail_marker in preview
    assert "AssertionError" in preview
    assert "[middle error anchors]" in preview or "elided" in preview

    # Non-error large text output also preserves BOTH head and tail with elision marker
    plain_big = (
        f"{head_marker}\n"
        + ("normal line of output\n" * 1200)
        + f"\n{tail_marker}\n"
    )
    plain_preview, plain_trunc = tool_result_storage.generate_preview(plain_big, max_chars=2500)
    assert plain_trunc is True
    assert head_marker in plain_preview
    assert tail_marker in plain_preview
    assert "elided" in plain_preview


# ---------------------------------------------------------------------------
# A3: Wildcard compact skill index + cron USER PROFILE suppression
# ---------------------------------------------------------------------------


def test_build_skills_system_prompt_wildcard_compacts_all_categories(tmp_path):
    skills_dir = tmp_path / "skills"
    for i in range(6):
        (skills_dir / "cat-a" / f"alpha-skill-{i}").mkdir(parents=True)
        (skills_dir / "cat-a" / f"alpha-skill-{i}" / "SKILL.md").write_text(
            f"---\nname: alpha-skill-{i}\ndescription: A very long description that would inflate the system prompt #{i}.\n---\n# Alpha {i}\n",
            encoding="utf-8",
        )
    (skills_dir / "standalone-skill").mkdir(parents=True)
    (skills_dir / "standalone-skill" / "SKILL.md").write_text(
        "---\nname: standalone-skill\ndescription: Another long description.\n---\n# Standalone\n",
        encoding="utf-8",
    )

    full = prompt_builder.build_skills_system_prompt(
        compact_categories=frozenset(), skills_dir_override=skills_dir
    )
    compact = prompt_builder.build_skills_system_prompt(
        compact_categories=frozenset({"*"}), skills_dir_override=skills_dir
    )

    assert "alpha-skill-0" in compact
    assert "standalone-skill" in compact
    assert "A very long description" in full
    assert "A very long description" not in compact
    assert len(compact) < len(full)


def test_cron_user_profile_suppressed_when_disabled(monkeypatch):
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly",
        lambda: {"memory": {"cron_user_profile_enabled": False}},
    )

    class FakeStore:
        def format_for_system_prompt(self, kind: str) -> str:
            return f"BLOCK:{kind}"

    cron_agent = SimpleNamespace(
        _memory_store=FakeStore(),
        _memory_enabled=True,
        _user_profile_enabled=True,
        _memory_manager=None,
        platform="cron",
        valid_tool_names=set(),
    )
    desktop_agent = SimpleNamespace(
        _memory_store=FakeStore(),
        _memory_enabled=True,
        _user_profile_enabled=True,
        _memory_manager=None,
        platform="desktop",
        valid_tool_names=set(),
    )
    assert system_prompt._memory_parts(cron_agent) == ["BLOCK:memory"]
    assert system_prompt._memory_parts(desktop_agent) == ["BLOCK:memory", "BLOCK:user"]
