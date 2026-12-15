"""A plugin ``pre_tool_call`` escalation that nobody can answer (single-query, cron, unattended
platform) is blocked with wording that sends the agent to the user: no other route, and no
``approvals.<ctx>_mode: approve`` switch it could flip itself (#132507)."""

import pytest

from approval import context as approval_context
from approval import gate as approval
from approval.gate import request_tool_approval

_CONTEXTS = {
    "single_query": ({"HERMES_SINGLE_QUERY_SESSION": "1", "HERMES_INTERACTIVE": "1"}, "single-query"),
    "cron": ({"HERMES_CRON_SESSION": "1"}, "cron"),
    "unattended": ({"HERMES_SESSION_PLATFORM": "webhook", "HERMES_EXEC_ASK": "1"}, "unattended platform"),
}


@pytest.mark.parametrize("ctx", sorted(_CONTEXTS))
def test_unattended_plugin_escalation_points_at_the_user(monkeypatch, ctx):
    for var in ("HERMES_SINGLE_QUERY_SESSION", "HERMES_INTERACTIVE", "HERMES_CRON_SESSION", "HERMES_GATEWAY_SESSION",
                "HERMES_SESSION_PLATFORM", "HERMES_EXEC_ASK", "HERMES_YOLO_MODE"):
        monkeypatch.delenv(var, raising=False)
    env, clause = _CONTEXTS[ctx]
    for var, value in env.items():
        monkeypatch.setenv(var, value)
    monkeypatch.setenv("HERMES_SESSION_KEY", f"plugin-escalation-{ctx}")
    monkeypatch.setattr(approval, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    monkeypatch.setattr(approval, "_human_decision", lambda *a, **k: pytest.fail("nobody can answer this prompt"))
    for getter in ("_get_single_query_approval_mode", "_get_cron_approval_mode", "_get_unattended_approval_mode"):
        monkeypatch.setattr(approval_context, getter, lambda: "deny")

    res = request_tool_approval("email_send", "send the weekly report", rule_key="bulk-email")

    message = res["message"]
    assert res["approved"] is False
    assert "'bulk-email'" in message and clause in message.lower()
    assert "ask the user" in message
    assert "alternative" not in message.lower() and "approvals." not in message and "config.yaml" not in message


def test_force_prompt_in_process_notification_surfaces_unattended_reason(monkeypatch):
    """When force_prompt=True blocks inside an unattended turn_origin (e.g. a background
    process notification), the block message must name the real cause rather than claiming
    no interactive user or gateway exists, while staying strictly fail-closed."""
    for var in ("HERMES_SINGLE_QUERY_SESSION", "HERMES_CRON_SESSION",
                "HERMES_SESSION_PLATFORM", "HERMES_EXEC_ASK", "HERMES_YOLO_MODE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_SESSION_KEY", "plugin-force-prompt-proc-notif")
    monkeypatch.setattr(approval, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    monkeypatch.setattr(approval, "_human_decision", lambda *a, **k: pytest.fail("must not prompt unattended"))
    monkeypatch.setattr(approval_context, "_get_unattended_approval_mode", lambda: "deny")
    monkeypatch.setattr(approval_context, "bound_turn_origin", lambda: "process_notification")

    res = request_tool_approval(
        "terminal",
        "Protected branch merge requires interactive confirmation",
        rule_key="github_pr_merge:test#1",
        force_prompt=True,
        one_shot=True,
    )

    assert res["approved"] is False
    assert res["pattern_key"] == "plugin_rule:github_pr_merge:test#1"
    assert "'github_pr_merge:test#1'" in res["message"]
    assert "background process notification" in res["message"]
    assert "no interactive user or gateway" not in res["message"]


def test_force_prompt_in_process_notification_still_blocks_even_if_unattended_mode_approve(monkeypatch):
    """Fail-closed polarity check: force_prompt=True must STILL block even when unattended_mode=approve."""
    for var in ("HERMES_SINGLE_QUERY_SESSION", "HERMES_INTERACTIVE", "HERMES_CRON_SESSION",
                "HERMES_GATEWAY_SESSION", "HERMES_SESSION_PLATFORM", "HERMES_EXEC_ASK",
                "HERMES_YOLO_MODE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HERMES_SESSION_KEY", "plugin-force-prompt-proc-notif-approve")
    monkeypatch.setattr(approval, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "off")
    monkeypatch.setattr(approval_context, "_get_unattended_approval_mode", lambda: "approve")
    monkeypatch.setattr(approval_context, "bound_turn_origin", lambda: "process_notification")

    res = request_tool_approval(
        "terminal",
        "Protected branch merge requires interactive confirmation",
        rule_key="github_pr_merge:test#2",
        force_prompt=True,
        one_shot=True,
    )

    assert res["approved"] is False
    assert "BLOCKED:" in res["message"]
