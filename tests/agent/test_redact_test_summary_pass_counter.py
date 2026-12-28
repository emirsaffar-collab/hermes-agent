"""Polarity tests for test-summary PASS=<digits> counter exemption in agent.redact."""
import pytest

from agent.redact import redact_code_output, redact_sensitive_text


def test_test_summary_pass_counter_preserved() -> None:
    lines = [
        "destructive-guard-tests: PASS=347 FAIL=0",
        "PASS=33 FAIL=0",
        "PASS=33 FAIL=0 SKIP=2",
        "FAIL=0 PASS=33",
        "suite summary: PASS=120 ERROR=0 WARN=1 TOTAL=121",
    ]
    for line in lines:
        assert redact_sensitive_text(line) == line


def test_test_summary_col0_preserved_in_code_output_and_still_masks_trailing_secret() -> None:
    assert redact_code_output("PASS=347 FAIL=0\n", force=True) == "PASS=347 FAIL=0\n"
    mixed = "PASS=347 FAIL=0 DB_PASS=hunter2secret\n"
    out = redact_code_output(mixed, force=True)
    assert "PASS=347 FAIL=0" in out
    assert "hunter2secret" not in out


@pytest.mark.parametrize(
    "line,leaked_value",
    [
        ("PASS=1234", "1234"),
        ("PASS=347\nFAIL=0", "347"),
        ('PASS="347" FAIL=0', "347"),
        ("PASS='347' FAIL=0", "347"),
        ("export PASS=347 FAIL=0", "347"),
        ("DB_PASS=347 FAIL=0", "347"),
        ("PASSWORD=347 FAIL=0", "347"),
        ("PASS=s3cr3t FAIL=0", "s3cr3t"),
        ("PASS=347a FAIL=0", "347a"),
        ("PASS=347 FAIL=0 DB_PASS=hunter2secret", "hunter2secret"),
    ],
)
def test_hostile_and_real_pass_secrets_still_redacted(line: str, leaked_value: str) -> None:
    out = redact_sensitive_text(line)
    assert leaked_value not in out, f"expected {leaked_value!r} redacted in {out!r}"
