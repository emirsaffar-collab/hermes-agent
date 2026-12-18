"""``HERMES_GIL_SWITCH_INTERVAL_S``: opt-in, clamped, logged, applied after logging and before MCP discovery."""

from __future__ import annotations

import inspect
import logging
import sys

import pytest

from hermes_cli import gil_switch
from hermes_cli.mcp_startup import _DISCOVERY_SWITCH_INTERVAL_S, _discovery_gil_budget

LOGGER = "hermes_cli.gil_switch"


# CPython keeps the interval as whole microseconds, so a set/get round trip can lose 1 us.
def _near(expected):
    return pytest.approx(expected, abs=2e-6)


@pytest.fixture(autouse=True)
def _restore_interval(monkeypatch):
    monkeypatch.delenv(gil_switch.ENV_VAR, raising=False)
    previous = sys.getswitchinterval()
    yield
    sys.setswitchinterval(previous)


def test_unset_changes_nothing_and_logs_nothing(caplog):
    sys.setswitchinterval(0.005)
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        assert gil_switch.apply_global_switch_interval() is None
    assert sys.getswitchinterval() == _near(0.005)
    assert caplog.records == []


@pytest.mark.parametrize("raw", ["abc", "5ms", "nan", "inf", "-inf", "-1", "0", "0.0"])
def test_invalid_values_are_ignored_with_a_warning(monkeypatch, caplog, raw):
    monkeypatch.setenv(gil_switch.ENV_VAR, raw)
    sys.setswitchinterval(0.005)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        assert gil_switch.apply_global_switch_interval() is None
    assert sys.getswitchinterval() == _near(0.005)
    assert [r.levelno for r in caplog.records] == [logging.WARNING]


@pytest.mark.parametrize("raw", ["", "   "])
def test_blank_is_treated_as_unset(monkeypatch, caplog, raw):
    monkeypatch.setenv(gil_switch.ENV_VAR, raw)
    sys.setswitchinterval(0.005)
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        assert gil_switch.apply_global_switch_interval() is None
    assert sys.getswitchinterval() == _near(0.005)
    assert caplog.records == []


@pytest.mark.parametrize("raw, expected", [("0.0005", 0.0005), ("0.001", 0.001), ("0.005", 0.005)])
def test_in_range_values_are_applied_and_logged(monkeypatch, caplog, raw, expected):
    monkeypatch.setenv(gil_switch.ENV_VAR, raw)
    sys.setswitchinterval(0.004)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        assert gil_switch.apply_global_switch_interval() == _near(expected)
    assert sys.getswitchinterval() == _near(expected)
    assert [r.levelno for r in caplog.records] == [logging.INFO]


@pytest.mark.parametrize("raw, expected", [
    ("0.00001", gil_switch.MIN_INTERVAL_S),  # too small would thrash: clamped up
    ("0.5", gil_switch.MAX_INTERVAL_S),      # a seconds-vs-milliseconds typo: clamped down, never loosened past 5 ms
    ("1", gil_switch.MAX_INTERVAL_S),
])
def test_out_of_range_values_are_clamped_with_a_warning(monkeypatch, caplog, raw, expected):
    monkeypatch.setenv(gil_switch.ENV_VAR, raw)
    sys.setswitchinterval(0.004)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        assert gil_switch.apply_global_switch_interval() == _near(expected)
    assert sys.getswitchinterval() == _near(expected)
    assert [r.levelno for r in caplog.records] == [logging.WARNING, logging.INFO]


def test_apply_is_idempotent(monkeypatch):
    monkeypatch.setenv(gil_switch.ENV_VAR, "0.0005")
    assert gil_switch.apply_global_switch_interval() == gil_switch.apply_global_switch_interval()
    assert sys.getswitchinterval() == _near(0.0005)


def test_discovery_budget_lowers_the_default_then_restores_it():
    sys.setswitchinterval(0.005)
    with _discovery_gil_budget():
        assert sys.getswitchinterval() == _near(_DISCOVERY_SWITCH_INTERVAL_S)
    assert sys.getswitchinterval() == _near(0.005)


def test_discovery_budget_restores_a_custom_mid_range_interval():
    sys.setswitchinterval(0.001)
    with _discovery_gil_budget():
        assert sys.getswitchinterval() == _near(_DISCOVERY_SWITCH_INTERVAL_S)
    assert sys.getswitchinterval() == _near(0.001)


def test_discovery_budget_never_loosens_a_tighter_global_setting():
    sys.setswitchinterval(gil_switch.MIN_INTERVAL_S)
    with _discovery_gil_budget():
        assert sys.getswitchinterval() == _near(gil_switch.MIN_INTERVAL_S)
    assert sys.getswitchinterval() == _near(gil_switch.MIN_INTERVAL_S)


def test_gateway_applies_it_after_logging_and_before_threads_start():
    """The receipt must reach gateway.log, and MCP discovery (initialize_gateway_runtime) must not capture 5 ms first."""
    from gateway import run_bootstrap

    source = inspect.getsource(run_bootstrap._start_gateway_runtime)
    logging_at = source.index("_start_gateway_configure_logging(verbosity)")
    applied_at = source.index("apply_global_switch_interval()")
    plugins_at = source.index("recover_plugins_for_start(")
    runtime_at = source.index("initialize_gateway_runtime(runner)")
    assert logging_at < applied_at < plugins_at < runtime_at
    assert source.count("apply_global_switch_interval()") == 1
