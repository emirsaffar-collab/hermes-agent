"""Per-agent iteration budget — thread-safe consume/refund counter.

Each ``AIAgent`` (parent or subagent) holds its own :class:`IterationBudget`: the parent's
cap is ``agent.max_turns``, each subagent's ``delegation.max_iterations`` (both unlimited by default,
parsed by ``hermes_cli.config.resolve_turn_limit``), so total iterations across parent + subagents can
exceed the parent's cap.
"""

from __future__ import annotations

import math
import threading


def normalize_budget_warning_ratio(value) -> float | None:
    """A finite ratio strictly between zero and one, or None (feature off)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        ratio = float(value)
    except (TypeError, ValueError):
        return None
    return ratio if math.isfinite(ratio) and 0 < ratio < 1 else None


class IterationBudget:
    """Thread-safe iteration counter; ``execute_code`` (programmatic tool calling)
    iterations are refunded via :meth:`refund` so they don't eat into the budget."""

    _extensions_granted: int = 0
    _refunds_used: int = 0

    def __init__(self, max_total: int):
        self.max_total = max_total
        self.initial_max_total = max_total
        self._initial_max_total = max_total
        self._used = 0
        self._extensions_granted = 0
        self._refunds_used = 0
        self._lock = threading.Lock()

    def consume(self) -> bool:
        """Try to consume one iteration.  Returns True if allowed."""
        with self._lock:
            if self._used >= self.max_total:
                return False
            self._used += 1
            return True

    def refund(self, *, capped: bool = False, max_refunds: int = 20) -> bool:
        """Give back one iteration (e.g. for execute_code turns or cancelled requests).

        When ``capped=True`` (used for ``execute_code`` tool rounds), refunds are bounded
        by ``max_refunds`` per turn so a loop of ``execute_code`` calls cannot run forever.
        """
        with self._lock:
            if self._used <= 0:
                return False
            if capped:
                refunds_used = getattr(self, "_refunds_used", 0)
                if refunds_used >= max_refunds:
                    return False
                self._refunds_used = refunds_used + 1
            self._used -= 1
            return True

    def extend_on_progress(
        self,
        amount: int = 1,
        *,
        min_initial_max: int = 20,
        low_watermark: int = 5,
        max_multiplier: int = 2,
    ) -> bool:
        """Extend ``max_total`` by ``amount`` when a real session (``initial_max_total >= min_initial_max``)
        is making verified progress and within ``low_watermark`` iterations of exhaustion."""
        initial_max = getattr(self, "initial_max_total", None)
        if initial_max is None:
            initial_max = getattr(self, "_initial_max_total", self.max_total)
            self.initial_max_total = initial_max
        if amount <= 0 or initial_max < min_initial_max:
            return False
        with self._lock:
            if self.max_total - self._used > low_watermark:
                return False
            ceiling = initial_max * max_multiplier
            if self.max_total + amount > ceiling:
                return False
            self.max_total += amount
            self._extensions_granted = getattr(self, "_extensions_granted", 0) + amount
            return True

    @property
    def used(self) -> int:
        with self._lock:
            return self._used

    @property
    def remaining(self) -> int:
        with self._lock:
            return max(0, self.max_total - self._used)


def take_back_iteration(agent, iteration_start: tuple[int, bool], budget_charged: bool) -> int:
    """Undo what ``begin_iteration`` took for an iteration whose call is made again: set back and return the call count
    from before it (*iteration_start*), and give back its budget charge, or the grace call it spent. A budget refund
    for a grace call gives nothing back, so a re-made last allowed call ends in the iteration-limit wrap-up."""
    calls, was_grace = iteration_start
    agent._api_call_count = calls
    if budget_charged:
        agent.iteration_budget.refund()
    elif was_grace:
        agent._budget_grace_call = True
    return calls


def allows_another_model_call(agent, api_call_count: int) -> bool:
    """The agent loop's test for making one more model call: under ``max_iterations`` with
    iteration budget left, or the one grace call after the budget ran out."""
    budget = agent.iteration_budget
    effective_calls = min(api_call_count, getattr(budget, "used", api_call_count))
    effective_cap = max(agent.max_iterations, getattr(budget, "max_total", 0) or 0)
    return (effective_calls < effective_cap and budget.remaining > 0) or bool(
        agent._budget_grace_call)


__all__ = ["IterationBudget", "allows_another_model_call", "take_back_iteration"]
