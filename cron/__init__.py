"""Cron job scheduling system for Hermes Agent."""

from cron.jobs import (
    create_job,
    get_job,
    list_jobs,
    mark_job_run,
    parse_schedule,
    remove_job,
    update_job,
)

# Everything a run does after its body (status + next run, execution ledger, incidents, failure
# copy, response/media repair, the worker's delivery queue) runs minutes after the job started. A
# process spanning an in-place `hermes update` would resolve a first-time import there against the
# NEW file on disk while its cached siblings are OLD (`cannot import name ...`), after the output
# was written and before it was recorded or delivered. Load that tail with the package so it stays
# on the generation this process booted on (tests/cron/test_completion_tail_imports.py).
from cron import (
    delivery_outcome, delivery_queue, incidents, lifecycle_guard, notepad, occurrences, quota_hold,
    scheduler_authority, scheduler_failure_copy, scheduler_worker_failure, unreachable_retry,
)
from gateway import media_policy, media_repair, response_filters
from gateway.outbound import send  # explicit `deliver: <platform>:<chat>` targets resolve and send here
from hermes_cli import sqlite_util

__all__ = [  # noqa: F822
    "create_job",
    "get_job",
    "list_jobs",
    "mark_job_run",
    "parse_schedule",
    "remove_job",
    "tick",
    "update_job",
]


def __getattr__(name: str):
    if name == "tick":
        from cron.scheduler import tick

        return tick
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
