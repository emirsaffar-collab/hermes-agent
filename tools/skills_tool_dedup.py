"""skill_view repeat-view dedup registry: per-task cache of skill bodies and resolved linked files.
A repeat with identical content and metadata (except echoed linked-file arguments) returns a short
stub — the earlier tool result already carries the content verbatim. Content digests need no file
timestamps, so a same-size rewrite in one coarse mtime tick (or on a host whose clock disagrees with
the filesystem's) is never mistaken for "unchanged". Cleared via ``reset_skill_view_dedup()`` on
context compression AND on a committed proactive tool-result prune, because both replace the
original content with a one-line marker. Each entry also keeps the tool call that served it, so a
view the model received as anything but that whole result (a spill preview, a guardrail reference
stub) is released by that call (``release_replaced_skill_view``); a notice appended after the whole
result keeps it.
"""

import hashlib
import json
import threading
from pathlib import Path
from typing import NamedTuple

from tools.skills_tool_plugin import _LinkedFileResult


class _View(NamedTuple):
    comparison: str
    call_id: str
    length: int
    delivered: str
    requested: tuple[str, str]
    link: Path | None


_existing_skill_tracker = globals().get("_skill_view_tracker")
_skill_view_tracker: dict[str, dict[tuple, _View]] = (
    _existing_skill_tracker if isinstance(_existing_skill_tracker, dict) else {}
)
_existing_skill_epoch_history = globals().get("_skill_view_epoch_history")
_skill_view_epoch_history: dict[str, dict[tuple, tuple[str, int, str]]] = (
    _existing_skill_epoch_history if isinstance(_existing_skill_epoch_history, dict) else {}
)
_skill_view_tracker_lock = globals().get("_skill_view_tracker_lock") or threading.Lock()
_SKILL_VIEW_DEDUP_CAP = 200

_SKILL_VIEW_DEDUP_MESSAGE = (
    "Skill content unchanged since it was loaded earlier in this "
    "conversation — refer to the earlier skill_view result; it is still "
    "current and complete. (Re-issued after context compression, this "
    "returns the full content again.)")


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def dedup_skill_view(task_id, name, file_path, payload: dict, result: str) -> str | None:
    """The "unchanged" stub when this task was already served this revision of the skill
    file; otherwise record ``result``'s digest and return None (serve the full result)."""
    # Never dedup setup-needed views: readiness depends on config/env state that
    # changes without the file changing; the model must see the refreshed status.
    if (not task_id or payload.get("setup_needed")
            or payload.get("readiness_status") == "setup_needed"):
        return None
    from approval.context import _approval_tool_call_id

    resolved = str(payload.get("name") or name)
    key = (resolved, file_path or "")
    link = None
    digest = comparison = _digest(result)
    if isinstance(result, _LinkedFileResult):
        # Name and file echo the request, not the revision. Retain the exact
        # wire digest separately so replacement detection still sees previews.
        key = result.source
        link = result.source[0] / file_path  # lexical path: normalize ./ and // without following the link
        revision = {k: v for k, v in payload.items() if k not in ("name", "file", "file_type")}
        comparison = _digest(json.dumps(revision, ensure_ascii=False))
    with _skill_view_tracker_lock:
        cache = _skill_view_tracker.setdefault(str(task_id), {})
        if isinstance(result, _LinkedFileResult):
            # Once a link changes destinations its former full view is no
            # longer a reliable reference, even if the link later points back.
            for previous, view in list(cache.items()):
                if previous != key and (view.link == link or view.requested == (resolved, file_path)):
                    del cache[previous]
        if (entry := cache.get(key)) and entry.comparison == comparison:
            message = _SKILL_VIEW_DEDUP_MESSAGE
            if entry.requested != (resolved, file_path or ""):
                message += f" Earlier view: {entry.requested[0]} / {entry.requested[1]}"
            stub = json.dumps({
                "success": True, "status": "unchanged", "name": resolved,
                "file": file_path or "SKILL.md", "dedup": True, "content_returned": False,
                "message": message}, ensure_ascii=False)
            if entry.requested == (resolved, file_path or "") or len(stub) < len(result):
                return stub
        cache.pop(key, None)  # re-insert at the end: FIFO eviction keeps the recently served
        cache[key] = _View(comparison, _approval_tool_call_id.get(), len(result), digest, (resolved, file_path or ""), link)
        while len(cache) > _SKILL_VIEW_DEDUP_CAP:  # FIFO eviction
            del cache[next(iter(cache))]
    return None


def release_replaced_skill_view(task_id, tool_call_id, delivered) -> None:
    """Forget the view ``tool_call_id`` recorded unless ``delivered`` starts with that whole result: a
    spill preview or a reference stub in its place leaves the model without the content a later stub
    would point at, while a guardrail notice appended after it does not."""
    if not tool_call_id:
        return
    with _skill_view_tracker_lock:
        cache = _skill_view_tracker.get(str(task_id)) or {}
        key = next((key for key, entry in cache.items() if entry.call_id == tool_call_id), None)
        if key is None:
            return
        entry = cache[key]
        if not isinstance(delivered, str) or _digest(delivered[:entry.length]) != entry.delivered:
            del cache[key]


def release_replaced_skill_views(task_id, batch: list[dict], contents_before: list) -> None:
    """``release_replaced_skill_view`` for each row of a batch whose content the turn budget replaced."""
    for message, before in zip(batch, contents_before):
        if message.get("content") is not before:
            release_replaced_skill_view(task_id, message.get("tool_call_id"), message.get("content"))


def reset_skill_view_dedup(task_id: str | None = None) -> None:
    """Clear the dedup cache (all tasks when task_id is None); called on context compression."""
    with _skill_view_tracker_lock:
        if task_id is None:
            _skill_view_tracker.clear()
        else:
            _skill_view_tracker.pop(str(task_id), None)


def seed_skill_view_dedup_from_messages(task_id: str | None, messages: list | None) -> None:
    """Populate the per-task dedup cache from unpruned ``skill_view`` tool results in *messages*.

    Called after compaction or proactive prune so skills whose full JSON bodies survived in the
    protected tail stay deduplicated, while skills pruned to ``[SKILL_PRUNED: ...]`` markers are
    absent and serve full content on reload.
    """
    if not task_id or not isinstance(messages, list):
        return
    entries: list[tuple[tuple[str, str], str, int]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "tool":
            parsed = parse_unpruned_skill_view_payload(msg.get("content"))
            if parsed is None:
                continue
            payload, json_prefix = parsed
            resolved = str(payload.get("name") or "")
            if not resolved:
                continue
            key = (resolved, str(payload.get("file") or ""))
            digest = hashlib.sha256(json_prefix.encode("utf-8")).hexdigest()
            entries.append((key, digest, len(json_prefix)))
        elif role == "user":
            raw_user = msg.get("content")
            if not isinstance(raw_user, str) or "[IMPORTANT: The " not in raw_user[:64]:
                continue
            try:
                from agent.skill_commands import skills_loaded_by_scaffold
                from agent.skill_utils import normalize_skill_lookup_name
                from tools.skills_tool import skill_view
                for sname in skills_loaded_by_scaffold(raw_user):
                    norm_name = normalize_skill_lookup_name(sname)
                    sv_raw = skill_view(norm_name, task_id=task_id, preprocess=True)
                    parsed_sv = parse_unpruned_skill_view_payload(sv_raw)
                    if parsed_sv is None:
                        continue
                    sv_payload, sv_prefix = parsed_sv
                    sv_body = str(sv_payload.get("content") or "").strip()
                    if not sv_body or sv_body not in raw_user:
                        continue
                    resolved = str(sv_payload.get("name") or norm_name)
                    if resolved:
                        entries.append(
                            ((resolved, ""), hashlib.sha256(sv_prefix.encode("utf-8")).hexdigest(), len(sv_prefix))
                        )
            except Exception:
                continue
    if not entries:
        return
    with _skill_view_tracker_lock:
        cache = _skill_view_tracker.setdefault(str(task_id), {})
        epoch_map = _skill_view_epoch_history.setdefault(str(task_id), {})
        for key, digest, length in entries:
            cache.pop(key, None)
            cache[key] = (digest, "", length)
            while len(cache) > _SKILL_VIEW_DEDUP_CAP:
                del cache[next(iter(cache))]
            prev_ep = epoch_map.get(key)
            if prev_ep is None or prev_ep[0] != digest:
                epoch_map.pop(key, None)
                epoch_map[key] = (digest, 1, "")
                while len(epoch_map) > _SKILL_VIEW_DEDUP_CAP:
                    del epoch_map[next(iter(epoch_map))]


def reset_skill_view_dedup(
    task_id: str | None = None, *, surviving_messages: list | None = None
) -> None:
    """Clear the dedup cache (all tasks when task_id is None); called on context compression.
    When *surviving_messages* is provided, re-seeds unpruned ``skill_view`` results that survived
    in the kept tail so redundant reloads of still-live skills return the unchanged stub."""
    with _skill_view_tracker_lock:
        if task_id is None:
            _skill_view_tracker.clear()
            _skill_view_epoch_history.clear()
        else:
            existing = _skill_view_tracker.get(str(task_id))
            if isinstance(existing, dict):
                existing.clear()
    if task_id is not None and surviving_messages:
        seed_skill_view_dedup_from_messages(task_id, surviving_messages)


def migrate_skill_view_state(old_task_id: str | None, new_task_id: str | None) -> None:
    """Carry skill_view dedup and cross-epoch load history across session rotation.
    Shares the underlying dicts across ``old_tid`` and ``new_tid`` so mid-turn calls
    bound to ``effective_task_id`` and subsequent turns bound to ``new_tid`` stay in sync."""
    if not old_task_id or not new_task_id:
        return
    old_tid = str(old_task_id)
    new_tid = str(new_task_id)
    if old_tid == new_tid:
        return
    with _skill_view_tracker_lock:
        old_cache = _skill_view_tracker.get(old_tid)
        dst_cache = _skill_view_tracker.setdefault(new_tid, {})
        if old_cache and old_cache is not dst_cache:
            for k, v in old_cache.items():
                dst_cache.setdefault(k, v)
            for k, v in list(_skill_view_tracker.items()):
                if v is old_cache:
                    _skill_view_tracker[k] = dst_cache
        else:
            _skill_view_tracker[old_tid] = dst_cache
        old_epochs = _skill_view_epoch_history.get(old_tid)
        dst_epochs = _skill_view_epoch_history.setdefault(new_tid, {})
        if old_epochs and old_epochs is not dst_epochs:
            for k, (digest, loads, compact_json) in old_epochs.items():
                prev = dst_epochs.get(k)
                if prev is None or (prev[0] == digest and loads > prev[1]):
                    dst_epochs[k] = (digest, loads, compact_json)
            for k, v in list(_skill_view_epoch_history.items()):
                if v is old_epochs:
                    _skill_view_epoch_history[k] = dst_epochs
        else:
            _skill_view_epoch_history[old_tid] = dst_epochs


def clear_skill_view_state(task_id: str | None = None) -> None:
    """Release both current-epoch and cross-epoch skill_view state when a session/task closes."""
    with _skill_view_tracker_lock:
        if task_id is None:
            _skill_view_tracker.clear()
            _skill_view_epoch_history.clear()
        else:
            tid = str(task_id)
            _skill_view_tracker.pop(tid, None)
            _skill_view_epoch_history.pop(tid, None)
