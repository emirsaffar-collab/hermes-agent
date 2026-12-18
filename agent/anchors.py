"""Extract and rank exact identifiers for lean compaction summaries."""

import re
from collections.abc import Iterator

_FILE = re.compile(r"\b[\w./-]+/[\w.-]+\.(?:py|ts|tsx|js|rs|md|yaml|yml|json|hujson|sql|csv|xlsx|toml|sh|php)\b")
_PATH_RUN = re.compile(r"[\w./-]+")
_WORD_BOUNDARY = re.compile(r"\b")


def _file_matches(text: str) -> Iterator[re.Match[str]]:
    """Skip runs without a slash and avoid retrying every boundary on a miss."""
    pos = 0
    while (slash := text.find("/", pos)) >= 0:
        left = slash
        while left > pos and (text[left - 1].isalnum() or text[left - 1] in "_.-"):
            left -= 1
        run = _PATH_RUN.match(text, slash)
        assert run is not None  # starts with a slash
        pos = run.end()
        if text.find(".", slash, pos) < 0:
            continue
        # Any later valid path in this run can extend back to the first
        # boundary: the greedy directory prefix accepts every run character.
        boundary = _WORD_BOUNDARY.search(text, left, pos)
        if boundary and (match := _FILE.match(text, boundary.start())):
            yield match


# Anchor ledger: mechanically harvested exact identifiers, no LLM, so needle facts
# (SHAs, ids, error strings) cannot be paraphrased away; also a session_search map.
_LEAN_ANCHOR_HEADING = "## Anchor Index (mechanically extracted, exact)"
_LEAN_ANCHOR_BUDGET_CHARS = 7_000
_ANCHOR_PATTERNS: list[tuple[str, re.Pattern[str], int]] = [
    ("PRs/issues", re.compile(r"#\d{3,6}\b"), 120),
    ("commits", re.compile(r"\b[0-9a-f]{9,40}\b"), 40),
    ("revisions", re.compile(r"\b[a-z][a-z0-9-]+-\d{5}-[a-z0-9]{3}\b"), 30),
    ("branches", re.compile(r"\b(?:fix|feat|docs|refactor|chore|salvage|ent)/[A-Za-z0-9._/-]{3,60}"), 40),
    ("files", _FILE, 80),
    ("urls", re.compile(r"https?://[^\s)\"'\\]{10,110}"), 40),
    ("errors", re.compile(r"\b(?:[A-Z][a-zA-Z]*Error|Exception|ENOSPC|EACCES|SIGKILL|Traceback)\b[^\n]{0,90}"), 40),
    ("handles", re.compile(r"(?:[a-z0-9._+-]+@[a-z0-9.-]+\.[a-z]{2,}|@[A-Za-z0-9._-]{3,30})\b", re.IGNORECASE), 40),
]
_SWEDISH_ORGNR_ANCHOR_RE = re.compile(
    r"(?<![\w/.-])(?:16)?(?!(?:20(?:2[2-9]|3[0-9])(?:0[1-9]|1[0-2]))-)(?:2[0-9]|3[0-9]|5[0-9]|6[0-9]|7[0-9]|8[0-9]|9[0-9])[2-9]\d{3}-\d{4}(?![\w/.-])"
)
_TOOL_FACT_PATTERNS: list[tuple[str, re.Pattern[str], int]] = [
    ("file_states", re.compile(r"\b(?:lines=\d+\s+sha256=[0-9a-f]{8,64}|total_lines[\"']?\s*[:=]\s*\d+|bytes=\d+\s+lines=\d+)\b"), 25),
    ("net_anchors", re.compile(r"\b(?:10|100|172|192)\.\d{1,3}\.\d{1,3}\.\d{1,3}(?:/\d{1,2})?\b"), 30),
    ("tool_rosters", re.compile(r"\b[a-z]{2,20}\.[a-z]{2,24}@(?:uropenn|techzola|2izii)\.[a-z]{2,6}\b", re.IGNORECASE), 35),
    ("tool_date_windows", re.compile(r"\b202\d-\d{2}-\d{2}\s*(?:\.\.|to|–|—)\s*202\d-\d{2}-\d{2}\b"), 20),
    ("tool_swedish_orgnrs", _SWEDISH_ORGNR_ANCHOR_RE, 30),
]
_ANCHOR_NOISE = frozenset({"@teknium", "@teknium1"})  # session owner, in every transcript


def build_anchor_index(text: str, *, tool_text: str = "") -> str:
    """Rank exact identifiers by frequency, breaking ties by recency."""
    if not text:
        return ""
    sections: list[str] = []
    used = 0
    all_specs: list[tuple[str, re.Pattern[str], int, str]] = [
        (label, pattern, cap, text) for label, pattern, cap in _ANCHOR_PATTERNS
    ]
    if tool_text:
        all_specs.extend(
            (label, pattern, cap, tool_text) for label, pattern, cap in _TOOL_FACT_PATTERNS
        )
    for label, pattern, cap, src_blob in all_specs:
        counts: dict[str, int] = {}
        last_seen: dict[str, int] = {}
        matches = _file_matches(src_blob) if pattern is _FILE else pattern.finditer(src_blob)
        for n, m in enumerate(matches):
            val = m.group(0).strip().rstrip(".,;:")
            if val.lower() in _ANCHOR_NOISE:
                continue
            if label == "files" and ("cache/pruned/" in val or "cache/spillover/" in val):
                continue
            counts[val] = counts.get(val, 0) + 1
            last_seen[val] = n
        if not counts:
            continue
        ranked = sorted(counts, key=lambda v: (-counts[v], -last_seen[v]))[:cap]
        rem = _LEAN_ANCHOR_BUDGET_CHARS - used - len(label) - 2
        if rem <= 0:
            break
        kept: list[str] = []
        cur_len = 0
        for v in ranked:
            item = f"{v}(x{counts[v]})" if counts[v] > 1 else v
            add_len = len(item) + (2 if kept else 0)
            if cur_len + add_len > rem:
                break
            kept.append(item)
            cur_len += add_len
        if not kept:
            continue
        line = f"{label}: " + ", ".join(kept)
        sections.append(line)
        used += len(line)
    if not sections:
        return ""
    return (
        "\n\n" + _LEAN_ANCHOR_HEADING + "\n"
        + "\n".join(sections)
        + "\n(Exact identifiers from the compacted region — use these verbatim, "
        "and as session_search query anchors to recover their full context.)"
    )
