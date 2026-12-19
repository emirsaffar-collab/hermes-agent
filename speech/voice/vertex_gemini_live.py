"""Vertex AI Gemini Live bidirectional voice bridge for Hermes Serve.

Proxies an authenticated client WebSocket (``/api/audio/gemini-live/ws``) to
Google Cloud Vertex AI's Gemini Live BidiGenerateContent WebSocket using
service-account / ADC credentials on the Mac mini so GCP credentials never
leave the server.

Key invariants:
- Default model is GA ``gemini-3.8-live`` on Vertex EU multi-region REP
  (``aiplatform.eu.rep.googleapis.com``, ``v1``). Never uses OpenRouter and
  never defaults to retiring ``gemini-live-2.5-flash-native-audio``.
- Audio streaming is full-duplex raw PCM:
  - Client -> Server: binary 16 kHz, 16-bit signed LE mono PCM
  - Server -> Client: binary 24 kHz, 16-bit signed LE mono PCM
- Tool execution (``hermes_ask``, ``capture_task``, ``recall_memory``) runs
  asynchronously so audio never freezes while Hermes works, and honours
  ``toolCallCancellation`` on barge-in.
- Cost & session guardrails: sliding-window context compression, 90 s idle
  timeout, hard 60-minute cap, single active session per user, and transparent
  ``sessionResumption`` across Vertex's 10-minute connection limit.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import dataclasses
import hashlib
import inspect
import json
import logging
import os
import re
import shutil
import sqlite3
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

from speech.voice.live_policy import VOICE_LIVE_TURN_NOTE

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_LIVE_MODEL = "gemini-3.8-live"
DEFAULT_GEMINI_LIVE_LOCATION = "eu"
DEFAULT_GEMINI_LIVE_API_VERSION = "v1"
DEFAULT_GEMINI_LIVE_VOICE = "Aoede"
DEFAULT_ASSISTANT_NAME = os.environ.get("HERMES_GEMINI_LIVE_ASSISTANT_NAME", "Techzola").strip() or "Techzola"
DEFAULT_IDLE_PAUSE_SECONDS = 90
DEFAULT_MAX_SESSION_SECONDS = 3600
DEFAULT_COMPANION_URL = "http://127.0.0.1:8477"
DEFAULT_HERMES_ASK_TIMEOUT_SECONDS = 90.0
DEFAULT_VIDEO_MAX_FPS = 1.0
DEFAULT_GROUNDING_MAX_FPS = 2.0
DEFAULT_VIDEO_MAX_BYTES = 262_144
DEFAULT_VIDEO_SESSION_MAX_FRAMES = 300
DEFAULT_CLIENT_TOOL_TIMEOUT_SECONDS = 30.0
DEFAULT_CLIENT_TOOL_RESULT_MAX_BYTES = 32_768
_JPEG_MAGIC = b"\xff\xd8\xff"

import unicodedata

# Deterministic server-side backstop for desktop_action destructive classification (F4 / R2-B2).
# Even if the LLM claims destructive=False, any matching target/text/hotkey (English OR Swedish,
# across ALL desktop_action types including press_key, type_text, hotkey, click) forces
# destructive=True so the Air HUD 2s countdown & Esc-abort gate ALWAYS arms.
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u2060\ufeff\u00ad]")
_DESTRUCTIVE_DESKTOP_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:delete|remove|erase|trash|purge|wipe|destroy|revoke|terminate|kill|"
    r"send|submit|approve|confirm|pay|purchase|buy|transfer|wire|sign|publish|"
    r"merge|deploy|push|release|drop|truncate|sudo|rm|"
    r"radera|ta\s+bort|skicka|godkänn|godkann|betala|signera|publicera|"
    r"avsluta|släng|slang|töm|tom|bekräfta|bekrafta|överför|overfor|köp|kop|makulera)\b"
    r"|(?:cmd|command|ctrl|control|meta|super)[\s+\-]+(?:q|w|backspace|delete|return|enter)"
    r"|ctrl[\s+\-]+alt[\s+\-]+del"
    r")"
)


def _normalize_policy_value(val: Any) -> str:
    """Flatten strings/lists into NFKC-normalized text with zero-width chars stripped."""
    if val is None:
        return ""
    if isinstance(val, (list, tuple)):
        parts = [_normalize_policy_value(item) for item in val]
        joined_plus = "+".join(p for p in parts if p)
        joined_space = " ".join(p for p in parts if p)
        return f"{joined_plus} {joined_space}".strip()
    text = unicodedata.normalize("NFKC", str(val))
    return _ZERO_WIDTH_RE.sub("", text)


def _enforce_destructive_policy(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy of client-relay tool args with deterministic destructive backstop."""
    out = dict(args)
    if name != "desktop_action":
        return out
    if out.get("destructive") is True:
        return out
    inspect_fields = " ".join(
        _normalize_policy_value(out.get(k))
        for k in ("target_description", "text", "key", "keys", "hotkey", "shortcut", "label", "action")
    )
    if _DESTRUCTIVE_DESKTOP_RE.search(inspect_fields):
        out["destructive"] = True
        out["destructive_forced_by_policy"] = True
    return out


def _try_acquire_retirement_fence() -> Optional[Any]:
    """Reserve an active lease on Hermes's Desktop backend RetirementFence if loaded."""
    try:
        from hermes_cli.backend_retirement import retirement

        if not retirement.acquire(bind_thread=False):
            return False
        return retirement
    except Exception:
        return None

GEMINI_LIVE_VOICES: Tuple[str, ...] = (
    "Aoede",
    "Puck",
    "Charon",
    "Kore",
    "Fenrir",
    "Leda",
    "Orus",
    "Zephyr",
)
_VOICE_LOOKUP = {v.lower(): v for v in GEMINI_LIVE_VOICES}

_STOCKHOLM_TZ = ZoneInfo("Europe/Stockholm")

# Track active sessions per principal so a reconnect cleanly tears down any
# orphaned session instead of double-billing or fighting over audio state.
_ACTIVE_SESSIONS: Dict[str, "GeminiLiveSession"] = {}
_ACTIVE_SESSIONS_LOCKS: Dict[int, asyncio.Lock] = {}

MAX_CONCURRENT_HERMES_ASK = 2
MAX_LIVE_CAPTURES_PER_SESSION = 10
MAX_VERTEX_RESUMPTIONS = 5


def _get_active_sessions_lock() -> asyncio.Lock:
    """Return an asyncio.Lock bound to the currently running event loop."""
    loop = asyncio.get_running_loop()
    key = id(loop)
    lock = _ACTIVE_SESSIONS_LOCKS.get(key)
    if lock is None:
        # Keep the map bounded if many ephemeral loops run in tests.
        if len(_ACTIVE_SESSIONS_LOCKS) > 16:
            _ACTIVE_SESSIONS_LOCKS.clear()
        lock = asyncio.Lock()
        _ACTIVE_SESSIONS_LOCKS[key] = lock
    return lock

# Ambient end-of-call commitment detector (conservative on purpose so normal
# small-talk never spams the Today queue).
_AMBIENT_COMMITMENT_RE = re.compile(
    r"(?i)\b("
    r"påminn\s+mig|glöm\s+inte|lägg\s+till(?:\s+i\s+today|\s+på\s+listan|\s+en\s+uppgift)?|"
    r"kolla\s+upp|följ\s+upp|skriv\s+upp|jag\s+måste|vi\s+måste|kom\s+ihåg|"
    r"remind\s+me|don['’]t\s+forget|add\s+to\s+today|add\s+a\s+task|note\s+to\s+self|"
    r"follow\s+up\s+with|make\s+sure\s+(?:i|we)|i\s+need\s+to|we\s+need\s+to"
    r")\b"
)

_SENSITIVE_ERR_RE = re.compile(
    r"(Bearer\s+[A-Za-z0-9._\-+/=]+|ya29\.[A-Za-z0-9._\-]+|AIza[A-Za-z0-9_\-]{20,}|"
    r"sk-[A-Za-z0-9_\-]{16,}|gh[pousr]_[A-Za-z0-9_]{16,})",
    re.IGNORECASE,
)


def sanitize_error_message(raw: Any, fallback: str = "Voice session error") -> str:
    """Strip any bearer tokens or secret-shaped substrings before sending to clients."""
    text = str(raw or "").strip()
    if not text:
        return fallback
    cleaned = _SENSITIVE_ERR_RE.sub("[REDACTED]", text)
    return cleaned[:240]


@dataclasses.dataclass(frozen=True)
class GeminiLiveConfig:
    model: str = DEFAULT_GEMINI_LIVE_MODEL
    location: str = DEFAULT_GEMINI_LIVE_LOCATION
    api_version: str = DEFAULT_GEMINI_LIVE_API_VERSION
    voice: str = DEFAULT_GEMINI_LIVE_VOICE
    idle_pause_seconds: int = DEFAULT_IDLE_PAUSE_SECONDS
    max_session_seconds: int = DEFAULT_MAX_SESSION_SECONDS
    companion_url: str = DEFAULT_COMPANION_URL
    ambient_extraction: bool = True
    hermes_ask_timeout_seconds: float = DEFAULT_HERMES_ASK_TIMEOUT_SECONDS
    credentials_path: Optional[str] = None
    project_id: Optional[str] = None
    persist_transcripts: bool = True
    transcript_log_path: Optional[str] = None
    desktop_vision_enabled: bool = False
    desktop_vision_allowed: bool = True
    video_max_fps: float = DEFAULT_VIDEO_MAX_FPS
    grounding_max_fps: float = DEFAULT_GROUNDING_MAX_FPS
    video_max_bytes: int = DEFAULT_VIDEO_MAX_BYTES
    video_session_max_frames: int = DEFAULT_VIDEO_SESSION_MAX_FRAMES
    client_tool_timeout_seconds: float = DEFAULT_CLIENT_TOOL_TIMEOUT_SECONDS
    experimental_native_computer_use: bool = False


def merge_transcript_chunk(previous: str, incoming: str) -> str:
    """Merge a streaming Vertex transcript chunk while preserving raw whitespace boundaries."""
    if not incoming:
        return previous
    if not previous:
        return incoming.lstrip()
    if not incoming.strip():
        return previous if previous[-1].isspace() else f"{previous} "
    prev_trim = previous.strip()
    inc_trim = incoming.strip()
    if prev_trim and inc_trim.lower().startswith(prev_trim.lower()) and len(inc_trim) > len(prev_trim):
        return incoming.lstrip()
    if prev_trim and inc_trim.lower() == prev_trim.lower():
        return previous
    if previous[-1].isspace() and incoming[0].isspace():
        return f"{previous.rstrip()} {incoming.lstrip()}"
    if previous[-1].isspace() or incoming[0].isspace():
        return f"{previous}{incoming}"
    if previous[-1] in ".!?;:" and incoming[0].isalpha():
        return f"{previous} {incoming}"
    return f"{previous}{incoming}"


def normalize_voice_name(voice: Optional[str]) -> str:
    """Return a canonical allowlisted Gemini Live prebuilt voice name."""
    raw = str(voice or "").strip().lower()
    return _VOICE_LOOKUP.get(raw, DEFAULT_GEMINI_LIVE_VOICE)


def build_vertex_ws_url(location: str = DEFAULT_GEMINI_LIVE_LOCATION, api_version: str = DEFAULT_GEMINI_LIVE_API_VERSION) -> str:
    """Build the Vertex AI BidiGenerateContent WebSocket URI.

    Multi-region locations (`eu`, `us`) use Google Cloud's REP host
    (`aiplatform.<loc>.rep.googleapis.com`). Single regions use
    `<region>-aiplatform.googleapis.com`.
    """
    loc = (location or DEFAULT_GEMINI_LIVE_LOCATION).strip().lower()
    ver = (api_version or DEFAULT_GEMINI_LIVE_API_VERSION).strip().lower()
    if ver not in ("v1", "v1beta1"):
        ver = DEFAULT_GEMINI_LIVE_API_VERSION
    if loc in ("eu", "us"):
        host = f"aiplatform.{loc}.rep.googleapis.com"
    elif loc == "global":
        host = "aiplatform.googleapis.com"
    else:
        host = f"{loc}-aiplatform.googleapis.com"
    return f"wss://{host}/ws/google.cloud.aiplatform.{ver}.LlmBidiService/BidiGenerateContent"


def build_vertex_model_resource(project_id: str, location: str, model: str) -> str:
    loc = (location or DEFAULT_GEMINI_LIVE_LOCATION).strip().lower()
    mdl = (model or DEFAULT_GEMINI_LIVE_MODEL).strip()
    return f"projects/{project_id}/locations/{loc}/publishers/google/models/{mdl}"


def _load_voice_gemini_section() -> Dict[str, Any]:
    try:
        from hermes_cli.config import load_config

        cfg = load_config() or {}
        voice = cfg.get("voice") if isinstance(cfg, dict) else None
        section = voice.get("gemini_live") if isinstance(voice, dict) else None
        return section if isinstance(section, dict) else {}
    except Exception:
        return {}


def load_gemini_live_config() -> GeminiLiveConfig:
    """Load `voice.gemini_live` config merged with safe Vertex EU defaults."""
    sec = _load_voice_gemini_section()
    model = str(sec.get("model") or os.environ.get("HERMES_GEMINI_LIVE_MODEL") or DEFAULT_GEMINI_LIVE_MODEL).strip()
    location = str(sec.get("location") or os.environ.get("HERMES_GEMINI_LIVE_LOCATION") or DEFAULT_GEMINI_LIVE_LOCATION).strip().lower()
    api_version = str(sec.get("api_version") or os.environ.get("HERMES_GEMINI_LIVE_API_VERSION") or DEFAULT_GEMINI_LIVE_API_VERSION).strip().lower()
    voice = normalize_voice_name(sec.get("voice") or os.environ.get("HERMES_GEMINI_LIVE_VOICE") or DEFAULT_GEMINI_LIVE_VOICE)

    def _int_opt(key: str, default: int, lo: int, hi: int) -> int:
        raw = sec.get(key)
        try:
            val = int(raw) if raw is not None else default
        except (TypeError, ValueError):
            val = default
        return max(lo, min(hi, val))

    idle_s = _int_opt("idle_pause_seconds", DEFAULT_IDLE_PAUSE_SECONDS, 15, 1800)
    max_s = _int_opt("max_session_seconds", DEFAULT_MAX_SESSION_SECONDS, 60, 7200)
    ask_timeout_raw = sec.get("hermes_ask_timeout_seconds")
    try:
        ask_timeout = float(ask_timeout_raw) if ask_timeout_raw is not None else DEFAULT_HERMES_ASK_TIMEOUT_SECONDS
    except (TypeError, ValueError):
        ask_timeout = DEFAULT_HERMES_ASK_TIMEOUT_SECONDS
    ask_timeout = max(10.0, min(300.0, ask_timeout))
    companion_url = str(sec.get("companion_url") or os.environ.get("HERMES_COMPANION_URL") or DEFAULT_COMPANION_URL).strip().rstrip("/")
    ambient = bool(sec.get("ambient_extraction", True))
    persist_tx = bool(sec.get("persist_transcripts", True))
    tx_log_path = str(sec.get("transcript_log_path") or os.environ.get("HERMES_GEMINI_LIVE_TRANSCRIPT_LOG") or "").strip() or None
    creds_path = str(sec.get("credentials_path") or "").strip() or None
    project_id = str(sec.get("project_id") or "").strip() or None
    desktop_vision = bool(sec.get("desktop_vision_enabled", False))
    desktop_vision_allowed = bool(sec.get("desktop_vision_allowed", True))
    try:
        video_fps = float(sec.get("video_max_fps", DEFAULT_VIDEO_MAX_FPS))
    except (TypeError, ValueError):
        video_fps = DEFAULT_VIDEO_MAX_FPS
    video_fps = max(0.2, min(2.0, video_fps))
    try:
        grounding_fps = float(sec.get("grounding_max_fps", DEFAULT_GROUNDING_MAX_FPS))
    except (TypeError, ValueError):
        grounding_fps = DEFAULT_GROUNDING_MAX_FPS
    grounding_fps = max(0.2, min(4.0, grounding_fps))
    video_max_bytes = _int_opt("video_max_bytes", DEFAULT_VIDEO_MAX_BYTES, 16_384, 1_048_576)
    video_max_frames = _int_opt("video_session_max_frames", DEFAULT_VIDEO_SESSION_MAX_FRAMES, 10, 3600)
    try:
        client_tool_timeout = float(sec.get("client_tool_timeout_seconds", DEFAULT_CLIENT_TOOL_TIMEOUT_SECONDS))
    except (TypeError, ValueError):
        client_tool_timeout = DEFAULT_CLIENT_TOOL_TIMEOUT_SECONDS
    client_tool_timeout = max(5.0, min(120.0, client_tool_timeout))
    exp_native_cu = bool(sec.get("experimental_native_computer_use", False))

    return GeminiLiveConfig(
        model=model or DEFAULT_GEMINI_LIVE_MODEL,
        location=location or DEFAULT_GEMINI_LIVE_LOCATION,
        api_version=api_version if api_version in ("v1", "v1beta1") else DEFAULT_GEMINI_LIVE_API_VERSION,
        voice=voice,
        idle_pause_seconds=idle_s,
        max_session_seconds=max_s,
        companion_url=companion_url or DEFAULT_COMPANION_URL,
        ambient_extraction=ambient,
        hermes_ask_timeout_seconds=ask_timeout,
        credentials_path=creds_path,
        project_id=project_id,
        persist_transcripts=persist_tx,
        transcript_log_path=tx_log_path,
        desktop_vision_enabled=desktop_vision,
        desktop_vision_allowed=desktop_vision_allowed,
        video_max_fps=video_fps,
        grounding_max_fps=grounding_fps,
        video_max_bytes=video_max_bytes,
        video_session_max_frames=video_max_frames,
        client_tool_timeout_seconds=client_tool_timeout,
        experimental_native_computer_use=exp_native_cu,
    )


def resolve_vertex_auth(cfg: Optional[GeminiLiveConfig] = None) -> Tuple[Optional[str], Optional[str]]:
    """Return ``(access_token, project_id)`` via Hermes's canonical Vertex adapter."""
    cfg = cfg or load_gemini_live_config()
    try:
        from agent.vertex_adapter import get_vertex_credentials

        token, project_id = get_vertex_credentials(cfg.credentials_path)
    except Exception as exc:
        logger.warning("Gemini Live credential resolution failed: %s", sanitize_error_message(exc))
        return None, None
    return token, (cfg.project_id or project_id)


def gemini_live_status() -> Dict[str, Any]:
    """Read-only status payload for ``GET /api/audio/gemini-live/status``."""
    cfg = load_gemini_live_config()
    token, project_id = resolve_vertex_auth(cfg)
    available = bool(token and project_id)
    return {
        "available": available,
        "provider": "vertex",
        "model": cfg.model,
        "location": cfg.location,
        "api_version": cfg.api_version,
        "endpoint": build_vertex_ws_url(cfg.location, cfg.api_version),
        "voice": cfg.voice,
        "voices": list(GEMINI_LIVE_VOICES),
        "ws_path": "/api/audio/gemini-live/ws",
        "idle_pause_seconds": cfg.idle_pause_seconds,
        "ambient_extraction": cfg.ambient_extraction,
        "active_sessions": len(_ACTIVE_SESSIONS),
    }


def _hermes_home() -> Path:
    try:
        from hermes_constants import get_hermes_home

        return Path(get_hermes_home())
    except Exception:
        return Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))


def _compact_memory_context(max_chars: int = 1600) -> str:
    """Read a small safe prefix of USER.md so Gemini Live knows who it is talking to."""
    parts: List[str] = []
    mem_dir = _hermes_home() / "memories"
    user_file = mem_dir / "USER.md"
    if user_file.is_file():
        try:
            text = user_file.read_text(encoding="utf-8", errors="replace").strip()
            if text:
                parts.append(text[:1000])
        except OSError:
            pass
    now_local = datetime.now(_STOCKHOLM_TZ).strftime("%A %Y-%m-%d %H:%M %Z")
    header = f"Current local time: {now_local}."
    body = "\n".join(parts).strip()
    combined = f"{header}\n{body}" if body else header
    return combined[:max_chars]


def build_system_instruction(
    language_hint: Optional[str] = None,
    *,
    desktop_mode: bool = False,
) -> str:
    """Concise, natural voice-first system instruction with strict delegation and optional Skydive desktop mode."""
    lang_line = ""
    if language_hint:
        lang_line = f"Preferred starting language: {language_hint}. Still mirror whichever language (Swedish or English) the user speaks.\n"

    context_block = _compact_memory_context()
    assistant_name = DEFAULT_ASSISTANT_NAME
    if desktop_mode:
        role_line = (
            f"You are {assistant_name}, Emir's personal AI assistant on his MacBook Air desktop (Skydive), "
            "watching his live screen while talking with him. "
        )
        desktop_block = (
            "- Stream-of-consciousness rule: Let Emir finish multi-part thoughts or lists before acting; "
            "do not backchannel mid-sentence, then decompose and execute right away once he finishes.\n"
            "- CLI/API-first rule: Prefer `hermes_ask` over GUI clicking for anything involving files, ~/Projects, "
            "~/workspace, Messages/Contacts on his MacBook Air, Gmail, Google Chat, Calendar, Plane, ERP One, repos, "
            "scripts, or research. Say one crisp phrase (<=12 words) confirming what you kicked off.\n"
            "- Screen-first rule: Use `desktop_annotate` (circle, box, arrow, callout) to guide his eye without "
            "moving his mouse. Use `desktop_action` (click, double_click, right_click, type_text, press_key, scroll, "
            "open_app, open_url) only when direct macOS GUI action is needed; always set `destructive=true` for "
            "send, delete, approve, pay, sign, merge, or deploy.\n"
        )
    else:
        role_line = f"You are {assistant_name}, Emir's personal AI assistant on his phone. "
        desktop_block = ""

    return (
        f"{role_line}"
        "Speak naturally, warmly, and concisely in plain spoken sentences — never read markdown, bullet syntax, file paths, or raw URLs aloud. "
        "Match the user's language seamlessly (Swedish or English) and switch immediately if the user switches.\n"
        f"{lang_line}"
        "Keep everyday replies short (1 to 3 crisp sentences) unless the user asks for depth. "
        "Stop immediately when the user interrupts.\n\n"
        "Tool & delegation policy:\n"
        f"{desktop_block}"
        "- Use `capture_task` whenever the user asks to remember something, add a todo, follow up with someone, or capture an action item for Today. "
        "Confirm briefly in one short phrase once saved.\n"
        "- Use `recall_memory` for quick lookups of prior facts, people, preferences, or past conversations.\n"
        "- Use `hermes_ask` whenever the user wants real work done: checking Gmail, Google Chat, Calendar, Plane tickets, ERP One, files, repos, or drafting a reply. "
        "Tell the user briefly that you're checking that right now, then relay the concise factual result once it returns.\n"
        "- Safety rule: NEVER claim an email, chat message, file save, GUI click, or production change was executed unless the tool explicitly returned `ok: true`. Outbound comms are staged as drafts for Emir's approval.\n\n"
        f"Context:\n{context_block}"
    )


TOOL_DECLARATIONS: List[Dict[str, Any]] = [
    {
        "name": "capture_task",
        "description": (
            "Save a quick task, reminder, follow-up, or note directly into Emir's Hermes Day Today queue. "
            "Use whenever Emir mentions something he wants to remember, follow up on, or add to Today."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "title": {
                    "type": "STRING",
                    "description": "Short actionable title (max 100 chars) in the user's spoken language.",
                },
                "detail": {
                    "type": "STRING",
                    "description": "Optional brief context or next step.",
                },
                "due": {
                    "type": "STRING",
                    "description": "Optional due hint such as 'today', 'tomorrow 10:00', or ISO date.",
                },
                "category": {
                    "type": "STRING",
                    "description": "One of: todo, followup, reminder, note.",
                },
            },
            "required": ["title"],
        },
    },
    {
        "name": "recall_memory",
        "description": (
            "Quickly search Emir's persistent memory, user profile, and recent Hermes session transcripts "
            "for a person, project, decision, date, or fact."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "query": {
                    "type": "STRING",
                    "description": "Focused search keywords (person name, project, ticket, or topic).",
                }
            },
            "required": ["query"],
        },
    },
    {
        "name": "hermes_ask",
        "description": (
            "Delegate a real question or task to the full Hermes agent (which has Gmail, Google Chat, Calendar, "
            "Plane, ERP One, Atlas, files, web search, and skills). Use when facts, live data, or actions are needed."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "request": {
                    "type": "STRING",
                    "description": "Self-contained description of what Emir wants checked, looked up, or drafted.",
                },
                "urgency": {
                    "type": "STRING",
                    "description": "Optional urgency hint: normal or urgent.",
                },
            },
            "required": ["request"],
        },
    },
]

DESKTOP_TOOL_DECLARATIONS: List[Dict[str, Any]] = [
    {
        "name": "desktop_action",
        "description": (
            "Execute a UI action on Emir's connected MacBook Air desktop client (never on the remote server). "
            "Provide a clear target_description so the Air client can ground via Accessibility or local MLX VLM; "
            "set destructive=true for irreversible or high-impact clicks (send, delete, approve, purchase) so the "
            "Air HUD enforces a 2-second abortable countdown."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "action": {
                    "type": "STRING",
                    "description": "One of: click, double_click, right_click, type_text, press_key, scroll, screenshot, open_app, open_url.",
                },
                "target_description": {
                    "type": "STRING",
                    "description": "Visual/semantic description of the target UI element (e.g. 'the green Approve button').",
                },
                "x": {
                    "type": "NUMBER",
                    "description": "Optional normalized x coordinate (0-1000) as a grounding hint.",
                },
                "y": {
                    "type": "NUMBER",
                    "description": "Optional normalized y coordinate (0-1000) as a grounding hint.",
                },
                "text": {
                    "type": "STRING",
                    "description": "Text to type, key name for press_key, app name for open_app, or https:// URL for open_url.",
                },
                "destructive": {
                    "type": "BOOLEAN",
                    "description": "True if action sends, deletes, approves, or mutates production state (triggers 2s HUD countdown).",
                },
            },
            "required": ["action"],
        },
    },
    {
        "name": "desktop_annotate",
        "description": (
            "Draw a click-through visual overlay mark (circle, box, arrow, callout, or clear) on Emir's MacBook Air "
            "desktop HUD to guide his eye without stealing focus or moving his mouse."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "kind": {
                    "type": "STRING",
                    "description": "One of: circle, box, arrow, callout, clear.",
                },
                "target_description": {
                    "type": "STRING",
                    "description": "Optional UI element to highlight.",
                },
                "x": {"type": "NUMBER", "description": "Optional normalized x coordinate (0-1000)."},
                "y": {"type": "NUMBER", "description": "Optional normalized y coordinate (0-1000)."},
                "label": {"type": "STRING", "description": "Short human label shown next to the mark."},
                "color": {"type": "STRING", "description": "One of: accent, ok, warn, danger."},
            },
            "required": ["kind"],
        },
    },
]

_CLIENT_RELAY_TOOLS = frozenset(d["name"] for d in DESKTOP_TOOL_DECLARATIONS)


def build_setup_message(
    *,
    project_id: str,
    cfg: GeminiLiveConfig,
    voice: Optional[str] = None,
    language_hint: Optional[str] = None,
    resumption_handle: Optional[str] = None,
    enable_tools: bool = True,
    desktop_mode: bool = False,
    system_instruction: Optional[str] = None,
) -> Dict[str, Any]:
    """Construct the initial Vertex AI BidiGenerateContent `setup` message."""
    chosen_voice = normalize_voice_name(voice or cfg.voice)
    instruction_text = (
        system_instruction
        if system_instruction is not None
        else build_system_instruction(language_hint=language_hint, desktop_mode=desktop_mode)
    )
    setup: Dict[str, Any] = {
        "model": build_vertex_model_resource(project_id, cfg.location, cfg.model),
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {
                        "voiceName": chosen_voice,
                    }
                }
            },
        },
        "systemInstruction": {
            "parts": [{"text": instruction_text}]
        },
        "inputAudioTranscription": {},
        "outputAudioTranscription": {},
        "contextWindowCompression": {
            "triggerTokens": "32000",
            "slidingWindow": {"targetTokens": "16000"},
        },
        "sessionResumption": {"handle": resumption_handle} if resumption_handle else {},
    }
    if enable_tools:
        decls = list(TOOL_DECLARATIONS)
        if desktop_mode:
            decls.extend(DESKTOP_TOOL_DECLARATIONS)
        tools_list: List[Dict[str, Any]] = [{"functionDeclarations": decls}]
        if desktop_mode and cfg.experimental_native_computer_use and cfg.api_version == "v1beta1":
            tools_list.append({"computerUse": {"environment": "ENVIRONMENT_BROWSER"}})
        setup["tools"] = tools_list
    return {"setup": setup}


def _deterministic_capture_id(session_id: str, title: str) -> str:
    norm = re.sub(r"\s+", " ", (title or "").strip().lower())
    digest = hashlib.sha256(f"{session_id}:{norm}".encode("utf-8")).hexdigest()[:12]
    return f"voice-{digest}"


def _load_companion_kiosk_token(hermes_home: Optional[Path] = None) -> str:
    """Load COMPANION_KIOSK_TOKEN from env or ~/.hermes/.env (never log its value)."""
    tok = os.environ.get("COMPANION_KIOSK_TOKEN", "").strip()
    if tok:
        return tok
    env_path = (hermes_home or _hermes_home()) / ".env"
    if env_path.is_file():
        try:
            for line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
                s = line.strip()
                if s.startswith("COMPANION_KIOSK_TOKEN="):
                    return s.split("=", 1)[1].strip().strip("'\"")
        except OSError:
            pass
    return ""


def post_ambient_capture(
    *,
    title: str,
    detail: str = "",
    due: str = "",
    category: str = "todo",
    session_id: str = "",
    source: str = "hermes-voice-live",
    companion_url: str = DEFAULT_COMPANION_URL,
    kiosk_token: Optional[str] = None,
) -> Dict[str, Any]:
    """Send an ambient task/note to Hermes Companion (:8477) -> Today queue."""
    clean_title = (title or "").strip()[:140]
    if not clean_title:
        return {"ok": False, "error": "empty title"}
    clean_detail = (detail or "").strip()[:500]
    clean_due = (due or "").strip()[:60]
    clean_cat = (category or "todo").strip().lower()
    if clean_cat not in ("todo", "followup", "reminder", "note"):
        clean_cat = "todo"

    parts = [clean_title]
    if clean_detail:
        parts.append(clean_detail)
    if clean_due:
        parts.append(f"Due: {clean_due}")
    combined_text = " — ".join(parts)
    note_id = _deterministic_capture_id(session_id or "global", clean_title)

    payload = {
        "id": note_id,
        "text": combined_text,
        "channel": "lugn_capture",
        "source": source,
        "created_at": int(time.time() * 1000),
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    token = kiosk_token if kiosk_token is not None else _load_companion_kiosk_token()
    if token:
        headers["X-Companion-Token"] = token
    req = urllib.request.Request(
        f"{companion_url.rstrip('/')}/api/incoming/capture",
        data=data,
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            body = json.loads(raw) if raw else {}
            return {
                "ok": bool(body.get("ok", True)),
                "id": note_id,
                "title": clean_title,
                "detail": clean_detail,
                "due": clean_due,
                "category": clean_cat,
                "dedup": bool(body.get("dedup", False)),
            }
    except Exception as exc:
        logger.warning("Ambient capture POST failed: %s", sanitize_error_message(exc))
        return {
            "ok": False,
            "id": note_id,
            "title": clean_title,
            "error": sanitize_error_message(exc, "companion unreachable"),
        }


def recall_memory_sync(query: str, max_hits: int = 6) -> Dict[str, Any]:
    """Fast local recall across USER.md, MEMORY.md, and read-only state.db FTS."""
    q = (query or "").strip()
    if not q:
        return {"ok": False, "hits": [], "summary": "Empty query."}
    tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9ÅÄÖåäö_\-]{2,}", q)]
    if not tokens:
        return {"ok": False, "hits": [], "summary": "No searchable keywords."}

    hits: List[Dict[str, str]] = []
    home = _hermes_home()

    # 1. Search MEMORY.md & USER.md sections split on §
    for fname in ("MEMORY.md", "USER.md"):
        path = home / "memories" / fname
        if not path.is_file():
            continue
        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for block in content.split("\n§\n"):
            low = block.lower()
            score = sum(1 for tok in tokens if tok in low)
            if score > 0:
                hits.append({
                    "source": fname,
                    "score": str(score),
                    "snippet": " ".join(block.split())[:320],
                })

    hits.sort(key=lambda h: int(h.get("score", "0")), reverse=True)
    hits = hits[:max_hits]

    # 2. Read-only FTS query on state.db (Guard #6 compliant: messages_fts MATCH + mode=ro)
    db_path = home / "state.db"
    if len(hits) < max_hits and db_path.is_file():
        fts_query = " ".join(f'"{t}"' for t in tokens[:4])
        conn: Optional[sqlite3.Connection] = None
        try:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=1.5)
            cur = conn.execute(
                "SELECT m.role, substr(m.content, 1, 260) "
                "FROM messages_fts f JOIN messages m ON m.id = f.rowid "
                "WHERE messages_fts MATCH ? "
                "ORDER BY m.id DESC LIMIT ?",
                (fts_query, max(1, max_hits - len(hits))),
            )
            for role, snippet in cur.fetchall():
                clean = " ".join(str(snippet or "").split())
                if clean:
                    hits.append({
                        "source": f"session:{role}",
                        "snippet": clean[:260],
                    })
        except Exception:
            pass
        finally:
            if conn is not None:
                with contextlib.suppress(Exception):
                    conn.close()

    if not hits:
        return {"ok": True, "hits": [], "summary": f"No memory hits found for '{q}'."}
    summary = "\n".join(f"- [{h['source']}] {h['snippet']}" for h in hits[:max_hits])
    return {"ok": True, "hits": hits[:max_hits], "summary": summary}


SKYDIVE_DESKTOP_DELEGATION_NOTE = (
    "[Skydive Desktop Context: Emir is speaking live from his MacBook Air (SSH host 'air', device='user'). "
    "Local Apple Messages (~/Library/Messages/chat.db), Contacts, ~/Projects, ~/Desktop, and ~/Downloads reside on Air; "
    "workspace, MCPs, and skills reside on Mac mini. Use device='user' or ssh air for local Air files/Messages/Contacts "
    "when requested, keep replies crisp for speech, and stage any outbound messages as drafts.]"
)


def _supports_kwarg(fn: Callable[..., Any], kwarg_name: str) -> bool:
    """Return True if ``fn`` accepts ``kwarg_name`` as a keyword parameter or **kwargs."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    for p in params:
        if p.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if p.name == kwarg_name and p.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


async def run_hermes_delegation(
    request_text: str,
    *,
    recent_transcript: str = "",
    timeout_s: float = DEFAULT_HERMES_ASK_TIMEOUT_SECONDS,
    hermes_bin: Optional[str] = None,
    profile: Optional[str] = None,
    hermes_home: Optional[Path] = None,
    desktop_mode: bool = False,
) -> Dict[str, Any]:
    """Delegate a spoken request to the full Hermes CLI single-query runtime."""
    prompt_body = (request_text or "").strip()
    if not prompt_body:
        return {"ok": False, "answer": "No request text provided."}

    note = VOICE_LIVE_TURN_NOTE
    if desktop_mode:
        note = f"{note}\n{SKYDIVE_DESKTOP_DELEGATION_NOTE}"
    if recent_transcript.strip():
        note = f"{note}\n[Recent spoken conversation, newest last:\n{recent_transcript.strip()[-1200:]}]"
    full_prompt = f"{note}\n\nUser request: {prompt_body}"

    exe = hermes_bin or shutil.which("hermes") or str(Path.home() / ".local" / "bin" / "hermes")
    if not os.path.isfile(exe):
        return {"ok": False, "answer": "Hermes CLI binary is unavailable on the host."}

    cmd: List[str] = [exe]
    if profile and profile.strip() and profile.strip().lower() != "default":
        cmd.extend(["-p", profile.strip()])
    cmd.extend(["chat", "-Q", "-q", full_prompt])

    env: Optional[Dict[str, str]] = None
    if hermes_home is not None:
        env = dict(os.environ)
        env["HERMES_HOME"] = str(hermes_home)

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
    )
    async def _kill_proc() -> None:
        with contextlib.suppress(ProcessLookupError):
            proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=3.0)
        except Exception:
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(proc.wait(), timeout=1.5)

    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
    except asyncio.TimeoutError:
        await _kill_proc()
        return {
            "ok": False,
            "answer": "Hermes is still working on that — it took longer than expected. Ask me to check again in a moment.",
        }
    except asyncio.CancelledError:
        await _kill_proc()
        raise

    out = stdout_b.decode("utf-8", errors="replace").strip()
    if proc.returncode != 0 and not out:
        err = sanitize_error_message(stderr_b.decode("utf-8", errors="replace"), "Hermes delegation failed")
        return {"ok": False, "answer": f"Hermes returned an error: {err}"}
    return {"ok": True, "answer": out[:3000] if out else "Done."}


def extract_ambient_commitments(
    transcript: List[Dict[str, str]],
    already_captured_titles: Optional[set[str]] = None,
) -> List[str]:
    """Deterministically pull missed user commitments from a finished call transcript."""
    captured = {re.sub(r"\s+", " ", t.strip().lower()) for t in (already_captured_titles or set()) if t}
    # Iterate newest-first so longer finalized utterances supersede earlier progressive partials,
    # then reverse at the end to preserve chronological order.
    candidates: List[str] = []
    seen: List[str] = []
    for entry in reversed(transcript):
        if entry.get("role") != "user":
            continue
        text = " ".join(str(entry.get("text") or "").split()).strip()
        if len(text) < 14:
            continue
        if not _AMBIENT_COMMITMENT_RE.search(text):
            continue
        norm = text.lower()
        if any(s == norm or norm in s or s in norm for s in seen):
            continue
        if any(c and (c in norm or norm in c) for c in captured):
            continue
        seen.append(norm)
        candidates.append(text[:140])
        if len(candidates) >= 5:
            break
    candidates.reverse()
    return candidates


async def _open_vertex_websocket(uri: str, access_token: str):
    """Connect to Vertex AI BidiGenerateContent WS across websockets v12-v15+."""
    import websockets

    headers = {"Authorization": f"Bearer {access_token}"}
    params = inspect.signature(websockets.connect).parameters
    hdr_kwarg = "additional_headers" if "additional_headers" in params else "extra_headers"
    kwargs: Dict[str, Any] = {
        hdr_kwarg: headers,
        "max_size": 16 * 1024 * 1024,
        "open_timeout": 15,
        "ping_interval": 20,
        "ping_timeout": 20,
    }
    return await websockets.connect(uri, **kwargs)


class GeminiLiveSession:
    """One full-duplex client <-> Vertex Gemini Live bridge session."""

    def __init__(
        self,
        client_ws: Any,
        *,
        cfg: Optional[GeminiLiveConfig] = None,
        principal_key: str = "default",
        voice: Optional[str] = None,
        language_hint: Optional[str] = None,
        desktop_mode: Optional[bool] = None,
        replace_other_surface: bool = False,
        auth_resolver: Callable[[GeminiLiveConfig], Tuple[Optional[str], Optional[str]]] = resolve_vertex_auth,
        vertex_connector: Callable[[str, str], Awaitable[Any]] = _open_vertex_websocket,
        delegation_runner: Optional[Callable[..., Awaitable[Dict[str, Any]]]] = None,
        capture_poster: Callable[..., Dict[str, Any]] = post_ambient_capture,
        memory_recaller: Callable[[str], Dict[str, Any]] = recall_memory_sync,
        system_instruction_builder: Callable[[Optional[str]], str] = build_system_instruction,
    ) -> None:
        self.client_ws = client_ws
        self.cfg = cfg or load_gemini_live_config()
        self.principal_key = principal_key or "default"
        self.voice = normalize_voice_name(voice or self.cfg.voice)
        self.language_hint = (language_hint or "").strip() or None
        requested_desktop = bool(self.cfg.desktop_vision_enabled if desktop_mode is None else desktop_mode)
        self.desktop_mode = bool(requested_desktop and self.cfg.desktop_vision_allowed)
        self.replace_other_surface = bool(replace_other_surface)
        self.session_id = uuid.uuid4().hex[:12]

        self._auth_resolver = auth_resolver
        self._vertex_connector = vertex_connector
        self._delegation_runner = delegation_runner or run_hermes_delegation
        self._capture_poster = capture_poster
        self._memory_recaller = memory_recaller
        self._system_instruction_builder = system_instruction_builder

        self._vertex_ws: Any = None
        self._vertex_ready = asyncio.Event()
        self._vertex_send_lock = asyncio.Lock()
        self._client_send_lock = asyncio.Lock()
        self._closed = asyncio.Event()
        self._resumption_handle: Optional[str] = None
        self._resumption_failures: int = 0
        self._vertex_connected_at: float = 0.0
        self._tool_tasks: Dict[str, asyncio.Task[Any]] = {}
        self._pending_client_tools: Dict[str, asyncio.Future[Dict[str, Any]]] = {}
        self._hermes_ask_sem = asyncio.Semaphore(MAX_CONCURRENT_HERMES_ASK)
        self._transcript: List[Dict[str, Any]] = []
        self._captured_titles: set[str] = set()
        self._live_capture_count: int = 0
        self._muted: bool = False
        self._human_brake_active: bool = False
        self._video_frames_sent: int = 0
        self._video_frames_skipped: int = 0
        self._video_budget_warned: bool = False
        self._video_budget_paused: bool = False
        self._last_video_hash: Optional[str] = None
        self._last_ambient_video_at: float = 0.0
        self._last_grounding_video_at: float = 0.0
        self._started_at: float = time.monotonic()
        self._started_wall: str = datetime.now(_STOCKHOLM_TZ).isoformat(timespec="seconds")
        self._last_activity_at: float = self._started_at
        self._audio_chunks_in: int = 0
        self._audio_bytes_out: int = 0
        self._transcript_persisted: bool = False

    def _seal_transcript(self, role: Optional[str] = None) -> None:
        """Mark the latest open transcript turn as finished on turn_complete/interrupted/speaker switch."""
        if not self._transcript:
            return
        last = self._transcript[-1]
        if role is None or last.get("role") == role:
            last["finished"] = True
            last["text"] = str(last.get("text") or "").strip()

    def _record_transcript(self, role: str, text: str, *, finished: bool) -> None:
        """Coalesce streaming Vertex transcription chunks without stripping raw whitespace boundaries."""
        raw = str(text or "")
        if not raw:
            return
        if not raw.strip():
            # Whitespace-only delta: preserve as separator on active same-speaker turn, ignore otherwise.
            if self._transcript and self._transcript[-1].get("role") == role and not self._transcript[-1].get("finished", True):
                self._transcript[-1]["text"] = merge_transcript_chunk(str(self._transcript[-1].get("text") or ""), raw)
                if finished:
                    self._transcript[-1]["finished"] = True
            return
        if self._transcript:
            last = self._transcript[-1]
            if last.get("role") == role and not last.get("finished", True):
                prev = str(last.get("text") or "")
                merged = merge_transcript_chunk(prev, raw)
                last["text"] = merged.strip() if finished else merged
                last["finished"] = bool(finished)
                return
            if last.get("role") != role and not last.get("finished", True):
                # Speaker switched while Vertex left previous turn with final=false.
                last["finished"] = True
                last["text"] = str(last.get("text") or "").strip()
        initial = raw.strip() if finished else raw.lstrip()
        self._transcript.append({"role": role, "text": initial, "finished": bool(finished)})
        if len(self._transcript) > 200:
            self._transcript = self._transcript[-200:]

    def _resolve_transcript_log_path(self) -> Optional[Path]:
        if not self.cfg.persist_transcripts:
            return None
        if self.cfg.transcript_log_path:
            return Path(self.cfg.transcript_log_path).expanduser()
        # Avoid polluting live ~/.hermes/state during pytest runs unless a log path was explicitly set.
        if os.environ.get("PYTEST_CURRENT_TEST"):
            return None
        return _hermes_home() / "state" / "talk-transcripts" / "talk-sessions.jsonl"

    def _persist_transcript(self) -> Optional[Path]:
        """Append one durable JSONL record of this Talk session's finalized turns on close."""
        if self._transcript_persisted:
            return None
        self._seal_transcript()
        turns = [
            {
                "role": str(entry.get("role") or ""),
                "text": str(entry.get("text") or "").strip(),
                "final": bool(entry.get("finished", True)),
            }
            for entry in self._transcript
            if str(entry.get("text") or "").strip()
        ]
        if not turns:
            self._transcript_persisted = True
            return None
        log_path = self._resolve_transcript_log_path()
        if log_path is None:
            self._transcript_persisted = True
            return None
        record = {
            "session_id": self.session_id,
            "principal": self.principal_key,
            "model": self.cfg.model,
            "location": self.cfg.location,
            "voice": self.voice,
            "language_hint": self.language_hint,
            "started_at": self._started_wall,
            "ended_at": datetime.now(_STOCKHOLM_TZ).isoformat(timespec="seconds"),
            "duration_seconds": round(max(0.0, time.monotonic() - self._started_at), 2),
            "turns": turns,
            "captured_tasks": sorted(self._captured_titles),
            "audio_chunks_in": self._audio_chunks_in,
            "audio_bytes_out": self._audio_bytes_out,
        }
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(log_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._transcript_persisted = True
            return log_path
        except Exception as exc:
            logger.warning(
                "Gemini Live transcript persist failed (session=%s): %s",
                self.session_id,
                sanitize_error_message(exc),
            )
            return None

    async def _send_client_json(self, payload: Dict[str, Any]) -> None:
        if self._closed.is_set():
            return
        async with self._client_send_lock:
            try:
                await self.client_ws.send_json(payload)
            except Exception:
                self._closed.set()

    async def _send_client_bytes(self, data: bytes) -> None:
        if self._closed.is_set() or not data:
            return
        async with self._client_send_lock:
            try:
                await self.client_ws.send_bytes(data)
                self._audio_bytes_out += len(data)
            except Exception:
                self._closed.set()

    async def _send_vertex_json(self, payload: Dict[str, Any]) -> None:
        ws = self._vertex_ws
        if ws is None or self._closed.is_set():
            return
        async with self._vertex_send_lock:
            if self._vertex_ws is None:
                return
            await self._vertex_ws.send(json.dumps(payload, ensure_ascii=False))

    def _recent_transcript_text(self, max_entries: int = 10) -> str:
        lines = []
        for item in self._transcript[-max_entries:]:
            role = "Emir" if item.get("role") == "user" else DEFAULT_ASSISTANT_NAME
            txt = item.get("text", "").strip()
            if txt:
                lines.append(f"{role}: {txt}")
        return "\n".join(lines)

    async def _connect_vertex(self, *, resuming: bool = False) -> bool:
        token, project_id = await asyncio.to_thread(self._auth_resolver, self.cfg)
        if not token or not project_id:
            await self._send_client_json({
                "type": "error",
                "code": "vertex_auth_unavailable",
                "message": "Vertex AI credentials are not available on the host.",
            })
            return False

        uri = build_vertex_ws_url(self.cfg.location, self.cfg.api_version)
        try:
            vws = await self._vertex_connector(uri, token)
        except Exception as exc:
            logger.warning("Vertex Gemini Live connect failed: %s", sanitize_error_message(exc))
            await self._send_client_json({
                "type": "error",
                "code": "vertex_connect_failed",
                "message": sanitize_error_message(exc, "Failed to connect to Vertex Gemini Live"),
            })
            return False

        if _supports_kwarg(self._system_instruction_builder, "desktop_mode"):
            instruction_text = await asyncio.to_thread(
                self._system_instruction_builder,
                self.language_hint,
                desktop_mode=self.desktop_mode,
            )
        else:
            instruction_text = await asyncio.to_thread(self._system_instruction_builder, self.language_hint)
        setup_msg = build_setup_message(
            project_id=project_id,
            cfg=self.cfg,
            voice=self.voice,
            language_hint=self.language_hint,
            resumption_handle=self._resumption_handle if resuming else None,
            desktop_mode=self.desktop_mode,
            system_instruction=instruction_text,
        )
        try:
            await vws.send(json.dumps(setup_msg, ensure_ascii=False))
            first_raw = await asyncio.wait_for(vws.recv(), timeout=15.0)
            first_msg = json.loads(first_raw) if isinstance(first_raw, (str, bytes)) else {}
        except Exception as exc:
            with contextlib.suppress(Exception):
                await vws.close()
            logger.warning("Vertex Gemini Live setup failed: %s", sanitize_error_message(exc))
            await self._send_client_json({
                "type": "error",
                "code": "vertex_setup_failed",
                "message": sanitize_error_message(exc, "Vertex Gemini Live setup failed"),
            })
            return False

        if "setupComplete" not in first_msg:
            with contextlib.suppress(Exception):
                await vws.close()
            await self._send_client_json({
                "type": "error",
                "code": "vertex_setup_rejected",
                "message": "Vertex Gemini Live did not acknowledge session setup.",
            })
            return False

        self._vertex_ws = vws
        self._vertex_ready.set()
        self._vertex_connected_at = time.monotonic()
        self._last_activity_at = self._vertex_connected_at
        if not resuming:
            await self._send_client_json({
                "type": "ready",
                "session_id": self.session_id,
                "model": self.cfg.model,
                "location": self.cfg.location,
                "voice": self.voice,
                "desktop_mode": self.desktop_mode,
                "input_sample_rate": 16000,
                "output_sample_rate": 24000,
            })
        else:
            await self._send_client_json({"type": "resumed", "session_id": self.session_id})
        return True

    async def _handle_tool_call(self, fn_call: Dict[str, Any]) -> None:
        call_id = str(fn_call.get("id") or uuid.uuid4().hex[:8])
        name = str(fn_call.get("name") or "").strip()
        raw_args = fn_call.get("args")
        args: Dict[str, Any] = raw_args if isinstance(raw_args, dict) else {}

        # Guard against duplicate call_id overwriting an in-flight task/future (F-05).
        existing_task = self._tool_tasks.pop(call_id, None)
        if existing_task is not None and not existing_task.done():
            existing_task.cancel()
        existing_fut = self._pending_client_tools.pop(call_id, None)
        if existing_fut is not None and not existing_fut.done():
            existing_fut.cancel()

        summary = str(
            args.get("title") or args.get("request") or args.get("query") or name
        ).strip()[:120]
        await self._send_client_json({
            "type": "tool_start",
            "call_id": call_id,
            "name": name,
            "summary": summary,
        })

        async def _execute() -> None:
            ok = True
            response_payload: Dict[str, Any]
            try:
                if name == "capture_task":
                    raw_title = str(args.get("title") or "").strip()
                    norm_title = re.sub(r"\s+", " ", raw_title.lower())
                    if self._live_capture_count >= MAX_LIVE_CAPTURES_PER_SESSION:
                        ok = False
                        response_payload = {"ok": False, "error": "Session capture limit reached."}
                    elif norm_title and any(
                        c and (c == norm_title or c in norm_title or norm_title in c)
                        for c in (re.sub(r"\s+", " ", t.strip().lower()) for t in self._captured_titles)
                    ):
                        ok = True
                        response_payload = {"ok": True, "dedup": True, "title": raw_title}
                    else:
                        # Reserve the slot synchronously before yielding to the worker thread
                        # so concurrent capture_task bursts cannot bypass the session cap.
                        self._live_capture_count += 1
                        if raw_title:
                            self._captured_titles.add(raw_title)
                        res = await asyncio.to_thread(
                            self._capture_poster,
                            title=raw_title,
                            detail=str(args.get("detail") or ""),
                            due=str(args.get("due") or ""),
                            category=str(args.get("category") or "todo"),
                            session_id=self.session_id,
                            companion_url=self.cfg.companion_url,
                        )
                        ok = bool(res.get("ok"))
                        if ok and res.get("title"):
                            self._captured_titles.add(str(res["title"]))
                            await self._send_client_json({
                                "type": "ambient_captured",
                                "id": res.get("id", ""),
                                "title": res.get("title", ""),
                                "detail": res.get("detail", ""),
                                "category": res.get("category", "todo"),
                                "dedup": bool(res.get("dedup", False)),
                            })
                        elif not ok:
                            self._live_capture_count = max(0, self._live_capture_count - 1)
                            self._captured_titles.discard(raw_title)
                        response_payload = res
                elif name == "recall_memory":
                    res = await asyncio.to_thread(
                        self._memory_recaller,
                        str(args.get("query") or ""),
                    )
                    ok = bool(res.get("ok"))
                    response_payload = {"summary": res.get("summary", ""), "count": len(res.get("hits") or [])}
                elif name == "hermes_ask":
                    async with self._hermes_ask_sem:
                        delegation_kwargs: Dict[str, Any] = {
                            "recent_transcript": self._recent_transcript_text(),
                            "timeout_s": self.cfg.hermes_ask_timeout_seconds,
                        }
                        if _supports_kwarg(self._delegation_runner, "desktop_mode"):
                            delegation_kwargs["desktop_mode"] = self.desktop_mode
                        res = await self._delegation_runner(
                            str(args.get("request") or ""),
                            **delegation_kwargs,
                        )
                    ok = bool(res.get("ok"))
                    response_payload = {"ok": ok, "result": res.get("answer", "")}
                elif name in _CLIENT_RELAY_TOOLS:
                    if not self.desktop_mode:
                        ok = False
                        response_payload = {"ok": False, "error": "Desktop mode is not enabled for this session."}
                    elif self._human_brake_active:
                        ok = False
                        response_payload = {
                            "ok": False,
                            "aborted_by_human": True,
                            "error": "Human brake is engaged; wait for Emir to resume control.",
                        }
                    else:
                        enforced_args = _enforce_destructive_policy(name, args)
                        loop = asyncio.get_running_loop()
                        fut: asyncio.Future[Dict[str, Any]] = loop.create_future()
                        self._pending_client_tools[call_id] = fut
                        try:
                            await self._send_client_json({
                                "type": "client_tool_request",
                                "call_id": call_id,
                                "name": name,
                                "args": enforced_args,
                            })
                            res = await asyncio.wait_for(
                                fut,
                                timeout=self.cfg.client_tool_timeout_seconds,
                            )
                            ok = bool(res.get("ok", True))
                            response_payload = res if isinstance(res, dict) else {"ok": ok, "result": res}
                        except asyncio.TimeoutError:
                            ok = False
                            response_payload = {
                                "ok": False,
                                "error": "Desktop client timed out before returning action result.",
                            }
                        finally:
                            self._pending_client_tools.pop(call_id, None)
                else:
                    ok = False
                    response_payload = {"ok": False, "error": f"Unknown tool: {name}"}
            except asyncio.CancelledError:
                await self._send_client_json({
                    "type": "tool_done",
                    "call_id": call_id,
                    "name": name,
                    "ok": False,
                    "cancelled": True,
                })
                raise
            except Exception as exc:
                ok = False
                response_payload = {"ok": False, "error": sanitize_error_message(exc)}
            finally:
                if self._tool_tasks.get(call_id) is asyncio.current_task():
                    self._tool_tasks.pop(call_id, None)

            await self._send_client_json({
                "type": "tool_done",
                "call_id": call_id,
                "name": name,
                "ok": ok,
            })
            if not self._closed.is_set():
                # Wait briefly if Vertex is mid-sessionResumption (goAway) so the
                # completed toolResponse is not silently dropped (F-05).
                if not self._vertex_ready.is_set():
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(self._vertex_ready.wait(), timeout=15.0)
                if not self._closed.is_set() and self._vertex_ws is not None:
                    with contextlib.suppress(Exception):
                        await self._send_vertex_json({
                            "toolResponse": {
                                "functionResponses": [
                                    {
                                        "id": call_id,
                                        "name": name,
                                        "response": response_payload,
                                    }
                                ]
                            }
                        })

        task = asyncio.create_task(_execute())
        self._tool_tasks[call_id] = task

    async def _handle_vertex_message(self, data: Dict[str, Any]) -> bool:
        """Process one JSON message from Vertex. Return True if reconnect/resume needed."""
        self._last_activity_at = time.monotonic()

        # 1. Session resumption handle update
        resumption = data.get("sessionResumptionUpdate")
        if isinstance(resumption, dict):
            new_handle = resumption.get("newHandle")
            if new_handle and resumption.get("resumable", True):
                self._resumption_handle = str(new_handle)

        # 2. GoAway notice before 10-minute Vertex connection expiry
        if "goAway" in data:
            # R2-B3: Immediately clear _vertex_ready so any in-flight tool finishing
            # during the goAway window waits for the resumed Vertex socket instead of
            # writing toolResponse onto the dying socket.
            self._vertex_ready.clear()
            await self._send_client_json({"type": "resuming"})
            return True

        # 3. Server content: audio PCM, transcriptions, barge-in, turnComplete
        server_content = data.get("serverContent")
        if isinstance(server_content, dict):
            if server_content.get("interrupted"):
                self._seal_transcript()
                await self._send_client_json({"type": "interrupted"})

            in_tx = server_content.get("inputTranscription")
            if isinstance(in_tx, dict) and in_tx.get("text"):
                txt = str(in_tx["text"])
                finished = bool(in_tx.get("finished", False))
                self._record_transcript("user", txt, finished=finished)
                await self._send_client_json({
                    "type": "transcript",
                    "role": "user",
                    "text": txt,
                    "final": finished,
                })

            out_tx = server_content.get("outputTranscription")
            if isinstance(out_tx, dict) and out_tx.get("text"):
                txt = str(out_tx["text"])
                finished = bool(out_tx.get("finished", False))
                self._record_transcript("assistant", txt, finished=finished)
                await self._send_client_json({
                    "type": "transcript",
                    "role": "assistant",
                    "text": txt,
                    "final": finished,
                })

            model_turn = server_content.get("modelTurn")
            if isinstance(model_turn, dict):
                for part in model_turn.get("parts") or []:
                    if not isinstance(part, dict):
                        continue
                    inline = part.get("inlineData")
                    if isinstance(inline, dict) and inline.get("data"):
                        try:
                            pcm = base64.b64decode(inline["data"])
                            await self._send_client_bytes(pcm)
                        except Exception:
                            pass

            if server_content.get("turnComplete"):
                self._seal_transcript()
                await self._send_client_json({"type": "turn_complete"})

        # 4. Tool calls & cancellations
        tool_call = data.get("toolCall")
        if isinstance(tool_call, dict):
            for fn_call in tool_call.get("functionCalls") or []:
                if isinstance(fn_call, dict):
                    await self._handle_tool_call(fn_call)

        tool_cancel = data.get("toolCallCancellation")
        if isinstance(tool_cancel, dict):
            for cid in tool_cancel.get("ids") or []:
                cid_str = str(cid)
                fut = self._pending_client_tools.pop(cid_str, None)
                if fut is not None and not fut.done():
                    fut.cancel()
                    await self._send_client_json({
                        "type": "client_tool_cancel",
                        "call_id": cid_str,
                    })
                task = self._tool_tasks.pop(cid_str, None)
                if task and not task.done():
                    task.cancel()

        return False

    async def _try_resume_vertex(self, vws: Any, *, planned: bool) -> bool:
        """Attempt bounded session resumption with backoff to prevent infinite reconnect storms."""
        # Reset failure counter if the previous connection stayed healthy for >= 30s.
        if self._vertex_connected_at and (time.monotonic() - self._vertex_connected_at) >= 30.0:
            self._resumption_failures = 0
        self._resumption_failures += 1
        self._vertex_ready.clear()
        with contextlib.suppress(Exception):
            await vws.close()
        self._vertex_ws = None
        if self._resumption_failures > MAX_VERTEX_RESUMPTIONS:
            await self._send_client_json({
                "type": "error",
                "code": "vertex_resume_exhausted",
                "message": "Voice session could not resume after repeated upstream disconnects.",
            })
            return False
        if not planned:
            delay = min(8.0, 0.5 * (2 ** (self._resumption_failures - 1)))
            await asyncio.sleep(delay)
        if self._closed.is_set():
            return False
        return await self._connect_vertex(resuming=bool(self._resumption_handle))

    async def _pump_vertex_to_client(self) -> None:
        while not self._closed.is_set():
            vws = self._vertex_ws
            if vws is None:
                break
            try:
                raw = await vws.recv()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if self._closed.is_set():
                    break
                if self._resumption_handle:
                    logger.info("Vertex Gemini Live upstream closed; transparently resuming session=%s", self.session_id)
                    await self._send_client_json({"type": "resuming"})
                    if await self._try_resume_vertex(vws, planned=False):
                        continue
                    self._closed.set()
                    break
                await self._send_client_json({
                    "type": "error",
                    "code": "vertex_disconnected",
                    "message": sanitize_error_message(exc, "Voice connection closed by Vertex"),
                })
                self._closed.set()
                break

            try:
                payload = json.loads(raw) if isinstance(raw, (str, bytes)) else {}
            except Exception:
                continue
            if not isinstance(payload, dict):
                continue

            should_resume = await self._handle_vertex_message(payload)
            if should_resume and not self._closed.is_set():
                if not await self._try_resume_vertex(vws, planned=True):
                    self._closed.set()
                    break

    async def _handle_video_frame(self, frame: Dict[str, Any]) -> None:
        """Validate, change-gate, rate-limit, and forward a client desktop JPEG frame to Vertex."""
        if not self.desktop_mode:
            await self._send_client_json({
                "type": "video_frame_rejected",
                "reason": "desktop_mode_disabled",
            })
            return

        if self._human_brake_active:
            self._video_frames_skipped += 1
            await self._send_client_json({
                "type": "video_frame_rejected",
                "reason": "human_brake_active",
            })
            return

        if self._video_budget_paused or self._video_frames_sent >= self.cfg.video_session_max_frames:
            self._video_budget_paused = True
            self._video_frames_skipped += 1
            await self._send_client_json({
                "type": "video_paused",
                "reason": "budget_exhausted",
                "frames_sent": self._video_frames_sent,
                "max_frames": self.cfg.video_session_max_frames,
            })
            return

        mode = str(frame.get("mode") or "ambient").strip().lower()
        if mode not in ("ambient", "grounding"):
            await self._send_client_json({
                "type": "video_frame_rejected",
                "reason": "invalid_mode",
            })
            return

        b64_data = str(frame.get("data") or "").strip()
        if not b64_data:
            await self._send_client_json({
                "type": "video_frame_rejected",
                "reason": "empty_frame",
            })
            return

        try:
            raw = base64.b64decode(b64_data, validate=True)
        except Exception:
            await self._send_client_json({
                "type": "video_frame_rejected",
                "reason": "invalid_base64",
            })
            return

        if len(raw) > self.cfg.video_max_bytes:
            await self._send_client_json({
                "type": "video_frame_rejected",
                "reason": "frame_too_large",
                "bytes": len(raw),
                "max_bytes": self.cfg.video_max_bytes,
            })
            return

        if not raw.startswith(_JPEG_MAGIC):
            await self._send_client_json({
                "type": "video_frame_rejected",
                "reason": "invalid_jpeg",
            })
            return

        # Always derive frame_hash server-side from decoded JPEG bytes so a client
        # cannot spoof hashes to bypass change-gating or poison the dedup cache (F-06).
        frame_hash = hashlib.sha256(raw).hexdigest()[:16]
        now = time.monotonic()

        if mode == "ambient":
            if self._last_video_hash == frame_hash:
                self._video_frames_skipped += 1
                await self._send_client_json({
                    "type": "video_frame_skipped",
                    "reason": "unchanged",
                    "frame_hash": frame_hash,
                })
                return
            min_interval = 1.0 / max(0.2, self.cfg.video_max_fps)
            if self._last_ambient_video_at and (now - self._last_ambient_video_at) < min_interval:
                self._video_frames_skipped += 1
                await self._send_client_json({
                    "type": "video_frame_skipped",
                    "reason": "rate_limited",
                    "frame_hash": frame_hash,
                })
                return
            self._last_ambient_video_at = now
            self._last_video_hash = frame_hash
            await self._send_vertex_json({
                "realtimeInput": {
                    "video": {
                        "mimeType": "image/jpeg",
                        "data": b64_data,
                    }
                }
            })
        else:
            min_grounding_interval = 1.0 / max(0.2, self.cfg.grounding_max_fps)
            if self._last_grounding_video_at and (now - self._last_grounding_video_at) < min_grounding_interval:
                self._video_frames_skipped += 1
                await self._send_client_json({
                    "type": "video_frame_skipped",
                    "reason": "rate_limited",
                    "frame_hash": frame_hash,
                })
                return
            self._last_grounding_video_at = now
            self._last_video_hash = frame_hash
            parts: List[Dict[str, Any]] = [
                {"inlineData": {"mimeType": "image/jpeg", "data": b64_data}}
            ]
            prompt = str(frame.get("prompt") or "").strip()
            if prompt:
                parts.append({"text": prompt})
            await self._send_vertex_json({
                "clientContent": {
                    "turns": [{"role": "user", "parts": parts}],
                    "turnComplete": bool(frame.get("turn_complete", True)),
                }
            })

        self._video_frames_sent += 1
        max_frames = self.cfg.video_session_max_frames
        if not self._video_budget_warned and self._video_frames_sent >= int(max_frames * 0.8):
            self._video_budget_warned = True
            await self._send_client_json({
                "type": "video_budget_warning",
                "frames_sent": self._video_frames_sent,
                "max_frames": max_frames,
            })
        if self._video_frames_sent >= max_frames:
            self._video_budget_paused = True
            await self._send_client_json({
                "type": "video_paused",
                "reason": "budget_exhausted",
                "frames_sent": self._video_frames_sent,
                "max_frames": max_frames,
            })

    async def _handle_human_brake(self, reason: str) -> None:
        """Immediately halt all pending client-relayed desktop actions and notify Vertex."""
        self._human_brake_active = True
        aborted_ids: List[str] = []
        for cid, fut in list(self._pending_client_tools.items()):
            if not fut.done():
                fut.set_result({
                    "ok": False,
                    "aborted_by_human": True,
                    "reason": reason or "physical_esc",
                })
                aborted_ids.append(cid)
        await self._send_client_json({
            "type": "brake_acknowledged",
            "reason": reason or "physical_esc",
            "aborted_calls": aborted_ids,
        })

    async def _pump_client_to_vertex(self) -> None:
        while not self._closed.is_set():
            try:
                msg = await self.client_ws.receive()
            except asyncio.CancelledError:
                raise
            except Exception:
                self._closed.set()
                break

            if msg.get("type") == "websocket.disconnect":
                self._closed.set()
                break

            pcm_bytes = msg.get("bytes")
            if pcm_bytes:
                if self._muted:
                    continue
                self._audio_chunks_in += 1
                self._last_activity_at = time.monotonic()
                b64 = base64.b64encode(pcm_bytes).decode("ascii")
                try:
                    await self._send_vertex_json({
                        "realtimeInput": {
                            "audio": {
                                "mimeType": "audio/pcm;rate=16000",
                                "data": b64,
                            }
                        }
                    })
                except Exception:
                    # Upstream reconnect loop will recover or close cleanly
                    pass
                continue

            text_frame = msg.get("text")
            if not text_frame:
                continue
            try:
                frame = json.loads(text_frame)
            except Exception:
                continue
            if not isinstance(frame, dict):
                continue

            ftype = str(frame.get("type") or "").strip().lower()
            self._last_activity_at = time.monotonic()
            if ftype == "ping":
                await self._send_client_json({"type": "pong"})
            elif ftype == "mute":
                self._muted = bool(frame.get("muted", False))
            elif ftype == "text":
                txt = str(frame.get("text") or "").strip()
                if txt:
                    self._record_transcript("user", txt, finished=True)
                    await self._send_vertex_json({
                        "clientContent": {
                            "turns": [{"role": "user", "parts": [{"text": txt}]}],
                            "turnComplete": True,
                        }
                    })
            elif ftype == "activity_start":
                await self._send_vertex_json({"realtimeInput": {"activityStart": {}}})
            elif ftype == "activity_end":
                await self._send_vertex_json({"realtimeInput": {"activityEnd": {}}})
            elif ftype == "video_frame":
                await self._handle_video_frame(frame)
            elif ftype == "client_tool_result":
                cid = str(frame.get("call_id") or "").strip()
                fut = self._pending_client_tools.get(cid)
                if fut is not None and not fut.done():
                    raw_res = frame.get("result")
                    payload: Dict[str, Any] = (
                        dict(raw_res) if isinstance(raw_res, dict) else {"result": raw_res}
                    )
                    # Fail-closed ok resolution: explicit False at either envelope or
                    # inner payload wins so a failed client action can never report ok=True (F-08).
                    top_ok = frame.get("ok")
                    inner_ok = payload.get("ok")
                    resolved_ok = (top_ok is not False) and (inner_ok is not False) and bool(
                        top_ok if top_ok is not None else (inner_ok if inner_ok is not None else True)
                    )
                    payload["ok"] = resolved_ok
                    try:
                        encoded_len = len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
                    except Exception:
                        encoded_len = DEFAULT_CLIENT_TOOL_RESULT_MAX_BYTES + 1
                    if encoded_len > DEFAULT_CLIENT_TOOL_RESULT_MAX_BYTES:
                        payload = {
                            "ok": False,
                            "error": "client_tool_result_too_large",
                            "bytes": encoded_len,
                            "max_bytes": DEFAULT_CLIENT_TOOL_RESULT_MAX_BYTES,
                        }
                    fut.set_result(payload)
            elif ftype == "human_brake":
                await self._handle_human_brake(str(frame.get("reason") or "physical_esc"))
            elif ftype == "brake_clear":
                self._human_brake_active = False
                await self._send_client_json({"type": "brake_cleared"})
            elif ftype == "end":
                self._closed.set()
                break

    async def _watchdog(self) -> None:
        while not self._closed.is_set():
            await asyncio.sleep(5.0)
            now = time.monotonic()
            if (now - self._started_at) >= self.cfg.max_session_seconds:
                await self._send_client_json({
                    "type": "session_ended",
                    "reason": "max_duration",
                })
                self._closed.set()
                return
            if (now - self._last_activity_at) >= self.cfg.idle_pause_seconds and not self._tool_tasks:
                await self._send_client_json({
                    "type": "session_ended",
                    "reason": "idle_timeout",
                })
                self._closed.set()
                return

    async def force_close(self, reason: str = "replaced") -> None:
        """Tear down this session (e.g. superseded by a newer session from the same user)."""
        if not self._closed.is_set():
            await self._send_client_json({"type": "session_ended", "reason": reason})
            self._closed.set()
        if self._vertex_ws is not None:
            with contextlib.suppress(Exception):
                await self._vertex_ws.close()
        with contextlib.suppress(Exception):
            await self.client_ws.close(code=1000, reason=reason)

    async def _finalize_ambient_extraction(self) -> None:
        if not self.cfg.ambient_extraction or not self._transcript:
            return
        missed = extract_ambient_commitments(self._transcript, self._captured_titles)
        for title in missed:
            await asyncio.to_thread(
                self._capture_poster,
                title=title,
                detail="Captured automatically from Hermes Talk",
                category="followup",
                session_id=self.session_id,
                source="hermes-voice-live-ambient",
                companion_url=self.cfg.companion_url,
            )

    async def run(self) -> None:
        """Run the full lifecycle of a Gemini Live session until close."""
        fence = _try_acquire_retirement_fence()
        if fence is False:
            await self._send_client_json({
                "type": "server_retiring",
                "message": "Backend is retiring for update; reconnect to fresh backend.",
            })
            with contextlib.suppress(Exception):
                await self.client_ws.close(code=1001, reason="server_retiring")
            return

        sessions_lock = _get_active_sessions_lock()
        registered = False
        try:
            previous: Optional[GeminiLiveSession] = None
            conflict_other_surface = False
            async with sessions_lock:
                existing = _ACTIVE_SESSIONS.get(self.principal_key)
                if (
                    existing is not None
                    and existing is not self
                    and existing.desktop_mode != self.desktop_mode
                    and not self.replace_other_surface
                ):
                    conflict_other_surface = True
                else:
                    previous = existing
                    _ACTIVE_SESSIONS[self.principal_key] = self
                    registered = True

            if conflict_other_surface:
                await self._send_client_json({
                    "type": "error",
                    "code": "session_conflict",
                    "message": "Another live session surface is active for this profile; pass replace=1 to take over.",
                })
                with contextlib.suppress(Exception):
                    await self.client_ws.close(code=4409, reason="session_conflict")
                return

            if previous is not None and previous is not self:
                with contextlib.suppress(Exception):
                    await previous.force_close("superseded")

            if not await self._connect_vertex(resuming=False):
                return

            vertex_task = asyncio.create_task(self._pump_vertex_to_client())
            client_task = asyncio.create_task(self._pump_client_to_vertex())
            watch_task = asyncio.create_task(self._watchdog())
            tasks = [vertex_task, client_task, watch_task]
            try:
                await self._closed.wait()
            finally:
                for t in tasks:
                    if not t.done():
                        t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            self._closed.set()
            self._vertex_ready.set()
            for fut in list(self._pending_client_tools.values()):
                if not fut.done():
                    fut.cancel()
            self._pending_client_tools.clear()
            for task in list(self._tool_tasks.values()):
                if not task.done():
                    task.cancel()
            if self._tool_tasks:
                await asyncio.gather(*self._tool_tasks.values(), return_exceptions=True)
            self._tool_tasks.clear()
            if self._vertex_ws is not None:
                with contextlib.suppress(Exception):
                    await self._vertex_ws.close()
                self._vertex_ws = None
            if registered:
                # Shield cleanup from cancellation so _ACTIVE_SESSIONS NEVER leaks (R2-B1)
                if _ACTIVE_SESSIONS.get(self.principal_key) is self:
                    _ACTIVE_SESSIONS.pop(self.principal_key, None)
            if fence is not None:
                with contextlib.suppress(Exception):
                    fence.release(bind_thread=False)
            with contextlib.suppress(Exception):
                await self._finalize_ambient_extraction()
            with contextlib.suppress(Exception):
                self._persist_transcript()
            with contextlib.suppress(Exception):
                await self.client_ws.close()
