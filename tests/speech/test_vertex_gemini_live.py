"""Unit & contract tests for the Vertex AI Gemini Live bidirectional voice bridge."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any, Dict, List

import pytest

from speech.voice.vertex_gemini_live import (
    DEFAULT_GEMINI_LIVE_LOCATION,
    DEFAULT_GEMINI_LIVE_MODEL,
    DEFAULT_GEMINI_LIVE_VOICE,
    GeminiLiveConfig,
    GeminiLiveSession,
    build_setup_message,
    build_vertex_model_resource,
    build_vertex_ws_url,
    extract_ambient_commitments,
    normalize_voice_name,
    sanitize_error_message,
)


class FakeClientWebSocket:
    def __init__(self, incoming: List[Dict[str, Any]]) -> None:
        self._in: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()
        for msg in incoming:
            self._in.put_nowait(msg)
        self.sent_json: List[Dict[str, Any]] = []
        self.sent_bytes: List[bytes] = []
        self.closed_codes: List[int] = []

    def push(self, msg: Dict[str, Any]) -> None:
        self._in.put_nowait(msg)

    async def receive(self) -> Dict[str, Any]:
        return await self._in.get()

    async def send_json(self, data: Dict[str, Any]) -> None:
        self.sent_json.append(data)

    async def send_bytes(self, data: bytes) -> None:
        self.sent_bytes.append(data)

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed_codes.append(code)


class FakeVertexWebSocket:
    def __init__(self, script: List[Dict[str, Any]], *, close_after_script: bool = False) -> None:
        self._script: asyncio.Queue[Any] = asyncio.Queue()
        for item in script:
            self._script.put_nowait(item)
        if close_after_script:
            self._script.put_nowait(StopAsyncIteration())
        self.sent: List[Dict[str, Any]] = []
        self.closed = False

    def push(self, payload: Dict[str, Any]) -> None:
        self._script.put_nowait(payload)

    async def send(self, text: str) -> None:
        self.sent.append(json.loads(text))

    async def recv(self) -> str:
        item = await self._script.get()
        if isinstance(item, BaseException):
            raise item
        return json.dumps(item)

    async def close(self) -> None:
        self.closed = True


def test_vertex_ws_url_routing():
    assert build_vertex_ws_url("eu", "v1") == (
        "wss://aiplatform.eu.rep.googleapis.com/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent"
    )
    assert build_vertex_ws_url("us", "v1beta1") == (
        "wss://aiplatform.us.rep.googleapis.com/ws/google.cloud.aiplatform.v1beta1.LlmBidiService/BidiGenerateContent"
    )
    assert build_vertex_ws_url("europe-west4", "v1") == (
        "wss://europe-west4-aiplatform.googleapis.com/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent"
    )
    assert build_vertex_model_resource("uop-atlas", "eu", "gemini-3.8-live") == (
        "projects/uop-atlas/locations/eu/publishers/google/models/gemini-3.8-live"
    )


def test_voice_normalization_and_error_redaction():
    assert normalize_voice_name("aoede") == "Aoede"
    assert normalize_voice_name("KORE") == "Kore"
    assert normalize_voice_name("not-a-real-voice") == DEFAULT_GEMINI_LIVE_VOICE
    synthetic_bearer = "Bearer " + "sampleTokenValue1234567890"
    redacted = sanitize_error_message(f"HTTP 401 {synthetic_bearer} failed")
    assert "sampleTokenValue" not in redacted
    assert "[REDACTED]" in redacted


def test_setup_message_contains_cost_and_resumption_guards():
    cfg = GeminiLiveConfig()
    msg = build_setup_message(project_id="uop-atlas", cfg=cfg, voice="Kore", language_hint="sv")
    setup = msg["setup"]
    assert setup["model"].endswith(f"/models/{DEFAULT_GEMINI_LIVE_MODEL}")
    assert f"/locations/{DEFAULT_GEMINI_LIVE_LOCATION}/" in setup["model"]
    assert setup["generationConfig"]["responseModalities"] == ["AUDIO"]
    assert setup["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"] == "Kore"
    assert setup["contextWindowCompression"]["triggerTokens"] == "32000"
    assert setup["contextWindowCompression"]["slidingWindow"]["targetTokens"] == "16000"
    assert setup["sessionResumption"] == {}
    tool_names = {d["name"] for d in setup["tools"][0]["functionDeclarations"]}
    assert tool_names == {"capture_task", "recall_memory", "hermes_ask"}

    resumed = build_setup_message(project_id="uop-atlas", cfg=cfg, resumption_handle="handle-xyz")
    assert resumed["setup"]["sessionResumption"] == {"handle": "handle-xyz"}


def test_extract_ambient_commitments_dedups_and_ignores_chitchat():
    transcript = [
        {"role": "user", "text": "Hej Hermes, läget?"},
        {"role": "assistant", "text": "Hej Emir, allt lugnt!"},
        {"role": "user", "text": "Påminn mig att ringa Jacob Hansen imorgon klockan tio."},
        {"role": "user", "text": "Remind me to check the Svea invoice refund on Monday."},
        {"role": "user", "text": "Påminn mig att ringa Jacob Hansen imorgon klockan tio."},
    ]
    extracted = extract_ambient_commitments(
        transcript,
        already_captured_titles={"check the svea invoice refund"},
    )
    assert len(extracted) == 1
    assert "Jacob Hansen" in extracted[0]


@pytest.mark.asyncio
async def test_session_streams_audio_barge_in_and_tools():
    pcm_in = b"\x01\x02" * 160
    pcm_out = b"\x03\x04" * 240
    client_ws = FakeClientWebSocket([
        {"type": "websocket.receive", "bytes": pcm_in},
        {"type": "websocket.receive", "text": json.dumps({"type": "ping"})},
    ])
    fake_vertex = FakeVertexWebSocket([
        {"setupComplete": {}},
        {"sessionResumptionUpdate": {"newHandle": "h-001", "resumable": True}},
        {
            "serverContent": {
                "inputTranscription": {"text": "Lägg till att ringa Celina", "finished": True},
                "modelTurn": {
                    "parts": [{"inlineData": {"mimeType": "audio/pcm;rate=24000", "data": base64.b64encode(pcm_out).decode()}}]
                },
                "outputTranscription": {"text": "Fixat, lagt i Today.", "finished": True},
            }
        },
        {
            "toolCall": {
                "functionCalls": [
                    {
                        "id": "call-1",
                        "name": "capture_task",
                        "args": {"title": "Ringa Celina", "category": "followup"},
                    }
                ]
            }
        },
        {"serverContent": {"interrupted": True}},
        {"serverContent": {"turnComplete": True}},
    ])

    captured_calls: List[Dict[str, Any]] = []

    def fake_capture(**kwargs: Any) -> Dict[str, Any]:
        captured_calls.append(kwargs)
        return {
            "ok": True,
            "id": "voice-abc123",
            "title": kwargs["title"],
            "detail": kwargs.get("detail", ""),
            "category": kwargs.get("category", "todo"),
            "dedup": False,
        }

    async def fake_connect(uri: str, token: str):
        assert "aiplatform.eu.rep.googleapis.com" in uri
        assert token == "fake-oauth-token"
        return fake_vertex

    session = GeminiLiveSession(
        client_ws,
        cfg=GeminiLiveConfig(ambient_extraction=False, idle_pause_seconds=60),
        principal_key="test:emir",
        auth_resolver=lambda _cfg: ("fake-oauth-token", "uop-atlas"),
        vertex_connector=fake_connect,
        capture_poster=fake_capture,
    )

    run_task = asyncio.create_task(session.run())
    for _ in range(50):
        types = [m.get("type") for m in client_ws.sent_json]
        has_tool_resp = any("toolResponse" in m for m in fake_vertex.sent)
        if "ready" in types and "ambient_captured" in types and "interrupted" in types and "turn_complete" in types and has_tool_resp:
            break
        await asyncio.sleep(0.02)

    client_ws.push({"type": "websocket.receive", "text": json.dumps({"type": "end"})})
    await asyncio.wait_for(run_task, timeout=3.0)

    types = [m.get("type") for m in client_ws.sent_json]
    assert "ready" in types
    assert "pong" in types
    assert "ambient_captured" in types
    assert "interrupted" in types
    assert "turn_complete" in types
    assert client_ws.sent_bytes == [pcm_out]
    assert len(captured_calls) == 1
    assert captured_calls[0]["title"] == "Ringa Celina"
    assert any("realtimeInput" in m for m in fake_vertex.sent)


@pytest.mark.asyncio
async def test_session_transparent_resumption_on_go_away():
    client_ws = FakeClientWebSocket([])
    conn1 = FakeVertexWebSocket([
        {"setupComplete": {}},
        {"sessionResumptionUpdate": {"newHandle": "resume-token-99", "resumable": True}},
        {"goAway": {"timeLeft": "5s"}},
    ])
    conn2 = FakeVertexWebSocket([
        {"setupComplete": {}},
        {"serverContent": {"turnComplete": True}},
    ])
    conns = [conn1, conn2]

    async def fake_connect(_uri: str, _token: str):
        return conns.pop(0)

    session = GeminiLiveSession(
        client_ws,
        cfg=GeminiLiveConfig(ambient_extraction=False, idle_pause_seconds=60),
        principal_key="test:resume",
        auth_resolver=lambda _cfg: ("tok", "uop-atlas"),
        vertex_connector=fake_connect,
    )
    run_task = asyncio.create_task(session.run())
    for _ in range(50):
        types = [m.get("type") for m in client_ws.sent_json]
        if "resuming" in types and "resumed" in types and "turn_complete" in types:
            break
        await asyncio.sleep(0.02)

    client_ws.push({"type": "websocket.receive", "text": json.dumps({"type": "end"})})
    await asyncio.wait_for(run_task, timeout=3.0)

    types = [m.get("type") for m in client_ws.sent_json]
    assert "resuming" in types
    assert "resumed" in types
    assert conn2.sent[0]["setup"]["sessionResumption"] == {"handle": "resume-token-99"}


@pytest.mark.asyncio
async def test_session_fails_closed_when_vertex_credentials_missing():
    client_ws = FakeClientWebSocket([])
    session = GeminiLiveSession(
        client_ws,
        cfg=GeminiLiveConfig(ambient_extraction=False),
        principal_key="test:noauth",
        auth_resolver=lambda _cfg: (None, None),
    )
    await asyncio.wait_for(session.run(), timeout=3.0)
    assert client_ws.sent_json
    assert client_ws.sent_json[0]["type"] == "error"
    assert client_ws.sent_json[0]["code"] == "vertex_auth_unavailable"


@pytest.mark.asyncio
async def test_session_supersedes_previous_session_for_same_principal():
    client1 = FakeClientWebSocket([])
    client2 = FakeClientWebSocket([])
    v1 = FakeVertexWebSocket([{"setupComplete": {}}])
    v2 = FakeVertexWebSocket([{"setupComplete": {}}])
    conns = [v1, v2]

    async def fake_connect(_uri: str, _token: str):
        return conns.pop(0)

    s1 = GeminiLiveSession(
        client1,
        cfg=GeminiLiveConfig(ambient_extraction=False, idle_pause_seconds=60),
        principal_key="test:single",
        auth_resolver=lambda _cfg: ("tok", "uop-atlas"),
        vertex_connector=fake_connect,
    )
    t1 = asyncio.create_task(s1.run())
    for _ in range(40):
        if any(m.get("type") == "ready" for m in client1.sent_json):
            break
        await asyncio.sleep(0.02)

    s2 = GeminiLiveSession(
        client2,
        cfg=GeminiLiveConfig(ambient_extraction=False, idle_pause_seconds=60),
        principal_key="test:single",
        auth_resolver=lambda _cfg: ("tok", "uop-atlas"),
        vertex_connector=fake_connect,
    )
    t2 = asyncio.create_task(s2.run())
    await asyncio.wait_for(t1, timeout=3.0)
    assert any(m.get("type") == "session_ended" and m.get("reason") == "superseded" for m in client1.sent_json)

    for _ in range(40):
        if any(m.get("type") == "ready" for m in client2.sent_json):
            break
        await asyncio.sleep(0.02)
    client2.push({"type": "websocket.receive", "text": json.dumps({"type": "end"})})
    await asyncio.wait_for(t2, timeout=3.0)


def test_socket_registry_includes_gemini_live():
    from hermes_cli.dashboard_auth.native_http import AUDIO_STREAM_PATHS
    from hermes_cli.web_routers.webapp import SOCKET_TICKETS
    from hermes_cli.web_session_sockets import AUDIO_SOCKETS, GEMINI_LIVE_SOCKET

    assert GEMINI_LIVE_SOCKET == "gemini-live"
    assert GEMINI_LIVE_SOCKET in AUDIO_SOCKETS
    assert SOCKET_TICKETS.get(GEMINI_LIVE_SOCKET) == ("gateway_ticket", False)
    assert "/api/audio/gemini-live/ws" in AUDIO_STREAM_PATHS


def test_extract_ambient_commitments_coalesces_progressive_partials():
    transcript = [
        {"role": "user", "text": "Påminn mig att ringa Jacob"},
        {"role": "user", "text": "Påminn mig att ringa Jacob om betalplanen imorgon"},
    ]
    out = extract_ambient_commitments(transcript)
    assert len(out) == 1
    assert "betalplanen imorgon" in out[0]


@pytest.mark.asyncio
async def test_session_caps_live_captures_and_coalesces_partial_transcripts():
    from speech.voice.vertex_gemini_live import MAX_LIVE_CAPTURES_PER_SESSION

    fn_calls = [
        {"id": f"cap-{i}", "name": "capture_task", "args": {"title": f"Unique task number {i} alpha"}}
        for i in range(MAX_LIVE_CAPTURES_PER_SESSION + 3)
    ]
    vertex_ws = FakeVertexWebSocket([
        {"setupComplete": {}},
        {"serverContent": {"inputTranscription": {"text": "Påminn mig att skicka", "finished": False}}},
        {"serverContent": {"inputTranscription": {"text": "Påminn mig att skicka fakturan idag", "finished": True}}},
        {"toolCall": {"functionCalls": fn_calls}},
    ])
    client_ws = FakeClientWebSocket([])
    posted = []

    def fake_capture(**kwargs):
        posted.append(kwargs["title"])
        return {"ok": True, "id": f"id-{len(posted)}", "title": kwargs["title"], "detail": "", "category": "todo"}

    async def fake_connect(_uri: str, _token: str):
        return vertex_ws

    session = GeminiLiveSession(
        client_ws,
        cfg=GeminiLiveConfig(ambient_extraction=False, idle_pause_seconds=60),
        principal_key="test:caps",
        auth_resolver=lambda _cfg: ("tok", "uop-atlas"),
        vertex_connector=fake_connect,
        capture_poster=fake_capture,
    )
    run_task = asyncio.create_task(session.run())
    for _ in range(50):
        done_count = sum(1 for m in client_ws.sent_json if m.get("type") == "tool_done")
        if done_count >= len(fn_calls):
            break
        await asyncio.sleep(0.02)

    client_ws.push({"type": "websocket.receive", "text": json.dumps({"type": "end"})})
    await asyncio.wait_for(run_task, timeout=3.0)

    assert len(posted) == MAX_LIVE_CAPTURES_PER_SESSION
    user_entries = [e for e in session._transcript if e.get("role") == "user"]
    assert len(user_entries) == 1
    assert user_entries[0]["text"] == "Påminn mig att skicka fakturan idag"


@pytest.mark.asyncio
async def test_session_bounds_vertex_go_away_resumption_storm():
    from speech.voice.vertex_gemini_live import MAX_VERTEX_RESUMPTIONS

    calls = 0

    async def fake_connect(_uri: str, _token: str):
        nonlocal calls
        calls += 1
        return FakeVertexWebSocket([
            {"setupComplete": {}},
            {"sessionResumptionUpdate": {"newHandle": f"h-{calls}", "resumable": True}},
            {"goAway": {"timeLeft": "0s"}},
        ])

    client_ws = FakeClientWebSocket([])
    session = GeminiLiveSession(
        client_ws,
        cfg=GeminiLiveConfig(ambient_extraction=False, idle_pause_seconds=60),
        principal_key="test:storm",
        auth_resolver=lambda _cfg: ("tok", "uop-atlas"),
        vertex_connector=fake_connect,
    )
    await asyncio.wait_for(session.run(), timeout=3.0)
    assert calls == MAX_VERTEX_RESUMPTIONS + 1
    assert any(m.get("type") == "error" and m.get("code") == "vertex_resume_exhausted" for m in client_ws.sent_json)


def test_http_and_ws_route_auth_gates_fail_closed(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect

    from hermes_cli.dashboard_auth.public_paths import PUBLIC_API_PATHS
    from hermes_cli.web_routers import audio as audio_router

    assert "/api/audio/gemini-live/status" not in PUBLIC_API_PATHS

    app = FastAPI()
    app.include_router(audio_router.router)
    client = TestClient(app)

    # Unauthenticated WS must fail closed with 4401 before accept.
    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect("/api/audio/gemini-live/ws"):
            pass
    assert exc_info.value.code == 4401

    # Bad Origin with mocked auth pass must fail closed with 4403 before accept.
    monkeypatch.setattr(audio_router, "_ws_auth_ok", lambda _ws, allow_internal=False, socket=None: True)
    monkeypatch.setattr(audio_router, "_ws_request_is_allowed", lambda _ws: False)
    with pytest.raises(WebSocketDisconnect) as exc_origin:
        with client.websocket_connect("/api/audio/gemini-live/ws"):
            pass
    assert exc_origin.value.code == 4403


def test_post_ambient_capture_attaches_companion_kiosk_token(tmp_path, monkeypatch):
    from speech.voice import vertex_gemini_live as gl

    env_file = tmp_path / ".env"
    env_file.write_text('COMPANION_KIOSK_TOKEN="test-kiosk-tok-123"\n', encoding="utf-8")
    monkeypatch.delenv("COMPANION_KIOSK_TOKEN", raising=False)
    monkeypatch.setattr(gl, "_hermes_home", lambda: tmp_path)

    captured = {}

    class _FakeResp:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self):
            return b'{"ok": true, "synced_id": "voice-abc", "dedup": false}'

    def _fake_urlopen(req, timeout=5):
        captured["url"] = req.full_url
        captured["headers"] = {k.lower(): v for k, v in req.header_items()}
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _FakeResp()

    monkeypatch.setattr(gl.urllib.request, "urlopen", _fake_urlopen)
    res = gl.post_ambient_capture(
        title="Ring revisorn",
        detail="Stäm av moms",
        due="imorgon",
        session_id="sess-9",
        companion_url="http://127.0.0.1:8477",
    )
    assert res["ok"] is True
    assert captured["url"] == "http://127.0.0.1:8477/api/incoming/capture"
    assert captured["headers"].get("x-companion-token") == "test-kiosk-tok-123"
    assert captured["body"]["channel"] == "lugn_capture"
    assert "Ring revisorn" in captured["body"]["text"]


def test_merge_transcript_chunk_preserves_raw_whitespace_and_subwords():
    from speech.voice.vertex_gemini_live import merge_transcript_chunk

    # Real Vertex EU chunk sequence captured in live probe: leading/trailing spaces carry word boundaries.
    acc = ""
    for chunk in ["Hej! Ja, ", "jag", " hör dig", " jättebra. Hur kan", " jag hjälpa dig idag?"]:
        acc = merge_transcript_chunk(acc, chunk)
    assert acc == "Hej! Ja, jag hör dig jättebra. Hur kan jag hjälpa dig idag?"

    # Sub-word split must NOT inject a space in the middle of a word.
    assert merge_transcript_chunk("betal", "planen") == "betalplanen"
    # Cumulative prefix supersedes cleanly.
    assert merge_transcript_chunk("Påminn mig", "Påminn mig att ringa Jacob") == "Påminn mig att ringa Jacob"
    # Sentence punctuation followed by a letter inserts a single space.
    assert merge_transcript_chunk("Hej.", "Hur mår du?") == "Hej. Hur mår du?"


def test_build_system_instruction_uses_techzola_brand():
    from speech.voice.vertex_gemini_live import build_system_instruction

    prompt = build_system_instruction("sv")
    assert "You are Techzola," in prompt
    assert "You are Hermes," not in prompt
    assert "checking with Hermes" not in prompt


@pytest.mark.asyncio
async def test_vertex_final_false_two_turns_and_jsonl_persistence(tmp_path):
    """Real Vertex gemini-3.8-live never sets finished=true; turns must seal on speaker switch/turnComplete/interrupted and persist on close."""
    log_path = tmp_path / "talk-sessions.jsonl"
    client_ws = FakeClientWebSocket([])
    # Exact wire shape returned by Vertex EU gemini-3.8-live (no `finished` field anywhere).
    vertex_ws = FakeVertexWebSocket([
        {"setupComplete": {}},
        {"serverContent": {"inputTranscription": {"text": "Hej, hör "}}},
        {"serverContent": {"inputTranscription": {"text": "du mig?"}}},
        {"serverContent": {"outputTranscription": {"text": "Hej! Ja, "}}},
        {"serverContent": {"outputTranscription": {"text": "jag"}}},
        {"serverContent": {"outputTranscription": {"text": " hör dig jättebra."}}},
        {"serverContent": {"turnComplete": True}},
        {"serverContent": {"inputTranscription": {"text": "Påminn mig att granska betal"}}},
        {"serverContent": {"inputTranscription": {"text": "planen imorgon."}}},
        {"serverContent": {"outputTranscription": {"text": "Självklart, "}}},
        {"serverContent": {"interrupted": True}},
        {"serverContent": {"inputTranscription": {"text": "Tack!"}}},
        {"serverContent": {"outputTranscription": {"text": "Varsågod!"}}},
        {"serverContent": {"turnComplete": True}},
    ])

    async def fake_connect(_uri: str, _tok: str):
        return vertex_ws

    session = GeminiLiveSession(
        client_ws,
        cfg=GeminiLiveConfig(
            ambient_extraction=False,
            persist_transcripts=True,
            transcript_log_path=str(log_path),
        ),
        principal_key="emir",
        auth_resolver=lambda _cfg: ("fake-token", "uop-atlas"),
        vertex_connector=fake_connect,
        system_instruction_builder=lambda _lang: "test",
    )

    run_task = asyncio.create_task(session.run())
    for _ in range(100):
        turn_completes = [m for m in client_ws.sent_json if m.get("type") == "turn_complete"]
        if len(turn_completes) >= 2:
            break
        await asyncio.sleep(0.02)
    client_ws.push({"type": "websocket.receive", "text": json.dumps({"type": "end"})})
    await asyncio.wait_for(run_task, timeout=3.0)

    # Every forwarded transcript keeps raw text (no .strip() loss).
    forwarded_out = [
        m["text"] for m in client_ws.sent_json if m.get("type") == "transcript" and m.get("role") == "assistant"
    ]
    assert forwarded_out[:3] == ["Hej! Ja, ", "jag", " hör dig jättebra."]

    # Durable JSONL log written with 0o600 permissions and 6 cleanly separated turns.
    assert log_path.is_file()
    mode = log_path.stat().st_mode & 0o777
    assert mode == 0o600
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1
    row = rows[0]
    assert row["principal"] == "emir"
    assert row["model"] == "gemini-3.8-live"
    assert [(t["role"], t["text"]) for t in row["turns"]] == [
        ("user", "Hej, hör du mig?"),
        ("assistant", "Hej! Ja, jag hör dig jättebra."),
        ("user", "Påminn mig att granska betalplanen imorgon."),
        ("assistant", "Självklart,"),
        ("user", "Tack!"),
        ("assistant", "Varsågod!"),
    ]
    assert all(t["final"] is True for t in row["turns"])
    # Assistant label in recent transcript text uses Techzola, not Hermes.
    summary = session._recent_transcript_text()
    assert "Techzola: Varsågod!" in summary
    assert "Hermes:" not in summary


def test_build_setup_message_desktop_mode_and_native_cu_gate():
    cfg_v1 = GeminiLiveConfig(api_version="v1", experimental_native_computer_use=True)
    msg_mobile = build_setup_message(project_id="uop-atlas", cfg=cfg_v1, desktop_mode=False)
    mobile_names = [d["name"] for d in msg_mobile["setup"]["tools"][0]["functionDeclarations"]]
    assert "desktop_action" not in mobile_names
    assert "desktop_annotate" not in mobile_names
    assert len(msg_mobile["setup"]["tools"]) == 1

    # Desktop mode on GA v1 declares desktop_action + desktop_annotate, never computerUse
    msg_v1_desktop = build_setup_message(project_id="uop-atlas", cfg=cfg_v1, desktop_mode=True)
    v1_names = [d["name"] for d in msg_v1_desktop["setup"]["tools"][0]["functionDeclarations"]]
    assert "desktop_action" in v1_names
    assert "desktop_annotate" in v1_names
    assert len(msg_v1_desktop["setup"]["tools"]) == 1

    # Desktop mode on v1beta1 with flag ON adds computerUse
    cfg_beta = GeminiLiveConfig(api_version="v1beta1", experimental_native_computer_use=True)
    msg_beta = build_setup_message(project_id="uop-atlas", cfg=cfg_beta, desktop_mode=True)
    assert len(msg_beta["setup"]["tools"]) == 2
    assert msg_beta["setup"]["tools"][1] == {"computerUse": {"environment": "ENVIRONMENT_BROWSER"}}


@pytest.mark.asyncio
async def test_video_frame_validation_change_gating_and_budget():
    fake_jpg_1 = base64.b64encode(b"\xff\xd8\xff\xe0" + b"A" * 64).decode("ascii")
    fake_jpg_2 = base64.b64encode(b"\xff\xd8\xff\xe0" + b"B" * 64).decode("ascii")
    fake_jpg_3 = base64.b64encode(b"\xff\xd8\xff\xe0" + b"C" * 64).decode("ascii")
    fake_png = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"P" * 32).decode("ascii")
    oversized = base64.b64encode(b"\xff\xd8\xff\xe0" + b"X" * 2048).decode("ascii")

    client_ws = FakeClientWebSocket([])
    vertex_ws = FakeVertexWebSocket([{"setupComplete": {}}])

    async def fake_connect(_uri: str, _tok: str):
        return vertex_ws

    session = GeminiLiveSession(
        client_ws,
        cfg=GeminiLiveConfig(
            ambient_extraction=False,
            persist_transcripts=False,
            desktop_vision_enabled=True,
            video_max_fps=1.0,
            video_max_bytes=512,
            video_session_max_frames=2,
        ),
        principal_key="emir-air",
        auth_resolver=lambda _cfg: ("fake-token", "uop-atlas"),
        vertex_connector=fake_connect,
        system_instruction_builder=lambda _lang: "test",
    )

    run_task = asyncio.create_task(session.run())
    for _ in range(50):
        if any(m.get("type") == "ready" for m in client_ws.sent_json):
            break
        await asyncio.sleep(0.01)

    # 1. Invalid PNG rejected
    client_ws.push({"type": "websocket.receive", "text": json.dumps({"type": "video_frame", "mode": "ambient", "data": fake_png})})
    # 2. Oversized JPEG rejected
    client_ws.push({"type": "websocket.receive", "text": json.dumps({"type": "video_frame", "mode": "ambient", "data": oversized})})
    # 3. Valid ambient frame #1 forwarded via realtimeInput.video
    client_ws.push({"type": "websocket.receive", "text": json.dumps({"type": "video_frame", "mode": "ambient", "data": fake_jpg_1})})
    # 4. Duplicate ambient frame skipped (change-gated!)
    client_ws.push({"type": "websocket.receive", "text": json.dumps({"type": "video_frame", "mode": "ambient", "data": fake_jpg_1})})
    # 5. Distinct ambient frame within <1s rate-limited
    client_ws.push({"type": "websocket.receive", "text": json.dumps({"type": "video_frame", "mode": "ambient", "data": fake_jpg_2})})
    # 6. Grounding frame #2 forwarded via clientContent inlineData (hits 2/2 budget)
    client_ws.push({"type": "websocket.receive", "text": json.dumps({
        "type": "video_frame", "mode": "grounding", "data": fake_jpg_2, "prompt": "Click Approve"
    })})
    # 7. Frame #3 blocked by exhausted session budget
    client_ws.push({"type": "websocket.receive", "text": json.dumps({
        "type": "video_frame", "mode": "grounding", "data": fake_jpg_3, "prompt": "Over budget"
    })})
    await asyncio.sleep(0.1)
    client_ws.push({"type": "websocket.receive", "text": json.dumps({"type": "end"})})
    await asyncio.wait_for(run_task, timeout=3.0)

    rejected = [m["reason"] for m in client_ws.sent_json if m.get("type") == "video_frame_rejected"]
    skipped = [m["reason"] for m in client_ws.sent_json if m.get("type") == "video_frame_skipped"]
    paused = [m for m in client_ws.sent_json if m.get("type") == "video_paused"]
    assert rejected == ["invalid_jpeg", "frame_too_large"]
    assert skipped == ["unchanged", "rate_limited"]
    assert len(paused) >= 1

    # Verify wire payloads sent to Vertex: setup + 1 realtimeInput.video + 1 clientContent inlineData
    vertex_video = [m for m in vertex_ws.sent if "realtimeInput" in m and "video" in m["realtimeInput"]]
    vertex_inline = [m for m in vertex_ws.sent if "clientContent" in m]
    assert len(vertex_video) == 1
    assert vertex_video[0]["realtimeInput"]["video"]["mimeType"] == "image/jpeg"
    assert len(vertex_inline) == 1
    parts = vertex_inline[0]["clientContent"]["turns"][0]["parts"]
    assert parts[0]["inlineData"]["mimeType"] == "image/jpeg"
    assert parts[1]["text"] == "Click Approve"


@pytest.mark.asyncio
async def test_desktop_client_tool_relay_and_human_brake_abort():
    client_ws = FakeClientWebSocket([])
    vertex_ws = FakeVertexWebSocket([
        {"setupComplete": {}},
        {"toolCall": {"functionCalls": [
            {"id": "c-ann", "name": "desktop_annotate", "args": {"kind": "box", "x": 500, "y": 400, "label": "Look here"}},
            {"id": "c-act", "name": "desktop_action", "args": {"action": "click", "target_description": "Delete", "destructive": True}},
        ]}},
    ])

    async def fake_connect(_uri: str, _tok: str):
        return vertex_ws

    session = GeminiLiveSession(
        client_ws,
        cfg=GeminiLiveConfig(
            ambient_extraction=False,
            persist_transcripts=False,
            desktop_vision_enabled=True,
            client_tool_timeout_seconds=10.0,
        ),
        principal_key="emir-air",
        auth_resolver=lambda _cfg: ("fake-token", "uop-atlas"),
        vertex_connector=fake_connect,
        system_instruction_builder=lambda _lang: "test",
    )

    run_task = asyncio.create_task(session.run())
    for _ in range(100):
        reqs = [m for m in client_ws.sent_json if m.get("type") == "client_tool_request"]
        if len(reqs) == 2:
            break
        await asyncio.sleep(0.01)

    reqs = [m for m in client_ws.sent_json if m.get("type") == "client_tool_request"]
    assert {r["call_id"] for r in reqs} == {"c-ann", "c-act"}

    # Air client completes desktop_annotate normally
    client_ws.push({"type": "websocket.receive", "text": json.dumps({
        "type": "client_tool_result", "call_id": "c-ann", "ok": True, "result": {"drawn": True}
    })})
    # Human hits physical Esc while desktop_action is still in-flight!
    client_ws.push({"type": "websocket.receive", "text": json.dumps({
        "type": "human_brake", "reason": "physical_esc"
    })})
    for _ in range(100):
        tool_resps = [m for m in vertex_ws.sent if "toolResponse" in m]
        if len(tool_resps) >= 2:
            break
        await asyncio.sleep(0.01)

    client_ws.push({"type": "websocket.receive", "text": json.dumps({"type": "end"})})
    await asyncio.wait_for(run_task, timeout=3.0)

    by_id = {}
    for m in vertex_ws.sent:
        if "toolResponse" in m:
            for fr in m["toolResponse"]["functionResponses"]:
                by_id[fr["id"]] = fr["response"]
    assert by_id["c-ann"]["ok"] is True
    assert by_id["c-ann"]["drawn"] is True
    assert by_id["c-act"]["ok"] is False
    assert by_id["c-act"]["aborted_by_human"] is True
    assert by_id["c-act"]["reason"] == "physical_esc"

    acks = [m for m in client_ws.sent_json if m.get("type") == "brake_acknowledged"]
    assert len(acks) == 1
    assert acks[0]["aborted_calls"] == ["c-act"]

