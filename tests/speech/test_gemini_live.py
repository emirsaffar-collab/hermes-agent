"""Unit & contract tests for the Vertex AI Gemini Live bidirectional voice bridge."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any, Dict, List

import pytest

from speech.voice.gemini_live import (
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
    from hermes_cli.web_routers.webapp import SOCKET_TICKETS
    from hermes_cli.web_session_sockets import AUDIO_SOCKETS, GEMINI_LIVE_SOCKET

    assert GEMINI_LIVE_SOCKET == "gemini-live"
    assert GEMINI_LIVE_SOCKET in AUDIO_SOCKETS
    assert SOCKET_TICKETS.get(GEMINI_LIVE_SOCKET) == ("gateway_ticket", False)
