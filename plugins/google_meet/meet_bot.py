# health: allow FILE_LINES -- carried meet brief screenshare extension
"""Headless Google Meet bot — Playwright + live-caption scraping.

Standalone subprocess spawned by ``process_manager.py``; configured via ``HERMES_MEET_*`` env,
status + transcript written under ``$HERMES_MEET_OUT_DIR`` (filesystem is the only IPC).
No WebRTC audio parsing for *output*, but remote audio IS captured (see ``_RTC_HOOK_JS``):
an ``RTCPeerConnection`` wrapper intercepts ``ontrack`` remote streams and MediaRecorder
streams 10 s opus fragments out via ``page.expose_function``; each fragment is decoded
with PyAV and transcribed locally with faster-whisper (``HERMES_MEET_RTC_AUDIO=0`` to
disable, ``HERMES_MEET_WHISPER_MODEL`` to pick the model).
Debug: ``HERMES_MEET_URL=... HERMES_MEET_OUT_DIR=./meet-out HERMES_MEET_HEADED=1 \\
    python -m plugins.google_meet.meet_bot``
"""

from __future__ import annotations

import base64
import itertools
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

from hermes_cli.browser_runtime import chromium_executable
from utils import atomic_json_write

# Short three-segment code, a lookup URL, /new, or a Microsoft Teams meeting URL.
MEET_URL_RE = re.compile(
    r"^https://(?:meet\.google\.com/([a-z0-9]{3,}-[a-z0-9]{3,}-[a-z0-9]{3,}|lookup/[^/?#]+|new)|teams\.(?:microsoft|live)\.com/(?:meet|l/meetup-join)/[^/?#\s]+)"
    r"(?:[/?#].*)?$")

_FFMPEG_MISSING = "ffmpeg not found — install via `brew install ffmpeg` for realtime on macOS"


def _is_safe_meet_url(url: str) -> bool:
    """True if *url* is a Google Meet or Microsoft Teams meeting URL we're willing to navigate to."""
    return isinstance(url, str) and bool(MEET_URL_RE.match(url.strip()))


BRIEF_URL_RE = re.compile(
    r"^(?:https://meetings\.(?:uropenn|techzola)\.se|http://(?:100\.117\.81\.127|127\.0\.0\.1):(?:8096|8106))/(?:brief|studio/brief)(?:[/?#].*)?$"
)


def _is_safe_brief_url(url: str) -> bool:
    """True if *url* is an origin-pinned U&P Meetings brief surface safe to render & screenshare."""
    return isinstance(url, str) and bool(BRIEF_URL_RE.match(url.strip()))


def _meeting_id_from_url(url: str) -> str:
    """3-segment meeting code, teams-<id>, or a timestamped id for ``/lookup/...`` and ``/new``."""
    m = re.search(r"meet\.google\.com/([a-z0-9]{3,}-[a-z0-9]{3,}-[a-z0-9]{3,})", url or "")
    if m:
        return m.group(1)
    mt = re.search(r"teams\.(?:microsoft|live)\.com/meet/([A-Za-z0-9_-]+)", url or "")
    if mt:
        return f"teams-{mt.group(1)[:16]}"
    return f"meet-{int(time.time())}"


def _quiet(fn, *args, **kwargs):
    """Call *fn*, swallowing any exception (best-effort teardown steps)."""
    try:
        return fn(*args, **kwargs)
    except Exception:
        return None


# status.json keys in file order → _BotState attribute + initial value.
_STATUS_FIELDS = (
    ("meetingId", "meeting_id", None), ("url", "url", None), ("inCall", "in_call", False),
    ("captioning", "captioning", False), ("captionsEnabledAttempted", "captions_enabled_attempted", False),
    ("lobbyWaiting", "lobby_waiting", False), ("joinAttemptedAt", "join_attempted_at", None),
    ("joinedAt", "joined_at", None), ("lastCaptionAt", "last_caption_at", None),
    ("transcriptLines", "transcript_lines", 0), ("transcriptPath", "transcript_path", None),
    ("error", "error", None), ("exited", "exited", False), ("pid", None, None),
    # realtime telemetry
    ("realtime", "realtime", False), ("realtimeReady", "realtime_ready", False),
    ("realtimeDevice", "realtime_device", None), ("audioBytesOut", "audio_bytes_out", 0),
    ("lastAudioOutAt", "last_audio_out_at", None), ("lastBargeInAt", "last_barge_in_at", None),
    ("leaveReason", "leave_reason", None), ("micState", "mic_state", None),
    # rtc capture telemetry
    ("rtcCapturing", "rtc_capturing", False), ("audioFragments", "audio_fragments", 0),
    ("lastAudioActivityAt", "last_audio_activity_at", None),
    ("whisperModel", "whisper_model", None), ("pausedCapture", "paused_capture", False),
    ("briefSharing", "brief_sharing", False), ("briefUrl", "brief_url", None))


_WAKE_ADDRESS_RE = re.compile(
    r"\b(?:"
    r"mr\.?\s*[ae]gent\w*|mister\s*[ae]gent\w*|mr\.?\s*notetaker|"
    r"it-?notetaker|it-?nautiker|notetaker|notiker|"
    r"mötesbotten|ai-?botten|chattbotten|botten|"
    r"ai-?robot\w*|roboten|ai-?agent\w*|agenten|"
    r"min\s+kära\s+ai|kära\s+ai\w*|ai-?kolleg\w*|ai-?mir"
    r")\b",
    re.IGNORECASE,
)
_WAKE_IDIOM_EXCLUDE_RE = re.compile(
    r"\b(?:i\s+grund\s+och\s+botten|gasen\s+i\s+botten|topp\s+till\s+botten|"
    r"glashyllor\s+och\s+botten|stillbotten|komma\s+till\s+botten|roboterad\s+order)\b",
    re.IGNORECASE,
)


def _classify_voice_control(text: str) -> Optional[str]:
    """Classify real-world spoken control commands addressed to Mr Agent / botten / roboten / agenten / notetaker."""
    if not text or not _WAKE_ADDRESS_RE.search(text):
        return None
    cleaned = _WAKE_IDIOM_EXCLUDE_RE.sub("", text)
    if not _WAKE_ADDRESS_RE.search(cleaned):
        return None
    candidates = [cleaned]
    if len(cleaned.split()) > 14:
        candidates = [
            s.strip()
            for s in re.split(r"[.!?]+", cleaned)
            if s.strip() and _WAKE_ADDRESS_RE.search(s)
        ]
    for cand in candidates:
        if len(cand.split()) > 16:
            continue
        low = cand.lower()
        if re.search(r"\b(?:lämna\s+inte|stanna\s+kvar|gå\s+inte\s+ut)\b", low):
            return "stay_in_call"
        if re.search(r"\b(?:lämnar?\s+m[öa]t+et|du\s+kan\s+lämna|hoppa\s+ut|gå\s+ur\s+mötet|leave\s+the\s+meeting)\b", low):
            return "leave_call"
        if re.search(r"\b(?:pausa\s+anteckning\w*|pausa\s+inspelning\w*|sluta\s+anteckna|sluta\s+spela\s+in|pause\s+notes)\b", low):
            return "pause_capture"
        if re.search(r"\b(?:fortsätt\s+anteckna|börja\s+anteckna|återuppta\s+anteckning\w*|resume\s+notes)\b", low):
            return "resume_capture"
        if re.search(r"\b(?:sluta\s+dela|sluta\s+presentera|stäng\s+brief\w*|dölj\s+brief\w*|stop\s+sharing|stop\s+presenting|hide\s+brief)\b", low):
            return "stop_present_brief"
        if re.search(r"\b(?:visa\s+brief\w*|dela\s+brief\w*|presentera\s+brief\w*|visa\s+agenda\w*|dela\s+agenda\w*|visa\s+skärm\w*|present\s+brief|show\s+brief|share\s+brief)\b", low):
            return "present_brief"
    return None


class _BotState:
    """Single-process mutable state, flushed to ``status.json`` on each change."""

    audio_fragments: int = 0
    last_audio_activity_at: Optional[float] = None
    external_latched: bool = False

    def __init__(self, out_dir: Path, meeting_id: str, url: str):
        self.__dict__.update({attr: default for _, attr, default in _STATUS_FIELDS if attr})
        self.__dict__.update(out_dir=out_dir, meeting_id=meeting_id, url=url, _seen=set(),  # seen "speaker|text"
                             speaker_timeline=[],  # list of (epoch_ts, speaker_name) from DOM active-speaker/captions
                             actual_participants=set(),
                             stream_meta={},
                             last_audio_activity_at=None,
                             _last_timeline_flush_at=0.0,
                             speaker_timeline_path=out_dir / "speaker_timeline.json",
                             transcript_path=out_dir / "transcript.txt", status_path=out_dir / "status.json")
        out_dir.mkdir(parents=True, exist_ok=True)
        self._flush()

    @staticmethod
    def clean_speaker_label(speaker: str) -> str:
        spk = (speaker or "").strip()
        # Drop pure overflow labels like "och 2 till" / "and 3 more" / "+4"
        if re.fullmatch(r"(?:(?:och|and)\s+\d+\s+(?:till|more|andra|others)|\+\s*\d+)", spk, flags=re.IGNORECASE):
            return ""
        # Strip Google Meet / Teams spotlight, screen-share & overflow suffixes repeatedly
        # so combined suffixes (e.g. "Emir Saffar (presentation) på huvudskärmen") normalize cleanly.
        for _ in range(3):
            cleaned = re.sub(
                r"(?:\s+(?:på\s+(?:huvud)?skärmen|on\s+(?:the\s+)?main\s+screen|pinned\s+to\s+(?:your\s+)?screen|och\s+\d+\s+till|and\s+\d+\s+(?:more|others)|presenterar|is\s+presenting|delar\s+sin\s+skärm)|\s*\((?:presentation|presenterar|presenting|skärmdelning|unverified|guest|gäst|external|extern|organizer|organisatör)\))\s*$",
                "",
                spk,
                flags=re.IGNORECASE,
            ).strip()
            if cleaned == spk:
                break
            spk = cleaned
        return spk

    def record_dom_participant(self, participant: str) -> None:
        """Record a visible human participant observed in Meet/Teams DOM tiles/roster."""
        spk = self.clean_speaker_label(participant)
        if not spk or spk.lower() in {"unknown", "you", "du", "mig", "me"}:
            return
        if re.search(
            r"(notetaker|tl\s*;?\s*dv|tldv|mötesanteckningar|motesanteckningar|techzola\s+(?:assistant|meeting|agent|notetaker|bot|m[öo]tes)|meetings@techzola|moten@techzola)",
            spk,
            re.IGNORECASE,
        ):
            return
        if re.match(r"^Voice\s+\d+$", spk, re.IGNORECASE):
            return
        if spk not in self.actual_participants:
            self.actual_participants.add(spk)
            self._last_timeline_flush_at = 0.0
            self._flush()

    def record_dom_speaker(self, speaker: str, epoch_ts: Optional[float] = None) -> None:
        """Record an active human speaker observed in the Meet/Teams DOM at *epoch_ts*."""
        spk = self.clean_speaker_label(speaker)
        if not spk or spk.lower() in {"unknown", "you", "du", "mig", "me"}:
            return
        if re.search(
            r"(notetaker|tl\s*;?\s*dv|tldv|mötesanteckningar|motesanteckningar|techzola\s+(?:assistant|meeting|agent|notetaker|bot|m[öo]tes)|meetings@techzola|moten@techzola)",
            spk,
            re.IGNORECASE,
        ):
            return
        if not re.match(r"^Voice\s+\d+$", spk, re.IGNORECASE):
            self.actual_participants.add(spk)
        ts = float(epoch_ts) if epoch_ts is not None else time.time()
        self.speaker_timeline.append((ts, spk))
        if len(self.speaker_timeline) > 40000:
            self.speaker_timeline = self.speaker_timeline[-36000:]

    def resolve_speaker_at(self, epoch_ts: float, fallback: str, window_s: float = 6.0) -> str:
        """Return the closest DOM-observed active speaker within *window_s* of *epoch_ts*, or *fallback*."""
        if not self.speaker_timeline:
            return fallback
        best_dt, best_spk = window_s + 1.0, fallback
        for ts, spk in self.speaker_timeline:
            dt = abs(float(epoch_ts) - float(ts))
            if dt <= window_s and dt < best_dt:
                best_dt, best_spk = dt, spk
        return best_spk

    def record_caption(self, speaker: str, text: str, offset_s: Optional[float] = None) -> None:
        """Append a caption line unless this exact (speaker, text) was already seen."""
        speaker = self.clean_speaker_label(speaker) or "Unknown"
        text = (text or "").strip()
        key = f"{speaker}|{text}"
        if not text or key in self._seen:
            return
        self._seen.add(key)
        now_ts = time.time()
        self.last_caption_at = now_ts
        vc_enabled = os.environ.get("HERMES_MEET_VOICE_CONTROL", "1").strip().lower() not in {"0", "false", "no", "off"}
        vc_allow_raw = os.environ.get("HERMES_MEET_VOICE_CONTROL_ALLOWLIST", "").strip()
        vc_allowed = (
            vc_enabled
            and not getattr(self, "external_latched", False)
            and (
                not vc_allow_raw
                or any(tok.strip().lower() in speaker.lower() for tok in vc_allow_raw.split(",") if tok.strip())
            )
        )
        vcmd = _classify_voice_control(text) if vc_allowed else None
        if vcmd == "resume_capture":
            self.paused_capture = False
            print(f"[meet_bot] voice_control=resume_capture by={speaker!r}", flush=True)
        elif vcmd == "pause_capture":
            self.paused_capture = True
            print(f"[meet_bot] voice_control=pause_capture by={speaker!r}", flush=True)
            self._flush()
            return
        elif vcmd == "stay_in_call":
            self.stay_override_until = now_ts + 3600.0
            print(f"[meet_bot] voice_control=stay_in_call (+3600s) by={speaker!r}", flush=True)
        elif vcmd == "leave_call":
            self.leave_reason = "voice_command_leave"
            print(f"[meet_bot] voice_control=leave_call by={speaker!r}", flush=True)
        elif vcmd == "present_brief":
            self.brief_present_requested = True
            self.brief_stop_requested = False
            print(f"[meet_bot] voice_control=present_brief by={speaker!r}", flush=True)
        elif vcmd == "stop_present_brief":
            self.brief_stop_requested = True
            self.brief_present_requested = False
            print(f"[meet_bot] voice_control=stop_present_brief by={speaker!r}", flush=True)
        elif vc_allowed and _WAKE_ADDRESS_RE.search(text):
            try:
                out_dir_path = getattr(self, "out_dir", None)
                if isinstance(out_dir_path, Path):
                    q_path = out_dir_path / "interactive_questions.jsonl"
                    with q_path.open("a", encoding="utf-8") as qf:
                        qf.write(json.dumps({"ts": now_ts, "speaker": speaker, "text": text}, ensure_ascii=False) + "\n")
                    print(f"[meet_bot] interactive_question queued by={speaker!r} text={text!r}", flush=True)
            except (OSError, TypeError, ValueError):
                pass
        if getattr(self, "paused_capture", False):
            return
        self.transcript_lines += 1
        anchor = self.joined_at or self.join_attempted_at
        cap_epoch = (float(anchor) + float(offset_s)) if (offset_s is not None and anchor) else now_ts
        ts = time.strftime("%H:%M:%S", time.localtime(cap_epoch))
        with self.transcript_path.open("a", encoding="utf-8") as f:
            f.write(f"[{ts}] {speaker}: {text}\n")
        self._flush()

    def _flush(self) -> None:
        data = {key: getattr(self, attr) if attr else None for key, attr, _ in _STATUS_FIELDS}
        data.update(transcriptPath=str(self.transcript_path), pid=os.getpid())  # keeps table key order
        atomic_json_write(self.status_path, data)
        now_ts = time.time()
        if getattr(self, "exited", False) or (now_ts - getattr(self, "_last_timeline_flush_at", 0.0)) >= 10.0:
            self._last_timeline_flush_at = now_ts
            rle_tl = []
            for ts, spk in getattr(self, "speaker_timeline", []):
                if not rle_tl or rle_tl[-1][1] != spk or (ts - rle_tl[-1][2]) > 2.5:
                    rle_tl.append([round(ts, 2), spk, round(ts, 2)])
                else:
                    rle_tl[-1][2] = round(ts, 2)
            tl_data = {
                "joinedAt": getattr(self, "joined_at", None),
                "actualParticipants": sorted(getattr(self, "actual_participants", set())),
                "streamMeta": getattr(self, "stream_meta", {}),
                "timeline": rle_tl,
            }
            try:
                atomic_json_write(self.speaker_timeline_path, tl_data)
            except Exception:
                pass

    def set(self, **kwargs) -> None:
        self.__dict__.update(kwargs)
        self._flush()


# JS injected before page load: wraps RTCPeerConnection so every remote audio stream
# Meet sets up is recorded by its own MediaRecorder; 10 s opus fragments are shipped to
# Python via the ``__hermesMeetAudioChunk`` binding (base64 through readAsDataURL —
# page.evaluate corrupts bytes > 127). One stream per remote participant (Meet's unified
# plan), so per-stream transcription doubles as speaker separation.
_RTC_HOOK_JS = r"""
(() => {
  if (!navigator.mediaDevices) {
    try { Object.defineProperty(navigator, 'mediaDevices', { value: {}, configurable: true }); } catch (e) {}
  }
  if (navigator.mediaDevices && !window.__hermesSynthMedia) {
    window.__hermesSynthMedia = true;
    const makeAudioTrack = () => {
      const ctx = window.__hermesMicCtx || new (window.AudioContext || window.webkitAudioContext)();
      window.__hermesMicCtx = ctx;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      gain.gain.value = 0.0;
      const dst = window.__hermesMicDest || ctx.createMediaStreamDestination();
      window.__hermesMicDest = dst;
      osc.connect(gain);
      gain.connect(dst);
      osc.start();
      window.__hermesStopTts = () => {
        try {
          if (window.__hermesActiveTtsSource) {
            window.__hermesActiveTtsSource.stop();
            window.__hermesActiveTtsSource.disconnect();
            window.__hermesActiveTtsSource = null;
          }
          window.__hermesTtsPlaying = false;
          return true;
        } catch (e) { return false; }
      };
      window.__hermesAutoBargeInState = window.__hermesAutoBargeInState || {
        triggeredCount: 0,
        lastSpeaker: null,
        lastRms: 0.0,
        stoppedBotSpeech: false
      };
      window.__hermesIngestColleagueWavBase64 = async (b64, speakerTag) => {
        try {
          if (ctx.state === 'suspended') await ctx.resume();
          const bin = atob(b64);
          const bytes = new Uint8Array(bin.length);
          for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
          const audioBuf = await ctx.decodeAudioData(bytes.buffer.slice(0));
          const chan = audioBuf.getChannelData(0);
          let sumSq = 0.0;
          const step = Math.max(1, Math.floor(chan.length / 4000));
          let count = 0;
          for (let i = 0; i < chan.length; i += step) {
            sumSq += chan[i] * chan[i];
            count++;
          }
          const rms = count > 0 ? Math.sqrt(sumSq / count) : 0.0;
          let autoStopped = false;
          if (rms > 0.015 && window.__hermesTtsPlaying) {
            window.__hermesStopTts();
            autoStopped = !window.__hermesTtsPlaying;
            window.__hermesAutoBargeInState.triggeredCount += 1;
            window.__hermesAutoBargeInState.lastSpeaker = speakerTag || 'remote_colleague';
            window.__hermesAutoBargeInState.lastRms = Number(rms.toFixed(4));
            window.__hermesAutoBargeInState.stoppedBotSpeech = autoStopped;
          }
          return {
            ok: true,
            speaker: speakerTag || 'remote_colleague',
            rms: Number(rms.toFixed(4)),
            autoStoppedBotSpeech: autoStopped
          };
        } catch (e) {
          return { ok: false, error: String(e) };
        }
      };
      window.__hermesPlayWavBase64 = async (b64) => {
        try {
          if (ctx.state === 'suspended') await ctx.resume();
          window.__hermesStopTts();
          const bin = atob(b64);
          const bytes = new Uint8Array(bin.length);
          for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
          const audioBuf = await ctx.decodeAudioData(bytes.buffer.slice(0));
          const src = ctx.createBufferSource();
          src.buffer = audioBuf;
          src.connect(dst);
          window.__hermesActiveTtsSource = src;
          window.__hermesTtsPlaying = true;
          src.onended = () => {
            if (window.__hermesActiveTtsSource === src) {
              window.__hermesActiveTtsSource = null;
              window.__hermesTtsPlaying = false;
            }
          };
          src.start(0);
          return { ok: true, durationSec: audioBuf.duration, sampleRate: audioBuf.sampleRate };
        } catch (e) {
          window.__hermesTtsPlaying = false;
          return { ok: false, error: String(e) };
        }
      };
      return dst.stream.getAudioTracks()[0];
    };
    const makeVideoTrack = () => {
      const c = ensureBriefCanvas();
      repaintBriefCanvas();
      const stream = c.captureStream(4);
      const track = stream.getVideoTracks()[0];
      window.__hermesBriefVideoTrack = track;
      if (!window.__hermesBriefPumpId) {
        window.__hermesBriefPumpId = setInterval(repaintBriefCanvas, 250);
      }
      setTimeout(repaintBriefCanvas, 150);
      setTimeout(repaintBriefCanvas, 600);
      return track;
    };
    window.__hermesBriefDebug = {
      getDisplayMediaCalls: 0,
      framesDecoded: 0,
      pumpTicks: 0,
      lastError: null,
      centerRgba: null,
      attached: false,
    };
    const ensureBriefCanvas = () => {
      let c = window.__hermesBriefCanvas;
      if (!c) {
        c = document.createElement("canvas");
        c.width = 1600; c.height = 900;
        c.style.cssText = "position:fixed;left:0;top:0;width:2px;height:2px;opacity:0.01;pointer-events:none;z-index:-9999;";
        const g = c.getContext("2d", { alpha: false, willReadFrequently: true });
        g.fillStyle = "#EBF1FF"; g.fillRect(0, 0, 1600, 900);
        window.__hermesBriefCanvas = c;
      }
      if (!c.isConnected && (document.body || document.documentElement)) {
        try {
          (document.body || document.documentElement).appendChild(c);
          window.__hermesBriefDebug.attached = true;
        } catch (e) {}
      }
      return c;
    };
    const repaintBriefCanvas = () => {
      try {
        const c = ensureBriefCanvas();
        const g = c.getContext("2d", { alpha: false, willReadFrequently: true });
        const bmp = window.__hermesBriefBitmap;
        if (bmp) {
          g.drawImage(bmp, 0, 0, c.width, c.height);
          // 1px corner toggle guarantees Chromium marks the canvas dirty and feeds WebRTC frames
          window.__hermesBriefDebug.pumpTicks += 1;
          g.fillStyle = (window.__hermesBriefDebug.pumpTicks & 1) ? "#f8faff" : "#f7f9fe";
          g.fillRect(c.width - 1, c.height - 1, 1, 1);
          for (const tr of [window.__hermesBriefDisplayTrack, window.__hermesBriefVideoTrack]) {
            if (tr && typeof tr.requestFrame === "function") {
              try { tr.requestFrame(); } catch (e) {}
            }
          }
          return true;
        }
      } catch (e) {
        window.__hermesBriefDebug.lastError = "repaint:" + String(e);
      }
      return false;
    };
    window.__hermesUpdateBriefFrame = async (b64OrDataUrl) => {
      try {
        const c = ensureBriefCanvas();
        const b64 = b64OrDataUrl.indexOf(",") >= 0 ? b64OrDataUrl.split(",", 2)[1] : b64OrDataUrl;
        const bin = atob(b64);
        const bytes = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
        const blob = new Blob([bytes], { type: "image/jpeg" });
        const bmp = await createImageBitmap(blob);
        if (window.__hermesBriefBitmap && typeof window.__hermesBriefBitmap.close === "function") {
          try { window.__hermesBriefBitmap.close(); } catch (e) {}
        }
        window.__hermesBriefBitmap = bmp;
        window.__hermesBriefDebug.framesDecoded += 1;
        repaintBriefCanvas();
        const g = c.getContext("2d", { alpha: false, willReadFrequently: true });
        const px = g.getImageData(Math.floor(c.width / 2), Math.floor(c.height / 2), 1, 1).data;
        window.__hermesBriefDebug.centerRgba = [px[0], px[1], px[2], px[3]];
        if (!window.__hermesBriefPumpId) {
          window.__hermesBriefPumpId = setInterval(repaintBriefCanvas, 250);
        }
        return { ok: true, w: bmp.width, h: bmp.height, centerRgba: window.__hermesBriefDebug.centerRgba };
      } catch (e) {
        window.__hermesBriefDebug.lastError = "decode:" + String(e);
        return { ok: false, error: String(e) };
      }
    };
    const makeBriefDisplayTrack = () => {
      window.__hermesBriefDebug.getDisplayMediaCalls += 1;
      const c = ensureBriefCanvas();
      repaintBriefCanvas();
      const stream = c.captureStream(4);
      const track = stream.getVideoTracks()[0];
      try {
        const origSettings = track.getSettings ? track.getSettings.bind(track) : () => ({});
        track.getSettings = () => Object.assign({ width: 1600, height: 900, frameRate: 4, displaySurface: "monitor" }, origSettings());
      } catch (e) {}
      window.__hermesBriefDisplayTrack = track;
      if (!window.__hermesBriefPumpId) {
        window.__hermesBriefPumpId = setInterval(repaintBriefCanvas, 250);
      }
      setTimeout(repaintBriefCanvas, 100);
      setTimeout(repaintBriefCanvas, 500);
      window.__hermesStopBriefDisplay = () => {
        try {
          if (window.__hermesBriefPumpId) {
            clearInterval(window.__hermesBriefPumpId);
            window.__hermesBriefPumpId = null;
          }
          if (window.__hermesBriefDisplayTrack) {
            window.__hermesBriefDisplayTrack.stop();
            window.__hermesBriefDisplayTrack = null;
          }
          return true;
        } catch (e) { return false; }
      };
      return track;
    };
    navigator.mediaDevices.enumerateDevices = async () => [
      { deviceId: "default", kind: "audioinput", label: "Virtual Mic", groupId: "g1", toJSON() { return this; } },
      { deviceId: "default", kind: "videoinput", label: "Virtual Cam", groupId: "g2", toJSON() { return this; } },
      { deviceId: "default", kind: "audiooutput", label: "Virtual Speaker", groupId: "g3", toJSON() { return this; } }
    ];
    navigator.mediaDevices.getUserMedia = async (constraints) => {
      const tracks = [];
      if (constraints && constraints.audio) tracks.push(makeAudioTrack());
      if (constraints && constraints.video) tracks.push(makeVideoTrack());
      return new MediaStream(tracks);
    };
    const synthGetDisplayMedia = async (constraints) => {
      return new MediaStream([makeBriefDisplayTrack()]);
    };
    try {
      Object.defineProperty(navigator.mediaDevices, "getDisplayMedia", {
        value: synthGetDisplayMedia, configurable: true, writable: true,
      });
    } catch (e) {
      try { navigator.mediaDevices.getDisplayMedia = synthGetDisplayMedia; } catch (e2) {}
    }
    if (typeof MediaDevices !== "undefined" && MediaDevices.prototype) {
      try {
        Object.defineProperty(MediaDevices.prototype, "getDisplayMedia", {
          value: synthGetDisplayMedia, configurable: true, writable: true,
        });
      } catch (e) {
        try { MediaDevices.prototype.getDisplayMedia = synthGetDisplayMedia; } catch (e2) {}
      }
    }
  }
  window.__hermesRtcStreams = new Map();
  window.__hermesPeerConns = new Set();
  const CHUNK_MS = window.__hermesMeetChunkMs || 10000;
  function hookTrack(track) {
    try {
      if (!track || track.kind !== 'audio' || track.__hermesRtc) return;
      track.__hermesRtc = true;
      const audioStream = new MediaStream([track]);
      try {
        if (!window.__hermesPullCtx) {
          window.__hermesPullCtx = new (window.AudioContext || window.webkitAudioContext)();
        }
        if (window.__hermesPullCtx.state === 'suspended') {
          window.__hermesPullCtx.resume();
        }
        const src = window.__hermesPullCtx.createMediaStreamSource(audioStream);
        const silentGain = window.__hermesPullCtx.createGain();
        silentGain.gain.value = 0.0001;
        src.connect(silentGain);
        silentGain.connect(window.__hermesPullCtx.destination);
        window.__hermesPullNodes = window.__hermesPullNodes || [];
        window.__hermesPullNodes.push({src, silentGain, audioStream, track});
      } catch (e) {}
      track.addEventListener('unmute', () => {
        try {
          if (window.__hermesPullCtx && window.__hermesPullCtx.state === 'suspended') {
            window.__hermesPullCtx.resume();
          }
        } catch (e) {}
      });
      const id = window.__hermesRtcStreams.size + 1;
      const mr = new MediaRecorder(audioStream, {mimeType: 'audio/webm;codecs=opus'});
      track.addEventListener('ended', () => {
        try { if (mr.state !== 'inactive') mr.stop(); } catch (e) {}
      });
      mr.ondataavailable = e => {
        if (!e.data || e.data.size === 0) return;
        const r = new FileReader();
        r.onload = () => {
          try { window.__hermesMeetAudioChunk(id, r.result.split(',')[1]); } catch (err) {}
        };
        r.readAsDataURL(e.data);
      };
      mr.start(CHUNK_MS);
      window.__hermesRtcStreams.set(id, mr);
    } catch (e) { window.__hermesRtcErr = String(e); }
  }
  function hookStream(stream) {
    try {
      if (!stream || !stream.getAudioTracks) return;
      for (const t of stream.getAudioTracks()) hookTrack(t);
    } catch (e) {}
  }
  const OrigPC = window.RTCPeerConnection;
  function PatchedPC(...args) {
    const pc = new OrigPC(...args);
    try {
      window.__hermesPeerConns.add(pc);
      pc.addEventListener('track', ev => {
        try {
          if (ev.track) hookTrack(ev.track);
          if (ev.streams) for (const s of ev.streams) hookStream(s);
        } catch (e) {}
      });
    } catch (e) {}
    return pc;
  }
  PatchedPC.prototype = OrigPC.prototype;
  window.RTCPeerConnection = PatchedPC;
  window.webkitRTCPeerConnection = PatchedPC;
  const desc = Object.getOwnPropertyDescriptor(OrigPC.prototype, 'ontrack');
  if (desc && desc.set) {
    Object.defineProperty(OrigPC.prototype, 'ontrack', {
      get: desc.get,
      set(fn) {
        desc.set.call(this, function(ev) {
          try {
            if (ev.track) hookTrack(ev.track);
            if (ev.streams) for (const s of ev.streams) hookStream(s);
          } catch (e) {}
          if (fn) return fn.call(this, ev);
        });
      }
    });
  }
  try {
    const srcDesc = Object.getOwnPropertyDescriptor(HTMLMediaElement.prototype, 'srcObject');
    if (srcDesc && srcDesc.set) {
      Object.defineProperty(HTMLMediaElement.prototype, 'srcObject', {
        get: srcDesc.get,
        set(val) {
          try { if (val) hookStream(val); } catch (e) {}
          return srcDesc.set.call(this, val);
        }
      });
    }
    const origPlay = HTMLMediaElement.prototype.play;
    if (origPlay) {
      HTMLMediaElement.prototype.play = function(...args) {
        try { if (this.srcObject) hookStream(this.srcObject); } catch (e) {}
        return origPlay.apply(this, args);
      };
    }
  } catch (e) {}
  setInterval(() => {
    try {
      if (window.__hermesPullCtx && window.__hermesPullCtx.state === 'suspended') {
        window.__hermesPullCtx.resume();
      }
      for (const pc of window.__hermesPeerConns) {
        if (pc.connectionState === 'closed') continue;
        for (const r of (pc.getReceivers ? pc.getReceivers() : [])) {
          if (r && r.track && r.track.kind === 'audio' && r.track.readyState === 'live') {
            hookTrack(r.track);
          }
        }
      }
      for (const el of document.querySelectorAll('audio,video')) {
        if (el.srcObject && el.srcObject.getAudioTracks) {
          hookStream(el.srcObject);
        }
      }
    } catch (e) {}
  }, 2000);
  window.__hermesMeetRtcStop = () => {
    for (const mr of window.__hermesRtcStreams.values()) {
      try { if (mr.state !== 'inactive') mr.stop(); } catch (e) {}
    }
  };
  window.__hermesMeetRtcPoll = () => ({
    streams: window.__hermesRtcStreams.size,
    activeStreams: Array.from(window.__hermesRtcStreams.values()).filter(mr => mr && mr.state === 'recording').length,
    err: window.__hermesRtcErr || null
  });
})();
"""


def _patch_silero_vad_batch_limit(max_batch: int = 1500) -> None:
    """Cap SileroVADModel encoder_batch_size from 10000 to max_batch to avoid a 2.4 GB ONNX arena."""
    try:
        from faster_whisper import vad as fw_vad
        import numpy as np
        if getattr(fw_vad.SileroVADModel, "_hermes_batch_patched", False):
            return
        def _bounded_call(self, audio, num_samples: int = 512, context_size_samples: int = 64):
            h = np.zeros((1, 1, 128), dtype="float32")
            c = np.zeros((1, 1, 128), dtype="float32")
            batched_audio = audio.reshape(-1, num_samples)
            context = batched_audio[..., -context_size_samples:].copy()
            context[-1] = 0
            context = np.roll(context, 1, 0)
            batched_audio = np.concatenate([context, batched_audio], 1).reshape(
                -1, num_samples + context_size_samples
            )
            outputs = []
            for i in range(0, batched_audio.shape[0], max_batch):
                output, h, c = self.session.run(
                    None, {"input": batched_audio[i : i + max_batch], "h": h, "c": c}
                )
                outputs.append(output)
            return np.concatenate(outputs, axis=0)
        fw_vad.SileroVADModel.__call__ = _bounded_call
        fw_vad.SileroVADModel._hermes_batch_patched = True
    except Exception:
        pass


def _is_ct2_float16(model_bin: Path) -> bool:
    if not model_bin.is_file():
        return False
    import struct
    dtypes = ("float32", "int8", "int16", "int32", "float16", "bfloat16")
    try:
        with model_bin.open("rb") as fin:
            def read_str():
                n = struct.unpack("H", fin.read(2))[0]
                s = fin.read(n - 1).decode("utf-8")
                fin.read(1)
                return s
            _ver = struct.unpack("I", fin.read(4))[0]
            _spec = read_str()
            _rev = struct.unpack("I", fin.read(4))[0]
            nvars = struct.unpack("I", fin.read(4))[0]
            for _ in range(min(nvars, 20)):
                vname = read_str()
                rank = struct.unpack("B", fin.read(1))[0]
                _dims = [struct.unpack("I", fin.read(4))[0] for _ in range(rank)]
                tid = struct.unpack("B", fin.read(1))[0]
                nbytes = struct.unpack("I", fin.read(4))[0]
                if vname.endswith("/weight"):
                    return dtypes[tid] == "float16"
                fin.seek(nbytes, 1)
    except Exception:
        return False
    return False


def _ensure_ct2_int8_on_disk(model_path_or_id: str) -> bool:
    """If model_path_or_id points to a float16 CTranslate2 model.bin, atomically pre-quantize it to int8 on disk.
    Eliminates the 6.1 GB peak / 2.9 GB MALLOC_LARGE runtime float16->int8 quantization spike per process."""
    p = Path(str(model_path_or_id))
    model_bin = p / "model.bin" if p.is_dir() else (p if p.name == "model.bin" else None)
    if model_bin is None or not _is_ct2_float16(model_bin):
        return False
    import struct
    import numpy as np
    target_bin = model_bin.resolve()
    dtypes = ("float32", "int8", "int16", "int32", "float16", "bfloat16")
    np_dtypes = {"float32": np.float32, "int8": np.int8, "int16": np.int16, "int32": np.int32, "float16": np.float16}
    entries = []
    with target_bin.open("rb") as fin:
        def read_str():
            n = struct.unpack("H", fin.read(2))[0]
            s = fin.read(n - 1).decode("utf-8")
            fin.read(1)
            return s
        ver = struct.unpack("I", fin.read(4))[0]
        spec_name = read_str()
        rev = struct.unpack("I", fin.read(4))[0]
        nvars = struct.unpack("I", fin.read(4))[0]
        for _ in range(nvars):
            vname = read_str()
            rank = struct.unpack("B", fin.read(1))[0]
            dims = [struct.unpack("I", fin.read(4))[0] for _ in range(rank)]
            tid = struct.unpack("B", fin.read(1))[0]
            nbytes = struct.unpack("I", fin.read(4))[0]
            offset = fin.tell()
            fin.seek(nbytes, 1)
            dt_str = dtypes[tid]
            is_q = vname.endswith("/weight") and len(dims) == 2 and dt_str in ("float16", "float32") and not vname.endswith(("/conv1/weight", "/conv2/weight", "/embeddings/weight"))
            entries.append((vname, dims, tid, nbytes, offset, is_q))
        naliases = struct.unpack("I", fin.read(4))[0]
        aliases = [(read_str(), read_str()) for _ in range(naliases)]

    plan = []
    for vname, dims, tid, nbytes, offset, is_q in entries:
        if is_q:
            plan.append((vname, "quant_weight", dims, tid, nbytes, offset))
            plan.append((f"{vname}_scale", "quant_scale", dims, tid, nbytes, offset))
        elif dtypes[tid] == "float16":
            plan.append((vname, "to_f32", dims, tid, nbytes, offset))
        else:
            plan.append((vname, "raw", dims, tid, nbytes, offset))
    plan.sort(key=lambda x: x[0])

    out_aliases = []
    for al, target in aliases:
        out_aliases.append((al, target))
        if target.endswith("/weight") and not target.endswith(("/conv1/weight", "/conv2/weight", "/embeddings/weight")):
            out_aliases.append((f"{al}_scale", f"{target}_scale"))

    tmp_bin = target_bin.parent / f"{target_bin.name}.int8.{os.getpid()}.tmp"
    cache_last = {}
    with target_bin.open("rb") as fin, tmp_bin.open("wb") as fout:
        def write_str(s: str):
            b = s.encode("utf-8")
            fout.write(struct.pack("H", len(b) + 1))
            fout.write(b)
            fout.write(struct.pack("B", 0))
        fout.write(struct.pack("I", ver))
        write_str(spec_name)
        fout.write(struct.pack("I", rev))
        fout.write(struct.pack("I", len(plan)))

        for out_name, kind, dims, tid, nbytes, offset in plan:
            if kind in ("quant_weight", "quant_scale"):
                base_name = out_name[:-6] if kind == "quant_scale" else out_name
                if base_name not in cache_last:
                    cache_last.clear()
                    fin.seek(offset)
                    raw = fin.read(nbytes)
                    arr = np.frombuffer(raw, dtype=np_dtypes[dtypes[tid]]).reshape(dims).astype(np.float32)
                    old_shape = None
                    if len(arr.shape) == 3:
                        old_shape = arr.shape
                        arr = arr.reshape(arr.shape[0], -1)
                    amax = np.amax(np.absolute(arr), axis=1)
                    amax[amax == 0] = 127.0
                    scale = (127.0 / amax).astype(np.float32)
                    q_arr = np.rint(arr * np.expand_dims(scale, 1)).astype(np.int8)
                    if old_shape:
                        q_arr = q_arr.reshape(old_shape)
                    cache_last[base_name] = (
                        (list(q_arr.shape), 1, q_arr.tobytes()),
                        (list(scale.shape), 0, scale.tobytes()),
                    )
                    del arr, q_arr, scale, raw
                w_item, s_item = cache_last[base_name]
                out_dims, out_tid, out_bytes = w_item if kind == "quant_weight" else s_item
            elif kind == "to_f32":
                fin.seek(offset)
                raw = fin.read(nbytes)
                arr = np.frombuffer(raw, dtype=np.float16).reshape(dims).astype(np.float32)
                out_dims, out_tid, out_bytes = dims, 0, arr.tobytes()
            else:
                fin.seek(offset)
                out_dims, out_tid, out_bytes = dims, tid, fin.read(nbytes)

            write_str(out_name)
            fout.write(struct.pack("B", len(out_dims)))
            for d in out_dims:
                fout.write(struct.pack("I", d))
            fout.write(struct.pack("B", out_tid))
            fout.write(struct.pack("I", len(out_bytes)))
            fout.write(out_bytes)

        fout.write(struct.pack("I", len(out_aliases)))
        for al, target in out_aliases:
            write_str(al)
            write_str(target)

    os.replace(tmp_bin, target_bin)
    return True


class _RtcTranscriber:
    """Decodes recorded WebRTC audio and transcribes it with faster-whisper.

    MediaRecorder timeslice blobs are NOT standalone files: only the first blob per
    stream carries the EBML/Tracks header; continuation blobs are raw slices of the
    same byte stream (sometimes with a fresh EBML header when Chrome restarts a
    segment). So fragments are appended, in order, to one growing ``stream_NN.webm``
    per stream — re-headers stripped down to the first Cluster element — and the
    merged file is re-decoded per batch, transcribing only the PCM beyond what was
    already transcribed. One worker thread per stream keeps fragments in order;
    silence is skipped by a peak gate and VAD. Whisper runs lazily so the bot still
    joins/records when av/faster-whisper are missing (merged audio stays on disk
    under ``audio/`` for post-processing).
    """

    _EBML_MAGIC = b"\x1a\x45\xdf\xa3"
    _CLUSTER_ID = b"\x1f\x43\xb6\x75"

    def __init__(self, cfg: _BotConfig, state: _BotState, stop_flag: dict):
        self.cfg, self.state, self.stop = cfg, state, stop_flag
        self._queue = deque()          # (stream_id, nbytes)
        self._lock = threading.Lock()
        self._whisper_lock = threading.Lock()
        self.threads = []
        self._last_text = {}
        self._transcribed = {}         # stream_id → samples already transcribed
        self._decoded_bytes = {}       # stream_id → byte offset in merged WebM already decoded
        self._webm_headers = {}        # stream_id → EBML+Tracks header bytes before first Cluster
        self._last_cluster_off = {}    # stream_id → byte offset of latest WebM Cluster header
        self._cluster_base_samples = {}  # stream_id → cumulative PCM samples prior to _last_cluster_off
        self._stream_lang = {}         # stream_id → most recent detected language
        self._stream_lang_locked = {}  # stream_id → sticky locked language once >=3s @ prob>=0.85
        self._stream_lang_sec = {}     # stream_id → cumulative high-confidence speech seconds
        self._detected_language = None
        self._model = None
        self._mlx_model = None
        self._whisper_failed = False

    def _whisper(self):
        if self._model is not None:
            return self._model
        with self._whisper_lock:
            if self._model is None:
                _patch_silero_vad_batch_limit(1500)
                _ensure_ct2_int8_on_disk(self.cfg.whisper_model)
                from faster_whisper import WhisperModel
                cpu_threads = int(os.environ.get("HERMES_MEET_CPU_THREADS", "2") or 2)
                self._model = WhisperModel(
                    self.cfg.whisper_model, device="cpu", compute_type="int8",
                    cpu_threads=cpu_threads,
                    download_root=str(Path.home() / ".open-webui/cache/whisper/models"))
        return self._model

    def _transcribe_mlx_dynamic(
        self,
        tail,
        lang_env: Optional[str],
        prompt_env: Optional[str],
        allowed_langs: Optional[set[str]] = None,
        speeches: Optional[list[dict]] = None,
    ):
        """Run Simul-Whisper style variable-length dynamic encoder via `voice_gpu_worker.py` (127.0.0.1:8817)
        on the GUI main thread, avoiding background-thread Metal (`IOGPUCommandQueueSubmitCommandBuffers`) `UNs` deadlocks
        and duplicate 2.7 GB per-bot Metal memory allocations.
        """
        import base64
        import gc
        import importlib
        import io
        import urllib.request
        import wave
        import numpy as np
        from types import SimpleNamespace

        if speeches:
            speech_pcm = np.concatenate([tail[sp["start"]:sp["end"]] for sp in speeches])
            seg_start_s = float(speeches[0]["start"]) / 16000.0
            seg_end_s = float(speeches[-1]["end"]) / 16000.0
        else:
            speech_pcm = tail
            seg_start_s = 0.0
            seg_end_s = max(1.0, float(len(tail)) / 16000.0)

        window_samples = 25 * 16000
        total_samples = len(speech_pcm)
        chunk_ranges = (
            [(off, min(total_samples, off + window_samples)) for off in range(0, total_samples, window_samples)]
            if total_samples > 30 * 16000
            else [(0, total_samples)]
        )

        if os.environ.get("HERMES_MEET_INPROC_MLX", "0").strip() != "1":
            worker_url = os.environ.get("HERMES_MEET_GPU_WORKER_URL", "http://127.0.0.1:8817/transcribe").strip()
            worker_tok = os.environ.get("VOICE_GPU_WORKER_TOKEN", "").strip()
            if not worker_tok:
                tok_file = Path.home() / ".hermes" / "state" / "voice-gpu-worker.token"
                try:
                    if tok_file.is_file():
                        worker_tok = tok_file.read_text(encoding="ascii").strip()
                except OSError:
                    worker_tok = ""
            req_headers = {"Content-Type": "application/json"}
            if worker_tok:
                req_headers["X-Voice-Worker-Token"] = worker_tok
                req_headers["Authorization"] = f"Bearer {worker_tok}"
            segs = []
            det_lang = lang_env if (lang_env and lang_env != "auto") else "sv"
            worker_err_exc: Optional[Exception] = None
            for c_start, c_end in chunk_ranges:
                c_pcm = np.asarray(speech_pcm[c_start:c_end], dtype=np.float32)
                if len(c_pcm) < 3200:
                    continue
                peak = float(np.max(np.abs(c_pcm))) if len(c_pcm) else 0.0
                if peak < 0.005:
                    continue
                norm_pcm = np.clip((c_pcm / peak) * 0.9, -1.0, 1.0)
                pcm_i16 = (norm_pcm * 32767.0).astype(np.int16).tobytes()
                wav_buf = io.BytesIO()
                with wave.open(wav_buf, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(16000)
                    wf.writeframes(pcm_i16)
                body_obj = {
                    "audio_b64": base64.b64encode(wav_buf.getvalue()).decode("ascii"),
                    "ext": "wav",
                    "fast": True,
                    "voice_gate": "off",
                }
                if prompt_env:
                    body_obj["initial_prompt"] = str(prompt_env)[:240]
                payload = json.dumps(body_obj).encode("utf-8")
                try:
                    req = urllib.request.Request(
                        worker_url,
                        data=payload,
                        headers=req_headers,
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=18.0) as resp:
                        out = json.loads(resp.read().decode("utf-8"))
                    txt = str(out.get("transcript") or "").strip()
                    langs = out.get("detected_languages") or []
                    if langs and isinstance(langs, list) and langs[0]:
                        det_lang = str(langs[0]).lower()
                    if txt and not re.search(r"\b(\w+)(?:[\s,]+\1){3,}", txt, re.IGNORECASE):
                        c_s = seg_start_s + (float(c_start) / 16000.0)
                        c_e = min(seg_end_s, seg_start_s + (float(c_end) / 16000.0))
                        segs.append(SimpleNamespace(text=txt, start=c_s, end=c_e))
                except Exception as exc:
                    sys.stderr.write(f"meet rtc: voice_gpu_worker chunk {c_start}..{c_end} deferred ({exc})\n")
                    worker_err_exc = exc
                    break
            if worker_err_exc is not None and not segs:
                raise RuntimeError(f"voice_gpu_worker failed: {worker_err_exc}") from worker_err_exc
            info = SimpleNamespace(
                language=det_lang or "sv",
                language_probability=0.98,
                no_speech_prob=0.0 if segs else 0.5,
                compression_ratio=1.0,
            )
            return segs, info

        asr_site = "/Users/emirsaffar/.hermes/tools/asr-sv/.venv/lib/python3.11/site-packages"
        if Path(asr_site).is_dir() and asr_site not in sys.path:
            sys.path.insert(0, asr_site)
        mx = importlib.import_module("mlx.core")
        nn = importlib.import_module("mlx.nn")
        ModelHolder = importlib.import_module("mlx_whisper.transcribe").ModelHolder
        mlx_audio = importlib.import_module("mlx_whisper.audio")
        log_mel_spectrogram = mlx_audio.log_mel_spectrogram
        pad_or_trim = mlx_audio.pad_or_trim
        DecodingOptions = importlib.import_module("mlx_whisper.decoding").DecodingOptions
        get_tokenizer = importlib.import_module("mlx_whisper.tokenizer").get_tokenizer

        mlx_repo = os.environ.get(
            "HERMES_MEET_MLX_MODEL",
            "models--mlx-community--whisper-large-v3-turbo",
        ).strip()
        snap_root = Path.home() / ".cache/huggingface/hub" / mlx_repo / "snapshots"
        model_path = str(max(snap_root.iterdir())) if snap_root.is_dir() else mlx_repo
        with self._whisper_lock:
            if self._mlx_model is None:
                m = ModelHolder.get_model(model_path, mx.float16)

                def _dynamic_encoder_call(enc_self, x):
                    if x.shape[-1] == enc_self.ln_post.weight.shape[0]:
                        return x
                    x = nn.gelu(enc_self.conv1(x))
                    x = nn.gelu(enc_self.conv2(x))
                    seq_len = x.shape[1]
                    x = x + enc_self._positional_embedding[:seq_len]
                    for block in enc_self.blocks:
                        x, _, _ = block(x)
                    return enc_self.ln_post(x)

                type(m.encoder).__call__ = _dynamic_encoder_call
                self._mlx_model = m
            m = self._mlx_model
            window_samples = 25 * 16000
            total_samples = len(speech_pcm)
            chunk_ranges = (
                [(off, min(total_samples, off + window_samples)) for off in range(0, total_samples, window_samples)]
                if total_samples > 30 * 16000
                else [(0, total_samples)]
            )
            segs = []
            is_auto_lang = (not lang_env) or (lang_env == "auto") or lang_env.startswith("auto_")
            det_lang = "sv" if is_auto_lang else lang_env
            det_prob = 0.98
            no_speech_p = 0.0
            comp_ratio = 1.0
            for c_start, c_end in chunk_ranges:
                c_pcm = speech_pcm[c_start:c_end]
                if len(c_pcm) < 1600:
                    continue
                dur_s = max(1.0, float(len(c_pcm)) / 16000.0)
                dyn_frames = max(1200, min(3000, ((int(dur_s * 100) + 400 + 99) // 100) * 100))
                mel = pad_or_trim(
                    log_mel_spectrogram(c_pcm, n_mels=m.dims.n_mels, padding=480000),
                    dyn_frames,
                    axis=-2,
                ).astype(mx.float16)
                audio_features = m.encoder(mel[None])
                if is_auto_lang:
                    tok = get_tokenizer(
                        m.is_multilingual,
                        num_languages=m.num_languages,
                        language="en",
                        task="transcribe",
                    )
                    x_sot = mx.array([[tok.sot]])
                    logits = m.logits(x_sot, audio_features)[:, 0]
                    mask = mx.full(logits.shape[-1], -mx.inf, dtype=mx.float32)
                    if allowed_langs:
                        for tid_tok, code in zip(tok.all_language_tokens, tok.all_language_codes):
                            if code in allowed_langs:
                                mask[tid_tok] = 0.0
                    else:
                        mask[list(tok.all_language_tokens)] = 0.0
                    probs = mx.softmax(logits + mask, axis=-1)[0]
                    code_to_prob = {
                        code: float(probs[tid_tok].item())
                        for tid_tok, code in zip(tok.all_language_tokens, tok.all_language_codes)
                    }
                    sv_p = code_to_prob.get("sv", 0.0)
                    en_p = code_to_prob.get("en", 0.0)
                    pl_p = code_to_prob.get("pl", 0.0)
                    if pl_p >= 0.72 and pl_p >= max(sv_p, en_p):
                        det_lang = "pl"
                        det_prob = pl_p
                    elif en_p >= 0.35 and en_p > sv_p * 1.35:
                        det_lang = "en"
                        det_prob = en_p
                    elif sv_p >= 0.10 or "sv" in (allowed_langs or {"sv"}):
                        det_lang = "sv"
                        det_prob = max(sv_p, 0.5)
                    else:
                        best_idx = int(mx.argmax(probs).item())
                        lang_map = dict(zip(tok.all_language_tokens, tok.all_language_codes))
                        det_lang = lang_map.get(best_idx, "sv")
                        det_prob = float(probs[best_idx].item())
                opts = DecodingOptions(
                    language=det_lang,
                    temperature=0.0,
                    fp16=True,
                    prompt=prompt_env,
                    sample_len=max(24, min(224, int(dur_s * 12))),
                )
                res = m.decode(audio_features[0], opts)
                no_speech_p = float(getattr(res, "no_speech_prob", 0.0) or 0.0)
                comp_ratio = float(getattr(res, "compression_ratio", 1.0) or 1.0)
                txt = (getattr(res, "text", "") or "").strip()
                if (comp_ratio > 2.4 or re.search(r"\b(\w+)(?:[\s,]+\1){3,}", txt, re.IGNORECASE) or "tretkora" in txt.lower()) and prompt_env:
                    res_unprompted = m.decode(
                        audio_features[0],
                        DecodingOptions(
                            language=det_lang,
                            temperature=0.0,
                            fp16=True,
                            prompt=None,
                            sample_len=max(24, min(224, int(dur_s * 12))),
                        ),
                    )
                    alt_comp = float(getattr(res_unprompted, "compression_ratio", 1.0) or 1.0)
                    alt_txt = (getattr(res_unprompted, "text", "") or "").strip()
                    if alt_comp <= 2.4 and alt_txt:
                        res, comp_ratio, txt = res_unprompted, alt_comp, alt_txt
                        no_speech_p = float(getattr(res_unprompted, "no_speech_prob", 0.0) or 0.0)
                if no_speech_p <= 0.75 and comp_ratio <= 2.4 and txt:
                    c_s = seg_start_s + (float(c_start) / 16000.0)
                    c_e = min(seg_end_s, seg_start_s + (float(c_end) / 16000.0))
                    segs.append(SimpleNamespace(text=txt, start=c_s, end=c_e))
            try:
                if hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
                    mx.metal.clear_cache()
                elif hasattr(mx, "clear_cache"):
                    mx.clear_cache()
            except Exception:
                pass
            gc.collect()
        info = SimpleNamespace(
            language=det_lang or "sv",
            language_probability=det_prob,
            no_speech_prob=0.0 if segs else no_speech_p,
            compression_ratio=1.0 if segs else comp_ratio,
        )
        return segs, info

    def _decode_bytes(self, buf: bytes):
        import io
        import av
        import numpy as np
        c = av.open(io.BytesIO(buf))
        astream = next((s for s in c.streams if s.type == "audio"), None)
        if astream is None:
            c.close()
            return None
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        pcm = bytearray()
        for frame in c.decode(astream):
            rf = resampler.resample(frame)
            for f in (rf if isinstance(rf, list) else [rf]):
                pcm.extend(f.to_ndarray().tobytes())
        c.close()
        return np.frombuffer(bytes(pcm), dtype=np.int16).astype(np.float32) / 32768.0

    def _decode(self, path: Path):
        import av
        import numpy as np
        c = av.open(str(path))
        astream = next((s for s in c.streams if s.type == "audio"), None)
        if astream is None:
            c.close()
            return None
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        pcm = bytearray()
        for frame in c.decode(astream):
            rf = resampler.resample(frame)
            for f in (rf if isinstance(rf, list) else [rf]):
                pcm.extend(f.to_ndarray().tobytes())
        c.close()
        return np.frombuffer(bytes(pcm), dtype=np.int16).astype(np.float32) / 32768.0

    def _merge_fragment_immediately(self, stream_id: int, path: Path) -> int:
        merged = self.cfg.out_dir / "audio" / f"stream_{stream_id:02d}.webm"
        merged.parent.mkdir(parents=True, exist_ok=True)
        try:
            data = path.read_bytes()
            now_ts = time.time()
            chunk_ms = float(os.environ.get("HERMES_MEET_CHUNK_MS", "10000") or 10000)
            s_key = str(stream_id)
            if s_key not in self.state.stream_meta:
                self.state.stream_meta[s_key] = {
                    "streamId": stream_id,
                    "firstChunkEpoch": round(now_ts, 3),
                    "streamStartEpoch": round(now_ts - (chunk_ms / 1000.0), 3),
                    "chunks": 0,
                    "bytes": 0,
                }
            self.state.stream_meta[s_key]["chunks"] = int(self.state.stream_meta[s_key].get("chunks", 0)) + 1
            self.state.stream_meta[s_key]["bytes"] = int(self.state.stream_meta[s_key].get("bytes", 0)) + len(data)
            self.state.stream_meta[s_key]["lastChunkEpoch"] = round(now_ts, 3)
            if data.startswith(self._EBML_MAGIC):
                cluster = data.find(self._CLUSTER_ID)
                if cluster > 0 and stream_id not in self._webm_headers:
                    self._webm_headers[stream_id] = data[:cluster]
                if merged.exists() and merged.stat().st_size > 0 and cluster > 0:
                    data = data[cluster:]
            with merged.open("ab") as f:
                f.write(data)
            # Do NOT bump last_audio_activity_at here on raw WebM byte length:
            # 10s of digital silence (peak 0.0000) still produces >2 KB WebM chunks,
            # which previously kept empty rooms extending overtime for 4h.
            # Real audio activity is stamped after PCM decode (peak >= 0.01) / VAD.
            self.state.set(
                audio_fragments=self.state.audio_fragments + 1,
            )
            _quiet(path.unlink)
            return len(data)
        except Exception as e:
            sys.stderr.write(f"meet rtc: merge {path.name} failed: {e}\n")
            return 0

    def submit(self, stream_id: int, path: Path) -> None:
        with self._lock:
            nbytes = self._merge_fragment_immediately(stream_id, path)
            self._queue.append((stream_id, nbytes))
        alive = any(t.name == f"meet-rtc-{stream_id}" and t.is_alive() for t in self.threads)
        if not alive:
            t = threading.Thread(target=self._worker, args=(stream_id,),
                                 name=f"meet-rtc-{stream_id}", daemon=True)
            self.threads.append(t)
            t.start()

    def _pop(self, stream_id):
        with self._lock:
            for item in self._queue:
                if item[0] == stream_id:
                    self._queue.remove(item)
                    return item
        return None

    def _drain_stream_queue(self, stream_id: int) -> int:
        """Drain all queued items for stream_id whose bytes are already merged on disk."""
        drained = 0
        with self._lock:
            keep = deque()
            for item in self._queue:
                if item[0] == stream_id:
                    drained += int(item[1] or 0)
                else:
                    keep.append(item)
            self._queue = keep
        return drained

    def _worker(self, stream_id: int) -> None:
        label = f"Voice {stream_id}"
        merged = self.cfg.out_dir / "audio" / f"stream_{stream_id:02d}.webm"
        merged.parent.mkdir(parents=True, exist_ok=True)  # standalone/offline use
        fresh_bytes, last_flush = 0, time.time()
        flush_sec = float(os.environ.get("HERMES_MEET_FLUSH_SEC", "10") or 10)
        idle_flush_sec = max(flush_sec + 1.0, 20.0 if flush_sec >= 10.0 else flush_sec * 1.5)
        while True:
            if self.stop.get("stop"):
                self._drain_stream_queue(stream_id)
                self._flush_stream(stream_id, merged, label)
                return
            item = self._pop(stream_id)
            if item is None:
                if self.stop.get("stop"):
                    self._drain_stream_queue(stream_id)
                    self._flush_stream(stream_id, merged, label)
                    return
                # idle: flush whatever accumulated so the transcript stays near-live
                if fresh_bytes > 0 and time.time() - last_flush > idle_flush_sec:
                    self._drain_stream_queue(stream_id)
                    self._flush_stream(stream_id, merged, label)
                    fresh_bytes, last_flush = 0, time.time()
                time.sleep(0.25)
                continue
            _, nbytes = item
            fresh_bytes += int(nbytes or 0)
            if fresh_bytes > 400_000 or time.time() - last_flush > flush_sec:
                self._drain_stream_queue(stream_id)
                self._flush_stream(stream_id, merged, label)
                fresh_bytes, last_flush = 0, time.time()

    def _decode_incremental_tail(self, stream_id: int, merged: Path):
        """Decode only the newly appended WebM clusters in O(1) time; support mid-cluster cursor when needed."""
        done = self._transcribed.get(stream_id, 0)
        min_tail_samples = int(16000 * (0.8 if os.environ.get("HERMES_MEET_REALTIME_STANDUP") == "1" else 5.0))
        if "_decode" in self.__dict__:
            audio = self._decode(merged)
            if audio is None or len(audio) <= done + min_tail_samples:
                return None, done
            tail = audio[done:]
            self._transcribed[stream_id] = len(audio)
            return tail, done

        file_size = merged.stat().st_size
        prev_off = self._decoded_bytes.get(stream_id, 0)
        if prev_off > 0 and file_size <= prev_off:
            return None, done

        try:
            with merged.open("rb") as f:
                if stream_id not in self._webm_headers:
                    head_probe = f.read(4096)
                    if head_probe.startswith(self._EBML_MAGIC):
                        first_cl = head_probe.find(self._CLUSTER_ID)
                        if first_cl > 0:
                            self._webm_headers[stream_id] = head_probe[:first_cl]
                            self._last_cluster_off[stream_id] = first_cl
                            self._cluster_base_samples[stream_id] = 0
                header = self._webm_headers.get(stream_id)
                if header is not None:
                    start_off = max(prev_off, len(header))
                    if file_size > start_off:
                        f.seek(start_off)
                        new_clusters = f.read(file_size - start_off)
                        if new_clusters.startswith(self._CLUSTER_ID):
                            tail = self._decode_bytes(header + new_clusters)
                            if tail is not None:
                                if len(tail) <= min_tail_samples:
                                    return None, done
                                self._last_cluster_off[stream_id] = start_off
                                self._cluster_base_samples[stream_id] = done
                                self._decoded_bytes[stream_id] = file_size
                                self._transcribed[stream_id] = done + len(tail)
                                return tail, done
                    cl_off = self._last_cluster_off.get(stream_id, len(header))
                    base_samples = self._cluster_base_samples.get(stream_id, 0)
                    if file_size > cl_off:
                        f.seek(cl_off)
                        chunk_bytes = f.read(file_size - cl_off)
                        if chunk_bytes.startswith(self._CLUSTER_ID):
                            combined = self._decode_bytes(header + chunk_bytes)
                            if combined is not None:
                                rel_start = max(0, done - base_samples)
                                if len(combined) <= rel_start + min_tail_samples:
                                    return None, done
                                tail = combined[rel_start:]
                                total_now = base_samples + len(combined)
                                last_cl_rel = chunk_bytes.rfind(self._CLUSTER_ID, 4)
                                if last_cl_rel > 0:
                                    tail_cl_pcm = self._decode_bytes(header + chunk_bytes[last_cl_rel:])
                                    if tail_cl_pcm is not None:
                                        self._cluster_base_samples[stream_id] = total_now - len(tail_cl_pcm)
                                        self._last_cluster_off[stream_id] = cl_off + last_cl_rel
                                self._decoded_bytes[stream_id] = file_size
                                self._transcribed[stream_id] = total_now
                                return tail, done
        except Exception:
            pass

        audio = self._decode(merged)
        if audio is None or len(audio) <= done + min_tail_samples:
            return None, done
        tail = audio[done:]
        self._decoded_bytes[stream_id] = file_size
        self._transcribed[stream_id] = len(audio)
        return tail, done

    def _flush_stream(self, stream_id: int, merged: Path, label: str) -> None:
        """Decode the merged stream file incrementally and transcribe only the PCM not yet done."""
        if not merged.exists() or merged.stat().st_size == 0:
            return
        try:
            tail, done = self._decode_incremental_tail(stream_id, merged)
        except Exception as e:
            sys.stderr.write(f"meet rtc: decode {merged.name} failed: {e}\n")
            return
        if tail is None:
            return
        try:
            peak = float(abs(tail).max())
            sys.stderr.write(f"meet rtc: flush stream {stream_id}: +{len(tail)/16000:.1f}s new audio, peak {peak:.4f}\n")
            if peak < 0.01:  # digital silence / DTX noise floor
                return
            self.state.set(last_audio_activity_at=time.time())
        except Exception:
            return
        speech_dur_s = 0.0
        speeches = None
        try:
            _patch_silero_vad_batch_limit(1500)
            from faster_whisper.vad import get_speech_timestamps, VadOptions
            speeches = get_speech_timestamps(
                tail, VadOptions(threshold=0.5, min_speech_duration_ms=350, speech_pad_ms=200)
            )
            if not speeches:
                return
            speech_dur_s = sum(sp["end"] - sp["start"] for sp in speeches) / 16000.0
            if speech_dur_s > 0.25:
                self.state.set(last_audio_activity_at=time.time())
        except Exception:
            pass
        use_mlx_dynamic = os.environ.get("HERMES_MEET_ASR_BACKEND", "faster_whisper").strip().lower() in ("mlx", "mlx_dynamic")
        model = None
        if not use_mlx_dynamic:
            try:
                model = self._whisper()
            except Exception as e:
                if not self._whisper_failed:
                    self._whisper_failed = True
                    self.state.set(error=f"whisper unavailable ({e}) — merged audio kept on disk")
                return
        try:
            raw_lang_env = os.environ.get("HERMES_MEET_LANGUAGE", "").strip() or None
            lang_env = raw_lang_env
            multilang_set = {
                x.strip().lower()
                for x in os.environ.get("HERMES_MEET_MULTILANG", "").split(",")
                if x.strip()
            }
            if lang_env == "auto" or lang_env is None:
                if use_mlx_dynamic:
                    lang_env = "auto"
                elif multilang_set:
                    lang_env = self._stream_lang_locked.get(stream_id)
                else:
                    lang_env = self._detected_language
            prompt_env = os.environ.get("HERMES_MEET_INITIAL_PROMPT", "").strip() or self._last_text.get(stream_id) or None
            segs: list = []
            _info = None
            if use_mlx_dynamic:
                try:
                    segs, _info = self._transcribe_mlx_dynamic(
                        tail,
                        lang_env=lang_env,
                        prompt_env=prompt_env,
                        allowed_langs=multilang_set or None,
                        speeches=speeches,
                    )
                except Exception as mlx_err:
                    sys.stderr.write(f"meet rtc: mlx_dynamic failed ({mlx_err}), falling back to faster_whisper\n")
                    use_mlx_dynamic = False
                    model = self._whisper()
            if not use_mlx_dynamic:
                assert model is not None
                # Normalize auto / auto_sv_en / auto_* to None so faster_whisper runs language detection
                # instead of crashing with ValueError: 'auto_sv_en' is not a valid language code.
                fw_lang = None if (not lang_env or lang_env == "auto" or lang_env.startswith("auto_")) else lang_env
                with self._whisper_lock:
                    segs_iter, _info = model.transcribe(
                        tail,
                        language=fw_lang,
                        vad_filter=True,
                        vad_parameters=dict(threshold=0.5, min_speech_duration_ms=350, speech_pad_ms=200),
                        beam_size=1,
                        temperature=0.0,
                        condition_on_previous_text=False,
                        initial_prompt=prompt_env,
                    )
                    segs = list(segs_iter)
                    det_lang = getattr(_info, "language", None)
                    if multilang_set and det_lang not in multilang_set and det_lang not in ("no", "da"):
                        fallback_lang = self._stream_lang_locked.get(stream_id) or self._stream_lang.get(stream_id, "en")
                        segs_iter, _info = model.transcribe(
                            tail,
                            language=fallback_lang,
                            vad_filter=True,
                            vad_parameters=dict(threshold=0.5, min_speech_duration_ms=350, speech_pad_ms=200),
                            beam_size=1,
                            temperature=0.0,
                            condition_on_previous_text=False,
                            initial_prompt=prompt_env,
                        )
                        segs = list(segs_iter)
            det_lang = getattr(_info, "language", None)
            lang_prob = float(getattr(_info, "language_probability", 0.0) or 0.0)
            if multilang_set and det_lang in multilang_set and det_lang != "pl":
                self._stream_lang[stream_id] = det_lang
                if lang_prob >= 0.85 and speech_dur_s > 0.0:
                    acc_s = self._stream_lang_sec.get(stream_id, 0.0) + speech_dur_s
                    self._stream_lang_sec[stream_id] = acc_s
                    if acc_s >= 3.0:
                        self._stream_lang_locked[stream_id] = det_lang
            if (
                not multilang_set
                and self._detected_language is None
                and speech_dur_s >= 3.0
                and det_lang
                and det_lang != "pl"
                and lang_prob >= 0.80
            ):
                self._detected_language = det_lang
            base_offset_s = float(done) / 16000.0
            _hallucination_pat = re.compile(
                r"^(?:mikael wiehe:?|tack till elever och personal.*|undertextning:?.*|textning\.nu.*)$",
                re.IGNORECASE,
            )
            s_meta = self.state.stream_meta.get(str(stream_id), {})
            anchor = s_meta.get("streamStartEpoch") or self.state.joined_at or self.state.join_attempted_at or time.time()
            for s in segs:
                text = (s.text or "").strip()
                if re.search(r"\b(\w+)(?:[\s,]+\1){4,}", text, re.IGNORECASE):
                    continue
                if text and not _hallucination_pat.match(text):
                    seg_offset_s = base_offset_s + float(getattr(s, "start", 0.0) or 0.0)
                    seg_epoch = float(anchor) + seg_offset_s
                    resolved_speaker = self.state.resolve_speaker_at(seg_epoch, fallback=label)
                    self.state.record_caption(speaker=resolved_speaker, text=text, offset_s=seg_offset_s)
                    self._last_text[stream_id] = text
        except Exception as e:
            sys.stderr.write(f"meet rtc: transcribe {merged.name} failed: {e}\n")


# JS injected into the Meet tab: MutationObserver on the caption container
# collects {speaker, text}; ``window.__hermesMeetDrain()`` pulls new entries.
_CAPTION_OBSERVER_JS = r"""
(() => {
  if (window.__hermesMeetInstalled) return;
  window.__hermesMeetInstalled = true;
  window.__hermesMeetQueue = [];

  const captionSelectors = [
    '[role="region"][aria-label*="aption" i]',
    '[role="region"][aria-label*="textning" i]',
    '[role="region"][aria-label*="undertext" i]',
    'div[jsname="YSxPC"]',  // legacy
    'div[jsname="tgaKEf"]', // current (Apr 2026)
  ];

  function findCaptionRoot() {
    for (const sel of captionSelectors) {
      const el = document.querySelector(sel);
      if (el) return el;
    }
    return null;
  }

  function pushEntry(speaker, text) {
    if (!text || !text.trim()) return;
    window.__hermesMeetQueue.push({
      ts: Date.now(),
      speaker: (speaker || '').trim(),
      text: text.trim(),
    });
  }

  function scan(root) {
    // Meet captions render as rows of speaker label + text block. Selectors
    // vary across Meet rewrites; try a few shapes and fall back to raw text.
    const rows = root.querySelectorAll('div[jsname="dsyhDe"], div.CNusmb, div.TBMuR');
    if (rows.length) {
      rows.forEach((row) => {
        const spkEl = row.querySelector('div.KcIKyf, div.zs7s8d, span[jsname="YSxPC"]');
        const txtEl = row.querySelector('div.bh44bd, span[jsname="tgaKEf"], div.iTTPOb');
        pushEntry(spkEl ? spkEl.innerText : '', txtEl ? txtEl.innerText : row.innerText);
      });
      return;
    }
    // Fallback: treat the whole region's innerText as one anonymous line.
    pushEntry('', (root.innerText || '').split('\n').filter(Boolean).pop());
  }

  let attachedEl = null;
  let attachedObs = null;

  function attach() {
    const el = findCaptionRoot();
    if (!el) return false;
    if (el === attachedEl && document.contains(attachedEl)) return true;
    if (attachedObs) {
      try { attachedObs.disconnect(); } catch (e) {}
    }
    attachedEl = el;
    attachedObs = new MutationObserver(() => scan(el));
    attachedObs.observe(el, { childList: true, subtree: true, characterData: true });
    scan(el);
    return true;
  }

  // Keep watching on interval so caption container remounts re-attach cleanly.
  attach();
  setInterval(() => {
    if (!attachedEl || !document.contains(attachedEl)) {
      attachedEl = null;
      attach();
    }
  }, 1500);

  window.__hermesMeetDrain = () => {
    const out = window.__hermesMeetQueue.slice();
    window.__hermesMeetQueue = [];
    return out;
  };

  window.__hermesSpeakerQueue = [];
  window.__hermesCleanSpeakerName = (raw) => {
    let s = (raw || '').replace(/\s+/g, ' ').trim();
    if (/^(?:(?:och|and)\s+\d+\s+(?:till|more|andra|others)|\+\s*\d+)$/i.test(s)) return '';
    for (let i = 0; i < 3; i++) {
      const prev = s;
      s = s.replace(/\s+(?:och|and|\+)\s+\d+\s+(?:till|more|andra|others)\b.*$/i, '').trim();
      s = s.replace(/\s*\((?:presentation|presenterar|presenting|skärmdelning|unverified|guest|gäst|external|extern|organizer|organisatör)\)\s*$/i, '').trim();
      s = s.replace(/\s*,\s*(?:muted|unmuted|ljud av|mikrofon av|speaking|pratar|talar)\s*$/i, '').trim();
      s = s.replace(/\s+(?:p[åa]\s+(?:huvud)?sk[äa]rmen|on\s+(?:the\s+)?main\s+screen|pinned\s+to\s+(?:your\s+)?screen|presenterar|is presenting|delar sin sk[äa]rm)\s*$/i, '').trim();
      if (s === prev) break;
    }
    return s;
  };
  window.__hermesExtractTileName = (t) => {
    if (!t) return '';
    // Tier 1: Legacy Meet data-self-name attribute
    const selfName = (t.getAttribute('data-self-name') || '').trim();
    if (selfName) return window.__hermesCleanSpeakerName(selfName);
    // Tier 2: Teams Web v1/v2 & legacy Meet name selectors
    const legacyEl = t.querySelector(
      '[data-tid="participant-display-name"], [data-tid="roster-participant-name"], [data-tid="display-name"], [data-tid="participant-name"], [data-cid="roster-participant-name"], .zWGUib, .KcIKyf, .zs7s8d'
    );
    if (legacyEl) {
      const txt = window.__hermesCleanSpeakerName(legacyEl.innerText || legacyEl.textContent || '');
      if (txt) return txt;
    }
    const uiNoiseRe = /^(?:more_vert|mic|mic_off|videocam|videocam_off|push_pin|keep|keep_off|visual_effects|frame_person|background_replace|devices|volume_up|volume_off|call_end|present_to_all|front_hand|mood|closed_caption|fler alternativ|more options|fäst|pin|ljud av|muted|du|you|mig|me)$/i;
    // Tier 2b: Teams Web v2 tile aria-label ("Klas Hansson-Gladh (Unverified), muted" / "Agnese Noah, speaking")
    const tileAria = (t.getAttribute('aria-label') || '').trim();
    if (tileAria && !/^(?:more options|fler alternativ|video|stage|gallery|roster)/i.test(tileAria)) {
      const firstSeg = tileAria.split(/\s*,\s*/)[0] || '';
      const candAria = window.__hermesCleanSpeakerName(firstSeg);
      if (candAria && candAria.length >= 2 && candAria.length <= 80 && !uiNoiseRe.test(candAria) && /[A-Za-zÅÄÖåäö]/.test(candAria)) {
        return candAria;
      }
    }
    // Tier 3: Google Meet 2026+ renders tile display names in <span class="notranslate">
    const notrEls = t.querySelectorAll('span.notranslate');
    for (const el of notrEls) {
      if (el.closest('button, [role="button"], [aria-hidden="true"], i, svg')) continue;
      const cand = window.__hermesCleanSpeakerName(el.innerText || el.textContent || '');
      if (cand && cand.length >= 2 && cand.length <= 80 && !uiNoiseRe.test(cand) && !/^[a-z0-9_]+$/.test(cand)) {
        return cand;
      }
    }
    // Tier 4: Stable accessibility label on per-tile action buttons ("Fler alternativ för <Name>" / "More options for <Name>")
    const ariaBtns = t.querySelectorAll('button[aria-label], [role="button"][aria-label]');
    for (const btn of ariaBtns) {
      const lbl = (btn.getAttribute('aria-label') || '').trim();
      const m = lbl.match(/^(?:Fler alternativ f[öo]r|More options for|F[äa]st|Pin)\s+(.+?)(?:\s+p[åa]\s+sk[äa]rmen|\s+to\s+(?:your\s+)?screen)?$/i);
      if (m && m[1]) {
        const cand = window.__hermesCleanSpeakerName(m[1]);
        if (cand && cand.length >= 2 && !uiNoiseRe.test(cand)) return cand;
      }
    }
    // Tier 5: Filtered visible text lines fallback (excludes Material icon ligatures & Meet chrome)
    const lines = (t.innerText || '').split(/\n+/).map((x) => window.__hermesCleanSpeakerName(x)).filter(Boolean);
    for (const ln of lines) {
      if (ln.length >= 2 && ln.length <= 64 && !uiNoiseRe.test(ln) && !/^[a-z0-9_]+$/.test(ln) && !/^\d{1,2}:\d{2}$/.test(ln)) {
        return ln;
      }
    }
    return '';
  };
  window.__hermesActiveSpeaker = () => {
    const botRe = /(notetaker|tl\s*;?\s*dv|tldv|mötesanteckningar|motesanteckningar|techzola\s+(?:assistant|meeting|agent|notetaker|bot|m[öo]tes)|meetings@techzola|moten@techzola|fireflies|otter\.ai)/i;
    const selfRe = /^(\s*(du|you|mig|me)\s*)$/i;
    const isVisible = (el) => {
      if (!el) return false;
      if (el.getAttribute && el.getAttribute('aria-hidden') === 'true') return false;
      try {
        const st = window.getComputedStyle ? window.getComputedStyle(el) : null;
        if (st && (st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity || '1') <= 0.05)) return false;
        const r = el.getBoundingClientRect ? el.getBoundingClientRect() : null;
        if (r && (r.width <= 0 || r.height <= 0)) return false;
      } catch (_e) {}
      return true;
    };
    const isMutedTile = (t) => !!(
      t.getAttribute('data-is-muted') === 'true' ||
      t.querySelector('[data-is-muted="true"], [aria-label*="microphone is off" i], [aria-label*="mikrofonen är av" i], [aria-label*="muted" i]')
    );
    const hasAnimatedAudioBars = (t) => {
      const barsRoot = t.querySelector('.kssMZb, .S7urwe, .HX2H7, [jsname="tgaKEf"], [class*="audio-indicator" i], [data-tid*="voice-level" i], [data-tid*="audio-level" i]');
      if (!barsRoot || !isVisible(barsRoot)) return false;
      const kids = Array.from(barsRoot.querySelectorAll('div, span, svg rect, svg path, svg line')).filter((k) => isVisible(k));
      if (kids.length < 2) return false;
      const heights = kids.map((k) => (k.getBoundingClientRect ? k.getBoundingClientRect().height : 0)).filter((h) => h > 0);
      if (heights.length >= 2) {
        const minH = Math.min(...heights);
        const maxH = Math.max(...heights);
        // Silent Meet indicator renders identical static dots (maxH - minH ~= 0); active speech bounces bar heights.
        if ((maxH - minH) >= 1.5 && maxH >= 6) return true;
      }
      // Modern Google Meet animates audio bars via CSS transform: scaleY(...) or matrix(..., d, ...)
      // without mutating layout height. Check computed scaleY variance across sibling bars.
      const scales = kids.map((k) => {
        try {
          const tf = window.getComputedStyle(k).transform || '';
          if (!tf || tf === 'none') return 1.0;
          const m = tf.match(/matrix\(([^)]+)\)/);
          if (m) {
            const parts = m[1].split(',').map((x) => parseFloat(x.trim()));
            if (parts.length >= 4 && Number.isFinite(parts[3])) return Math.abs(parts[3]);
          }
          const ms = tf.match(/scaleY\(([^)]+)\)/i);
          if (ms && Number.isFinite(parseFloat(ms[1]))) return Math.abs(parseFloat(ms[1]));
        } catch (e) {}
        return 1.0;
      });
      if (scales.length >= 2) {
        const minS = Math.min(...scales);
        const maxS = Math.max(...scales);
        if ((maxS - minS) >= 0.12 && (maxS > 1.02 || (minS < 0.85 && maxS > 0.25))) return true;
      }
      // Telemetry counter for Meet DOM drift diagnostics.
      try {
        window.__hermesAudioBarTelemetry = window.__hermesAudioBarTelemetry || { checks: 0, rootsFound: 0 };
        window.__hermesAudioBarTelemetry.checks += 1;
        window.__hermesAudioBarTelemetry.rootsFound += 1;
      } catch (e) {}
      return false;
    };
    const hasSpeakingRing = (t) => {
      // Google Meet 2026+ and Teams Web v2 highlight active speaker tiles with a blue/indigo border, outline, or box-shadow ring.
      const ringBlueRe = /(?:rgb\(\s*(?:26|66|102|116|138|168|91|98)\s*,\s*(?:115|133|157|166|180|199|95|100)\s*,\s*(?:232|244|246|248|250|199|167)\s*\)|#(?:1a73e8|4285f4|669df6|8ab4f8|a8c7fa|5b5fc7|6264a7))/i;
      const nodes = [t].concat(Array.from(t.children || []).slice(0, 4));
      for (const nd of nodes) {
        try {
          const cs = window.getComputedStyle ? window.getComputedStyle(nd) : null;
          if (!cs) continue;
          const bw = parseFloat(cs.borderTopWidth || '0');
          if (bw >= 2 && ringBlueRe.test(cs.borderTopColor || '')) return true;
          const ow = parseFloat(cs.outlineWidth || '0');
          if (ow >= 2 && ringBlueRe.test(cs.outlineColor || '')) return true;
          if (cs.boxShadow && cs.boxShadow !== 'none' && ringBlueRe.test(cs.boxShadow)) return true;
        } catch (_e) {}
      }
      return false;
    };
    const isTileActivelySpeaking = (t) => {
      if (!t || !isVisible(t) || isMutedTile(t)) return false;
      if (t.getAttribute('data-is-speaking') === 'true' || t.classList.contains('active-speaker')) return true;
      const explicitEl = t.querySelector(
        '[aria-label*="speaking" i], [aria-label*="pratar" i], [aria-label*="talar" i], [data-tid="voice-level-stream-outline"], [data-tid*="speaking" i], [jsname="tgaKEf"][data-speaking="true"]'
      );
      if (explicitEl && isVisible(explicitEl)) return true;
      if (hasAnimatedAudioBars(t)) return true;
      return hasSpeakingRing(t);
    };
    const _TILE_SEL = '[data-participant-id], [data-requested-participant-id], [data-cid="calling-participant-stream"], [data-tid="video-tile"], [data-tid="participant-video-tile"], [data-tid="calling-roster-item"], [data-tid="attendee-list-item"], [data-tid="roster-participant"], [role="listitem"][data-tid*="roster" i], [role="listitem"][data-tid*="participant" i]';
    // 1. Check active-speaker indicators on Meet & Teams participant tiles (exclude static/unanimated containers)
    const tiles = Array.from(document.querySelectorAll(_TILE_SEL));
    let tileSpk = null;
    for (const t of tiles) {
      if (!isTileActivelySpeaking(t)) continue;
      const spk = window.__hermesExtractTileName(t);
      if (spk && !botRe.test(spk) && !selfRe.test(spk)) {
        tileSpk = spk;
        break;
      }
    }
    // 2. Live caption speaker (always inspected so a sticky spotlight/screen-share tile cannot starve captions)
    let capSpk = null;
    let capTextSig = '';
    const capRoot = findCaptionRoot();
    if (capRoot) {
      const spkEls = capRoot.querySelectorAll('div.KcIKyf, div.zs7s8d, span[jsname="YSxPC"], span.NWpY1d');
      if (spkEls.length) {
        const lastSpk = window.__hermesCleanSpeakerName(spkEls[spkEls.length - 1].innerText || '');
        if (lastSpk && !botRe.test(lastSpk) && !selfRe.test(lastSpk)) {
          capSpk = lastSpk;
          capTextSig = (capRoot.innerText || '').slice(-120);
        }
      }
    }
    const nowSec = Date.now() / 1000.0;
    if (capSpk && capTextSig && capTextSig !== (window.__hermesLastCapSig || '')) {
      window.__hermesLastCapSig = capTextSig;
      window.__hermesLastCapSpk = capSpk;
      window.__hermesLastCapTs = nowSec;
    }
    if (tileSpk) {
      // If live captions actively changed speaker within the last 3s and disagree with a stuck tile, trust live captions.
      if (window.__hermesLastCapSpk && (nowSec - (window.__hermesLastCapTs || 0)) <= 3.0 && window.__hermesLastCapSpk !== tileSpk) {
        return window.__hermesLastCapSpk;
      }
      return tileSpk;
    }
    return capSpk || null;
  };
  setInterval(() => {
    const spk = window.__hermesActiveSpeaker && window.__hermesActiveSpeaker();
    if (spk) {
      window.__hermesSpeakerQueue.push({ ts: Date.now() / 1000.0, speaker: spk });
      if (window.__hermesSpeakerQueue.length > 500) window.__hermesSpeakerQueue.shift();
    }
  }, 500);
  window.__hermesDrainSpeakers = () => {
    const out = window.__hermesSpeakerQueue.slice();
    window.__hermesSpeakerQueue = [];
    return out;
  };
  window.__hermesScrapeParticipants = () => {
    const botRe = /(notetaker|tl\s*;?\s*dv|tldv|mötesanteckningar|motesanteckningar|techzola\s+(?:assistant|meeting|agent|notetaker|bot|m[öo]tes)|meetings@techzola|moten@techzola|fireflies|otter\.ai)/i;
    const selfRe = /^(\s*(du|you|mig|me)\s*)$/i;
    const found = new Set();
    const tiles = Array.from(document.querySelectorAll(
      '[data-participant-id], [data-requested-participant-id], [data-cid="calling-participant-stream"], [data-tid="video-tile"], [data-tid="participant-video-tile"], [data-tid="calling-roster-item"], [data-tid="attendee-list-item"], [data-tid="roster-participant"], [role="listitem"][data-tid*="roster" i], [role="listitem"][data-tid*="participant" i]'
    ));
    for (const t of tiles) {
      const cand = window.__hermesExtractTileName(t);
      if (cand && !botRe.test(cand) && !selfRe.test(cand) && !/^Voice\s+\d+$/i.test(cand)) {
        found.add(cand);
      }
    }
    return Array.from(found);
  };
})();
"""

# Best-effort caption toggle: Meet binds it to the ``c`` key; click targeting is too brittle.
_ENABLE_CAPTIONS_JS = (
    "(() => { document.body.dispatchEvent(new KeyboardEvent('keydown', "
    "{ key: 'c', code: 'KeyC', keyCode: 67, which: 67, bubbles: true })); return true; })();")

_LEAVE_CALL_JS = (
    "() => { const b = document.querySelector('button[aria-label*=\"eave call\" i], button[aria-label*=\"ämna samtal\" i], button[aria-label*=\"Avsluta samtal\" i], button[id=\"hangup-button\"], button[data-tid=\"hangup-main-btn\"], button[data-tid*=\"hangup\" i]');"
    " if (b) b.click(); }")

# Shared JS helper: extract visible UI chrome text from document.body EXCLUDING live captions,
# chat panels, scripts/styles, and hidden subtrees so human speech or chat messages can never
# hijack Meet state probes (_ADMISSION_PROBE_JS, _PARTICIPANT_COUNT_JS, _DENIED_PROBE_JS,
# _HUMAN_PRESENTING_PROBE_JS).
_CLEAN_CHROME_TEXT_FN_JS = r"""
      const _getCleanChromeText = () => {
        if (!document.body) return '';
        const excl = '[role="region"][aria-label*="caption" i], [role="region"][aria-label*="textning" i], [role="region"][aria-label*="undertext" i], [aria-label*="caption" i], [aria-label*="textning" i], [aria-label*="undertext" i], [jsname="tgaKEf"], [jsname="YSxPC"], .a4cQT, [aria-label*="chat" i], [aria-label*="chatt" i], [data-tab-id="2"], .z38b6, [aria-hidden="true"]';
        const parts = [];
        const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
        let node;
        while ((node = walker.nextNode())) {
          const val = (node.nodeValue || '').trim();
          if (!val) continue;
          const el = node.parentElement;
          if (!el) continue;
          const tag = el.tagName;
          if (tag === 'SCRIPT' || tag === 'STYLE' || tag === 'NOSCRIPT') continue;
          if (el.closest && el.closest(excl)) continue;
          const elCs = window.getComputedStyle ? window.getComputedStyle(el) : null;
          if ((!elCs || elCs.display !== 'contents') && el.getClientRects && el.getClientRects().length === 0) continue;
          let hidden = false;
          let cur = el;
          while (cur && cur !== document.body) {
            const cs = window.getComputedStyle ? window.getComputedStyle(cur) : null;
            if (cs && (cs.display === 'none' || cs.visibility === 'hidden' || cs.opacity === '0')) {
              hidden = true;
              break;
            }
            cur = cur.parentElement;
          }
          if (hidden) continue;
          parts.push(val);
        }
        return parts.join('\n');
      };
"""

# True once past the lobby: leave button, caption region (once our observer is installed)
# or participant list visible (supports both English and Swedish Meet UI + Microsoft Teams web UI).
_ADMISSION_PROBE_JS = (
    "(() => {\n"
    + _CLEAN_CHROME_TEXT_FN_JS
    + r"""
      const bodyTxt = _getCleanChromeText();
      if (/Vi har meddelat personerna i mötet att du väntar|Someone in the meeting should let you in soon|Vi släpper in dig snart|Väntar i lobbyn|Waiting in lobby|Redo att gå med\?|Ready to join\?/i.test(bodyTxt)) return false;
      const openDlgs = document.querySelectorAll('div[role="dialog"], div[role="alertdialog"]');
      for (const openDlg of openDlgs) {
        const cs = window.getComputedStyle ? window.getComputedStyle(openDlg) : null;
        if (cs && (cs.display === 'none' || cs.visibility === 'hidden' || cs.opacity === '0')) continue;
        if (openDlg.getClientRects && openDlg.getClientRects().length === 0) continue;
        if (/Gå med nu|Join now|spelas in|being recorded|transkrib|Anteckningar förs|taking notes/i.test(openDlg.innerText || '')) return false;
      }
      if (document.querySelector('button[aria-label*="eave call" i], button[aria-label*="ämna samtal" i], button[aria-label*="Avsluta samtal" i], button[id="hangup-button"], button[data-tid="hangup-main-btn"], button[data-tid*="hangup" i]')) return true;
      if (window.__hermesMeetInstalled && document.querySelector(
          '[role="region"][aria-label*="aption" i], [role="region"][aria-label*="textning" i], [role="region"][aria-label*="undertext" i], div[jsname="YSxPC"], div[jsname="tgaKEf"]')) return true;
      return !!document.querySelector('[aria-label*="articipants" i]');
    })();
    """
)

# Count of HUMAN participant tiles in call (returns 1 when bot is alone or only with other notetaker bots like tl;dv).
_PARTICIPANT_COUNT_JS = (
    "(() => {\n"
    + _CLEAN_CHROME_TEXT_FN_JS
    + r"""
      const bodyTxt = _getCleanChromeText();
      if (/Det finns ingen annan här|You're the only one here|Ingen annan är här|Väntar på att andra ska ansluta|Waiting for others to join/i.test(bodyTxt)) return 1;
      if (window.__hermesRtcStreams && window.__hermesRtcStreams.size > 0) {
        const activeStreams = Array.from(window.__hermesRtcStreams.values()).filter(mr => mr && mr.state === 'recording').length;
        if (activeStreams === 0) return 1;
      }
      if (typeof window.__hermesMeetRtcPoll === 'function') {
        try {
          const rtc = window.__hermesMeetRtcPoll();
          if (rtc && ((rtc.streams || 0) > 0 || (rtc.pcs || 0) >= 1) && rtc.activeStreams === 0) return 1;
        } catch (e) {}
      }
      const botRe = /(notetaker|tl\s*;?\s*dv|tldv|mötesanteckningar|motesanteckningar|techzola\s+(?:assistant|meeting|agent|notetaker|bot|m[öo]tes)|meetings@techzola|moten@techzola|fireflies|otter\.ai|fathom|read\.ai|gemini\s+notes|meeting\s+bot|recording\s+bot)/i;
      const selfRe = /^(\s*(du|you|mig|me)\s*)$/i;
      // Screen-share / presentation indicator means at least one HUMAN is actively presenting
      // (exclude self-presentation banners like "Du presenterar" / "You're presenting", even when split across sibling <span>s)
      const selfPresentingRe = /(?:du\s+presenterar(?:\s+f[öo]r\s+alla)?|du\s+delar\s+din\s+sk[äa]rm|you(?:'re|\s+are)\s+presenting|you(?:'re|\s+are)\s+sharing\s+(?:your\s+)?screen|sluta\s+presentera|avsluta\s+presentationen|avbryt\s+delning|stop\s+presenting|sluta\s+dela|stop\s+sharing)/gi;
      const cleanedForPresenting = bodyTxt
        .replace(/\s+/g, ' ')
        .replace(selfPresentingRe, ' ')
        .replace(new RegExp(botRe.source, 'gi'), ' ');
      if (/\b(?:presenterar|is presenting|delar sin sk[äa]rm|sharing their screen)\b/i.test(cleanedForPresenting)) {
        return 2;
      }
      // Collapsed "+N till" / "and N more" indicator means multiple participants are in the call
      if (/\b(?:och|and|\+)\s+\d+\s+(?:till|more|andra|others)\b/i.test(bodyTxt)) {
        return 3;
      }
      const tiles = Array.from(document.querySelectorAll('[data-participant-id], [data-cid="calling-participant-stream"], [data-tid="roster-participant"]'));
      if (tiles.length > 0) {
        const seenIds = new Set();
        let humanOtherCount = 0;
        for (const t of tiles) {
          const pid = t.getAttribute('data-participant-id') || t.getAttribute('data-tid') || t.id || '';
          if (pid && seenIds.has(pid) && pid !== 'roster-participant') continue;
          if (pid) seenIds.add(pid);
          const selfName = (t.getAttribute('data-self-name') || '').trim();
          const rawTxt = (t.innerText || t.textContent || '').trim();
          const aria = (t.getAttribute('aria-label') || '').trim();
          const combined = `${selfName} ${rawTxt} ${aria}`.trim();
          if (!combined) {
            const vid = t.querySelector('video');
            if (vid && vid.readyState >= 2 && vid.videoWidth > 0 && !vid.paused) {
              humanOtherCount += 1;
            }
            continue;
          }
          if (botRe.test(combined)) continue;
          const lines = rawTxt.split(/\n+/).map(s => s.trim()).filter(Boolean);
          if (lines.length > 0 && lines.every(l => selfRe.test(l) || botRe.test(l))) continue;
          if (selfRe.test(selfName) || selfRe.test(rawTxt)) continue;
          humanOtherCount += 1;
        }
        return 1 + humanOtherCount;
      }
      return 2;
    })();
    """
)
_DENIED_PROBE_JS = (
    "(() => {\n"
    + _CLEAN_CHROME_TEXT_FN_JS
    + r"""
      const leaveBtns = document.querySelectorAll(
        'button[aria-label*="eave call" i], button[aria-label*="ämna samtal" i], ' +
        'button[aria-label*="Avsluta samtal" i], button[id="hangup-button"], ' +
        'button[data-tid="hangup-main-btn"], button[data-tid*="hangup" i]'
      );
      for (const btn of leaveBtns) {
        if (btn.closest && btn.closest('div[role="dialog"], div[role="alertdialog"]')) continue;
        const cs = window.getComputedStyle ? window.getComputedStyle(btn) : null;
        const r = btn.getBoundingClientRect ? btn.getBoundingClientRect() : null;
        const visible = (!cs || (cs.display !== 'none' && cs.visibility !== 'hidden')) &&
                        (!r || (r.width > 0 && r.height > 0));
        if (visible) return false;
      }
      const rawText = _getCleanChromeText();
      const text = rawText.replace(
        /(?:efter att|när|after|when|once)\s+(?:mötet har avslutats|the meeting has ended|samtalet har avslutats|the call has ended)/gi,
        ''
      );
      return /You can't join this video call|You were removed from the meeting|No one responded to your request to join|Du kan inte gå med i det här videosamtalet|Du har tagits bort från mötet|Ingen svarade på din förfrågan|Samtalet har avslutats|Call ended|Mötet har avslutats|The meeting has ended|Du har lämnat mötet|Du lämnade mötet|You left the meeting|You've left the meeting|Återgå till startskärmen|Return to home screen|Hur var ljudet och bilden|How was the audio and video|Vi kunde inte släppa in dig|Sorry, we couldn't connect you|Ingen släppte in dig|No one let you in/i.test(text);
    })();
    """
)


_CONSENT_DIALOG_DENIED_RE = re.compile(
    r"you can't join|you were removed|no one responded|du kan inte gå med|du har tagits bort|"
    r"ingen svarade|samtalet har avslutats|call ended|mötet har avslutats|the meeting has ended|"
    r"du har lämnat mötet|you left the meeting|kunde inte släppa in dig|couldn't connect you",
    re.IGNORECASE,
)

_CONSENT_DIALOG_BUTTON_TEXTS = (
    "Gå med nu",
    "Join now",
    "Jag förstår",
    "Uppfattat",
    "Got it",
    "Fortsätt",
    "Continue",
    "OK",
)


def _dismiss_consent_dialog(page, wait_ms: int = 1_000) -> bool:
    """Click an exact-matched consent/acknowledge button inside a visible Meet dialog,
    using ARIA role+regex matching so Google Meet Material nested <span> labels match
    while refusing error/denied dialogs and substring traps like 'Boka om' vs 'OK'."""
    dialogs = page.locator('div[role="dialog"], div[role="alertdialog"]')
    count = _quiet(dialogs.count) or 0
    for idx in range(count):
        dlg = dialogs.nth(idx)
        if not _quiet(dlg.is_visible):
            continue
        dlg_txt = str(_quiet(dlg.inner_text, timeout=1_000) or "")
        if _CONSENT_DIALOG_DENIED_RE.search(dlg_txt):
            continue
        for label in _CONSENT_DIALOG_BUTTON_TEXTS:
            if not hasattr(dlg, "get_by_role"):
                continue
            btn_pat = re.compile(rf"^\s*{re.escape(label)}\s*$", re.IGNORECASE)
            cbtn = _visible(dlg.get_by_role("button", name=btn_pat))
            if cbtn is not None:
                _quiet(_click_nowait, cbtn, 2_000)
                if wait_ms > 0 and hasattr(page, "wait_for_timeout"):
                    _quiet(page.wait_for_timeout, wait_ms)
                return True
    return False


def _probe(page, js: str) -> bool:
    """Evaluate a boolean JS probe; conservative — False on any error."""
    return bool(_quiet(page.evaluate, js))


def _visible(locator):
    """``locator.first`` if it exists and is visible, else None (swallows Playwright errors)."""
    return _quiet(lambda: locator.first if locator.first.count() and locator.first.is_visible() else None)


def _pcm_tail_loop(proc, pcm_path: Path, stop_flag: dict, poll_interval: float = 0.05) -> None:
    """Follow ``speaker.pcm`` as it grows and forward every appended chunk to the pump's stdin.
    The pump itself would hit EOF on the (empty) file at start-up and exit; this thread keeps
    feeding it until the stop flag is set or the pump dies."""
    try:
        with open(pcm_path, "rb") as f:
            while not stop_flag.get("stop") and proc.poll() is None:
                chunk = f.read(65536)
                if not chunk:
                    time.sleep(poll_interval)
                    continue
                proc.stdin.write(chunk)
                proc.stdin.flush()
    except (OSError, ValueError):
        pass  # pump exited / pipe closed (BrokenPipeError, write on closed stdin): nothing left to stream to
    finally:
        _quiet(proc.stdin.close)


def _start_pcm_pump(rt: dict, bridge_info: dict, pcm_path: Path, state: _BotState,
                    stop_flag: dict) -> None:
    """Stream the growing ``speaker.pcm`` (24kHz s16le mono) into the device Chrome's fake mic reads.
    The pump reads raw PCM from stdin (``-``) so audio appended after start-up is still played —
    pointed at the file it would read the empty sink to EOF and exit before Realtime spoke."""
    bridge_info = bridge_info or {}
    platform_tag = bridge_info.get("platform")
    target = bridge_info.get("write_target")
    if platform_tag == "linux":
        cmd = ["paplay", "--raw", "--rate=24000", "--format=s16le", "--channels=1",
               f"--device={target or 'hermes_meet_sink'}", "-"]
        missing = "paplay not found — install pulseaudio-utils for realtime on Linux"
    elif platform_tag == "darwin":
        # User must have BlackHole as default input; ffmpeg targets it by audiotoolbox index.
        if not shutil.which("ffmpeg"):
            state.set(error=_FFMPEG_MISSING)
            return
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error",
               "-f", "s16le", "-ar", "24000", "-ac", "1", "-i", "-", "-f", "audiotoolbox",
               "-audio_device_index", _mac_audio_device_index(target or "BlackHole 2ch"), "-"]
        missing = _FFMPEG_MISSING
    else:
        return
    try:
        rt["pcm_pump"] = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        state.set(error=missing)
        return
    except Exception as e:
        if platform_tag != "darwin":
            raise
        state.set(error=f"macOS pcm pump failed to start: {e}")
        return
    rt["pcm_tail_thread"] = threading.Thread(
        target=_pcm_tail_loop, args=(rt["pcm_pump"], pcm_path, stop_flag), name="meet-pcm-tail", daemon=True)
    rt["pcm_tail_thread"].start()


def _start_realtime_speaker(rt: dict, cfg: _BotConfig, stop_flag: dict, state: _BotState) -> None:
    """Wire up the OpenAI Realtime session, the say-queue speaker thread and the PCM pump."""
    pcm_path, queue_path = cfg.out_dir / "speaker.pcm", cfg.out_dir / "say_queue.jsonl"
    pcm_path.write_bytes(b"")  # clean sink file per session
    queue_path.touch()  # so the speaker poller doesn't error on first iteration
    phase = "import"
    try:
        from plugins.google_meet.realtime.openai_client import RealtimeSession, RealtimeSpeaker
        phase = "connect"
        session = RealtimeSession(
            api_key=cfg.realtime_api_key, model=cfg.realtime_model, voice=cfg.realtime_voice,
            instructions=cfg.realtime_instructions, audio_sink_path=pcm_path, sample_rate=24000)
        session.connect()
    except Exception as e:
        state.set(error=f"realtime {phase} failed: {e}")
        return
    rt["session"] = session
    speaker = RealtimeSpeaker(session=session, queue_path=queue_path,
                              processed_path=cfg.out_dir / "say_processed.jsonl")

    def _speaker_loop():
        try:
            speaker.run_until_stopped(lambda: stop_flag.get("stop", False))
        except Exception as e:
            state.set(error=f"realtime speaker crashed: {e}")

    rt["speaker_thread"] = threading.Thread(target=_speaker_loop, name="meet-speaker", daemon=True)
    rt["speaker_thread"].start()
    _start_pcm_pump(rt, rt["bridge_info"], pcm_path, state, stop_flag)
    state.set(realtime_ready=True)


def _mac_audio_device_index(device_name: str) -> str:
    """ffmpeg ``-audio_device_index`` for *device_name* (case-insensitive; ``"0"`` if not found).
    ffmpeg prints the avfoundation device table on stderr as ``[N] Name``."""
    out = _quiet(subprocess.run, ["ffmpeg", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
                 capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=10)
    needle = device_name.strip().lower()
    for line in (out.stderr if out else "").splitlines():
        m = re.search(r"\[(\d+)\]\s+(.+)$", line)
        if m and m.group(2).strip().lower() == needle:
            return m.group(1)
    return "0"


def _setup_realtime(rt: dict, api_key: str, state: _BotState) -> None:
    """Provision the virtual audio bridge; on any failure fall back to transcribe mode."""
    if not api_key:
        state.set(error="realtime mode requested but no API key in HERMES_MEET_REALTIME_KEY/OPENAI_API_KEY — falling back to transcribe")
        rt["enabled"] = False
        return
    try:
        from plugins.google_meet.audio_bridge import AudioBridge
        rt["bridge"] = AudioBridge()
        rt["bridge_info"] = rt["bridge"].setup()
        state.set(realtime=True, realtime_device=rt["bridge_info"].get("device_name"))
    except Exception as e:
        state.set(error=f"audio bridge setup failed: {e} — falling back to transcribe")
        rt["enabled"] = False


def _teardown_realtime(rt: dict) -> None:
    if rt.get("pcm_pump"):
        _quiet(rt["pcm_pump"].terminate)
        _quiet(rt["pcm_pump"].wait, timeout=3)
    for key, method, kw in (("pcm_tail_thread", "join", {"timeout": 1.0}),
                            ("speaker_thread", "join", {"timeout": 5.0}), ("session", "close", {}),
                            ("bridge", "teardown", {})):
        if rt.get(key) is not None:
            _quiet(getattr(rt[key], method), **kw)


_BotConfig = SimpleNamespace  # everything the bot reads from ``HERMES_MEET_*`` env vars


def _config_from_env() -> _BotConfig:
    env = os.environ.get
    out_raw = env("HERMES_MEET_OUT_DIR", "").strip()
    return _BotConfig(
        url=env("HERMES_MEET_URL", "").strip(),
        out_dir=Path(out_raw) if out_raw else None,
        headed=env("HERMES_MEET_HEADED", "").lower() in {"1", "true", "yes"},
        auth_state=env("HERMES_MEET_AUTH_STATE", "").strip(),
        guest_name=env("HERMES_MEET_GUEST_NAME", "Hermes Agent"),
        duration_s=_parse_duration(env("HERMES_MEET_DURATION", "")),
        realtime=env("HERMES_MEET_MODE", "transcribe").strip().lower() == "realtime",
        # HERMES_MEET_REALTIME_KEY is resolved by process_manager.start() via the parent's
        # profile secret scope; OPENAI_API_KEY only serves standalone `python -m` runs.
        realtime_api_key=env("HERMES_MEET_REALTIME_KEY") or env("OPENAI_API_KEY", ""),
        realtime_model=env("HERMES_MEET_REALTIME_MODEL", "gpt-realtime"),
        realtime_voice=env("HERMES_MEET_REALTIME_VOICE", "alloy"),
        # RTC audio capture + local transcription (the reliable path; captions are dead)
        rtc_audio=env("HERMES_MEET_RTC_AUDIO", "1").strip().lower() not in {"0", "false", "no"},
        whisper_model=env("HERMES_MEET_WHISPER_MODEL", "small"),
        realtime_instructions=env("HERMES_MEET_REALTIME_INSTRUCTIONS", ""),
        lobby_timeout=float(env("HERMES_MEET_LOBBY_TIMEOUT", "300")),
        brief_url=env("HERMES_MEET_BRIEF_URL", "").strip(),
        brief_title=env("HERMES_MEET_TITLE", "").strip(),
        is_external=env("HERMES_MEET_IS_EXTERNAL", "0").strip().lower() in {"1", "true", "yes", "on"},
        brief_auto_present=env("HERMES_MEET_BRIEF_AUTO_PRESENT", "0").strip().lower() in {"1", "true", "yes", "on"},
        brief_max_seconds=float(env("HERMES_MEET_BRIEF_MAX_SECONDS", "300")))


def _click_nowait(el, timeout: int = 2_000) -> bool:
    try:
        el.click(timeout=timeout, no_wait_after=True)
        return True
    except TypeError:
        el.click(timeout=timeout)
        return True


def _is_google_auth_redirect_url(url: str) -> bool:
    """Return True if *url* is a Google sign-in/account challenge redirect (expired Meet session)."""
    try:
        from urllib.parse import urlparse
        host = (urlparse(str(url or "").strip()).hostname or "").lower()
    except Exception:
        return False
    return host in ("accounts.google.com", "myaccount.google.com")


def _should_persist_auth_state(state: _BotState, page_url: str) -> bool:
    """Only write back Playwright storage_state when the bot actually joined while authenticated.
    Prevents a logged-out bot on accounts.google.com from overwriting auth.json with dead cookies
    or bumping its mtime to mask an expired session."""
    if getattr(state, "leave_reason", None) == "auth_expired":
        return False
    if _is_google_auth_redirect_url(page_url):
        return False
    return bool(getattr(state, "in_call", False) or getattr(state, "joined_at", None) is not None)


def _join(page, cfg: _BotConfig, state: _BotState, timeout: float = 60.0) -> None:
    """Fill the guest-name field and click 'Join now' / 'Ask to join' (the latter → lobby_waiting).

    Meet renders the pre-join buttons asynchronously after ``domcontentloaded``, so poll for up to
    *timeout* seconds instead of checking once — a single miss leaves the bot silently in the lobby.
    Blocking modals are dismissed first ("Switch the call here" when this account is already in
    the call from another device; misc one-time notices) — they intercept all clicks — and the
    fake camera is turned off (visually disruptive to participants). Late-rendered dialogs are
    caught by later poll iterations.
    """
    deadline = time.time() + timeout
    auth_redirect_since: Optional[float] = None
    while True:
        page_url = str(getattr(page, "url", "") or "")
        if _is_google_auth_redirect_url(page_url):
            now_chk = time.time()
            if auth_redirect_since is None:
                auth_redirect_since = now_chk
            elif (now_chk - auth_redirect_since) >= 2.0 or now_chk >= deadline:
                state.set(
                    error=f"Google Meet redirected to login ({page_url.split('?')[0]}) — auth session expired",
                    leave_reason="auth_expired",
                    in_call=False,
                    lobby_waiting=False,
                )
                return
            time.sleep(0.5)
            continue
        auth_redirect_since = None
        for dlg_scope, btn_label in (
            ('div[role="dialog"][aria-label*="Byt samtal" i]', "Byt här"),
            ('div[role="dialog"][aria-label*="Switch" i]', "Switch here"),
            (None, "Fortsätt utan mikrofon och kamera"),
            (None, "Continue without microphone and camera"),
            (None, "Got it"),
            (None, "Uppfattat"),
            (None, "Jag förstår"),
        ):
            root = page.locator(dlg_scope) if dlg_scope else page
            if not hasattr(root, "get_by_role"):
                continue
            btn_pat = re.compile(rf"^\s*{re.escape(btn_label)}\s*$", re.IGNORECASE)
            dlg = _visible(root.get_by_role("button", name=btn_pat))
            if dlg is not None:
                _quiet(_click_nowait, dlg, 2_000)
                _quiet(page.wait_for_timeout, 1_500)
        _dismiss_consent_dialog(page, wait_ms=1_500)
        # Microsoft Teams web launcher & pre-join screen handling
        page_url = str(getattr(page, "url", "") or "")
        cfg_url = str(getattr(cfg, "url", "") or "")
        if "teams.microsoft.com" in page_url or "teams.live.com" in page_url or "teams." in cfg_url:
            for web_sel in (
                'button[data-tid="joinOnWeb"]',
                'button:has-text("Continue on this browser")',
                'button:has-text("Fortsätt i den här webbläsaren")',
                'button:has-text("Join on the web instead")',
                'button:has-text("Anslut på webben i stället")',
            ):
                wbtn = _visible(page.locator(web_sel))
                if wbtn is not None:
                    _quiet(_click_nowait, wbtn, 2_000)
                    _quiet(page.wait_for_timeout, 2_000)
                    break
            t_name = _visible(page.locator('input[data-tid="prejoin-display-name-input"]'))
            if t_name is not None:
                teams_guest = re.sub(r"&", " och ", cfg.guest_name or "Ur och Penn Mötesanteckningar")
                teams_guest = re.sub(r"[^\w\s\-'._@]", "", teams_guest, flags=re.UNICODE)
                teams_guest = re.sub(r"\s+", " ", teams_guest).strip() or "Ur och Penn Motesanteckningar"
                _quiet(t_name.click, timeout=2_000)
                _quiet(t_name.fill, teams_guest, timeout=2_000)
                _quiet(page.wait_for_timeout, 400)
            for t_toggle in ('input[data-tid="toggle-video"]', 'input[data-tid="toggle-mute"]'):
                tog = _visible(page.locator(t_toggle))
                if tog is not None and _quiet(tog.is_checked):
                    _quiet(_click_nowait, tog, 2_000)
            t_join = _visible(page.locator('button[data-tid="prejoin-join-button"]'))
            if t_join is not None and _quiet(t_join.is_enabled) and _quiet(_click_nowait, t_join, 3_000):
                state.set(lobby_waiting=True)
                return
            if time.time() >= deadline:
                return
            time.sleep(0.5)
            continue

        # Camera and microphone off on pre-join screen (EN + SV).
        for cam_label in ("Turn off camera", "Slå av kameran", "Stäng av kameran", "Slå av kamera"):
            cam_off = _visible(page.get_by_role("button", name=cam_label, exact=False))
            if cam_off is not None:
                _quiet(_click_nowait, cam_off, 2_000)
                break
        if getattr(cfg, "rtc_audio", False) and not getattr(cfg, "realtime", False):
            for mic_label in ("Turn off microphone", "Slå av mikrofonen", "Stäng av mikrofonen", "Slå av mikrofon", "Stäng av mikrofon"):
                mic_off = _visible(page.get_by_role("button", name=mic_label, exact=False))
                if mic_off is not None:
                    _quiet(_click_nowait, mic_off, 2_000)
                    break
        name_box = _visible(page.locator('input[aria-label*="name" i], input[aria-label*="namn" i]'))
        if name_box is not None:
            _quiet(name_box.fill, cfg.guest_name, timeout=2_000)
        for label in ("Join now", "Gå med nu", "Ask to join", "Be om att få gå med", "Join here too", "Gå med här också"):
            btn = _visible(page.get_by_role("button", name=label, exact=False))
            if btn is None:
                btn = _visible(page.locator(f'button:has-text("{label}")'))
            if btn is None and label in ("Join here too", "Gå med här också"):
                for acc_txt in ("Other ways to join", "Andra sätt att gå med"):
                    accordion = _visible(page.locator(f'text={acc_txt}'))
                    if accordion is not None:
                        _quiet(_click_nowait, accordion, 2_000)
                        time.sleep(1.5)
                        btn = _visible(page.locator(f'button:has-text("{label}")'))
                        break
            if btn is not None and _quiet(_click_nowait, btn, 3_000):
                if label in ("Ask to join", "Be om att få gå med"):
                    state.set(lobby_waiting=True)
                _quiet(getattr(page, "wait_for_timeout", None), 2_000)
                _dismiss_consent_dialog(page, wait_ms=1_000)
                return
        if time.time() >= deadline:
            return
        time.sleep(0.5)


def _ensure_mic_on(page) -> str:
    """Unmute the bot once admitted — Meet may seat an authenticated bot muted, and a muted mic makes
    realtime speech inaudible. The in-call toggle's aria-label is "Turn on microphone" while muted /
    "Turn off microphone" while live; returns ``unmuted_clicked`` / ``unmuted`` / ``unknown``
    (toggle not found: Meet variant changed or the label is localized)."""
    muted = _visible(page.locator('button[aria-label*="Turn on microphone" i], button[aria-label*="Slå på mikrofon" i], button[aria-label*="Aktivera mikrofon" i]'))
    if muted is not None and _quiet(lambda: (muted.click(timeout=3_000), True)):
        return "unmuted_clicked"
    if _visible(page.locator('button[aria-label*="Turn off microphone" i], button[aria-label*="Slå av mikrofon" i], button[aria-label*="Inaktivera mikrofon" i], button[aria-label*="Stäng av mikrofon" i]')) is not None:
        return "unmuted"
    return "unknown"


def _ensure_mic_muted(page) -> str:
    """RTC-capture mirror of ``_ensure_mic_on``: a transcribing bot must NEVER broadcast
    room audio from a real mic — mute on admission. Returns ``muted_clicked``/``muted``/``unknown``."""
    live = _visible(page.locator('button[aria-label*="Turn off microphone" i], button[aria-label*="Slå av mikrofon" i], button[aria-label*="Inaktivera mikrofon" i], button[aria-label*="Stäng av mikrofon" i]'))
    if live is not None and _quiet(lambda: (live.click(timeout=3_000, no_wait_after=True), True)):
        return "muted_clicked"
    if _visible(page.locator('button[aria-label*="Turn on microphone" i], button[aria-label*="Slå på mikrofon" i], button[aria-label*="Aktivera mikrofon" i]')) is not None:
        return "muted"
    return "unknown"


def _enable_captions_in_call(page) -> str:
    """Enable live captions once admitted into a call without toggling them off if already enabled."""
    mounted_region = _visible(page.locator(
        '[role="region"][aria-label*="aption" i], '
        '[role="region"][aria-label*="textning" i], '
        '[role="region"][aria-label*="undertext" i]'
    ))
    if mounted_region is not None:
        return "already_on"
    if hasattr(page, "mouse") and hasattr(page.mouse, "move"):
        _quiet(page.mouse.move, 640, 720)
    already_on = _visible(page.locator(
        'button[aria-label*="Turn off captions" i], button[aria-label*="Stäng av textning" i], '
        'button[aria-label*="Slå av textning" i], button[aria-label*="Inaktivera textning" i], '
        'button[aria-label*="Stäng av undertext" i], button[aria-label*="Slå av undertext" i], '
        'button[aria-label*="Inaktivera undertext" i], '
        'button[aria-pressed="true"][aria-label*="caption" i], '
        'button[aria-pressed="true"][aria-label*="textning" i], '
        'button[aria-pressed="true"][aria-label*="undertext" i]'
    ))
    if already_on is not None:
        return "already_on"
    turn_on = _visible(page.locator(
        'button[aria-label*="Turn on captions" i], button[aria-label*="Slå på textning" i], '
        'button[aria-label*="Aktivera textning" i], button[aria-label*="Slå på undertext" i], '
        'button[aria-label*="Aktivera undertext" i], '
        'button[aria-pressed="false"][aria-label*="caption" i], '
        'button[aria-pressed="false"][aria-label*="textning" i], '
        'button[aria-pressed="false"][aria-label*="undertext" i]'
    ))
    if turn_on is not None and _quiet(_click_nowait, turn_on, 2_000):
        return "clicked"
    if hasattr(page, "keyboard") and hasattr(page.keyboard, "press"):
        if _quiet(lambda: (page.keyboard.press("c"), True)):
            return "hotkey"
    if _quiet(page.evaluate, _ENABLE_CAPTIONS_JS):
        return "hotkey"
    return "unknown"


_HUMAN_PRESENTING_PROBE_JS = (
    "() => {\n"
    + _CLEAN_CHROME_TEXT_FN_JS
    + r"""
  const txt = _getCleanChromeText();
  // Never mistake our own active presentation for a human presenting
  if (/(?:du presenterar|du delar din sk[äa]rm|you(?:'re| are) presenting|you(?:'re| are) sharing (?:your )?screen|sluta presentera|avsluta presentationen|avbryt delning|stop presenting|sluta dela|stop sharing)/i.test(txt)) {
    return false;
  }
  if (/(?:presenterar|is presenting)/i.test(txt)) {
    // Ignore toolbar tooltip / self tile labels
    const lines = txt.split(/\n+/).filter(l => /(?:presenterar|is presenting)/i.test(l));
    const foreign = lines.filter(l => !/(?:presentera nu|present now|u&p m[öo]tes|m[öo]tesassistent|m[öo]tesanteckningar|moten@|techzola(?:\s+(?:meeting|ai|assistant|agent|notetaker|bot|m[öo]tes))?|meetings@techzola)/i.test(l));
    if (foreign.length > 0) return true;
  }
  return false;
}"""
)


_BRIEF_FIT_TO_FRAME_JS = """() => {
  if (document.body) document.body.classList.add('screenshare');
  if (!document.getElementById('hermes-brief-fit-style')) {
    const style = document.createElement('style');
    style.id = 'hermes-brief-fit-style';
    style.textContent = [
      '.topbar, .top-bar, .toolbar, .hud-controls, .search-bar, .filter-bar, .controls, .controls-bar, .action-bar { display: none !important; }',
      'html, body { overflow: hidden !important; margin: 0 !important; min-height: 0 !important; height: auto !important; }',
      'body { padding: 12px 18px !important; }',
      '.shell, .card, .board, .wrap, .container, main { max-width: 1540px !important; margin: 0 auto !important; }'
    ].join('\\n');
    document.head && document.head.appendChild(style);
  }
  const vw = window.innerWidth || 1600;
  const vh = window.innerHeight || 900;
  const measureBounds = () => {
    let maxBottom = 0;
    let maxRight = 0;
    const children = document.body ? Array.from(document.body.children) : [];
    for (const el of children) {
      const cs = getComputedStyle(el);
      if (cs.display === 'none' || cs.visibility === 'hidden' || cs.position === 'fixed') continue;
      const r = el.getBoundingClientRect();
      if (r.height > 0 && r.bottom > maxBottom) maxBottom = r.bottom;
      if (r.width > 0 && r.right > maxRight) maxRight = r.right;
    }
    return { bottom: Math.ceil(maxBottom), right: Math.ceil(maxRight) };
  };
  document.documentElement.style.zoom = '1';
  let b = measureBounds();
  let z = 1.0;
  if (b.bottom > vh - 12 || b.right > vw - 12) {
    z = Math.max(0.55, Math.min((vh - 16) / Math.max(b.bottom, 1), (vw - 16) / Math.max(b.right, 1)));
    document.documentElement.style.zoom = z.toFixed(4);
    b = measureBounds();
    if (b.bottom > vh - 4) {
      z = Math.max(0.55, z * ((vh - 12) / Math.max(b.bottom, 1)));
      document.documentElement.style.zoom = z.toFixed(4);
      b = measureBounds();
    }
  }
  return { zoom: Number(z.toFixed(4)), vw, vh, visualBottom: b.bottom, visualRight: b.right, fits: b.bottom <= vh && b.right <= vw };
}"""


_GENERIC_MEETING_TOKENS = frozenset({
    "uppföljning", "uppfoljning", "avstämning", "avstamning",
    "möte", "mote", "meeting", "sync", "synk", "call", "demo",
    "weekly", "daily", "check", "checkin", "review", "status",
    "intro", "brief", "agenda", "genomgång", "genomgang",
    "samtal", "session", "presentation", "intern", "extern",
})

_EXTERNAL_GUEST_DOM_PROBE_JS = r"""() => {
  const isVisible = (el) => {
    if (!el) return false;
    if (el.getAttribute && el.getAttribute('aria-hidden') === 'true') return false;
    if (el.closest && el.closest('[aria-hidden="true"]')) return false;
    const cs = window.getComputedStyle ? window.getComputedStyle(el) : null;
    if (cs && (cs.display === 'none' || cs.visibility === 'hidden' || cs.opacity === '0')) return false;
    const rect = el.getBoundingClientRect ? el.getBoundingClientRect() : null;
    if (!rect || (rect.width === 0 && rect.height === 0)) return false;
    return true;
  };
  const isExcluded = (el) => {
    if (!el || !el.closest) return false;
    return !!el.closest(
      '[aria-label*="caption" i], [aria-label*="textning" i], [aria-label*="undertext" i], ' +
      '[jsname="tgaKEf"], .a4cQT, ' +
      '[aria-label*="chat" i], [aria-label*="chatt" i], [data-tab-id="2"], .z38b6, ' +
      '[aria-label*="host" i], [aria-label*="värd" i], [aria-label*="settings" i], [aria-label*="inställningar" i], ' +
      '[data-meeting-title], h1, [role="heading"][aria-level="1"]'
    );
  };
  const phraseRe = /(?:utanf[öo]r\s+(?:din\s+)?(?:organisation(?:en)?|ur\s*&\s*penn)|outside\s+(?:your\s+org(?:anization)?|ur\s*&\s*penn)|n[åa]gon\s+utanf[öo]r|someone\s+outside|\(\s*(?:extern|external)\s*\)|\bextern(?:al)?\s+(?:guest|g[äa]st|deltagare|anv[äa]ndare|participant)\b)/i;
  const hostSettingRe = /(?:till[åa]t|allow|begr[äa]nsa|restrict|hantera|manage)\s+.*(?:utanf[öo]r|outside)/i;
  const nodes = document.querySelectorAll('[role="alert"], [role="status"], [data-participant-id], [role="listitem"], [data-self-name], .badge, span, div');
  for (const el of nodes) {
    if (!isVisible(el) || isExcluded(el)) continue;
    const raw = (el.innerText || el.textContent || '').trim();
    if (!raw || raw.length > 180) continue;
    if (hostSettingRe.test(raw)) continue;
    if (el.children.length === 0) {
      const low = raw.toLowerCase();
      if (low === 'extern' || low === 'external') return true;
    }
    if (phraseRe.test(raw)) {
      // Only fire on leaf/compact UI nodes (alerts, participant items, or spans/divs without deep layout trees)
      if (el.matches('[role="alert"], [role="status"], [data-participant-id], [role="listitem"]') || el.querySelectorAll('div, section, article, main').length === 0) {
        return true;
      }
    }
  }
  return false;
}"""


def _brief_titles_compatible(expected: str, actual_h1: str, actual_title: str) -> bool:
    """Fail-closed client-side check that the loaded brief page matches the active meeting title."""
    import html as _html
    import unicodedata as _ud

    def _norm(s: str) -> str:
        dec = _ud.normalize("NFC", _html.unescape(s or ""))
        return re.sub(r"[^a-z0-9åäö]+", " ", dec.lower()).strip()

    def _toks(s: str) -> set[str]:
        raw = [t for t in _norm(s).split() if len(t) >= 2]
        non_date = [t for t in raw if not re.fullmatch(r"(?:20\d{2}|\d{2,4})", t)]
        return set(non_date if non_date else raw)

    exp_norm = _norm(expected)
    if not exp_norm:
        return False
    exp = _toks(expected)
    exp_distinct = exp - _GENERIC_MEETING_TOKENS
    for cand in (actual_h1, actual_title):
        cand_norm = _norm(cand)
        if not cand_norm:
            continue
        if exp_norm == cand_norm:
            return True
        if not exp or len(exp) == 1 or not exp_distinct:
            continue
        ct = _toks(cand)
        if not ct or not (exp_distinct & (ct - _GENERIC_MEETING_TOKENS)):
            continue
        ov = exp & ct
        if len(ov) >= min(2, len(exp)) and (len(ov) / len(exp)) >= 0.6 and (len(ov) / len(ct)) >= 0.5:
            return True
    return False


def _refresh_brief_canvas(page, brief_state: dict, cfg: _BotConfig, state: _BotState) -> bool:
    """Render the brief URL in a 1600x900 fit-to-frame tab and push its frame to Meet's display canvas."""
    b_url = getattr(cfg, "brief_url", "") or getattr(state, "brief_url", "") or ""
    if not b_url or not _is_safe_brief_url(b_url):
        return False
    try:
        b_page = brief_state.get("page")
        if b_page is None or b_page.is_closed():
            b_page = page.context.new_page()
            b_page.set_viewport_size({"width": 1600, "height": 900})
            _tok_p = Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes")) / "tokens" / "uop-meetings-api-key"
            _file_key = _tok_p.read_text(encoding="utf-8").strip() if _tok_p.is_file() else ""
            b_api_key = os.environ.get("UOP_MEETINGS_SLED_API_KEY", "").strip() or os.environ.get("UOP_MEETINGS_API_KEY", "").strip() or _file_key or "uop-meetings-local-dev-key"
            b_actor = os.environ.get("HERMES_MEET_BRIEF_ACTOR", "").strip() or "moten@uropenn.se"  # health: allow HX002 -- optional actor override for meetings brief screenshare
            import urllib.parse
            _brief_origin = urllib.parse.urlsplit(b_url)
            _brief_netloc = _brief_origin.netloc.lower()
            _brief_scheme = _brief_origin.scheme.lower()
            if hasattr(b_page, "route") and _brief_netloc:
                def _scoped_brief_auth(route, _netloc=_brief_netloc, _scheme=_brief_scheme, _key=b_api_key, _actor=b_actor):
                    req = route.request
                    parts = urllib.parse.urlsplit(req.url)
                    if parts.netloc.lower() == _netloc and parts.scheme.lower() == _scheme:
                        hdrs = dict(req.headers)
                        hdrs["x-api-key"] = _key
                        hdrs["x-actor-email"] = _actor
                        route.continue_(headers=hdrs)
                    else:
                        route.continue_()
                _quiet(b_page.route, "**/*", _scoped_brief_auth)
            else:
                _quiet(b_page.set_extra_http_headers, {"X-Api-Key": b_api_key, "X-Actor-Email": b_actor})
            resp = b_page.goto(b_url, wait_until="load", timeout=15_000)
            resp_status = int(getattr(resp, "status", 0) or 0) if resp is not None else 0
            if resp_status != 200:
                sys.stderr.write(f"[meet_bot] brief_blocked reason=http_status status={resp_status} url={b_url!r}\n")
                sys.stderr.flush()
                _quiet(b_page.close)
                _quiet(page.bring_to_front)
                return False
            meta_chk = _quiet(b_page.evaluate, """() => ({
              title: document.title || '',
              h1: (document.querySelector('h1') && document.querySelector('h1').innerText) || '',
              audience: (document.documentElement && document.documentElement.getAttribute('data-audience')) || (document.body && document.body.getAttribute('data-audience')) || '',
              hasInternalOnly: !!document.querySelector('.internal-only'),
            })""") or {}
            exp_title = str(getattr(cfg, "brief_title", "") or "").strip()
            if exp_title and not _brief_titles_compatible(exp_title, str(meta_chk.get("h1") or ""), str(meta_chk.get("title") or "")):
                sys.stderr.write(f"[meet_bot] brief_blocked reason=title_mismatch expected={exp_title!r} got={meta_chk!r}\n")
                sys.stderr.flush()
                _quiet(b_page.close)
                _quiet(page.bring_to_front)
                return False
            if (getattr(cfg, "is_external", False) or getattr(state, "external_latched", False)) and str(meta_chk.get("audience") or "").lower() != "external-safe":
                sys.stderr.write(f"[meet_bot] brief_blocked reason=not_external_safe got={meta_chk!r}\n")
                sys.stderr.flush()
                _quiet(b_page.close)
                _quiet(page.bring_to_front)
                return False
            if meta_chk.get("hasInternalOnly"):
                sys.stderr.write(f"[meet_bot] brief_blocked reason=internal_only_dom_present got={meta_chk!r}\n")
                sys.stderr.flush()
                _quiet(b_page.close)
                _quiet(page.bring_to_front)
                return False
            _quiet(b_page.evaluate, "() => document.fonts ? Promise.race([document.fonts.ready, new Promise(r => setTimeout(r, 1500))]) : true")
            fit_info = _quiet(b_page.evaluate, _BRIEF_FIT_TO_FRAME_JS)
            _quiet(b_page.wait_for_timeout, 350)
            sys.stderr.write(f"[meet_bot] brief_fit={fit_info!r} verified_meta={meta_chk!r}\n")
            sys.stderr.flush()
            brief_state["page"] = b_page
        jpeg_bytes = b_page.screenshot(type="jpeg", quality=88)
        # CRITICAL: bring the Google Meet tab back to the foreground immediately so
        # Chromium never throttles/suspends the Meet compositor or captureStream encoder!
        _quiet(page.bring_to_front)
        try:
            out_dir = Path(cfg.out_dir) if getattr(cfg, "out_dir", None) else None
            if out_dir and out_dir.exists() and not brief_state.get("saved_brief_shot"):
                (out_dir / "brief_rendered.jpg").write_bytes(jpeg_bytes)
                brief_state["saved_brief_shot"] = True
        except Exception:
            pass
        b64_str = base64.b64encode(jpeg_bytes).decode("ascii")
        res = _quiet(page.evaluate, "async b64 => window.__hermesUpdateBriefFrame ? await window.__hermesUpdateBriefFrame(b64) : {ok:false, error:'no_fn'}", b64_str)
        brief_state["last_frame_at"] = time.time()
        ok = bool(isinstance(res, dict) and res.get("ok"))
        sys.stderr.write(f"[meet_bot] brief_canvas_frame ok={ok} bytes={len(jpeg_bytes)} res={res!r}\n")
        sys.stderr.flush()
        return ok
    except Exception as exc:  # health: allow BLE001 -- best effort background canvas refresh
        _quiet(page.bring_to_front)
        sys.stderr.write(f"[meet_bot] brief_canvas_refresh failed: {exc}\n")
        sys.stderr.flush()
        return False


def _latch_external_guest_kill(cfg: _BotConfig, state: _BotState, brief_state: dict) -> None:
    """Sticky latch once an external guest is observed in an internal call: never re-present internal briefs or honor voice control."""
    cfg.is_external = True
    cfg.brief_url = ""
    cfg.brief_auto_present = False
    cfg.voice_control = False
    state.external_latched = True
    state.brief_present_requested = False
    brief_state["auto_triggered"] = True
    _bp = brief_state.get("page")
    if _bp is not None:
        _quiet(_bp.close)
        brief_state["page"] = None


def _start_brief_presentation(page, brief_state: dict, cfg: _BotConfig, state: _BotState) -> bool:
    """Start sharing the 1920x1080 pre-meeting brief canvas inside Google Meet."""
    # Pre-presentation external-guest check: eliminates the 1-2s race window before any frame is shared!
    if getattr(state, "external_latched", False) and not ("external=1" in (getattr(cfg, "brief_url", "") or "").lower()):
        sys.stderr.write("[meet_bot] brief_blocked reason=external_latched\n")
        sys.stderr.flush()
        return False
    if not getattr(cfg, "is_external", False) and _probe(page, _EXTERNAL_GUEST_DOM_PROBE_JS):
        sys.stderr.write("[meet_bot] brief_blocked reason=external_participant_detected_pre_present\n")
        sys.stderr.flush()
        _latch_external_guest_kill(cfg, state, brief_state)
        return False
    if not _refresh_brief_canvas(page, brief_state, cfg, state):
        return False
    _quiet(page.bring_to_front)
    # Turn off the bot's black virtual camera if on, and dismiss any "Kameran kan vara blockerad" popup
    _quiet(lambda: page.locator('button[aria-label*="Stäng av kameran" i], button[aria-label*="Turn off camera" i]').first.click(timeout=1_500))
    _quiet(page.keyboard.press, "Escape")
    _quiet(page.wait_for_timeout, 300)
    # Wake Meet's auto-hiding bottom control bar across the bottom edge
    _quiet(page.mouse.move, 640, 760)
    _quiet(page.wait_for_timeout, 250)
    _quiet(page.mouse.move, 640, 755)
    _quiet(page.wait_for_timeout, 400)
    console_errs: list[str] = []
    def _on_console(msg):
        if msg.type in ("error", "warning"):
            console_errs.append(f"{msg.type}:{msg.text[:160]}")
    page.on("console", _on_console)
    try:
        gdm_check = _quiet(page.evaluate, "() => ({ fn: String(navigator.mediaDevices && navigator.mediaDevices.getDisplayMedia).slice(0, 80), secure: window.isSecureContext, vis: document.visibilityState, focus: document.hasFocus() })")
        sys.stderr.write(f"[meet_bot] brief_pre_click gdm={gdm_check!r}\n")
        sys.stderr.flush()
        btn_info = _quiet(page.evaluate, """() => {
          document.querySelectorAll('[data-hermes-present-btn]').forEach(el => el.removeAttribute('data-hermes-present-btn'));
          const re = /(?:present now|presentera nu|share screen|dela sk[äa]rm|dela din sk[äa]rm)/i;
          const btns = Array.from(document.querySelectorAll('button, [role="button"]'));
          for (let i = 0; i < btns.length; i++) {
            const b = btns[i];
            const lbl = [b.getAttribute('aria-label') || '', b.getAttribute('data-tooltip') || '', b.innerText || ''].join(' ').trim();
            if (!re.test(lbl)) continue;
            const r = b.getBoundingClientRect();
            if (r.width > 4 && r.height > 4) {
              b.setAttribute('data-hermes-present-btn', '1');
              return { label: lbl, x: r.left + r.width / 2, y: r.top + r.height / 2, w: r.width, h: r.height, disabled: !!b.disabled, ariaDisabled: b.getAttribute('aria-disabled'), jsaction: (b.getAttribute('jsaction') || '').slice(0, 80) };
            }
          }
          return null;
        }""")
        if btn_info:
            sys.stderr.write(f"[meet_bot] brief_click_present info={btn_info!r}\n")
            sys.stderr.flush()
            # Use Playwright locator.click() for full trusted focus + pointer + click event sequence
            loc = page.locator('[data-hermes-present-btn="1"]').first
            click_ok = _quiet(lambda: (loc.click(timeout=3_000), True))
            if not click_ok:
                _quiet(page.mouse.click, btn_info["x"], btn_info["y"])
            _quiet(page.wait_for_timeout, 1500)
            dbg_mid = _quiet(page.evaluate, "() => window.__hermesBriefDebug || null")
            if not (isinstance(dbg_mid, dict) and (dbg_mid.get("getDisplayMediaCalls") or 0) > 0):
                # Check if a dialog/menu popped up after clicking Present
                pop = _quiet(page.evaluate, """() => {
                  const items = Array.from(document.querySelectorAll('[role="menuitem"], [role="menuitemradio"], [role="option"], [role="dialog"] button, [role="menu"] li, [role="menu"] button'));
                  return items.map(el => ({
                    role: el.getAttribute('role') || el.tagName,
                    txt: (el.innerText || el.getAttribute('aria-label') || '').trim().slice(0, 80),
                    w: Math.round(el.getBoundingClientRect().width),
                    x: Math.round(el.getBoundingClientRect().left + el.getBoundingClientRect().width/2),
                    y: Math.round(el.getBoundingClientRect().top + el.getBoundingClientRect().height/2),
                  })).filter(x => x.w > 4 && x.txt).slice(0, 20);
                }""")
                sys.stderr.write(f"[meet_bot] brief_post_click_popups items={pop!r} console={console_errs[-5:]!r}\n")
                sys.stderr.flush()
                if isinstance(pop, list):
                    for item in pop:
                        txt_item = item.get("txt", "")
                        if re.search(r"(?:sluta|stop|avbryt|cancel|ljud|audio)", txt_item, re.IGNORECASE):
                            continue
                        if re.search(r"(?:entire screen|hela sk[äa]rmen|f[öo]nster|window|flik|tab|presentera [äa]nd[åa]|present anyway|forts[äa]tt|continue)", txt_item, re.IGNORECASE):
                            sys.stderr.write(f"[meet_bot] brief_click_popup item={item!r}\n")
                            sys.stderr.flush()
                            _quiet(page.mouse.click, item["x"], item["y"])
                            _quiet(page.wait_for_timeout, 1500)
                            break
            brief_state["started_at"] = time.time()
            _quiet(page.wait_for_timeout, 1500)
            _refresh_brief_canvas(page, brief_state, cfg, state)
            dbg = _quiet(page.evaluate, "() => window.__hermesBriefDebug || null")
            sys.stderr.write(f"[meet_bot] brief_presentation=post_click btn={btn_info.get('label')!r} debug={dbg!r} console={console_errs[-8:]!r}\n")
            sys.stderr.flush()
            try:
                out_dir = Path(cfg.out_dir) if getattr(cfg, "out_dir", None) else None
                if out_dir and out_dir.exists():
                    page.screenshot(path=str(out_dir / "meet_presenting.jpg"), type="jpeg", quality=82)
            except Exception:
                pass
            if isinstance(dbg, dict) and (dbg.get("getDisplayMediaCalls") or 0) > 0:
                state.set(brief_sharing=True, brief_url=getattr(cfg, "brief_url", None))
                return True
            sys.stderr.write(f"[meet_bot] brief_presentation=CLICKED_BUT_NO_GDM debug={dbg!r}\n")
            sys.stderr.flush()
            return False
        btn_labels = _quiet(page.evaluate, "() => Array.from(document.querySelectorAll('button')).map(b => ({l: b.getAttribute('aria-label') || b.innerText, r: b.getBoundingClientRect().width})).filter(x => x.l).slice(0, 40)")
        sys.stderr.write(f"[meet_bot] brief_presentation=NO_PRESENT_BTN buttons={btn_labels!r}\n")
        sys.stderr.flush()
        return False
    finally:
        _quiet(page.remove_listener, "console", _on_console)


def _stop_brief_presentation(page, brief_state: dict, state: _BotState, reason: str = "stopped") -> None:
    """Stop sharing the pre-meeting brief canvas and close the helper tab."""
    _quiet(page.evaluate, "window.__hermesStopBriefDisplay && window.__hermesStopBriefDisplay()")
    for stop_sel in (
        'button:has-text("Avsluta presentationen")',
        'button:has-text("Stop presenting")',
        'button:has-text("Sluta presentera")',
        'button:has-text("Stop sharing")',
        'button:has-text("Sluta dela")',
    ):
        s_btn = _visible(page.locator(stop_sel))
        if s_btn is not None:
            _quiet(_click_nowait, s_btn, 2_000)
            break
    b_page = brief_state.get("page")
    if b_page is not None:
        _quiet(b_page.close)
        brief_state["page"] = None
    brief_state["started_at"] = None
    state.set(brief_sharing=False)
    print(f"[meet_bot] brief_presentation=stopped reason={reason!r}", flush=True)


def _drain_loop(page, cfg: _BotConfig, state: _BotState, rt: dict, stop_flag: dict) -> None:  # health: allow CC -- brief screenshare auto-present and yield branches in meet drain loop
    """Admission + caption drain loop until SIGTERM, duration expiry, lobby timeout/denial or page loss.
    Sets ``leave_reason`` for every exit but SIGTERM; triggers barge-in; mirrors realtime counters."""
    deadline = (time.time() + cfg.duration_s) if cfg.duration_s else None
    lobby_deadline = time.time() + cfg.lobby_timeout
    last_admission_check = 0.0
    had_other_participants = False
    alone_since = None
    brief_state = {"page": None, "started_at": None, "last_frame_at": 0.0, "auto_triggered": False}
    if getattr(cfg, "brief_url", ""):
        state.set(brief_url=cfg.brief_url)
    while not stop_flag["stop"]:
        now = time.time()
        if getattr(state, "leave_reason", None) == "voice_command_leave":
            return
        if deadline and now > deadline:
            joined_ts = getattr(state, "joined_at", None)
            last_cap_ts = getattr(state, "last_caption_at", None)
            last_act_ts = getattr(state, "last_audio_activity_at", None)
            is_in_call = bool(getattr(state, "in_call", False))
            in_call_elapsed = (now - float(joined_ts)) if joined_ts else 0.0
            recent_speech = bool(last_cap_ts and (now - float(last_cap_ts)) < 600.0)
            recent_audio = bool(last_act_ts and (now - float(last_act_ts)) < 600.0)
            still_populated = bool(
                is_in_call
                and alone_since is None
                and in_call_elapsed < 14400.0
                and (recent_audio or (last_cap_ts is not None and (now - float(last_cap_ts)) < 900.0))
            )
            if is_in_call and in_call_elapsed < 21600.0 and (recent_speech or still_populated):
                deadline = now + 900.0
                print(
                    f"[meet_bot] overtime_extend new_deadline=+900s elapsed_s={in_call_elapsed:.1f} recent_speech={recent_speech}",
                    flush=True,
                )
            else:
                state.set(leave_reason="duration_expired")
                return
        if not state.in_call and (now - last_admission_check) > 3.0:
            last_admission_check = now
            if _probe(page, _ADMISSION_PROBE_JS):
                _cap_st = _enable_captions_in_call(page)
                state.set(in_call=True, lobby_waiting=False, joined_at=now,
                          captions_enabled_attempted=(getattr(state, "captions_enabled_attempted", False) or _cap_st != "unknown"),
                          mic_state=(_ensure_mic_muted(page) if (getattr(cfg, "rtc_audio", False) and not rt.get("enabled"))
                                     else _ensure_mic_on(page)))
            elif _visible(page.locator('button[data-tid="prejoin-join-button"], button[data-tid="joinOnWeb"]')) is not None:
                _join(page, cfg, state, timeout=5.0)
            elif now > lobby_deadline:
                waited = int(lobby_deadline - state.join_attempted_at) if state.join_attempted_at else 0
                state.set(error=f"lobby timeout — host never admitted the bot within {waited}s",
                          leave_reason="lobby_timeout")
                return
            elif _probe(page, _DENIED_PROBE_JS):
                state.set(error="host denied admission", leave_reason="denied")
                return
            else:
                # Dismiss late-rendered Meet recording/Gemini-notes consent dialogs after lobby admission
                _dismiss_consent_dialog(page, wait_ms=400)
        elif state.in_call and (now - last_admission_check) > 5.0:
            last_admission_check = now
            if state.mic_state == "unknown" and getattr(cfg, "rtc_audio", False) and not rt.get("enabled"):
                m_st = _ensure_mic_muted(page)
                if m_st != "unknown":
                    state.set(mic_state=m_st)
            if _probe(page, _DENIED_PROBE_JS):
                state.set(leave_reason="kicked_or_ended")
                return
            if not getattr(state, "external_latched", False) and _probe(page, _EXTERNAL_GUEST_DOM_PROBE_JS):
                state.external_latched = True
                if getattr(state, "brief_sharing", False):
                    _stop_brief_presentation(page, brief_state, state, reason="external_participant_detected")
                _latch_external_guest_kill(cfg, state, brief_state)
            dom_participants = _quiet(page.evaluate, "window.__hermesScrapeParticipants && window.__hermesScrapeParticipants()")
            if isinstance(dom_participants, list):
                for _dp in dom_participants:
                    state.record_dom_participant(str(_dp))
            raw_pcount = _quiet(page.evaluate, _PARTICIPANT_COUNT_JS)
            pcount = raw_pcount if isinstance(raw_pcount, int) else 2
            if isinstance(pcount, int) and pcount >= 2:
                had_other_participants = True
                alone_since = None
                if (
                    getattr(cfg, "brief_auto_present", False)
                    and getattr(cfg, "brief_url", "")
                    and not brief_state["auto_triggered"]
                    and not getattr(state, "brief_sharing", False)
                    and (now - float(brief_state.get("last_attempt_at") or 0.0)) >= 5.0
                ):
                    brief_state["last_attempt_at"] = now
                    attempts = int(brief_state.get("auto_attempts") or 0) + 1
                    brief_state["auto_attempts"] = attempts
                    if not _probe(page, _HUMAN_PRESENTING_PROBE_JS):
                        started_ok = _start_brief_presentation(page, brief_state, cfg, state)
                        if started_ok or attempts >= 3:
                            brief_state["auto_triggered"] = True
                    elif attempts >= 3:
                        brief_state["auto_triggered"] = True
            elif isinstance(pcount, int) and pcount <= 1:
                stay_until = float(getattr(state, "stay_override_until", 0.0) or 0.0)
                last_act_ts = getattr(state, "last_audio_activity_at", None)
                recent_audio = (
                    bool(state.last_caption_at and (now - float(state.last_caption_at)) < 45.0)
                    or bool(last_act_ts and (now - float(last_act_ts)) < 90.0)
                    or (now < stay_until)
                )
                if recent_audio:
                    alone_since = None
                elif had_other_participants:
                    if alone_since is None:
                        alone_since = now
                    elif (now - alone_since) >= 12.0:
                        print(f"[meet_bot] leave_reason=everyone_left alone_s={now - alone_since:.1f}", flush=True)
                        state.set(leave_reason="everyone_left")
                        return
                elif state.joined_at and (now - state.joined_at) >= 300.0:
                    reason = "empty_room_timeout" if state.transcript_lines == 0 else "everyone_left"
                    print(f"[meet_bot] leave_reason={reason} empty_from_start_s={now - state.joined_at:.1f}", flush=True)
                    state.set(leave_reason=reason)
                    return
        try:
            spk_events = page.evaluate("window.__hermesDrainSpeakers && window.__hermesDrainSpeakers()")
            for sev in (e for e in (spk_events if isinstance(spk_events, list) else ()) if isinstance(e, dict)):
                state.record_dom_speaker(str(sev.get("speaker", "")), sev.get("ts"))
            queued = page.evaluate("window.__hermesMeetDrain && window.__hermesMeetDrain()")
            for entry in (e for e in (queued if isinstance(queued, list) else ()) if isinstance(e, dict)):
                speaker = str(entry.get("speaker", ""))
                state.record_dom_speaker(speaker, now)
                if not cfg.rtc_audio:
                    state.record_caption(speaker=speaker, text=str(entry.get("text", "")))
                # Barge-in: a real human spoke while we may be generating audio.
                if _looks_like_human_speaker(speaker, cfg.guest_name):
                    if rt["session"] is not None and _quiet(rt["session"].cancel_response):
                        state.set(last_barge_in_at=now)
                    if _quiet(page.evaluate, "Boolean(window.__hermesTtsPlaying && window.__hermesStopTts && window.__hermesStopTts())"):
                        state.set(last_barge_in_at=now)
            for sev in (e for e in (spk_events if isinstance(spk_events, list) else ()) if isinstance(e, dict)):
                spk_name = str(sev.get("speaker", ""))
                if _looks_like_human_speaker(spk_name, cfg.guest_name):
                    if _quiet(page.evaluate, "Boolean(window.__hermesTtsPlaying && window.__hermesStopTts && window.__hermesStopTts())"):
                        state.set(last_barge_in_at=now)
            ctrl_f = cfg.out_dir / "brief_control.json" if cfg.out_dir else None
            if ctrl_f and ctrl_f.is_file():
                try:
                    ctrl_cmd = json.loads(ctrl_f.read_text(encoding="utf-8"))
                    ctrl_f.unlink(missing_ok=True)
                    act = str(ctrl_cmd.get("action") or "").strip().lower()
                    new_url = str(ctrl_cmd.get("url") or "").strip()
                    if new_url and _is_safe_brief_url(new_url):
                        cfg.brief_url = new_url
                        state.set(brief_url=new_url)
                        _bp = brief_state.get("page")
                        if _bp is not None:
                            _quiet(_bp.close)
                            brief_state["page"] = None
                    if act == "present":
                        state.brief_present_requested = True
                    elif act == "stop":
                        state.brief_stop_requested = True
                    elif act == "reload" and getattr(state, "brief_sharing", False):
                        _bp = brief_state.get("page")
                        if _bp is not None:
                            _quiet(_bp.close)
                            brief_state["page"] = None
                        _refresh_brief_canvas(page, brief_state, cfg, state)
                except Exception:
                    _quiet(ctrl_f.unlink, missing_ok=True)
            if getattr(state, "brief_present_requested", False):
                state.brief_present_requested = False
                if getattr(cfg, "brief_url", "") and (not getattr(state, "external_latched", False) or "external=1" in getattr(cfg, "brief_url", "").lower()):
                    _start_brief_presentation(page, brief_state, cfg, state)
            if getattr(state, "brief_stop_requested", False):
                state.brief_stop_requested = False
                if getattr(state, "brief_sharing", False):
                    _stop_brief_presentation(page, brief_state, state, reason="voice_command")
            if getattr(state, "brief_sharing", False):
                started_at = brief_state.get("started_at") or now
                raw_max = getattr(cfg, "brief_max_seconds", 300.0)
                max_s = float(raw_max) if raw_max is not None else 300.0
                if not getattr(cfg, "is_external", False) and _probe(page, _EXTERNAL_GUEST_DOM_PROBE_JS):
                    _stop_brief_presentation(page, brief_state, state, reason="external_participant_detected")
                    _latch_external_guest_kill(cfg, state, brief_state)
                elif (now - started_at) >= 5.0 and _probe(page, _HUMAN_PRESENTING_PROBE_JS):
                    _stop_brief_presentation(page, brief_state, state, reason="human_presenting_yield")
                elif max_s > 0 and (now - started_at) >= max_s:
                    _stop_brief_presentation(page, brief_state, state, reason="auto_park_timeout")
                elif (now - float(brief_state.get("last_frame_at") or 0.0)) >= 60.0:
                    _refresh_brief_canvas(page, brief_state, cfg, state)
            wav_q = cfg.out_dir / "say_wav_queue.jsonl" if cfg.out_dir else None
            if wav_q and wav_q.is_file() and wav_q.stat().st_size > 0:
                lines_raw = wav_q.read_text(encoding="utf-8-sig").splitlines()
                wav_q.write_text("", encoding="utf-8")
                for raw_line in lines_raw:
                    if not raw_line.strip():
                        continue
                    item = json.loads(raw_line)
                    b64_wav = str(item.get("wav_b64", "")).strip()
                    if b64_wav:
                        _ensure_mic_on(page)
                        res = _quiet(page.evaluate, "b64 => window.__hermesPlayWavBase64 && window.__hermesPlayWavBase64(b64)", b64_wav)
                        if isinstance(res, dict) and res.get("ok"):
                            prev_bytes = int(getattr(state, "audio_bytes_out", 0) or 0)
                            state.set(
                                audio_bytes_out=prev_bytes + int(len(b64_wav) * 3 // 4),
                                last_audio_out_at=now,
                                realtime_ready=True,
                            )
        except Exception:
            if page.is_closed():  # Meet reloaded or we got booted — exit rather than spin
                state.set(leave_reason="page_closed")
                return
        if rt["session"] is not None:
            state.set(audio_bytes_out=rt["session"].audio_bytes_out,
                      last_audio_out_at=rt["session"].last_audio_out_at)
        time.sleep(1.0)


_CONTEXT_ARGS = {
    "viewport": {"width": 1280, "height": 800},
    "user_agent": os.environ.get(
        "HERMES_MEET_USER_AGENT",
        # Default keeps the historical Linux UA (verified working 2026-09-08); the RTC audio
        # path, however, needs a Mac UA — Meet serves Linux clients digital-silence-only
        # audio in some builds (A/B receipt 2026-09-21: Mac UA captured speech, Linux UA
        # peak 0.0000 across 4 live runs). process_manager.start() sets the Mac UA when
        # rtc audio is enabled.
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/140.0.0.0 Safari/537.36"),
    "permissions": ["microphone", "camera"]}


def _build_chromium_launch_kwargs(cfg: _BotConfig, realtime_enabled: bool) -> dict:
    """Build Playwright ``chromium.launch`` kwargs for a Meet bot session.

    Receive-only WebRTC recorder bots (``cfg.rtc_audio`` without realtime audio output)
    pass ``--disable-audio-output`` so Chromium clocks WebAudio/WebRTC playout on its
    internal software timer instead of opening macOS ``coreaudiod`` (``BuiltInSpeakerDevice``).
    When macOS kernel wired memory exceeds ``vm.global_user_wire_limit``, ``coreaudiod``
    fails ``HALB_SharedBuffer::Lock`` (``mlock`` errno 35 / Error 2003329396), freezing
    ``AudioContext`` in ``suspended`` and silently dropping ``MediaRecorder`` to 0 bytes;
    ``--disable-audio-output`` bypasses ``coreaudiod`` completely while preserving full
    remote WebRTC RTP decode + Opus capture.
    """
    chrome_args = ["--use-fake-ui-for-media-stream", "--disable-blink-features=AutomationControlled"]
    # The fake silent mic breaks remote audio reception in some Meet builds (A/B receipt
    # 2026-09-21: spike with real-device grant captured speech, fake-device bot got digital
    # silence) — HERMES_MEET_NO_FAKE_DEVICE=1 opts into the real media stack.
    _no_fake = os.environ.get("HERMES_MEET_NO_FAKE_DEVICE", "").lower() in {"1", "true", "yes"}
    if not realtime_enabled and not _no_fake:
        chrome_args.insert(1, "--use-fake-device-for-media-stream")  # silent fake mic
    launch_kwargs: dict = dict(headless=not cfg.headed, args=chrome_args)
    if cfg.headed:
        chrome_args.append("--window-position=-2000,-2000")
    if cfg.rtc_audio:
        # headless Chromium ships --mute-audio by default — remote streams record
        # as digital silence without dropping it.
        launch_kwargs["ignore_default_args"] = ["--mute-audio"]
        chrome_args.append("--autoplay-policy=no-user-gesture-required")
        _allow_out = os.environ.get("HERMES_MEET_ALLOW_AUDIO_OUTPUT", "").lower() in {"1", "true", "yes"}
        if not realtime_enabled and not _allow_out:
            chrome_args.append("--disable-audio-output")
        launch_kwargs["args"] = chrome_args
    return launch_kwargs


def run_bot() -> int:
    cfg = _config_from_env()
    if not _is_safe_meet_url(cfg.url):
        sys.stderr.write("google_meet bot: refusing to launch — HERMES_MEET_URL must be a "
                         f"meet.google.com URL. got: {cfg.url!r}\n")
        return 2
    if cfg.out_dir is None:
        sys.stderr.write("google_meet bot: HERMES_MEET_OUT_DIR is required\n")
        return 2
    state = _BotState(out_dir=cfg.out_dir, meeting_id=_meeting_id_from_url(cfg.url), url=cfg.url)
    if getattr(cfg, "is_external", False):
        state.external_latched = True
    # SIGTERM sets a flag (not an exception) so the Playwright teardown below still runs
    # and ``meet_leave`` gets a finalized transcript.
    stop_flag = {"stop": False}
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda _sig, _frame: stop_flag.__setitem__("stop", True))
    # Realtime resources in one dict so teardown works however we exit.
    rt = dict(enabled=cfg.realtime, bridge=None, bridge_info=None, session=None, speaker_thread=None)
    if rt["enabled"]:
        _setup_realtime(rt, cfg.realtime_api_key, state)
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as e:
        state.set(error=f"playwright not installed: {e}", exited=True)
        sys.stderr.write("google_meet bot: playwright is not installed. Run "
                         "`hermes meet install`\n")
        if rt["bridge"]:
            rt["bridge"].teardown()
        return 3
    launch_kwargs = _build_chromium_launch_kwargs(cfg, realtime_enabled=bool(rt["enabled"]))
    if rt["enabled"] and rt["bridge_info"] and rt["bridge_info"].get("platform") == "linux":
        # Playwright's launch() takes no env: set PULSE_SOURCE on ourselves so Chrome inherits it.
        os.environ["PULSE_SOURCE"] = rt["bridge_info"].get("device_name", "")
    context_args = dict(_CONTEXT_ARGS)
    if cfg.auth_state and Path(cfg.auth_state).is_file():
        try:
            raw_auth = Path(cfg.auth_state).read_text(encoding="utf-8").lstrip()
            obj_auth, end_idx = json.JSONDecoder().raw_decode(raw_auth)
            if end_idx < len(raw_auth.rstrip()):
                tmp_heal = f"{cfg.auth_state}.heal.{os.getpid()}"
                _fd = os.open(tmp_heal, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                try:
                    with os.fdopen(_fd, "w", encoding="utf-8") as _fh:
                        _fh.write(json.dumps(obj_auth, ensure_ascii=False))
                    os.chmod(tmp_heal, 0o600)
                    os.replace(tmp_heal, cfg.auth_state)
                except Exception:
                    try:
                        Path(tmp_heal).unlink(missing_ok=True)
                    except OSError:
                        pass
                    raise
        except Exception:
            pass
        context_args["storage_state"] = cfg.auth_state
    # RTC capture plumbing: init script must precede any page load, the binding before
    # the first MediaRecorder chunk (~10 s after join). Fragments land in audio/ and are
    # transcribed by the _RtcTranscriber workers.
    rtc = {"transcriber": None, "audio_dir": None}
    if cfg.rtc_audio:
        rtc["audio_dir"] = cfg.out_dir / "audio"
        rtc["audio_dir"].mkdir(parents=True, exist_ok=True)
        rtc["transcriber"] = _RtcTranscriber(cfg, state, stop_flag)
        state.set(whisper_model=cfg.whisper_model)
        frag_seq = itertools.count()
        transcriber_ref = rtc["transcriber"]
        audio_dir_ref = rtc["audio_dir"]

        def _on_audio_chunk(stream_id, b64):
            try:
                frag = audio_dir_ref / f"frag_{int(stream_id):02d}_{next(frag_seq):06d}.webm"
                frag.write_bytes(base64.b64decode(b64))
                if not state.rtc_capturing:
                    state.set(rtc_capturing=True)
                transcriber_ref.submit(int(stream_id), frag)
            except Exception as e:  # never kill the binding thread
                sys.stderr.write(f"meet rtc: chunk save failed: {e}\n")

    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                channel="chromium", executable_path=chromium_executable(), **launch_kwargs)
            context = browser.new_context(**context_args)
            if cfg.rtc_audio:
                chunk_ms = int(os.environ.get("HERMES_MEET_CHUNK_MS", "10000") or 10000)
                if chunk_ms != 10000:
                    context.add_init_script(f"window.__hermesMeetChunkMs = {chunk_ms};")
                context.add_init_script(_RTC_HOOK_JS)
            context.add_init_script(_CAPTION_OBSERVER_JS)
            page = context.new_page()
            if cfg.rtc_audio:
                page.expose_function("__hermesMeetAudioChunk", _on_audio_chunk)
            try:
                page.goto(cfg.url, wait_until="domcontentloaded", timeout=30_000)
            except Exception as e:
                state.set(error=f"navigate failed: {e}", exited=True)
                return 4
            _join(page, cfg, state)
            if state.leave_reason != "auth_expired":
                try:
                    page.evaluate(_CAPTION_OBSERVER_JS)
                except Exception as e:
                    state.set(error=f"caption observer install failed: {e}")
                # in_call stays False until admission is confirmed by the drain loop;
                # captions are enabled idempotently via _enable_captions_in_call(page) once admitted.
                state.set(captioning=True, join_attempted_at=time.time())
                if rt["enabled"]:
                    _start_realtime_speaker(rt, cfg, stop_flag, state)
                _drain_loop(page, cfg, state, rt, stop_flag)
                # Stop the recorders so MediaRecorder flushes a final fragment, hang up and close
                # the browser IMMEDIATELY so the bot leaves the call right away, then drain workers.
                if cfg.rtc_audio:
                    _quiet(page.evaluate, "window.__hermesMeetRtcStop && window.__hermesMeetRtcStop()")
                    _quiet(page.wait_for_timeout, 1500)
                _quiet(page.evaluate, _LEAVE_CALL_JS)
            cur_url = str(getattr(page, "url", "") or "")
            if cfg.auth_state and _should_persist_auth_state(state, cur_url):
                tmp_auth = f"{cfg.auth_state}.tmp.{os.getpid()}"
                lock_path = f"{cfg.auth_state}.lock"
                prev_umask = os.umask(0o077)
                lock_fh = None
                try:
                    import fcntl as _fcntl
                    lock_fh = open(lock_path, "a+")
                    _fcntl.flock(lock_fh.fileno(), _fcntl.LOCK_EX)
                    if _quiet(context.storage_state, path=tmp_auth) is not None or Path(tmp_auth).is_file():
                        os.chmod(tmp_auth, 0o600)
                        os.replace(tmp_auth, cfg.auth_state)
                except OSError:
                    pass
                finally:
                    if lock_fh is not None:
                        try:
                            import fcntl as _fcntl
                            _fcntl.flock(lock_fh.fileno(), _fcntl.LOCK_UN)
                        except OSError:
                            pass
                        try:
                            lock_fh.close()
                        except OSError:
                            pass
                    os.umask(prev_umask)
            _quiet(context.close)
            _quiet(browser.close)
            if cfg.rtc_audio:
                stop_flag["stop"] = True
                for t in rtc["transcriber"].threads:
                    _quiet(t.join, timeout=45.0)
            _teardown_realtime(rt)
            state.set(in_call=False, captioning=False, rtc_capturing=False, exited=True)
            return 0
    except Exception as e:
        state.set(error=f"unhandled: {e}", exited=True)
        return 1


def _looks_like_human_speaker(speaker: str, bot_guest_name: str) -> bool:
    """Whether a caption's speaker is probably a human rather than our own echo (Meet attributes
    our fake-mic audio to the bot's name; blank/unknown speakers are ambiguous — no barge-in)."""
    return bool(speaker and speaker.strip()) and (
        speaker.strip().lower() not in {"unknown", "you", bot_guest_name.strip().lower()})


_DURATION_UNITS = {"h": 3600.0, "m": 60.0, "s": 1.0}


def _parse_duration(raw: str) -> Optional[float]:
    """Parse ``30m`` / ``2h`` / ``90`` (seconds) → float seconds, or None."""
    if not raw:
        return None
    raw = raw.strip().lower()
    mult = _DURATION_UNITS.get(raw[-1:])
    try:
        return float(raw[:-1]) * mult if mult else float(raw)
    except ValueError:
        return None


if __name__ == "__main__":  # pragma: no cover — subprocess entry point
    sys.exit(run_bot())
