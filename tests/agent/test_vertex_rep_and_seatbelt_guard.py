"""Regression + polarity tests for Vertex AI EU/US REP host recognition and
seatbelt_egress host-local lifecycle guard scanning.
"""
from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.anthropic_endpoints import _is_vertex_ai_endpoint
from agent.model_metadata import _infer_provider_from_url
from agent.transports.chat_completions import _model_consumes_thought_signature
from agent.turn_usage import maybe_rotate_vertex_flash_keepalive_pool
from agent.usage_pricing import resolve_billing_route
from agent.vision_message_prep import VisionMessagePrepMixin
from tools.terminal_tool_guards import gateway_lifecycle_block
from utils.urls import is_vertex_aiplatform_host

_EU_REP = "https://aiplatform.eu.rep.googleapis.com/v1beta1/projects/uop-atlas/locations/eu/endpoints/openapi"
_US_REP = "https://aiplatform.us.rep.googleapis.com/v1beta1/projects/uop-atlas/locations/us/endpoints/openapi"
_GLOBAL = "https://aiplatform.googleapis.com/v1beta1/projects/uop-atlas/locations/global/endpoints/openapi"
_REGIONAL = "https://europe-west2-aiplatform.googleapis.com/v1beta1/projects/uop-atlas/locations/europe-west2/endpoints/openapi"


class TestVertexAiplatformHost:
    @pytest.mark.parametrize("url", [_GLOBAL, _REGIONAL, _EU_REP, _US_REP, "aiplatform.eu.rep.googleapis.com"])
    def test_accepts_all_official_vertex_shapes(self, url: str) -> None:
        assert is_vertex_aiplatform_host(url) is True

    @pytest.mark.parametrize(
        "url",
        [
            "",
            None,
            "https://aiplatform.googleapis.com.evil.com/v1",
            "https://proxy.evil.com/aiplatform.eu.rep.googleapis.com/v1",
            "https://foo.aiplatform.eu.rep.googleapis.com/v1",
            "https://foo.europe-west2-aiplatform.googleapis.com/v1",
            "https://aiplatform..rep.googleapis.com/v1",
            "https://-aiplatform.googleapis.com/v1",
            "https://generativelanguage.googleapis.com/v1beta/openai",
            "https://openrouter.ai/api/v1",
        ],
    )
    def test_rejects_spoofs_and_other_providers(self, url) -> None:
        assert is_vertex_aiplatform_host(url) is False

    @pytest.mark.parametrize("url", [_GLOBAL, _REGIONAL, _EU_REP, _US_REP])
    def test_all_vertex_callers_recognize_rep_and_regional(self, url: str) -> None:
        assert _is_vertex_ai_endpoint(url) is True
        assert _infer_provider_from_url(url) == "vertex"
        # Use a bare model name without 'google/' prefix so resolution depends purely on base_url host matching.
        route = resolve_billing_route("gemini-4-neon", provider="", base_url=url)
        assert route.provider == "google"
        assert route.billing_mode == "official_docs_snapshot"
        assert _model_consumes_thought_signature("custom-alias", base_url=url, provider="") is True

        class _DummyPrep(VisionMessagePrepMixin):
            provider = ""
            base_url = url

        assert _DummyPrep()._anthropic_preserve_dots() is True

    def test_negative_control_non_vertex_rejected_by_callers(self) -> None:
        spoof = "https://aiplatform.eu.rep.googleapis.com.evil.com/v1"
        assert _is_vertex_ai_endpoint(spoof) is False
        assert _infer_provider_from_url(spoof) is None
        route = resolve_billing_route("custom-alias", provider="", base_url=spoof)
        assert route.provider == "unknown"
        assert _model_consumes_thought_signature("custom-alias", base_url=spoof, provider="") is False

        class _DummyPrep(VisionMessagePrepMixin):
            provider = ""
            base_url = spoof

        assert _DummyPrep()._anthropic_preserve_dots() is False

    def test_flash_keepalive_pool_rotation_skips_eu_rep_and_regional_but_rotates_global(self) -> None:
        class _Pool:
            def __init__(self) -> None:
                self.closed = 0

            def close(self) -> None:
                self.closed += 1

        def _make_client() -> tuple[SimpleNamespace, _Pool]:
            pool = _Pool()
            client = SimpleNamespace(_client=SimpleNamespace(_transport=SimpleNamespace(_pool=pool)))
            return client, pool

        for non_global_url in (_EU_REP, _US_REP, _REGIONAL):
            cli, pool = _make_client()
            ag = SimpleNamespace(
                model="google/gemini-3.8-flash",
                provider="vertex",
                base_url=non_global_url,
                session_api_calls=2,
                client=cli,
                _vertex_flash_pool_rotated_call=0,
                _vertex_flash_pool_rotation_count=0,
            )
            rotated = maybe_rotate_vertex_flash_keepalive_pool(
                ag, prompt_tokens=20_000, cache_read_tokens=0
            )
            assert rotated is False
            assert pool.closed == 0

        # Positive control: locations/global MUST rotate on 0-cache call #2+
        cli_g, pool_g = _make_client()
        ag_global = SimpleNamespace(
            model="google/gemini-3.8-flash",
            provider="vertex",
            base_url=_GLOBAL,
            session_api_calls=2,
            client=cli_g,
            _vertex_flash_pool_rotated_call=0,
            _vertex_flash_pool_rotation_count=0,
        )
        rotated_global = maybe_rotate_vertex_flash_keepalive_pool(
            ag_global, prompt_tokens=20_000, cache_read_tokens=0
        )
        assert rotated_global is True
        assert pool_g.closed == 1


class TestSeatbeltEgressLifecycleGuard:
    def test_host_fs_plugin_backend_scans_locally_without_remote_read_exhaustion(self, tmp_path) -> None:
        # Build a large benign script referencing >64 non-existent relative paths (mirrors carried-fixes-tripwire.sh)
        lines = ["#!/usr/bin/env bash"] + [f"bash ref_{i}/script_{i}.sh || true" for i in range(90)]
        script = tmp_path / "benign-tripwire.sh"
        script.write_text("\n".join(lines) + "\n")

        class _FakeSeatbeltEnv:
            uses_host_filesystem = True
            cwd = str(tmp_path)

            def execute(self, *args, **kwargs):
                raise AssertionError("remote script reader must not be invoked for host-local fs backend")

        with patch("gateway.systemd_scope._is_supervised_gateway_process", return_value=True):
            blocked = gateway_lifecycle_block(
                command=f"bash {script}",
                env=_FakeSeatbeltEnv(),
                env_type="seatbelt_egress",
                workdir=str(tmp_path),
                cwd=str(tmp_path),
                session_key="test-seatbelt",
            )
        assert blocked is None

    def test_host_fs_plugin_backend_still_blocks_gateway_kill_and_restart(self, tmp_path) -> None:
        class _FakeSeatbeltEnv:
            uses_host_filesystem = True
            cwd = str(tmp_path)

        with patch("gateway.systemd_scope._is_supervised_gateway_process", return_value=True):
            blocked_restart = gateway_lifecycle_block(
                command="hermes gateway restart",
                env=_FakeSeatbeltEnv(),
                env_type="seatbelt_egress",
                workdir=str(tmp_path),
                cwd=str(tmp_path),
                session_key="test-seatbelt",
            )
            blocked_kill_pid = gateway_lifecycle_block(
                command=f"kill -9 {os.getpid()}",
                env=_FakeSeatbeltEnv(),
                env_type="seatbelt_egress",
                workdir=str(tmp_path),
                cwd=str(tmp_path),
                session_key="test-seatbelt",
            )
        assert blocked_restart is not None and "Blocked:" in blocked_restart
        assert blocked_kill_pid is not None and "Blocked:" in blocked_kill_pid

    def test_non_host_fs_remote_backend_still_uses_remote_reader(self, tmp_path) -> None:
        # Negative control: a real remote backend (uses_host_filesystem=False) MUST invoke remote read
        calls: list[str] = []

        class _FakeRemoteEnv:
            uses_host_filesystem = False
            cwd = "/remote"

            def execute(self, cmd: str, **kwargs):
                calls.append(cmd)
                return {"output": "echo hello\n", "returncode": 0}

        with patch("gateway.systemd_scope._is_supervised_gateway_process", return_value=True):
            gateway_lifecycle_block(
                command="bash /remote/safe.sh",
                env=_FakeRemoteEnv(),
                env_type="ssh",
                workdir="/remote",
                cwd="/remote",
                session_key="test-ssh-remote",
            )
        assert len(calls) >= 1
