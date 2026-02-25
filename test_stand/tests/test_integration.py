"""
Integration tests for test_stand.

These tests run against a live gRPC server (test_stand.stand.server)
and exercise the full pipeline: gRPC client → server → model adapter.

Expected environment:
    STAND_HOST (default: stt-server)
    STAND_PORT (default: 50051)
    STAND_MODEL (default: mock)

Run::
    pytest test_stand/tests/test_integration.py -v -s
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import pytest

# ── Ensure imports ───────────────────────────────────────────────────
_stand_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_stand_root))

from stand.plugin_sim import (  # noqa: E402
    generate_silence_chunks,
    ping_test,
    run_streaming_test,
)


HOST = os.environ.get("STAND_HOST", "stt-server")
PORT = int(os.environ.get("STAND_PORT", "50051"))
MODEL = os.environ.get("STAND_MODEL", "mock")


@pytest.fixture(scope="module")
def event_loop():
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


class TestIntegration:
    """End-to-end tests against a running test_stand server."""

    @pytest.mark.asyncio
    async def test_ping(self):
        """Server should respond to Ping RPC."""
        result = await ping_test(HOST, PORT)
        assert result is True, "Server did not respond to Ping"

    @pytest.mark.asyncio
    async def test_streaming_silence(self):
        """
        Send 3 seconds of silence → server should return at least
        one response (partial or final).
        """
        chunks = generate_silence_chunks(
            duration_s=3.0,
            chunk_ms=100,
            sample_rate=48_000,
        )

        results = await run_streaming_test(
            host=HOST,
            port=PORT,
            model_id=MODEL,
            pcm_chunks=chunks,
            sample_rate=48_000,
        )

        assert len(results) >= 1, "Expected at least 1 response"
        # At least one response should be final
        finals = [r for r in results if r["is_final"]]
        assert len(finals) >= 1, "Expected at least 1 final response"

    @pytest.mark.asyncio
    async def test_response_has_transcript(self):
        """Every response should have a non-None transcript field."""
        chunks = generate_silence_chunks(
            duration_s=2.0,
            chunk_ms=100,
            sample_rate=48_000,
        )

        results = await run_streaming_test(
            host=HOST,
            port=PORT,
            model_id=MODEL,
            pcm_chunks=chunks,
            sample_rate=48_000,
        )

        for r in results:
            assert r["transcript"] is not None, "Transcript should not be None"

    @pytest.mark.asyncio
    async def test_final_response_is_last(self):
        """The last response in the stream should be marked as final."""
        chunks = generate_silence_chunks(
            duration_s=2.0,
            chunk_ms=100,
            sample_rate=48_000,
        )

        results = await run_streaming_test(
            host=HOST,
            port=PORT,
            model_id=MODEL,
            pcm_chunks=chunks,
            sample_rate=48_000,
        )

        if results:
            assert results[-1]["is_final"], "Last response should be is_final=True"
