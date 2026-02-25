"""
Plugin Simulator — gRPC client that imitates the OBS/Desktop plugin.

Streams a WAV/PCM audio file to the SayoService and logs all
received transcription responses.

Usage:
    python -m test_stand.stand.plugin_sim \
        --audio test.wav \
        --host localhost --port 50051 \
        --model mock
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
import time
from pathlib import Path

import grpc
import numpy as np

# ── Ensure imports ───────────────────────────────────────────────────
_project_root = Path(__file__).resolve().parents[2]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from server.backend.src.generated import sayo_pb2, sayo_pb2_grpc

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(name)-20s │ %(levelname)-5s │ %(message)s",
)
logger = logging.getLogger("plugin_sim")


def load_audio_as_pcm_chunks(
    audio_path: str,
    chunk_ms: int = 100,
    sample_rate: int = 48_000,
) -> list[bytes]:
    """
    Load audio from a file, resample to target rate if needed,
    and return a list of raw float32 PCM byte chunks.

    Parameters
    ----------
    audio_path : str
        Path to audio file (wav/flac/ogg).
    chunk_ms : int
        Size of each chunk in milliseconds.
    sample_rate : int
        Target sample rate (plugin sends 48kHz by default).

    Returns
    -------
    list[bytes]
        Raw PCM float32 data chunks.
    """
    import soundfile as sf

    audio, sr = sf.read(audio_path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    # Resample if needed (simple linear)
    if sr != sample_rate:
        ratio = sample_rate / sr
        new_len = int(len(audio) * ratio)
        indices = np.linspace(0, len(audio) - 1, new_len)
        audio = np.interp(indices, np.arange(len(audio)), audio).astype(
            np.float32
        )
        logger.info("Resampled %d Hz → %d Hz (%d samples)", sr, sample_rate, len(audio))

    chunk_samples = int(sample_rate * chunk_ms / 1000)
    chunks = []
    for start in range(0, len(audio), chunk_samples):
        chunk = audio[start : start + chunk_samples]
        chunks.append(chunk.tobytes())

    logger.info(
        "Loaded %s: %.2f s, %d chunks of %d ms",
        audio_path,
        len(audio) / sample_rate,
        len(chunks),
        chunk_ms,
    )
    return chunks


def generate_silence_chunks(
    duration_s: float = 5.0,
    chunk_ms: int = 100,
    sample_rate: int = 48_000,
) -> list[bytes]:
    """Generate silent PCM chunks for testing without an audio file."""
    chunk_samples = int(sample_rate * chunk_ms / 1000)
    total_samples = int(sample_rate * duration_s)
    silence = np.zeros(total_samples, dtype=np.float32)

    chunks = []
    for start in range(0, total_samples, chunk_samples):
        chunk = silence[start : start + chunk_samples]
        chunks.append(chunk.tobytes())

    logger.info(
        "Generated %.1f s of silence, %d chunks of %d ms",
        duration_s,
        len(chunks),
        chunk_ms,
    )
    return chunks


async def run_streaming_test(
    host: str,
    port: int,
    model_id: str,
    pcm_chunks: list[bytes],
    language_code: str = "en",
    sample_rate: int = 48_000,
    send_delay_ms: int = 0,
) -> list[dict]:
    """
    Open a StreamingRecognize bidi-stream, send config + audio chunks,
    and collect all responses.

    Returns
    -------
    list[dict]
        List of response dicts for logging/assertions.
    """
    channel = grpc.aio.insecure_channel(f"{host}:{port}")
    stub = sayo_pb2_grpc.SayoServiceStub(channel)

    responses_out: list[dict] = []

    async def request_generator():
        # 1. Send config first
        config = sayo_pb2.StreamingConfig(
            model_id=model_id,
            language_code=language_code,
            sample_rate_hertz=sample_rate,
            audio_channel_count=1,
            interim_results=True,
        )
        yield sayo_pb2.StreamingRecognizeRequest(config=config)
        logger.info("Sent config: model=%s, rate=%d", model_id, sample_rate)

        # 2. Stream audio chunks
        for i, chunk_bytes in enumerate(pcm_chunks):
            yield sayo_pb2.StreamingRecognizeRequest(audio_content=chunk_bytes)
            if send_delay_ms > 0:
                await asyncio.sleep(send_delay_ms / 1000.0)

        logger.info("All %d chunks sent.", len(pcm_chunks))

    t_start = time.perf_counter()

    try:
        stream = stub.StreamingRecognize(request_generator())
        async for response in stream:
            elapsed = time.perf_counter() - t_start
            entry = {
                "transcript": response.transcript,
                "is_final": response.is_final,
                "confidence": response.confidence,
                "metadata": dict(response.metadata),
                "wall_s": round(elapsed, 3),
            }
            responses_out.append(entry)
            logger.info(
                "← [%s] %.3fs | conf=%.2f | %s",
                "FINAL" if response.is_final else "partial",
                elapsed,
                response.confidence,
                response.transcript[:80],
            )
    except grpc.aio.AioRpcError as e:
        logger.error("gRPC error: %s — %s", e.code(), e.details())
    finally:
        await channel.close()

    total_time = time.perf_counter() - t_start
    logger.info(
        "Stream completed in %.3f s. Got %d responses.",
        total_time,
        len(responses_out),
    )
    return responses_out


async def ping_test(host: str, port: int) -> bool:
    """Quick Ping RPC to verify server is alive."""
    channel = grpc.aio.insecure_channel(f"{host}:{port}")
    stub = sayo_pb2_grpc.SayoServiceStub(channel)
    try:
        resp = await stub.Ping(sayo_pb2.PingRequest())
        logger.info("Ping response: %s", resp.message)
        await channel.close()
        return True
    except grpc.aio.AioRpcError as e:
        logger.error("Ping failed: %s — %s", e.code(), e.details())
        await channel.close()
        return False


async def main_async(args):
    """Main async entry point."""
    # 1. Ping
    logger.info("Pinging %s:%d ...", args.host, args.port)
    alive = await ping_test(args.host, args.port)
    if not alive:
        logger.error("Server is not reachable. Aborting.")
        sys.exit(1)

    # 2. Prepare audio
    if args.audio:
        pcm_chunks = load_audio_as_pcm_chunks(
            args.audio,
            chunk_ms=args.chunk_ms,
            sample_rate=args.sample_rate,
        )
    else:
        pcm_chunks = generate_silence_chunks(
            duration_s=5.0,
            chunk_ms=args.chunk_ms,
            sample_rate=args.sample_rate,
        )

    # 3. Stream
    results = await run_streaming_test(
        host=args.host,
        port=args.port,
        model_id=args.model,
        pcm_chunks=pcm_chunks,
        language_code=args.lang,
        sample_rate=args.sample_rate,
        send_delay_ms=args.send_delay_ms,
    )

    # 4. Summary
    print(f"\n{'='*60}")
    print(f"  Plugin Sim Results")
    print(f"{'='*60}")
    print(f"  Server         : {args.host}:{args.port}")
    print(f"  Model          : {args.model}")
    print(f"  Total responses: {len(results)}")
    finals = [r for r in results if r["is_final"]]
    print(f"  Final responses: {len(finals)}")
    if finals:
        print(f"  Last transcript: {finals[-1]['transcript'][:100]}")
    print(f"{'='*60}\n")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Plugin Simulator — gRPC client for test_stand"
    )
    parser.add_argument(
        "--host", default=os.environ.get("STAND_HOST", "localhost"),
    )
    parser.add_argument(
        "--port", type=int, default=int(os.environ.get("STAND_PORT", "50051")),
    )
    parser.add_argument(
        "--model", "-m", default=os.environ.get("STAND_MODEL", "mock"),
        help="Model ID to send in config",
    )
    parser.add_argument(
        "--audio", "-a", default=None,
        help="Path to audio file. If omitted, sends silence.",
    )
    parser.add_argument(
        "--lang", default="en",
        help="Language code (default: en)",
    )
    parser.add_argument(
        "--sample-rate", type=int, default=48_000,
        help="Sample rate to report to server (default: 48000)",
    )
    parser.add_argument(
        "--chunk-ms", type=int, default=100,
        help="Chunk size in ms (default: 100)",
    )
    parser.add_argument(
        "--send-delay-ms", type=int, default=0,
        help="Delay between sending chunks in ms (simulates real-time)",
    )
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
