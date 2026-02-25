"""
Test Stand gRPC Server.

A lightweight gRPC server wrapping ModelRepository that exposes the
SayoService interface. Designed to run inside a Docker container with
a single model loaded.

Usage:
    python -m test_stand.stand.server --model nemo-fastconformer --device cuda

Environment variables:
    STAND_MODEL      — model name from models/<name>/model.yaml (overrides --model)
    STAND_DEVICE     — pytorch device (overrides --device)
    STAND_PORT       — gRPC listen port (default: 50051)
    STAND_MODELS_DIR — path to models/ directory (default: /app/models)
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

# ── Ensure project root is on sys.path for model_manager imports ─────
_project_root = Path(__file__).resolve().parents[2]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from server.model_manager import ModelRepository, STTConfig

# Generated proto stubs (from server/backend/src/generated/)
from server.backend.src.generated import sayo_pb2, sayo_pb2_grpc

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(name)-20s │ %(levelname)-5s │ %(message)s",
)
logger = logging.getLogger("stand.server")


class StandSayoService(sayo_pb2_grpc.SayoServiceServicer):
    """
    gRPC servicer that delegates STT to the loaded model adapter.
    """

    def __init__(self, adapter, sample_rate: int = 16_000):
        self._adapter = adapter
        self._sample_rate = sample_rate

    async def Ping(self, request, context):
        return sayo_pb2.PingResponse(message="pong from test_stand")

    async def StreamingRecognize(self, request_iterator, context):
        config = None
        audio_buffer = bytearray()
        chunk_count = 0

        logger.info("New StreamingRecognize connection.")

        try:
            async for request in request_iterator:
                if request.HasField("config"):
                    config = request.config
                    logger.info(
                        "Config: model=%s, lang=%s, rate=%d, dry_run=%s",
                        config.model_id,
                        config.language_code,
                        config.sample_rate_hertz,
                        config.dry_run,
                    )

                elif request.HasField("audio_content"):
                    if config is None:
                        await context.abort(
                            grpc.StatusCode.INVALID_ARGUMENT,
                            "First message must be config.",
                        )
                        return

                    chunk_count += 1
                    audio_buffer.extend(request.audio_content)

                    # Accumulate ~1s of audio before processing
                    # (PCM float32: 4 bytes/sample)
                    samples_in_buffer = len(audio_buffer) // 4
                    if samples_in_buffer >= self._sample_rate:
                        audio_np = np.frombuffer(
                            bytes(audio_buffer), dtype=np.float32
                        )
                        audio_buffer.clear()

                        t0 = time.perf_counter()
                        result = self._adapter.transcribe(audio_np)
                        elapsed = time.perf_counter() - t0

                        yield sayo_pb2.StreamingRecognizeResponse(
                            transcript=result.transcript,
                            is_final=False,
                            confidence=result.confidence,
                            metadata={
                                "latency_ms": f"{elapsed * 1000:.1f}",
                                "chunks": str(chunk_count),
                            },
                        )

            # Final flush
            if len(audio_buffer) > 0:
                audio_np = np.frombuffer(
                    bytes(audio_buffer), dtype=np.float32
                )
                t0 = time.perf_counter()
                result = self._adapter.transcribe(audio_np)
                elapsed = time.perf_counter() - t0

                yield sayo_pb2.StreamingRecognizeResponse(
                    transcript=result.transcript,
                    is_final=True,
                    confidence=result.confidence,
                    metadata={
                        "latency_ms": f"{elapsed * 1000:.1f}",
                        "total_chunks": str(chunk_count),
                    },
                )
            else:
                yield sayo_pb2.StreamingRecognizeResponse(
                    transcript="",
                    is_final=True,
                    metadata={"total_chunks": str(chunk_count)},
                )

            logger.info(
                "Stream finished. Total chunks: %d", chunk_count
            )

        except Exception as e:
            logger.error("Stream error: %s", e, exc_info=True)
            raise


async def serve(model_name: str, device: str, port: int, models_dir: str):
    """Load model and start the gRPC server."""
    models_path = Path(models_dir)

    if models_path.is_dir():
        logger.info("Loading model repository from %s (per-model dirs)", models_path)
        repo = ModelRepository.from_model_dir(models_path)
    else:
        # Fallback to legacy single config.yaml
        legacy_config = _project_root / "server" / "model_manager" / "config.yaml"
        logger.info("Falling back to legacy config: %s", legacy_config)
        repo = ModelRepository.from_config(legacy_config)

    logger.info("Creating adapter for '%s' on device '%s'...", model_name, device)
    adapter = repo.get(model_name, device=device, auto_load=True)
    logger.info("Model '%s' loaded. Info: %s", model_name, adapter.model_info)

    entry = repo.get_entry(model_name)
    server = grpc.aio.server()
    servicer = StandSayoService(adapter, sample_rate=entry.sample_rate)
    sayo_pb2_grpc.add_SayoServiceServicer_to_server(servicer, server)

    listen_addr = f"[::]:{port}"
    server.add_insecure_port(listen_addr)

    logger.info("Test Stand gRPC server listening on %s", listen_addr)
    await server.start()

    try:
        await server.wait_for_termination()
    finally:
        adapter.unload()
        logger.info("Server stopped, model unloaded.")


def main():
    parser = argparse.ArgumentParser(description="Test Stand gRPC Server")
    parser.add_argument(
        "--model", "-m",
        default=os.environ.get("STAND_MODEL", "mock"),
        help="Model name from models/<name>/model.yaml (env: STAND_MODEL)",
    )
    parser.add_argument(
        "--device", "-d",
        default=os.environ.get("STAND_DEVICE", "cpu"),
        help="PyTorch device (env: STAND_DEVICE)",
    )
    parser.add_argument(
        "--port", "-p",
        type=int,
        default=int(os.environ.get("STAND_PORT", "50051")),
        help="gRPC listen port (env: STAND_PORT)",
    )
    parser.add_argument(
        "--models-dir",
        default=os.environ.get("STAND_MODELS_DIR", str(_project_root / "models")),
        help="Path to models/ directory (env: STAND_MODELS_DIR)",
    )
    args = parser.parse_args()
    asyncio.run(serve(args.model, args.device, args.port, args.models_dir))


if __name__ == "__main__":
    main()
