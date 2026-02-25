#!/usr/bin/env python3
"""
Quick CLI transcription test — runs adapter directly without gRPC.

Usage:
    python -m server.model_manager.transcribe --model mock --file test.wav
    python -m server.model_manager.transcribe --model mock --silence 5
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(
        description="Quick CLI transcription test"
    )
    parser.add_argument(
        "--models-dir", default=None,
        help="Models directory (default: auto-detect)",
    )
    parser.add_argument("--model", required=True, help="Model name")
    parser.add_argument("--device", default="cpu", help="Device (cpu/cuda)")
    parser.add_argument("--file", default=None, help="Audio file (.wav)")
    parser.add_argument(
        "--silence", type=float, default=None,
        help="Generate N seconds of silence instead of a file",
    )
    parser.add_argument(
        "--stream", action="store_true",
        help="Test streaming mode (chunk-by-chunk)",
    )
    parser.add_argument(
        "--chunk-ms", type=int, default=500,
        help="Chunk size in ms for streaming mode (default: 500)",
    )
    args = parser.parse_args()

    # ── Resolve models dir ───────────────────────────────────────────
    if args.models_dir:
        models_dir = Path(args.models_dir)
    else:
        # Auto-detect: check /app/models (Docker) then project root
        for candidate in [
            Path("/app/models"),
            Path(__file__).resolve().parents[2] / "models",
        ]:
            if candidate.exists():
                models_dir = candidate
                break
        else:
            print("ERROR: Cannot find models/ directory.", file=sys.stderr)
            sys.exit(1)

    # ── Load audio ───────────────────────────────────────────────────
    if args.file:
        import soundfile as sf
        audio, sr = sf.read(args.file, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)  # mono
        print(f"Loaded: {args.file} ({len(audio)/sr:.2f}s, {sr} Hz)")
    elif args.silence is not None:
        sr = 16_000
        audio = np.zeros(int(sr * args.silence), dtype=np.float32)
        print(f"Generated: {args.silence}s silence ({sr} Hz)")
    else:
        print("ERROR: Specify --file or --silence", file=sys.stderr)
        sys.exit(1)

    # ── Load model ───────────────────────────────────────────────────
    from server.model_manager.registry import ModelRepository

    print(f"\nLoading model '{args.model}' on {args.device}...")
    t0 = time.perf_counter()

    repo = ModelRepository.from_model_dir(models_dir)
    adapter = repo.get(args.model, device=args.device, auto_load=True)

    load_time = time.perf_counter() - t0
    print(f"Model loaded in {load_time:.2f}s\n")

    # ── Transcribe ───────────────────────────────────────────────────
    if args.stream:
        print("─ Streaming mode ──────────────────────────────────")
        chunk_samples = int(sr * args.chunk_ms / 1000)
        chunks = [
            audio[i:i + chunk_samples]
            for i in range(0, len(audio), chunk_samples)
        ]
        print(f"  {len(chunks)} chunks × {args.chunk_ms}ms\n")

        for result in adapter.transcribe_stream(iter(chunks)):
            print(f"  [{result.latency_ms:6.1f}ms] "
                  f"{'FINAL' if result.is_final else 'partial'}: "
                  f"{result.transcript!r}")
    else:
        print("─ Offline mode ────────────────────────────────────")
        result = adapter.transcribe(audio)

        print(f"  Transcript: {result.transcript!r}")
        print(f"  Final:      {result.is_final}")
        print(f"  Latency:    {result.latency_ms:.1f}ms")
        print(f"  Metadata:   {json.dumps(result.metadata, indent=2)}")

    # ── Cleanup ──────────────────────────────────────────────────────
    adapter.unload()
    print("\n✓ Done.")


if __name__ == "__main__":
    main()
