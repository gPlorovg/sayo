"""
STT Test Bench Runner
=====================

CLI tool for quickly testing STT model adapters.

Usage examples::

    # Offline transcription with the mock adapter
    python -m src.bench.runner --model mock --audio test.wav

    # Streaming simulation (chunks of 480 ms)
    python -m src.bench.runner --model mock --audio test.wav --streaming

    # Real NeMo model
    python -m src.bench.runner --model nemo_fastconformer --audio test.wav \\
        --model-id stt_en_fastconformer_hybrid_large_streaming_480ms

    # GigaAM
    python -m src.bench.runner --model gigaam --audio test.wav \\
        --model-id e2e_rnnt --lang ru

    # List registered adapters
    python -m src.bench.runner --list
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

# ── Force UTF-8 output on Windows ────────────────────────────────────────
import io, os
if os.name == 'nt':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# ── Ensure the project root is on sys.path ───────────────────────────────
_project_root = Path(__file__).resolve().parents[2]  # backend/
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

# ── Import adapters (triggers auto-registration via decorators) ──────────
from src.models import ModelRegistry, STTConfig, STTResult  # noqa: E402
import src.models.mock_adapter       # noqa: F401, E402
# Heavy adapters are imported lazily below to avoid crashing
# when their dependencies are not installed.


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(name)-24s │ %(levelname)-5s │ %(message)s",
)
logger = logging.getLogger("bench")


# ── Audio helpers ────────────────────────────────────────────────────────

def load_audio(path: str, target_sr: int = 16_000) -> np.ndarray:
    """
    Load an audio file and return a 1-D float32 array at *target_sr* Hz.

    Falls back to multiple backends:
    1. ``soundfile`` (fast, supports wav/flac/ogg)
    2. ``torchaudio`` (supports mp3/m4a via ffmpeg)
    3. ``scipy.io.wavfile`` (minimal dependency)
    """
    # Try soundfile first
    try:
        import soundfile as sf
        audio, sr = sf.read(path, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != target_sr:
            audio = _resample(audio, sr, target_sr)
        return audio
    except ImportError:
        pass

    # Try torchaudio
    try:
        import torchaudio
        waveform, sr = torchaudio.load(path)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != target_sr:
            waveform = torchaudio.transforms.Resample(sr, target_sr)(waveform)
        return waveform.squeeze().numpy()
    except ImportError:
        pass

    # Minimal fallback
    from scipy.io import wavfile
    sr, audio = wavfile.read(path)
    audio = audio.astype(np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    # Normalize int16 → float32
    if audio.max() > 1.0:
        audio /= 32768.0
    if sr != target_sr:
        audio = _resample(audio, sr, target_sr)
    return audio


def _resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Simple linear resampling (for CI/testing; prefer soxr in prod)."""
    ratio = target_sr / orig_sr
    new_len = int(len(audio) * ratio)
    indices = np.linspace(0, len(audio) - 1, new_len)
    return np.interp(indices, np.arange(len(audio)), audio).astype(np.float32)


def chunk_audio(audio: np.ndarray, chunk_ms: int, sample_rate: int):
    """Yield successive chunks of *chunk_ms* milliseconds."""
    chunk_samples = int(sample_rate * chunk_ms / 1000)
    for start in range(0, len(audio), chunk_samples):
        yield audio[start : start + chunk_samples]


# ── Pretty output ────────────────────────────────────────────────────────

def print_results_table(results: list[dict]):
    """Print results as a formatted table."""
    if not results:
        print("(no results)")
        return

    # Determine column widths
    headers = list(results[0].keys())
    widths = {h: len(h) for h in headers}
    for row in results:
        for h in headers:
            widths[h] = max(widths[h], len(str(row.get(h, ""))))

    # Header
    header_line = " | ".join(h.ljust(widths[h]) for h in headers)
    sep_line = "-+-".join("-" * widths[h] for h in headers)
    print(f"\n{header_line}")
    print(sep_line)

    # Rows
    for row in results:
        line = " | ".join(str(row.get(h, "")).ljust(widths[h]) for h in headers)
        print(line)
    print()


# ── Main ─────────────────────────────────────────────────────────────────

def _try_import_adapter(model_type: str):
    """Attempt to import the adapter module, emitting a warning on failure."""
    import importlib
    module_map = {
        "nemo_fastconformer": "src.models.nemo_fastconformer",
        "gigaam": "src.models.gigaam_adapter",
    }
    mod_name = module_map.get(model_type)
    if mod_name:
        try:
            importlib.import_module(mod_name)
        except ImportError as e:
            logger.warning("Could not import adapter '%s': %s", model_type, e)


def main():
    parser = argparse.ArgumentParser(
        prog="stt-bench",
        description="STT Adapter Test Bench — quick model comparison tool",
    )
    parser.add_argument(
        "--model", "-m", type=str, default="mock",
        help="Adapter type (mock, nemo_fastconformer, gigaam)",
    )
    parser.add_argument(
        "--audio", "-a", type=str, default=None,
        help="Path to audio file (wav/mp3/flac). If omitted, generates silence.",
    )
    parser.add_argument(
        "--model-id", type=str, default=None,
        help="Override model_id passed to config (e.g. 'e2e_rnnt')",
    )
    parser.add_argument(
        "--lang", type=str, default="en",
        help="Language code (default: en)",
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="PyTorch device (default: cuda)",
    )
    parser.add_argument(
        "--streaming", "-s", action="store_true",
        help="Run in streaming mode (chunk-by-chunk)",
    )
    parser.add_argument(
        "--chunk-ms", type=int, default=480,
        help="Chunk size in ms for streaming mode (default: 480)",
    )
    parser.add_argument(
        "--json", action="store_true",
        help="Output results as JSON instead of table",
    )
    parser.add_argument(
        "--list", "-l", action="store_true",
        help="List all registered adapters and exit",
    )
    args = parser.parse_args()

    # ── List mode ────────────────────────────────────────────────────────
    if args.list:
        # Try loading all known adapters
        for t in ["nemo_fastconformer", "gigaam"]:
            _try_import_adapter(t)
        adapters = ModelRegistry.list_available()
        print("Registered adapters:")
        for name in adapters:
            print(f"  • {name}")
        return

    # ── Import the requested adapter ─────────────────────────────────────
    _try_import_adapter(args.model)

    # ── Prepare audio ────────────────────────────────────────────────────
    sample_rate = 16_000
    if args.audio:
        logger.info("Loading audio: %s", args.audio)
        audio = load_audio(args.audio, target_sr=sample_rate)
    else:
        logger.info("No audio file given — generating 5 s of silence.")
        audio = np.zeros(sample_rate * 5, dtype=np.float32)

    duration_s = len(audio) / sample_rate
    logger.info("Audio: %.2f s, %d samples, %d Hz", duration_s, len(audio), sample_rate)

    # ── Model ID defaults ────────────────────────────────────────────────
    model_id_map = {
        "mock": "mock",
        "nemo_fastconformer": "stt_en_fastconformer_hybrid_large_streaming_480ms",
        "gigaam": "e2e_rnnt",
    }
    model_id = args.model_id or model_id_map.get(args.model, args.model)

    # ── Create and load model ────────────────────────────────────────────
    logger.info("Creating adapter: %s", args.model)
    adapter = ModelRegistry.create(args.model)

    config = STTConfig(
        model_id=model_id,
        language_code=args.lang,
        sample_rate=sample_rate,
        device=args.device,
        extra={"chunk_size_ms": args.chunk_ms},
    )

    logger.info("Loading model …")
    t_load = time.perf_counter()
    adapter.load(config)
    load_time = time.perf_counter() - t_load
    logger.info("Model loaded in %.2f s", load_time)
    logger.info("Model info: %s", adapter.model_info)

    # ── Run inference ────────────────────────────────────────────────────
    results = []

    if args.streaming:
        logger.info("Running streaming inference (chunk = %d ms) …", args.chunk_ms)
        chunks = list(chunk_audio(audio, args.chunk_ms, sample_rate))
        t_start = time.perf_counter()

        for result in adapter.transcribe_stream(iter(chunks)):
            elapsed_total = time.perf_counter() - t_start
            results.append({
                "transcript": result.transcript[:60],
                "is_final": result.is_final,
                "latency_ms": f"{result.latency_ms:.1f}",
                "wall_ms": f"{elapsed_total * 1000:.0f}",
            })
    else:
        logger.info("Running offline inference …")
        t_start = time.perf_counter()
        result = adapter.transcribe_timed(audio)
        elapsed_total = time.perf_counter() - t_start

        results.append({
            "transcript": result.transcript[:80],
            "is_final": result.is_final,
            "latency_ms": f"{result.latency_ms:.1f}",
            "rtf": result.metadata.get("rtf", "n/a"),
        })

    # ── Summary ──────────────────────────────────────────────────────────
    summary = {
        "adapter": args.model,
        "model_id": model_id,
        "audio_sec": round(duration_s, 2),
        "load_sec": round(load_time, 3),
        "mode": "streaming" if args.streaming else "offline",
    }

    if args.json:
        print(json.dumps({"summary": summary, "results": results}, indent=2, ensure_ascii=False))
    else:
        print("\n=== Summary ===")
        for k, v in summary.items():
            print(f"  {k:16s}: {v}")
        print_results_table(results)

    # ── Cleanup ──────────────────────────────────────────────────────────
    adapter.unload()
    logger.info("Done.")


if __name__ == "__main__":
    main()
