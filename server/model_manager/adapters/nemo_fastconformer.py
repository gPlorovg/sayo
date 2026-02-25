"""
NVIDIA NeMo FastConformer adapter.

Wraps ``nemo.collections.asr.models.ASRModel`` for both offline
and cache-aware streaming inference.

Streaming implementation is based on the original Sayo server code,
using ``conformer_stream_step`` with encoder caching for true
chunk-by-chunk inference without re-processing prior audio.

Target model:
    stt_en_fastconformer_hybrid_large_streaming_480ms
    - 114 M parameters
    - Hybrid CTC + RNNT
    - Cache-aware streaming with 480 ms look-ahead
    - Input: 16 kHz mono PCM

Requires:
    pip install nemo_toolkit[asr]
"""

from __future__ import annotations

import copy
import logging
import tempfile
import time
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

from ..base import BaseSTTModel, STTConfig, STTResult
from ..registry import ModelRegistry

logger = logging.getLogger(__name__)

# ── Defaults (overridden by model.yaml via STTConfig.extra) ──────────────────
_DEFAULT_DECODER_TYPE = "rnnt"
_DEFAULT_LOOKAHEAD_MS = 480
_DEFAULT_ENCODER_STEP_MS = 80


def _require_nemo():
    """Lazy import guard — gives a clear install hint on failure."""
    try:
        import nemo.collections.asr as nemo_asr  # noqa: F401
        return nemo_asr
    except ImportError as exc:
        raise ImportError(
            "NVIDIA NeMo is required for NemoFastConformerAdapter.\n"
            "Install:  pip install nemo_toolkit[asr]\n"
            "Docs:     https://docs.nvidia.com/nemo-framework/"
        ) from exc


# ── Streaming state ──────────────────────────────────────────────────────────

@dataclass
class _StreamingState:
    """Mutable state for cache-aware streaming inference."""

    cache_last_channel: object = None
    cache_last_time: object = None
    cache_last_channel_len: object = None
    cache_pre_encode: object = None
    pre_encode_cache_size: int = 0
    previous_hypotheses: object = None
    pred_out_stream: object = None
    last_prediction_len: int = 0
    preprocessor: object = None


# ── Adapter ──────────────────────────────────────────────────────────────────

@ModelRegistry.register("nemo_fastconformer")
class NemoFastConformerAdapter(BaseSTTModel):
    """
    Adapter for NVIDIA NeMo FastConformer Hybrid Streaming models.

    Supports two inference modes:

    1. **Offline** (``transcribe``): Full audio → single result.
    2. **Streaming** (``transcribe_stream``): Chunk-by-chunk via
       NeMo's cache-aware ``conformer_stream_step`` with encoder caching.
       Ported from the original Sayo server.
    """

    def __init__(self) -> None:
        self._model = None
        self._config: STTConfig | None = None
        self._stream: _StreamingState | None = None

        # Populated from config.extra during load()
        self._decoder_type: str = _DEFAULT_DECODER_TYPE
        self._chunk_ms: int = 0
        self._chunk_samples: int = 0

    # ── Interface ────────────────────────────────────────────────────────

    def load(self, config: STTConfig) -> None:
        nemo_asr = _require_nemo()
        import torch
        from omegaconf import OmegaConf, open_dict
        from nemo.collections.asr.models.ctc_bpe_models import EncDecCTCModelBPE

        self._config = config

        # ── Read streaming params from config ────────────────────────────
        self._decoder_type = config.extra.get("decoder_type", _DEFAULT_DECODER_TYPE)
        lookahead_ms = config.extra.get("lookahead_ms", _DEFAULT_LOOKAHEAD_MS)
        encoder_step_ms = config.extra.get("encoder_step_ms", _DEFAULT_ENCODER_STEP_MS)
        self._chunk_ms = config.extra.get("chunk_ms", lookahead_ms + encoder_step_ms)
        self._chunk_samples = config.extra.get(
            "chunk_samples",
            int(config.sample_rate * self._chunk_ms / 1000),
        )

        logger.info(
            "Loading NeMo model '%s' on device '%s' "
            "(chunk=%d ms / %d samples, decoder=%s) …",
            config.model_id, config.device,
            self._chunk_ms, self._chunk_samples, self._decoder_type,
        )

        # Load model — from local weight file or NGC pretrained
        weight_paths = config.extra.get("weights", [])
        if weight_paths:
            model_path = weight_paths[0]  # primary weight file
            logger.info("Loading from local file: %s", model_path)
            self._model = nemo_asr.models.ASRModel.restore_from(
                restore_path=model_path
            )
        else:
            logger.info("No local weights, downloading from NGC...")
            self._model = nemo_asr.models.ASRModel.from_pretrained(
                model_name=config.model_id
            )

        self._model = self._model.to(config.device)

        # ── Configure decoder ────────────────────────────────────────────
        decoder_type = self._decoder_type
        self._model.change_decoding_strategy(decoder_type=decoder_type)

        decoding_cfg = self._model.cfg.decoding
        with open_dict(decoding_cfg):
            decoding_cfg.strategy = "greedy"
            decoding_cfg.preserve_alignments = False
            if hasattr(self._model, "joint"):  # RNNT model
                decoding_cfg.greedy.max_symbols = 10
                decoding_cfg.fused_batch_size = -1
            self._model.change_decoding_strategy(decoding_cfg)

        self._model.eval()

        # ── Initialize streaming preprocessor ────────────────────────────
        cfg = copy.deepcopy(self._model._cfg)
        OmegaConf.set_struct(cfg.preprocessor, False)
        cfg.preprocessor.dither = 0.0
        cfg.preprocessor.pad_to = 0
        cfg.preprocessor.normalize = "None"

        preprocessor = EncDecCTCModelBPE.from_config_dict(cfg.preprocessor)
        preprocessor.to(self._model.device)

        # ── Initialize encoder cache ─────────────────────────────────────
        cache_last_channel, cache_last_time, cache_last_channel_len = (
            self._model.encoder.get_initial_cache_state(batch_size=1)
        )
        pre_encode_cache_size = (
            self._model.encoder.streaming_cfg.pre_encode_cache_size[1]
        )
        num_channels = self._model.cfg.preprocessor.features
        cache_pre_encode = torch.zeros(
            (1, num_channels, pre_encode_cache_size),
            device=self._model.device,
        )

        self._stream = _StreamingState(
            cache_last_channel=cache_last_channel,
            cache_last_time=cache_last_time,
            cache_last_channel_len=cache_last_channel_len,
            cache_pre_encode=cache_pre_encode,
            pre_encode_cache_size=pre_encode_cache_size,
            preprocessor=preprocessor,
        )

        params_m = sum(p.numel() for p in self._model.parameters()) / 1e6
        logger.info(
            "NeMo model loaded (%.1f M params). "
            "Streaming ready: chunk=%d ms (%d samples), decoder=%s.",
            params_m, self._chunk_ms, self._chunk_samples, self._decoder_type,
        )

    def transcribe(self, audio: np.ndarray) -> STTResult:
        self._assert_loaded()

        t0 = time.perf_counter()

        # Try tensor path first, fall back to temp file
        try:
            text = self._transcribe_tensor(audio)
        except Exception:
            text = self._transcribe_via_file(audio)

        elapsed = time.perf_counter() - t0
        duration_s = len(audio) / self._config.sample_rate
        rtf = elapsed / duration_s if duration_s > 0 else 0.0

        return STTResult(
            transcript=text,
            is_final=True,
            confidence=0.0,
            latency_ms=elapsed * 1000,
            metadata={"adapter": "nemo_fastconformer", "rtf": round(rtf, 4)},
        )

    def transcribe_stream(
        self,
        audio_chunks: Iterator[np.ndarray],
    ) -> Iterator[STTResult]:
        """
        Cache-aware streaming inference via ``conformer_stream_step``.

        Ported from the original Sayo server's ``SpeachToText`` class.
        Each chunk is processed incrementally, reusing encoder state.
        Only the *new* text since the last chunk is yielded.
        """
        self._assert_loaded()
        import torch
        from nemo.collections.asr.parts.utils.rnnt_utils import Hypothesis

        self._reset_streaming_cache()

        buffer = np.array([], dtype=np.float32)
        chunk_idx = 0
        chunk_samples = self._chunk_samples

        for incoming in audio_chunks:
            buffer = np.concatenate([buffer, incoming])

            while len(buffer) >= chunk_samples:
                chunk_np = buffer[:chunk_samples]
                buffer = buffer[chunk_samples:]
                chunk_idx += 1

                t0 = time.perf_counter()
                full_text = self._stream_step(
                    torch.tensor(chunk_np, dtype=torch.float32)
                )
                elapsed = time.perf_counter() - t0

                # Only emit the new portion of text
                new_text = full_text[self._stream.last_prediction_len:]
                self._stream.last_prediction_len = len(full_text)

                yield STTResult(
                    transcript=new_text,
                    is_final=False,
                    confidence=0.0,
                    latency_ms=elapsed * 1000,
                    metadata={
                        "adapter": "nemo_fastconformer",
                        "chunk_idx": chunk_idx,
                        "mode": "streaming",
                        "full_text": full_text,
                    },
                )

        # Process remaining audio
        if len(buffer) > 0:
            import torch
            t0 = time.perf_counter()

            # Pad to chunk_samples if needed
            if len(buffer) < self._chunk_samples:
                buffer = np.pad(
                    buffer, (0, self._chunk_samples - len(buffer)), mode="constant"
                )

            full_text = self._stream_step(
                torch.tensor(buffer, dtype=torch.float32)
            )
            elapsed = time.perf_counter() - t0

            new_text = full_text[self._stream.last_prediction_len:]

            yield STTResult(
                transcript=new_text,
                is_final=True,
                confidence=0.0,
                latency_ms=elapsed * 1000,
                metadata={
                    "adapter": "nemo_fastconformer",
                    "mode": "final",
                    "full_text": full_text,
                },
            )

        self._reset_streaming_cache()

    def unload(self) -> None:
        if self._model is not None:
            import torch
            del self._model
            self._model = None
            self._stream = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("NeMo model unloaded.")
        self._config = None

    # ── Properties ───────────────────────────────────────────────────────

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def model_info(self) -> dict:
        info = {
            "name": "NemoFastConformerAdapter",
            "language": "en",
            "streaming": True,
            "chunk_ms": self._chunk_ms,
        }
        if self._model is not None:
            info["params_m"] = round(
                sum(p.numel() for p in self._model.parameters()) / 1e6, 1
            )
        return info

    # ── Internal: streaming ──────────────────────────────────────────────

    def _stream_step(self, audio: "torch.Tensor") -> str:
        """
        Process a single chunk through the model with encoder caching.

        This is the core of cache-aware streaming, ported from the
        original Sayo server's ``SpeachToText._transcribe``.
        """
        import torch
        from nemo.collections.asr.parts.utils.rnnt_utils import Hypothesis

        s = self._stream
        device = self._model.device

        # Preprocess audio → mel-spectrogram
        audio_signal = audio.unsqueeze_(0).to(device)
        audio_signal_len = torch.tensor(
            [audio.numel()], dtype=torch.float32, device=device
        )
        processed_signal, processed_signal_length = s.preprocessor(
            input_signal=audio_signal, length=audio_signal_len
        )

        # Prepend cache_pre_encode
        processed_signal = torch.cat(
            [s.cache_pre_encode, processed_signal], dim=-1
        )
        processed_signal_length += s.cache_pre_encode.shape[1]

        # Save cache for next chunk
        s.cache_pre_encode = processed_signal[
            :, :, -s.pre_encode_cache_size:
        ]

        # Run conformer streaming step
        with torch.no_grad():
            (
                s.pred_out_stream,
                transcribed_texts,
                s.cache_last_channel,
                s.cache_last_time,
                s.cache_last_channel_len,
                s.previous_hypotheses,
            ) = self._model.conformer_stream_step(
                processed_signal=processed_signal,
                processed_signal_length=processed_signal_length,
                cache_last_channel=s.cache_last_channel,
                cache_last_time=s.cache_last_time,
                cache_last_channel_len=s.cache_last_channel_len,
                keep_all_outputs=False,
                previous_hypotheses=s.previous_hypotheses,
                previous_pred_out=s.pred_out_stream,
                drop_extra_pre_encoded=None,
                return_transcription=True,
            )

        # Extract text from hypothesis
        if isinstance(transcribed_texts[0], Hypothesis):
            return transcribed_texts[0].text
        return transcribed_texts[0]

    def _reset_streaming_cache(self) -> None:
        """Reset encoder caches for a new streaming session."""
        import torch

        if self._stream is None or self._model is None:
            return

        s = self._stream
        (
            s.cache_last_channel,
            s.cache_last_time,
            s.cache_last_channel_len,
        ) = self._model.encoder.get_initial_cache_state(batch_size=1)

        num_channels = self._model.cfg.preprocessor.features
        s.cache_pre_encode = torch.zeros(
            (1, num_channels, s.pre_encode_cache_size),
            device=self._model.device,
        )
        s.previous_hypotheses = None
        s.pred_out_stream = None
        s.last_prediction_len = 0

    # ── Internal: offline ────────────────────────────────────────────────

    def _transcribe_tensor(self, audio: np.ndarray) -> str:
        """Transcribe from a numpy array using in-memory tensor path."""
        import torch

        tensor = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)
        lengths = torch.tensor([len(audio)], dtype=torch.long)

        tensor = tensor.to(self._config.device)
        lengths = lengths.to(self._config.device)

        with torch.no_grad():
            hypotheses = self._model.transcribe(
                audio=tensor,
                batch_size=1,
            )

        if isinstance(hypotheses, list):
            return hypotheses[0] if hypotheses else ""
        return str(hypotheses)

    def _transcribe_via_file(self, audio: np.ndarray) -> str:
        """Fallback: write a temp WAV and use the file-based API."""
        import soundfile as sf

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            sf.write(tmp.name, audio, self._config.sample_rate)
            hypotheses = self._model.transcribe(
                paths2audio_files=[tmp.name]
            )

        if isinstance(hypotheses, list):
            return hypotheses[0] if hypotheses else ""
        return str(hypotheses)

    def _assert_loaded(self) -> None:
        if self._model is None:
            raise RuntimeError(
                "NemoFastConformerAdapter is not loaded. Call load() first."
            )
