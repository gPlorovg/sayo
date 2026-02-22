# Walkthrough: STT Adapter Layer & Test Bench

## What was built

An abstract adapter layer for STT models with a plug-and-play test bench.

### New Files (10)

| File | Purpose |
|---|---|
| [base.py](file:///c:/Users/Plorov/Documents/FinalPaper/Research/backend/src/models/base.py) | [BaseSTTModel](file:///c:/Users/Plorov/Documents/FinalPaper/Research/backend/src/models/base.py#66-162) ABC + [STTConfig](file:///c:/Users/Plorov/Documents/FinalPaper/Research/backend/src/models/base.py#23-42) / [STTResult](file:///c:/Users/Plorov/Documents/FinalPaper/Research/backend/src/models/base.py#44-62) dataclasses |
| [registry.py](file:///c:/Users/Plorov/Documents/FinalPaper/Research/backend/src/models/registry.py) | [ModelRegistry](file:///c:/Users/Plorov/Documents/FinalPaper/Research/backend/src/models/registry.py#26-88) factory with `@register` decorator |
| [mock_adapter.py](file:///c:/Users/Plorov/Documents/FinalPaper/Research/backend/src/models/mock_adapter.py) | GPU-free mock adapter for testing |
| [nemo_fastconformer.py](file:///c:/Users/Plorov/Documents/FinalPaper/Research/backend/src/models/nemo_fastconformer.py) | NVIDIA NeMo FastConformer adapter (cache-aware streaming) |
| [gigaam_adapter.py](file:///c:/Users/Plorov/Documents/FinalPaper/Research/backend/src/models/gigaam_adapter.py) | Sber GigaAM-v3 adapter (buffered pseudo-streaming) |
| [__init__.py](file:///c:/Users/Plorov/Documents/FinalPaper/Research/backend/src/models/__init__.py) | Package exports |
| [runner.py](file:///c:/Users/Plorov/Documents/FinalPaper/Research/backend/src/bench/runner.py) | CLI bench runner (offline + streaming modes) |
| [test_models.py](file:///c:/Users/Plorov/Documents/FinalPaper/Research/backend/src/tests/test_models.py) | 11 unit tests |

### Modified Files (2)
| File | Changes |
|---|---|
| [config.yaml](file:///c:/Users/Plorov/Documents/FinalPaper/Research/backend/config.yaml) | Added nemo-fastconformer, gigaam-rnnt, gigaam-ctc, mock entries |
| [requirements.txt](file:///c:/Users/Plorov/Documents/FinalPaper/Research/backend/requirements.txt) | Added numpy, soundfile, pytest |

## Architecture

```mermaid
classDiagram
    class BaseSTTModel {
        <<abstract>>
        +load(config: STTConfig)
        +transcribe(audio: ndarray) STTResult
        +transcribe_stream(chunks) Iterator~STTResult~
        +unload()
        +is_loaded: bool
        +model_info: dict
        +transcribe_timed(audio) STTResult
    }
    class MockSTTAdapter
    class NemoFastConformerAdapter
    class GigaAMAdapter
    class ModelRegistry {
        +register(type) decorator
        +create(type) BaseSTTModel
        +list_available() list
    }

    BaseSTTModel <|-- MockSTTAdapter
    BaseSTTModel <|-- NemoFastConformerAdapter
    BaseSTTModel <|-- GigaAMAdapter
    ModelRegistry --> BaseSTTModel : creates
```

## Test Results

```
11 passed in 0.94s
```

- 4 registry tests (registration, creation, unknown type, sorted listing)
- 7 mock adapter tests (lifecycle, transcribe, streaming, model_info, timed)

## Bench Runner Output (streaming mock)

```
=== Summary ===
  adapter         : mock
  audio_sec       : 5.0
  load_sec        : 0.0
  mode            : streaming

transcript                       | is_final | latency_ms | wall_ms
---------------------------------+----------+------------+--------
[MOCK partial #1] 0.48s          | False    | 0.0        | 0
[MOCK partial #2] 0.48s          | False    | 0.0        | 0
...
[MOCK final] 11 chunks processed | True     | 0.0        | 0
```

## Adding a New Model

```python
from src.models import BaseSTTModel, ModelRegistry, STTConfig, STTResult

@ModelRegistry.register("my_new_model")
class MyAdapter(BaseSTTModel):
    def load(self, config: STTConfig) -> None: ...
    def transcribe(self, audio) -> STTResult: ...
    def transcribe_stream(self, chunks) -> Iterator[STTResult]: ...
    def unload(self) -> None: ...
    # + is_loaded, model_info properties
```

Then test: `python -m src.bench.runner --model my_new_model --audio test.wav`
