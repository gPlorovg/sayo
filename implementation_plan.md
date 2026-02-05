# Implementation Plan: Universal Real-Time STT Service

## Goal
Create a scalable, distributed backend for real-time speech-to-text (STT) processing that integrates with an existing OBS plugin via gRPC. The service will support multiple STT models (Faster-Whisper, Vosk, etc.) and generalized configuration.

## User Review Required
> [!IMPORTANT]
> **Protocol Breaking Change**: The `sayo.proto` will be significantly updated to support per-session configuration (selecting models, sample rates) and streaming "partial" results. This means the OBS plugin C++ code will need to be updated to match the new proto definitions.

## 1. Architecture Design

### Components
1.  **OBS Plugin (Client)**
    *   Captures audio: **48kHz, Float32 Mono/Stereo** (Standard OBS output).
    *   Establishes gRPC Bidirectional Stream.
    *   Sends `StreamingRecognizeRequest`.
    *   Receives `StreamingRecognizeResponse` (Simplified structure).
2.  **gRPC Gateway (Python / Ray Head)**
    *   **Ray Head Concept**: The entrypoint node running the gRPC Server.
    *   **Role**:
        *   Accepts connections and reads Config.
        *   **Pass-through**: Immediately spawns/finds a Ray Actor and streams raw bytes to it.
        *   *Optimization*: Does **NOT** perform resampling. This avoids the CPU bottleneck on the Head node when handling 30+ streams.
3.  **Stream Processor (Ray Actor)**
    *   Runs on Worker Node (PC2-PC4).
    *   **Input**: Raw Audio (e.g. 48kHz).
    *   **Step 1: Resampling**: Uses `torchaudio` or `soxr` to convert 48kHz -> 16kHz (on Actor's CPU).
    *   **Step 2: VAD (CPU)**:
        *   *Why CPU?*: Silero VAD takes ~1ms on CPU. Moving tiny chunks to GPU for VAD incurs PCIe transfer latency that degrades performance. We keep the GPU free for the heavy STT work.
    *   **Step 3: Inference (GPU)**:
        *   **Model**: **NVIDIA NeMo** (e.g., Parakeet or Canary).
        *   Uses `nemo_toolkit` for streaming inference.
    *   **Push**: Stream results back to Gateway.

### Technology Stack
*   **Protocol**: gRPC (Gateway <-> Client).
*   **Cluster Comm**: Ray Native.
*   **Orchestration**: Ray.
*   **Inference**: **NVIDIA NeMo** (Base Model), Silero VAD.
*   **Audio**: Input 48kHz -> Distributed Resampling.

## 2. Updated Protocol Definition (`sayo.proto`)

Updated to be simpler and flatter, delegating configuration complexities (VAD settings) to the server-side model config files.

```protobuf
syntax = "proto3";
package sayo;

service SayoService {
  rpc StreamingRecognize(stream StreamingRecognizeRequest) returns (stream StreamingRecognizeResponse);
}

message StreamingRecognizeRequest {
  oneof streaming_request {
    StreamingConfig config = 1;
    bytes audio_content = 2; // raw PCM (typically 48kHz Float32 from OBS)
  }
}

message StreamingConfig {
  string model_id = 1;          // e.g. "whisper-large-v3"
  string language_code = 2;     // e.g. "en"
  bool interim_results = 3;     // If true, showing streaming partials
  
  // Optional: Client describes its audio format.
  // If omitted, Server defaults to 48000Hz, 1 Channel (Configurable default)
  int32 sample_rate_hertz = 4;
  int32 audio_channel_count = 5;
}

message StreamingRecognizeResponse {
  // Flattened structure to reduce complexity
  string transcript = 1;
  bool is_final = 2;
  float confidence = 3;
  map<string, string> metadata = 4;
}
```

## 3. Implementation Steps

### Phase 1: Protocol & basic Server
1.  Update `sayo.proto`.
2.  Generate Python gRPC code (`protoc`).
3.  Implement a basic `SayoService` in Python that accepts the connection and logs the config.

### Phase 2: Ray Integration
1.  Set up a Ray Cluster (locally).
2.  Create a `TranscriptionActor` class.
3.  Implement the "Sticky Session" logic: New gRPC stream -> Spawns/Get Actor -> Pushes Audio to Actor.

### Phase 3: Model Integration
1.  Integrate **Silero VAD** into the Actor loop.
2.  Integrate **Faster-Whisper** as the STT engine.
3.  Implement the buffer logic:
    *   *Streaming*: Push audio -> VAD -> Buffer -> (Every X ms or Silence) -> Whisper -> Result.

## Verification Plan

### Automated Tests
1.  **Unit Test Protocol**: Write a Python client that mimics the OBS plugin.
    *   Sends Config msg.
    *   Sends pre-recorded `test_audio.wav` chunks.
    *   Asserts it receives `StreamingRecognizeResponse` with correct text.
2.  **Load Test**: Spawn 10 parallel Python clients to simulate a cluster load.

### Manual Verification
1.  Run the Python Server locally.
2.  (User Action) User updates their OBS Plugin with new proto (or we simulate it if we don't have C++ access) -> *Actually, we can simulate the OBS plugin fully with a python script `mock_obs_client.py`*.
3.  Verify latency and accuracy on console output.

## 4. Deployment & Configuration

### OS Compatibility
*   **Linux**: Native support. Best performance.
*   **Windows**: **Strongly Recommended to use WSL 2**.
    *   *Why?* NVIDIA NeMo and Ray have significantly better stability and simpler dependency management on Linux. Native Windows setup for these libraries often leads to "DLL hell" and training/inference issues.
    *   *WSL 2 Workflow*: Install Ubuntu 22.04 from Microsoft Store -> Install Docker Desktop -> Enable WSL 2 backend -> Deploy containers.

### Deployment Method: Generic PyTorch Image
**Strategy**: Use a **standard PyTorch/CUDA base**. Specific libraries (NeMo, Whisper) can be installed during build or runtime (via `requirements.txt`).
*   **Why**: Decouples the infrastructure from specific models (NeMo).
*   **Base Image**: `nvcr.io/nvidia/pytorch:23.10-py3` (Contains CUDA, cuDNN, PyTorch).

#### 1. Dockerfile (Generic)
```dockerfile
FROM nvcr.io/nvidia/pytorch:23.10-py3
# Install core system dependencies
RUN apt-get update && apt-get install -y ffmpeg
# Python base
RUN pip install ray[default] grpcio protobuf
# (Optional) Pre-install heavy frameworks if known, otherwise leave for runtime
# RUN pip install nemo_toolkit[all] 
```

#### 2. Config & Model Propagation (Head -> Workers)
Since workers need to know *what* to run, the **Head Node** acts as the Truth Source.
1.  **Deployment**: User edits `config.yaml` on **Head Node** *only*.
2.  **Propagation**:
    *   Option A (Simple): `config.yaml` is passed to Workers via Ray Object Store or explicit file copy command.
    *   Option B (Shared Volume): `config.yaml` and `./models` are on a network share mounted to all containers.
3.  **Model Download**:
    *   Worker reads config.
    *   Checks if Model URL is a local path (on shared vol) or HTTP link.
    *   If HTTP: Worker downloads model to local cache on startup.

### OS Compatibility
*   **Linux**: Native `docker compose up`.
*   **Windows**: Docker Desktop.
    *   *Note*: While Docker Desktop works "out of the box", ensure **WSL 2 based engine** is checked in settings for optimal GPU passthrough performance. You run *Linux Containers* on Windows.


### VRAM strategy: **Hybrid "Slot" System with LRU Eviction**
**Constraint**: RTX 4060 (8GB) can hold only 1-2 concurrent large models. We cannot pre-load 10 different models.

**Strategy**:
1.  **Concept**: Treat each GPU as a "Slot" that holds **one active model** at a time.
2.  **Startup**: Pre-load the *Default/Most Popular* model (defined in config) on all workers. This ensures instant start for 90% of cases.
3.  **Dynamic Routing (The "Gateway" Logic)**:
    *   Client requests `model_id="custom-model"`.
    *   **Hit**: Gateway finds a worker *already running* "custom-model". Routes audio there. (Latency: ~0s).
    *   **Miss**: Gateway finds a worker with the *Least Recently Used* model.
    *   **Swap**: Sends command to Worker -> `Unload Current` -> `Load "custom-model"` -> `Process`. (Latency: ~2-4s penalty for the *first* user).
4.  **Optimization**: If VRAM permits (e.g. using quantized models), keep 2 models loaded. If OOM is imminent, strict eviction.

*   *Benefit*: Supports infinite model catalogue.
*   *Cost*: First user of a "rare" model waits a few seconds.


### Example `docker-compose.yml`
```yaml
services:
  ray-node:
    image: sayo-backend:latest
    # Bootstrap script handles Head/Worker reuse logic based on ENV
    command: python3 bootstrap.py
    environment:
      - RAY_ROLE=HEAD # or WORKER
      - RAY_HEAD_IP=192.168.1.10
    volumes:
      - ./config.yaml:/app/config.yaml
      - ./models_cache:/app/models # Shared cache for weights
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```
