# Research Report: Distributed Real-Time Stream Processing on Consumer GPU Clusters

## 1. Executive Summary
This report analyzes solutions for building a real-time audio/video processing cluster using consumer-grade hardware (NVIDIA RTX 4060). The focus is on low-latency tasks like Voice Activity Detection (VAD) and Speech-to-Text (STT) across a 4-node cluster.

**Key Conclusion**: While enterprise solutions like NVIDIA DeepStream offer the best raw performance, they are complex and rigid. Python-centric ecosystem tools (Ray Serve, specialized VAD/STT libraries) offer a better balance of flexibility and speed for a custom "video studio" product, provided network and VRAM bottlenecks are managed.

## 2. Solution Landscape

### 2.1 Commercial / Enterprise Solutions
| Solution | Description | Pros for Cluster | Cons for Cluster |
| :--- | :--- | :--- | :--- |
| **NVIDIA AI Enterprise (Triton / DeepStream)** | The gold standard for GPU inference. Triton handles models; DeepStream handles video pipelines. | Unmatched performance; maximized hardware utilization (NVENC/NVDEC). | Steep learning curve (C++/GStreamer); Licensing costs for Enterprise features; Overkill for small 4-node setups. |
| **Deepgram / AssemblyAI (Cloud)** | API-based STT/VAD services. | Zero maintenence; extremely low latency/high accuracy. | Privacy/Cost concerns; requires uploading streams to cloud (bandwidth intensive); Not a "local cluster" solution. |

### 2.2 Open Source Solutions
| Solution | Description | Pros for Cluster | Cons for Cluster |
| :--- | :--- | :--- | :--- |
| **Ray Serve** | Flexible, scalable Python framework for serving ML models (used by OpenAI, Uber, etc.). | Hardware agnostic; Easy scaling across 4 nodes; "Actor" model perfect for stateful streams; Great Python ecosystem. | Higher latency than C++ pure solutions; Requires tuning for real-time strict SLAs. |
| **NVIDIA Triton (OSS Version)** | High-performance inference server (clean C++ backend). | Batching, concurrent model execution; TensorRT optimization. | Complex configuration; Harder to orchestrate custom logic (like complex VAD triggering). |
| **LiveKit / Pipecat** | WebRTC-based infrastructure for real-time voice/video. | Built for *streams* (handling packet loss, latency); excellent plugin system for STT/LLM. | Primarily designed for communication (meetings/agents), not necessarily "batch processing" of studio feeds. |
| **GStreamer + Python** | Building custom pipelines using GStreamer bindings. | Access to hardware acceleration (NVENC/DEC) via plugins. | Extremely complex to debug; "Pipeline hell"; Hard to distribute logic across nodes dynamically. |

## 3. Hardware Suitability Analysis (RTX 4060 Cluster)
The RTX 4060 is a capable card for this task, with specific constraints:

*   **Encoder Limits**: Supports up to **8 concurrent NVENC sessions** (officially updated by NVIDIA). With 4 nodes, you have ~32 Encode streams capability.
*   **Decoder Limits**: No hard software limit (hardware bound). Efficient for ingesting many streams.
*   **VRAM (8GB)**: The biggest bottleneck. Running huge models (like Llama-70b) is impossible.
    *   *STT (Whisper Large-v3)*: ~3-4GB VRAM. Feasible.
    *   *VAD*: Negligible VRAM.
    *   *Video Analytics (YOLO)*: ~1-2GB.
    *   **Verdict**: You can run 1-2 heavy models or many light models per node.
*   **Inter-Node Bandwidth**: Assuming 1Gbps or 10Gbps Ethernet. Uncompressed video (RaW) is too heavy. You MUST decode locally or transmit compressed streams (RTSP/WebRTC) between nodes, which adds latency.

## 4. Deep Dive: Real-Time Subtitles & Transcription

For the specific goal of **real-time subtitles**, the pipeline needs to be optimized for "Accuracy vs. Latency".

### 4.1. Voice Activity Detection (VAD)
The Gatekeeper. It must be 100% locally processed and ultra-fast (<20ms).
*   **Silero VAD**: The current state-of-the-art for open source. High accuracy, separates speech from noise/music excellently.
    *   *Latency*: ~1ms per chunk.
    *   *Recommendation*: **USE THIS.** It prevents sending "silence" to the heavy STT model, saving massive compute.
*   **WebRTC VAD**: Extremely fast (C++), but less accurate. Prone to triggering on noise.
    *   *Verdict*: Use Silero. The compute cost difference is negligible on an RTX 4060.

### 4.2. Speech-to-Text (STT) Engine
*   **Faster-Whisper (CTranslate2)**: The best balance of speed and accuracy.
    *   *Latency*: Supports streaming inference (transcribing while the user speaks), but native behavior is chunk-based.
    *   *VRAM*: Efficient (Large-v3 fits in <4GB).
    *   *Accuracy*: Best-in-class for multiple languages.
*   **Vosk**: Ultra-low latency, but lower accuracy.
    *   *Use Case*: If <500ms latency is critical and simple vocabulary is used.
    *   *Recommendation*: Stick to **Faster-Whisper with a streaming wrapper** (like `whisper-streaming` or local implementation) to get <2s latency with high accuracy.

### 4.3. Subtitle Injection Strategy
How to get the text ONTO the video feed?
1.  **OBS WebSocket (Recommended):**
    *   Run a Python script that connects to OBS via WebSocket.
    *   Update a `Text (GDI+)` source instantly as text arrives.
    *   *Pros*: Zero delay injection, highly customizable fonts/positions in OBS.
    *   *Cons*: Requires OBS to be the broadcating software.
2.  **FFmpeg Filter (`drawtext`):**
    *   Hard-burns subtitles into the video stream before it leaves the server.
    *   *Pros*: Universal (works with any player receiving the RTMP stream).
    *   *Cons*: Re-encoding video adds latency and quality loss. Complex to update text dynamically without jitter.

## 5. Proposed Architecture: "The Subtitle Grid"

**Objective**: A 4-node cluster dedicated to ingesting audio, identifying speech, transcribing it, and pushing it to a broadcast controller.

**Flow:**
1.  **Ingest Node (Any PC)**:
    *   Receives Audio Streams (RTSP / NDI / Pulseaudio).
    *   Splits audio into 16kHz chunks.
2.  **VAD Routers (CPU)**:
    *   Running **Silero VAD** on entry.
    *   Drops silence packets immediately.
    *   Forwards valid "Speech Chunks" to the **Ray Cluster**.
3.  **Inference Workers (GPU Cluster - RTX 4060s)**:
    *   **Ray Serve** manages a pool of `FasterWhisperWorker` actors.
    *   Each active speaker gets a "Sticky" session on a specific GPU to maintain context.
    *   *Scaling*: 4 PCs * ~2-4 active streams per GPU = ~8-16 simultaneous real-time transcriptions.
4.  **Subtitle Controller (Python)**:
    *   Aggregates text chunks.
    *   Applies smoothing (wait for sentence end vs. immediate partial update).
    *   **Push**: Sends JSON payload via WebSocket to OBS Studio or overlay system.

## 6. Recommended Next Steps for Prototype
1.  **Single-Node Proof of Concept**:
    *   Script reading Microphone -> Silero VAD -> Faster-Whisper Small -> Print Text.
    *   Verify latency feel.
2.  **OBS Integration**:
    *   Connect the script to OBS WebSocket to update a text source.
3.  **Scale to Ray**:
    *   Wrap the model in a Ray Serve deployment to allow running across the 4-node cluster.
