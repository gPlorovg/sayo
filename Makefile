# ============================================================================
#  Test Stand — Makefile
# ============================================================================
#
#  make build                       — Build base image + run unit tests
#  make run   MODEL=mock DEVICE=cpu — Start gRPC server with specified model
#  make test  MODEL=mock            — Integration tests (server + plugin sim)
#  make wizard                      — Interactive scaffold wizard (rich CLI)
#  make new-model MODEL=… ADAPTER=… — Scaffold a new model (non-interactive)
#  make list-models                 — List all discovered models
#  make validate                    — Validate all model configs
#  make model-info MODEL=mock       — Show full info for a model
#  make clean                       — Remove containers and images
#
#  Environment variables:
#    MODEL   — model name from models/<name>/model.yaml (default: mock)
#    DEVICE  — pytorch device: cpu / cuda (default: cpu)
#    PORT    — gRPC port to expose (default: 50051)
# ============================================================================

MODEL   ?= mock
ADAPTER ?= $(MODEL)
DEVICE  ?= cpu
PORT    ?= 50051

IMAGE_NAME    = sayo
COMPOSE_FILE  = test_stand/docker-compose.test.yml

# ── build ────────────────────────────────────────────────────────────
# Builds the base Docker image (core deps + codegen).
.PHONY: build
build:
	docker build \
		-t $(IMAGE_NAME):latest \
		-f Dockerfile \
		.
	@echo "✓ Base image built: $(IMAGE_NAME):latest"

# ── build-model ──────────────────────────────────────────────────────
# Builds a per-model image: base + model deps + adapter .py.
# Configs and weights are still mounted at runtime.
# Requires: make build (base image must exist).
.PHONY: build-model
build-model:
	@echo "─ Resolving deps for '$(MODEL)'..."
	$(eval MODEL_DEPS := $(shell PYTHONPATH=. python3 -m server.model_manager.deps_resolver --models-dir models --model $(MODEL) --pip))
	$(eval ADAPTER_KEY := $(shell python3 -c "import yaml; print(yaml.safe_load(open('models/$(MODEL)/model.yaml'))['adapter'])"))
	@echo "  Adapter:  $(ADAPTER_KEY).py"
	@echo "  Packages: $(MODEL_DEPS)"
	@echo "─ Building $(IMAGE_NAME):$(MODEL)..."
	docker build \
		-t $(IMAGE_NAME):$(MODEL) \
		--build-arg BASE_IMAGE=$(IMAGE_NAME):latest \
		--build-arg "MODEL_DEPS=$(MODEL_DEPS)" \
		--build-arg "ADAPTER_FILE=$(ADAPTER_KEY).py" \
		-f Dockerfile.model \
		.
	@echo "✓ Model image built: $(IMAGE_NAME):$(MODEL)"

# ── build-all ────────────────────────────────────────────────────────
# Builds per-model images for all discovered models.
.PHONY: build-all
build-all: build
	@echo "─ Building per-model images for all models..."
	@for model in $$(docker run --rm \
		-v $(CURDIR)/models:/app/models \
		--entrypoint "" \
		$(IMAGE_NAME):latest \
		python3 -m server.model_manager.deps_resolver \
			--models-dir /app/models --list); do \
		echo ""; \
		echo "══ Building $$model..."; \
		$(MAKE) build-model MODEL=$$model; \
	done
	@echo ""
	@echo "✓ All model images built."

# ── check ────────────────────────────────────────────────────────────
# Validates configs, lists models, runs unit tests.
# Requires a built image and models/ on disk.
.PHONY: check
check:
	@echo "─ Validate configs ────────────────────────────────────"
	docker run --rm \
		-v $(CURDIR)/models:/app/models \
		--entrypoint "" \
		$(IMAGE_NAME):latest \
		python -m server.model_manager.deps_resolver \
			--models-dir /app/models --validate
	@echo ""
	@echo "─ Unit tests ──────────────────────────────────────────"
	docker run --rm \
		-v $(CURDIR)/models:/app/models \
		--entrypoint "" \
		$(IMAGE_NAME):latest \
		python -m pytest test_stand/tests/test_models.py -v --tb=short
	@echo ""
	@echo "✓ All checks passed."
	@echo ""
	@echo "─ Discovered models ───────────────────────────────────"
	docker run --rm \
		-v $(CURDIR)/models:/app/models \
		--entrypoint "" \
		$(IMAGE_NAME):latest \
		python -m server.model_manager.deps_resolver \
			--models-dir /app/models --list
	@echo ""

# ── run ──────────────────────────────────────────────────────────────
# Starts a container with the specified model loaded.
# The server listens on $PORT via gRPC.
# If DEVICE=cuda, the container gets GPU access.
.PHONY: run
run:
	@echo "══════════════════════════════════════════════"
	@echo "  Starting test-stand server"
	@echo "  Model:  $(MODEL)"
	@echo "  Device: $(DEVICE)"
	@echo "  Port:   $(PORT)"
	@echo "══════════════════════════════════════════════"
ifeq ($(DEVICE),cuda)
	docker run --rm -it \
		--gpus all \
		-p $(PORT):50051 \
		-v $(CURDIR)/models:/app/models \
		-e STAND_MODEL=$(MODEL) \
		-e STAND_DEVICE=$(DEVICE) \
		-e STAND_PORT=50051 \
		$(IMAGE_NAME):$(MODEL)
else
	docker run --rm -it \
		-p $(PORT):50051 \
		-v $(CURDIR)/models:/app/models \
		-e STAND_MODEL=$(MODEL) \
		-e STAND_DEVICE=$(DEVICE) \
		-e STAND_PORT=50051 \
		$(IMAGE_NAME):$(MODEL)
endif

# ── test ─────────────────────────────────────────────────────────────
# Runs the full integration test suite.
# Requires: make build (image must exist).
.PHONY: test
test:
	@echo "══════════════════════════════════════════════"
	@echo "  Integration tests"
	@echo "  Model:  $(MODEL)"
	@echo "  Device: $(DEVICE)"
	@echo "  Image:  $(IMAGE_NAME):$(MODEL)"
	@echo "══════════════════════════════════════════════"
	@mkdir -p test_stand/logs
	MODEL=$(MODEL) DEVICE=$(DEVICE) TEST_IMAGE=$(IMAGE_NAME):$(MODEL) \
		docker compose -f $(COMPOSE_FILE) up \
		--abort-on-container-exit --exit-code-from test-runner
	@echo ""
	@echo "Test logs saved to ./test_stand/logs/"

# ── list-models ──────────────────────────────────────────────────────
# List all discovered models from models/ directory.
.PHONY: list-models
list-models:
	@docker run --rm \
		-v $(CURDIR)/models:/app/models \
		--entrypoint "" \
		-e PYTHONPATH=/app \
		$(IMAGE_NAME):latest \
		python3 -m server.model_manager.deps_resolver \
			--models-dir /app/models --list

# ── validate ─────────────────────────────────────────────────────────
# Validate all model configs.
.PHONY: validate
validate:
	@docker run --rm \
		-v $(CURDIR)/models:/app/models \
		--entrypoint "" \
		-e PYTHONPATH=/app \
		$(IMAGE_NAME):latest \
		python3 -m server.model_manager.deps_resolver \
			--models-dir /app/models --validate

# ── model-info ───────────────────────────────────────────────────────
# Show full info for a specific model.
.PHONY: model-info
model-info:
	@docker run --rm \
		-v $(CURDIR)/models:/app/models \
		--entrypoint "" \
		-e PYTHONPATH=/app \
		$(IMAGE_NAME):latest \
		python3 -m server.model_manager.deps_resolver \
			--models-dir /app/models --model $(MODEL) --info
# ── dev ──────────────────────────────────────────────────────────────
# Hot-reload development mode.
# Mounts server/, models/, test_stand/ as volumes so code changes
# are reflected immediately — just restart the container, no rebuild.
# Only rebuild when requirements.txt or Dockerfile change.
.PHONY: dev
dev:
	@echo "══════════════════════════════════════════════"
	@echo "  DEV MODE (volume mounts)"
	@echo "  Model:  $(MODEL)"
	@echo "  Device: $(DEVICE)"
	@echo "  Port:   $(PORT)"
	@echo "  Image:  $(IMAGE_NAME):$(MODEL)"
	@echo "══════════════════════════════════════════════"
ifeq ($(DEVICE),cuda)
	docker run --rm -it \
		--gpus all \
		-p $(PORT):50051 \
		-v $(CURDIR)/server:/app/server \
		-v $(CURDIR)/models:/app/models \
		-v $(CURDIR)/test_stand:/app/test_stand \
		-e STAND_MODEL=$(MODEL) \
		-e STAND_DEVICE=$(DEVICE) \
		-e STAND_PORT=50051 \
		$(IMAGE_NAME):$(MODEL)
else
	docker run --rm -it \
		-p $(PORT):50051 \
		-v $(CURDIR)/server:/app/server \
		-v $(CURDIR)/models:/app/models \
		-v $(CURDIR)/test_stand:/app/test_stand \
		-e STAND_MODEL=$(MODEL) \
		-e STAND_DEVICE=$(DEVICE) \
		-e STAND_PORT=50051 \
		$(IMAGE_NAME):$(MODEL)
endif

# ── clean ────────────────────────────────────────────────────────────
.PHONY: clean
clean:
	docker compose -f $(COMPOSE_FILE) down --rmi local --volumes 2>/dev/null || true
	docker rmi $(IMAGE_NAME):latest 2>/dev/null || true
	@echo "Cleaned."

# ── new-model ───────────────────────────────────────────────────────
# Scaffold a new model: creates model.yaml + adapter .py.
.PHONY: new-model
new-model:
ifeq ($(origin MODEL), command line)
	PYTHONPATH=. python3 -m server.model_manager.scaffold \
		--name $(MODEL) --adapter $(ADAPTER)
else
	PYTHONPATH=. python3 -m server.model_manager.scaffold
endif
# ── wizard ──────────────────────────────────────────────────────────
# Interactive wizard for creating a new model (requires rich).
.PHONY: wizard
wizard:
	PYTHONPATH=. python3 -m server.model_manager.scaffold

# ── transcribe ──────────────────────────────────────────────────────
# Quick CLI test — runs adapter directly, no gRPC server needed.
# Uses per-model image if available, else base image.
FILE ?=
.PHONY: transcribe
transcribe:
	$(eval IMG := $(shell docker image inspect $(IMAGE_NAME):$(MODEL) > /dev/null 2>&1 && echo $(IMAGE_NAME):$(MODEL) || echo $(IMAGE_NAME):latest))
	@echo "─ Transcribe test ($(IMG)) ────────────────────"
ifeq ($(FILE),)
	docker run --rm \
		-v $(CURDIR)/models:/app/models \
		--entrypoint "" \
		$(IMG) \
		python3 -m server.model_manager.transcribe \
			--model $(MODEL) --device $(DEVICE) --silence 5
else
	docker run --rm \
		-v $(CURDIR)/models:/app/models \
		-v $(abspath $(FILE)):/tmp/audio_input \
		--entrypoint "" \
		$(IMG) \
		python3 -m server.model_manager.transcribe \
			--model $(MODEL) --device $(DEVICE) --file /tmp/audio_input
endif

# ── help ───────────────────────────────────────────────────────────
.PHONY: help
help:
	@echo "Usage:"
	@echo "  make new-model MODEL=whisper ADAPTER=whisper  Scaffold new model"
	@echo "  make wizard                          Interactive scaffold wizard"
	@echo "  make build                           Build base image"
	@echo "  make build-model MODEL=...           Build per-model image"
	@echo "  make build-all                       Build base + all model images"
	@echo "  make check                           Validate + list + unit tests"
	@echo "  make transcribe MODEL=mock           Quick CLI test (no gRPC)"
	@echo "  make transcribe MODEL=... FILE=a.wav Test with audio file"
	@echo "  make run   MODEL=mock DEVICE=cpu     Start gRPC server"
	@echo "  make dev   MODEL=mock DEVICE=cpu     Dev mode (volume mounts)"
	@echo "  make test  MODEL=mock                Integration tests"
	@echo "  make list-models                     List all discovered models"
	@echo "  make validate                        Validate all model configs"
	@echo "  make model-info MODEL=mock           Show model details"
	@echo "  make clean                           Remove containers/images"
