# Test Stand — STT Model Testing Toolkit

Инструмент разработчика для тестирования STT-моделей. Использует `server/model_manager` из основного кода, но имеет **строго изолированное окружение** (свой `requirements.txt`, свой Docker-образ).

## Структура

```
Research/                           # Корень проекта
├── Makefile                        # build / run / test команды (главная точка входа)
├── models/                         # Конфиги и веса моделей
├── server/                         # Серверный код + model_manager
└── test_stand/
    ├── Dockerfile                  # Сборка контейнера
    ├── docker-compose.test.yml     # Интеграционные тесты (сервер + клиент)
    ├── entrypoint.sh               # Установка зависимостей модели при старте
    ├── requirements.txt            # Базовые зависимости стенда (без моделей!)
    ├── stand/
    │   ├── __init__.py
    │   ├── server.py               # gRPC сервер (обёртка над ModelRepository)
    │   ├── plugin_sim.py           # Имитация плагина (gRPC клиент)
    │   └── runner.py               # CLI bench runner (локальное тестирование)
    ├── tests/
    │   ├── __init__.py
    │   ├── test_models.py          # Unit-тесты (mock адаптер, registry, repo)
    │   └── test_integration.py     # Интеграционные тесты (через gRPC)
    └── logs/                       # Логи интеграционных тестов
```

## Быстрый старт

Все команды запускаются **из корня проекта**:

```bash
# 1. Собрать и проверить базовую работу (unit-тесты на mock)
make build

# 2. Запустить сервер с конкретной моделью
make run MODEL=mock DEVICE=cpu

# 3. Интеграционные тесты (server + plugin simulator)
make test MODEL=mock
```

## Makefile команды

| Команда | Описание |
|---------|----------|
| `make build` | Сборка Docker-образа + юнит-тесты на mock-адаптере |
| `make run MODEL=<id> DEVICE=<cpu\|cuda>` | Запуск gRPC сервера с моделью |
| `make test MODEL=<id>` | Интеграционные тесты через docker-compose |
| `make clean` | Удаление контейнеров и образов |

### Примеры

```bash
# Тест с мок-моделью (без GPU)
make run MODEL=mock

# Запуск NeMo на GPU
make run MODEL=nemo-fastconformer DEVICE=cuda

# Интеграционные тесты с GigaAM
make test MODEL=gigaam-rnnt DEVICE=cuda
```

---

## Управление зависимостями моделей

### Проблема

Каждая модель тянет за собой свой набор тяжёлых зависимостей:
- **NeMo FastConformer** → `nemo_toolkit[asr]`, `torch`, CUDA
- **GigaAM** → `gigaam` (из git), `torch`, `soundfile`
- **Mock** → только `numpy`

Смешивать их в одном `requirements.txt` нельзя: конфликты версий, раздувание образа, долгая сборка.

### Решение: Динамическая установка через ModelRepository

Зависимости описаны прямо в `model.yaml` рядом с определением модели. `ModelRepository` умеет их парсить и выдавать. При старте контейнера `entrypoint.sh` запрашивает у репозитория список зависимостей для конкретной модели и ставит только их.

#### Способ 1: Inline packages (прямо в конфиге)

```yaml
models:
  mock:
    id: "mock"
    type: "mock"
    dependencies:
      packages:
        - "numpy>=1.24.0"
```

Плюсы: всё в одном месте, не надо заводить доп. файлы.  
Минусы: при большом количестве зависимостей конфиг раздувается.

#### Способ 2: requirements_file (ссылка на файл)

```yaml
models:
  gigaam-rnnt:
    id: "e2e_rnnt"
    type: "gigaam"
    dependencies:
      requirements_file: "adapters/gigaam_requirements.txt"
      weights:
        - "./weights/gigaam_rnnt.pt"
```

Файл `adapters/gigaam_requirements.txt` лежит рядом с адаптером:

```
gigaam @ git+https://github.com/salute-developers/GigaAM.git
torch>=2.1.0
soundfile>=0.12.0
```

Плюсы: зависимости версионируются вместе с адаптером, стандартный pip-формат.  
Минусы: нужно следить за синхронизацией (конфиг ↔ файл).

#### Способ 3: Комбинированный (рекомендуемый)

```yaml
dependencies:
  packages:           # Быстрые / лёгкие зависимости
    - "soundfile>=0.12.0"
  requirements_file: "adapters/gigaam_requirements.txt"  # Тяжёлые
  weights:            # Локальные файлы весов
    - "./weights/gigaam_rnnt.pt"
```

`ModelRepository.get_all_packages(name)` мержит оба списка (inline + файл), убирает дубли, и возвращает единый список для `pip install`.

### Файлы весов

Поле `weights` — это список путей к файлам весов (относительно `model_manager/`). Репозиторий резолвит их в абсолютные пути через `get_weights_paths(name)`. Это позволяет:
- Проверять наличие весов перед запуском
- Монтировать в Docker-контейнер только нужные файлы
- Не хранить веса в git (они в `.gitignore`)

### API для работы с зависимостями

```python
from server.model_manager import ModelRepository

repo = ModelRepository.from_model_dir("models")

# Все pip-пакеты (inline + requirements_file)
packages = repo.get_all_packages("gigaam-rnnt")
# → ["gigaam @ git+https://...", "torch>=2.1.0", "soundfile>=0.12.0"]

# Пути к весам (абсолютные)
weights = repo.get_weights_paths("gigaam-rnnt")
# → [PosixPath("/app/server/model_manager/weights/gigaam_rnnt.pt")]

# Сырой объект зависимостей
deps = repo.get_dependencies("gigaam-rnnt")
# → ModelDependencies(packages=[...], weights=[...], requirements_file="...")
```

---

## Plugin Simulator

Имитация OBS-плагина: gRPC клиент, который отправляет `StreamingConfig` + поток аудио-чанков через `StreamingRecognize` и логирует все ответы.

```bash
# Прямой запуск (если сервер уже работает)
python -m test_stand.stand.plugin_sim \
    --host localhost --port 50051 \
    --model mock \
    --audio test.wav \
    --chunk-ms 100

# Без аудио (тишина)
python -m test_stand.stand.plugin_sim --model mock
```

---

## Доступные модели

| Ключ | ID | Тип | Язык | Стриминг |
|------|----|-----|------|----------|
| `mock` | mock | mock | any | ✓ |
| `nemo-fastconformer` | stt_en_fast... | nemo_fastconformer | en | ✓ |
| `gigaam-rnnt` | e2e_rnnt | gigaam | ru | ✗ (pseudo) |
| `gigaam-ctc` | ctc | gigaam | ru | ✗ |
