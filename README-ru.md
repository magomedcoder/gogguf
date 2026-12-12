# GoGGUF

**GoGGUF** - лёгковесный способ запуска GGUF-моделей на Go.

> **GPU в активной разработке.**

Проект можно использовать как **библиотеку** (inference из Go-кода) и как **HTTP-сервер** (`gogguf serve` или пакет `server`).

**Внешних Go-зависимостей нет** - только стандартная библиотека.

**GPU / ОС:** см. [docs/ru/platforms.md](docs/ru/platforms.md).

## Модели

Qwen3 / Qwen3-MoE, Qwen4 (`qwen4exp` + mmproj), Llama, Gemma / Gemma2, DeepSeek / DeepSeek2 - [docs/ru/models.md](docs/ru/models.md).

## Быстрый старт

Пример модели для запуска CLI: `Qwen3-4B-Q8_0.gguf`

```bash
# скачать модель
mkdir -p models
curl -L -o models/Qwen3-4B-Q8_0.gguf https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q8_0.gguf

# собрать CLI
go build -o build/gogguf ./cmd/gogguf

# чат в терминале
./build/gogguf run -m ./models/Qwen3-4B-Q8_0.gguf --chat -p "Привет" -n 64

# или HTTP API (совместимый с OpenAI)
./build/gogguf serve -m ./models/Qwen3-4B-Q8_0.gguf --host 127.0.0.1:8000
```

На macOS те же команды (`darwin/arm64` или `amd64`). Windows (PowerShell):

```powershell
go build -o build/gogguf.exe ./cmd/gogguf
.\build\gogguf.exe run -m .\models\Qwen3-4B-Q8_0.gguf --chat -p "Привет" -n 64
.\build\gogguf.exe serve -m .\models\Qwen3-4B-Q8_0.gguf --host 127.0.0.1:8000
```

GPU (`-ngl`, Windows `nvcuda.dll`, macOS Metal): [docs/ru/platforms.md](docs/ru/platforms.md).

Опциональный простой чат-UI ([web-ui](web-ui/)): оставьте `serve` запущенным и в другом терминале:

```bash
cd web-ui
yarn install # или npm install
yarn dev # http://localhost:5173 - проксирует /api на :8000
```

Подробнее про API: [docs/ru/api.md](docs/ru/api.md). Про UI: [docs/ru/web-ui.md](docs/ru/web-ui.md).

## Документация

* [Платформы и видеокарты (где запускать)](docs/ru/platforms.md)
* [Сборка: CPU / Docker](docs/ru/build.md)
* [CLI: `info`, `inspect`, `run`, `serve`](docs/ru/cli.md)
* [HTTP API сервера](docs/ru/api.md)
* [Простой web UI](docs/ru/web-ui.md)
* [Inference из Go-кода](docs/ru/library.md)
* [`debugtok`, `vocab`, `bench`, `profile`](docs/ru/tools.md)
* [Формат GGUF](docs/ru/GGUF-FORMAT.md)
* [Поддерживаемые и планируемые модели](docs/ru/models.md)
* [Тестирование](docs/ru/testing.md)

## Участие в разработке

Мы рады любому вкладу! Подробности - в [CONTRIBUTING.md](CONTRIBUTING.md)

---

[English version](README.md)
