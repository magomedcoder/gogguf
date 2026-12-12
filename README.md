# GoGGUF

**GoGGUF** is a lightweight way to run GGUF models in Go.

> **GPU is under active development.**

Use it as a **library** (inference from Go code) or as an **HTTP server** (`gogguf serve` or the `server` package).

**No external Go dependencies** - standard library only.

**GPU / OS:** see [docs/platforms.md](docs/platforms.md).

## Models

Qwen3 / Qwen3-MoE, Qwen4 (`qwen4exp` + mmproj), Llama, Gemma / Gemma2, DeepSeek / DeepSeek2 - [docs/models.md](docs/models.md).

## Quick start

Example model for running the CLI: `Qwen3-4B-Q8_0.gguf`

```bash
# download model
mkdir -p models
curl -L -o models/Qwen3-4B-Q8_0.gguf https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q8_0.gguf

# build CLI
go build -o build/gogguf ./cmd/gogguf

# run chat in the terminal
./build/gogguf run -m ./models/Qwen3-4B-Q8_0.gguf --chat -p "Hello" -n 64

# or start the HTTP API (OpenAI-compatible)
./build/gogguf serve -m ./models/Qwen3-4B-Q8_0.gguf --host 127.0.0.1:8000
```

macOS uses the same commands (`darwin/arm64` or `amd64`). Windows (PowerShell):

```powershell
go build -o build/gogguf.exe ./cmd/gogguf
.\build\gogguf.exe run -m .\models\Qwen3-4B-Q8_0.gguf --chat -p "Hello" -n 64
.\build\gogguf.exe serve -m .\models\Qwen3-4B-Q8_0.gguf --host 127.0.0.1:8000
```

GPU flags (`-ngl`, Windows `nvcuda.dll`, macOS Metal): [docs/platforms.md](docs/platforms.md).

Optional simple chat UI ([web-ui](web-ui/)): keep `serve` running, then in another terminal:

```bash
cd web-ui
yarn install # or npm install
yarn dev # http://localhost:5173 - proxies /api to :8000
```

API details: [docs/api.md](docs/api.md). UI details: [docs/web-ui.md](docs/web-ui.md).

## Documentation

- [Platforms and GPUs (where to run)](docs/platforms.md)
- [Build: CPU / Docker](docs/build.md)
- [CLI: `info`, `inspect`, `run`, `serve`](docs/cli.md)
- [HTTP server API](docs/api.md)
- [Simple web UI](docs/web-ui.md)
- [Inference from Go](docs/library.md)
- [`debugtok`, `vocab`, `bench`, `profile`](docs/tools.md)
- [GGUF format spec](docs/GGUF-FORMAT.md)
- [Supported and planned models](docs/models.md)
- [Testing](docs/testing.md)

## Contributing

Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md)

---

[Русская версия](README-ru.md)
