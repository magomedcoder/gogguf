# Testing

Integration and golden tests use a smaller model than the examples, so CI and local runs stay lighter on RAM/CPU.

## Test model

Primary golden model: **`Qwen3-1.7B-Q8_0.gguf`**

```bash
mkdir -p models

curl -L -o models/Qwen3-1.7B-Q8_0.gguf https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q8_0.gguf
```

Place models under `models/` with fixed names (no test env overrides):

- `models/Qwen3-1.7B-Q8_0.gguf`
- `models/Llama-3.2-1B-Instruct-Q8_0.gguf` (optional)
- `models/Mistral-7B-Instruct-v0.2-Q4_K_M.gguf` (optional)

Fixtures: `test/fixtures/`.

## Run tests

```bash
# Unit tests (no GGUF required)
go test ./...

# Integration / golden (needs the 1.7B file under models/)
go test -tags=integration ./test/integration/...
```

CI (`.github/workflows/ci.yml`):

| Job                   | What runs                                                                 | Models / notes                                                                 |
|-----------------------|---------------------------------------------------------------------------|--------------------------------------------------------------------------------|
| `test`                | `go vet` + `go test ./...` + CLI build + `gogguf` usage smoke             | no GGUF; matrix: Linux / Windows / macOS                                       |
| `cross-build`         | CPU cross-compile `gogguf` + `tools`                                      | linux/darwin/windows * amd64/arm64                                             |
| `integration-qwen`    | `./pkg/model/qwen3/` + `-tags=integration` (skip Mistral/Llama)           | Qwen3-1.7B (actions/cache + GGUF magic check)                                  |
| `integration-llama`   | `-tags=integration -run TestLlama32`                                      | Llama-3.2-1B (cached)                                                          |
| `integration-mistral` | `-tags=integration -run TestMistral`                                      | Mistral-7B (~4.4GB); **not on PRs** - `main` push + `workflow_dispatch` only   |
| `cuda`                | `-tags=cuda` device/model packages + CPU<->GPU integration                | same Qwen cache key; **skips** GPU tests without NVIDIA                        |
| `metal-static`        | `-tags metal ./pkg/device/metal/...` (fakeGPU + MSL/driver static)        | Linux; no Apple GPU                                                            |
| `metal-macos`         | cgo `go build -tags metal` + `go test -tags metal ./pkg/device/metal/...` | macOS; on-device parity **skips** without Metal; no HF `-ngl`                  |

Release (`.github/workflows/release.yml`): on `v*` tags, cross-builds CPU `gogguf`/`tools` for linux/darwin/windows * amd64/arm64 and attaches them to a GitHub Release.

CUDA locally (Linux + NVIDIA) - see [platforms.md](platforms.md):

```bash
CGO_ENABLED=1 go test -tags=cuda ./pkg/device/cuda/...
CGO_ENABLED=1 go test -tags='cuda,integration' ./test/integration/
```

Metal locally - see [platforms.md](platforms.md):

```bash
# Linux / any OS: static + fakeGPU (no Metal device)
go test -tags metal ./pkg/device/metal/...

# macOS (cgo + Xcode command line tools; live runtime needs CGO_ENABLED=1)
CGO_ENABLED=1 go build -tags metal -o build/gogguf ./cmd/gogguf
CGO_ENABLED=1 go test -tags metal ./pkg/device/metal/...
```

## Other architecture fixtures

Locally (same URLs as CI):

```bash
# Llama 3.2 1B Instruct
curl -L -o models/Llama-3.2-1B-Instruct-Q8_0.gguf https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q8_0.gguf

# Mistral 7B Instruct v0.2
curl -fL -o models/Mistral-7B-Instruct-v0.2-Q4_K_M.gguf \
  https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.2-GGUF/resolve/main/mistral-7b-instruct-v0.2.Q4_K_M.gguf
test "$(head -c 4 models/Mistral-7B-Instruct-v0.2-Q4_K_M.gguf)" = "GGUF"
```

## OpenAI SDK smoke

Unit (no GGUF): `go test ./pkg/server/ -run OpenAIError` - mux 404/405, auth 401, validation 400 all return `{"error":{"message","type"}}` (see [api.md](api.md) Errors).

Live check against a running server (Python `openai` package; not run in CI):

```bash
./build/gogguf serve -m models/Qwen3-1.7B-Q8_0.gguf --host 127.0.0.1:8000

python - <<'PY'
from openai import OpenAI
c = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
print([m.id for m in c.models.list().data])
r = c.chat.completions.create(
    model=c.models.list().data[0].id,
    messages=[{"role": "user", "content": "Say hi in one word."}],
    max_tokens=16,
)
print(r.choices[0].message.content)
# error shape:
try:
    c.chat.completions.create(model="missing", messages=[{"role": "user", "content": "x"}])
except Exception as e:
    print(type(e).__name__, e)
PY
```

## Native tools (chat)

Unit coverage (no GGUF): `go test ./pkg/chat/ ./pkg/server/` - validation, `tool_choice=none`, Jinja fail-loud with tools, Qwen-style `tool_use` golden in `pkg/chat/testdata/`, HTTP 400 for bad `tools`/`tool_choice`, stream `delta.tool_calls` JSON shape.

Manual curl against a running server (see [api.md](api.md) for the full body):

```bash
# serve a tool-capable Instruct GGUF, then:
curl -s 127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Weather in Moscow?"}],"max_tokens":128,"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"location":{"type":"string"}}}}}],"tool_choice":"auto","parallel_tool_calls":false}'

curl -N 127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Weather in Moscow?"}],"max_tokens":128,"stream":true,"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}}],"tool_choice":"auto"}'
```

Optional compare with llama.cpp (same GGUF, same messages/tools JSON): run `llama-cli` / `llama-server` with `--jinja` and check that both surfaces emit a `get_weather` tool call (exact prompt bytes may differ; compare parseable `tool_calls` / `<tool_call>`). Prompt-only golden without a live binary: `TestFormatMessagesQwenToolUseGolden`.

## Regenerating Qwen3 fixtures

```bash
go run ./cmd/tools dumplogits -m models/Qwen3-1.7B-Q8_0.gguf -p Hello -o test/fixtures/qwen3_raw_hello_logits
go run ./cmd/tools dumplogits -m models/Qwen3-1.7B-Q8_0.gguf --chat -p Hello -o test/fixtures/qwen3_chat_hello_logits

go run ./cmd/tools dumplayers -m models/Qwen3-1.7B-Q8_0.gguf -p Hello -o test/fixtures/qwen3_raw_hello_layers
go run ./cmd/tools dumplayers -m models/Qwen3-1.7B-Q8_0.gguf --chat -p Hello -o test/fixtures/qwen3_chat_hello_layers

go run ./cmd/tools layerlogits -m models/Qwen3-1.7B-Q8_0.gguf -p Hello -top 5
go run ./cmd/tools layerlogits -m models/Qwen3-1.7B-Q8_0.gguf --chat -p Hello -top 5

go run ./cmd/tools greedy -m models/Qwen3-1.7B-Q8_0.gguf --chat "Count from 1 to 20, one number per line." -n 50
```

Then update JSON under `test/fixtures/`:

- `qwen3_golden.json` - from dumplogits `top`/`greedy` + greedy `tokens` (keep `encode_hello: [9707]`)
- `qwen3_layers.json` - from dumplayers `embed_rms` / `layer_rms` / `greedy`
- `qwen3_layer_logits.json` - both `cases` from the two `layerlogits` runs (`"model": "Qwen3-1.7B-Q8_0"`)

```bash
go test -tags=integration -count=1 -run 'TestGoldenFixture|TestLayersFixture|TestLayerLogits' ./test/integration/
```
