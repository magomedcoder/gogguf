# Тестирование

Integration и golden-тесты используют модель меньше, чем в примерах, чтобы CI и локальный прогон меньше нагружали RAM/CPU.

## Тестовая модель

Основная golden-модель: **`Qwen3-1.7B-Q8_0.gguf`**

```bash
mkdir -p models

curl -L -o models/Qwen3-1.7B-Q8_0.gguf https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q8_0.gguf
```

Модели кладите в `models/` с фиксированными именами (без тестовых env):

- `models/Qwen3-1.7B-Q8_0.gguf`
- `models/Llama-3.2-1B-Instruct-Q8_0.gguf` (опционально)
- `models/Mistral-7B-Instruct-v0.2-Q4_K_M.gguf` (опционально)

Фикстуры: `test/fixtures/`.

## Запуск тестов

```bash
# Юнит-тесты (GGUF не нужен)
go test ./...

# Integration / golden (нужен файл 1.7B в models/)
go test -tags=integration ./test/integration/...
```

CI (`.github/workflows/ci.yml`):

| Job                   | Что гоняет                                                                | Модели / заметки                                                                        |
|-----------------------|---------------------------------------------------------------------------|-----------------------------------------------------------------------------------------|
| `test`                | `go vet` + `go test ./...` + сборка CLI + smoke usage `gogguf`            | без GGUF; matrix: Linux / Windows / macOS                                               |
| `cross-build`         | CPU cross-compile `gogguf` + `tools`                                      | linux/darwin/windows \* amd64/arm64                                                     |
| `integration-qwen`    | `./pkg/model/qwen3/` + `-tags=integration` (skip Mistral/Llama)           | Qwen3-1.7B (actions/cache + проверка magic GGUF)                                        |
| `integration-llama`   | `-tags=integration -run TestLlama32`                                      | Llama-3.2-1B (кэш)                                                                      |
| `integration-mistral` | `-tags=integration -run TestMistral`                                      | Mistral-7B (~4.4GB); **не на PR** - только `main` push + `workflow_dispatch`            |
| `cuda`                | `-tags=cuda` пакеты device/model + CPU<->GPU integration                  | тот же ключ кэша Qwen; GPU-тесты **skip** без NVIDIA                                    |
| `metal-static`        | `-tags metal ./pkg/device/metal/...` (fakeGPU + MSL/driver static)        | Linux; без Apple GPU                                                                    |
| `metal-macos`         | cgo `go build -tags metal` + `go test -tags metal ./pkg/device/metal/...` | macOS; on-device parity **skip** без Metal; без HF `-ngl`                               |

CUDA локально (Linux + NVIDIA) - см. [platforms.md](platforms.md):

```bash
CGO_ENABLED=1 go test -tags=cuda ./pkg/device/cuda/...
CGO_ENABLED=1 go test -tags='cuda,integration' ./test/integration/
```

Metal локально - см. [platforms.md](platforms.md):

```bash
# Linux / любая ОС: static + fakeGPU (без Metal)
go test -tags metal ./pkg/device/metal/...

# macOS (cgo + Xcode command line tools; live runtime нужен CGO_ENABLED=1)
CGO_ENABLED=1 go build -tags metal -o build/gogguf ./cmd/gogguf
CGO_ENABLED=1 go test -tags metal ./pkg/device/metal/...
```

## Фикстуры других архитектур

Часть тестов ищет опциональные модели и делает skip, если файла нет:

```bash
# Llama 3.2 1B Instruct
curl -L -o models/Llama-3.2-1B-Instruct-Q8_0.gguf https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q8_0.gguf

# Mistral 7B Instruct v0.2
curl -fL -o models/Mistral-7B-Instruct-v0.2-Q4_K_M.gguf \
  https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.2-GGUF/resolve/main/mistral-7b-instruct-v0.2.Q4_K_M.gguf
test "$(head -c 4 models/Mistral-7B-Instruct-v0.2-Q4_K_M.gguf)" = "GGUF"
```

## OpenAI SDK smoke

Unit (без GGUF): `go test ./pkg/server/ -run OpenAIError` - mux 404/405, auth 401, validation 400 -> `{"error":{"message","type"}}` (см. [api.md](api.md) Errors).

Живая проверка на запущенном сервере (пакет `openai`; не в CI):

```bash
./build/gogguf serve -m models/Qwen3-1.7B-Q8_0.gguf --host 127.0.0.1:8000

python - <<'PY'
from openai import OpenAI
c = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
print([m.id for m in c.models.list().data])
r = c.chat.completions.create(
    model=c.models.list().data[0].id,
    messages=[{"role": "user", "content": "Скажи привет одним словом."}],
    max_tokens=16,
)
print(r.choices[0].message.content)
try:
    c.chat.completions.create(model="missing", messages=[{"role": "user", "content": "x"}])
except Exception as e:
    print(type(e).__name__, e)
PY
```

## Native tools (chat)

Unit (без GGUF): `go test ./pkg/chat/ ./pkg/server/` - валидация, `tool_choice=none`, fail-loud Jinja при tools, Qwen-style golden в `pkg/chat/testdata/`, HTTP 400 на плохие `tools`/`tool_choice`, форма `delta.tool_calls` в stream.

Ручной curl к запущенному серверу (полный body - в [api.md](api.md)):

```bash
curl -s 127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Погода в Москве?"}],"max_tokens":128,"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"location":{"type":"string"}}}}}],"tool_choice":"auto","parallel_tool_calls":false}'

curl -N 127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Погода в Москве?"}],"max_tokens":128,"stream":true,"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}}],"tool_choice":"auto"}'
```

Опционально сверка с llama.cpp (тот же GGUF, те же messages/tools): `llama-cli` / `llama-server` с `--jinja` - оба должны отдать parseable `get_weather` (`tool_calls` / `<tool_call>`; байты промпта могут отличаться). Prompt-only golden без бинарника: `TestFormatMessagesQwenToolUseGolden`.

## Перегенерация Qwen3-фикстур

```bash
go run ./cmd/tools dumplogits -m models/Qwen3-1.7B-Q8_0.gguf -p Hello -o test/fixtures/qwen3_raw_hello_logits
go run ./cmd/tools dumplogits -m models/Qwen3-1.7B-Q8_0.gguf --chat -p Hello -o test/fixtures/qwen3_chat_hello_logits

go run ./cmd/tools dumplayers -m models/Qwen3-1.7B-Q8_0.gguf -p Hello -o test/fixtures/qwen3_raw_hello_layers
go run ./cmd/tools dumplayers -m models/Qwen3-1.7B-Q8_0.gguf --chat -p Hello -o test/fixtures/qwen3_chat_hello_layers

go run ./cmd/tools layerlogits -m models/Qwen3-1.7B-Q8_0.gguf -p Hello -top 5
go run ./cmd/tools layerlogits -m models/Qwen3-1.7B-Q8_0.gguf --chat -p Hello -top 5

go run ./cmd/tools greedy -m models/Qwen3-1.7B-Q8_0.gguf --chat "Count from 1 to 20, one number per line." -n 50
```

Дальше обновите JSON в `test/fixtures/`:

- `qwen3_golden.json` - из dumplogits (`top`/`greedy`) + greedy (`tokens`); оставьте `encode_hello: [9707]`
- `qwen3_layers.json` - из dumplayers (`embed_rms` / `layer_rms` / `greedy`)
- `qwen3_layer_logits.json` - оба `cases` из двух запусков `layerlogits` (`"model": "Qwen3-1.7B-Q8_0"`)

```bash
go test -tags=integration -count=1 -run 'TestGoldenFixture|TestLayersFixture|TestLayerLogits' ./test/integration/
```
