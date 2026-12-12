# Утилиты

## `debugtok`

Проверяет encode промпта и logits после prefill: top-5 токенов и greedy-следующий.

```bash
go run ./cmd/tools debugtok ./models/Qwen3-4B-Q8_0.gguf "Привет"
```

## `vocab`

Показывает конфиг Qwen3 (`head_dim`, число heads) и id special tokens в словаре.

```bash
go run ./cmd/tools vocab ./models/Qwen3-4B-Q8_0.gguf
```

## `profile`

Разбивка wall-time по ops (matmul / attn / layer_gpu / sync / ...) для **prefill vs decode**, плюс опциональный `pprof`. Когда tok/s хуже llama.cpp - смотреть *куда* уходит время. Сейчас для **qwen3** (residency не отключается).

```bash
go build -o build/tools ./cmd/tools
./build/tools profile -m models/Qwen3-4B-Q8_0.gguf -p "Привет, как дела?" -n 64
./build/tools profile -m models/Qwen3-4B-Q8_0.gguf -p "Привет" -n 64 -ngl 999 --layers --json
./build/tools profile -m models/Qwen3-4B-Q8_0.gguf -p "Привет" -n 32 --cpuprofile=cpu.pprof
go tool pprof -http=:8080 cpu.pprof
```

| Флаг                            | Описание             |
|---------------------------------|----------------------|
| `--layers`                      | топ слоёв по wall ms |
| `--cpuprofile` / `--memprofile` | файлы Go pprof       |
| `--json`                        | отчёт + hints        |
| `-ngl` / `-b` / `--chat`        | как у `bench`        |

**Как читать:** 100% CPU по всем ядрам - норма: `ParallelForRows` забивает `GOMAXPROCS` на Q8_0 GEMV. Если `matmul` (CPU) или `layer_gpu` (GPU) ≥70%, отрыв от llama.cpp - в ядрах (SIMD/GEMM), не в glue. Сверять с `llama-bench` на том же GGUF / `-ngl` / `-b` / длине промпта.

## `bench`

Замер скорости inference: TTFT, prefill/decode tok/s. Режим `--compare` - CPU vs GPU.

```bash
# сборка GPU / ОС: platforms.md
CGO_ENABLED=1 go build -tags cuda -o build/tools ./cmd/tools

./build/tools bench -m ./models/Qwen3-4B-Q8_0.gguf -p "Привет" -n 128 --chat
./build/tools bench -m model.gguf -p "Привет" -n 64 -ngl 28 --runs 3 --json
./build/tools bench -m ./models/Qwen3-4B-Q8_0.gguf --chat -p "Привет" -n 32 --compare -c 2048 --runs 2 --warmup 1
./build/tools bench -m models/Qwen3-4B-Q8_0.gguf -p "Привет" -n 64 --profile
./build/tools bench -m models/Qwen3-4B-Q8_0.gguf -p "Привет" -n 64 --cpuprofile=cpu.pprof
```

| Флаг                              | По умолчанию | Описание                                                                    |
|-----------------------------------|--------------|-----------------------------------------------------------------------------|
| `-m`                              | -            | путь к `.gguf`                                                              |
| `-p`                              | `Привет`     | промпт                                                                      |
| `-n`                              | `128`        | число decode-токенов                                                        |
| `-ngl` / `-dev` / `-tensor-split` | -            | GPU - см. [platforms.md](platforms.md); при `--compare` `-ngl 0` = все слои |
| `-b` / `--n-batch`                | `32`         | chunk prefill (dense=GEMM; MoE/MLA=serial tok; см. [cli.md](cli.md))        |
| `-c`                              | `0`          | макс. длина GPU KV (`0` = авто, до 4096)                                    |
| `--chat`                          | `false`      | chat template                                                               |
| `--runs`                          | `1`          | прогонов для усреднения                                                     |
| `--warmup`                        | `1`          | прогревочных прогонов                                                       |
| `--json`                          | `false`      | вывод в JSON                                                                |
| `--compare`                       | `false`      | CPU (`ngl=0`) vs GPU (`-ngl`)                                               |
| `--profile`                       | `false`      | разбивка ops после bench (qwen3; не с `--compare`)                          |
| `--cpuprofile`                    | -            | pprof CPU на измеряемых прогонах                                            |

`--compare` печатает prefill/decode tok/s. Устройство / VRAM: [platforms.md](platforms.md).

### vs `llama-bench`

Тот же GGUF, те же `-ngl` / длина промпта / decode `-n` и тот же prefill batch (`-b` здесь и `-b` / `-n_batch` в llama.cpp).

| GoGGUF `tools bench` | llama.cpp `llama-bench`                        |
|----------------------|------------------------------------------------|
| prefill tok/s        | `pp` (prompt processing)                       |
| decode tok/s         | `tg` (token generation)                        |
| TTFT                 | задержка первого токена (не всегда печатается) |

Для measurable prefill нужен **длинный** `-p` (≥512 токенов); один токен делает `prefill_tps` похожим на decode:

```bash
PROMPT=$(python3 -c 'print("Привет мир "*200)')
CGO_ENABLED=1 go build -tags cuda -o build/tools ./cmd/tools/
./build/tools bench -m models/Qwen3-1.7B-Q8_0.gguf -p "$PROMPT" -n 128 -b 32 -ngl 999 --runs 3 --json
./llama-bench -m models/Qwen3-1.7B-Q8_0.gguf -p 512 -n 128 -ngl 999 -b 32
```

**DoD**: prefill ≥~0.5* `pp`, decode ≥~0.7* `tg` при `-b`≥32 на dense fused (эталон Qwen3-1.7B-Q8_0).

**DoD engineering (закрыт 2026-11-12):** dense decode residency; fused batch FFN + MatMulMat `skip_vec`; greedy `logits_argmax`; MoE/MLA/SWA `-b>1`; GPU KV reclaim; lazy host KV; multi-GPU P2P overlap; Q8_1 fused. Статус GPU: [platforms.md](platforms.md).

**Baseline (A1, RTX 5060 Ti sm_120, 2026-10-28):** `prompt_tokens≈601`, `prefill_tps≈43`, `decode_tps≈15.4`. **Paired ratio re-verify** с локальным `llama-bench`, когда есть `/dev/nvidia*`.

### Протокол bench на Metal (macOS)

Пока не прогонялся: чисел здесь нет. Запускать на том Mac, который измеряем (Apple Silicon или Intel + Metal GPU); для всех строк один GGUF / промпт / `-n` / `-b`:

```bash
# GoGGUF (Metal-сборка: cgo + Xcode command line tools)
PROMPT=$(python3 -c 'print("Привет мир "*200)')   # ~600 токенов
go test -tags metal ./pkg/device/metal/             # сначала parity (GPU-тесты skip без Metal)
go build -tags metal -o build/tools ./cmd/tools/
./build/tools bench -m models/Qwen3-1.7B-Q8_0.gguf -p "$PROMPT" -n 128 -b 1  -ngl 999 --runs 3 --json   # baseline без GEMM
./build/tools bench -m models/Qwen3-1.7B-Q8_0.gguf -p "$PROMPT" -n 128 -b 32 -ngl 999 --runs 3 --json   # B3 GEMM prefill
./build/tools bench -m models/Qwen3-1.7B-Q8_0.gguf -p "$PROMPT" -n 128 -b 32 -ngl 0   --runs 3 --json   # эталон CPU

# llama.cpp (Metal-сборка) на той же машине / GGUF / -ngl / -b
./llama-bench -m models/Qwen3-1.7B-Q8_0.gguf -p 512 -n 128 -ngl 999 -b 32
```

Фиксировать для каждого прогона: машина и чип, версия macOS, коммит GoGGUF, `prefill_tps`, `decode_tps`, `prompt_tokens`; затем считать `prefill_tps / pp` и `decode_tps / tg` относительно `llama-bench`. Дополнительно сверять greedy-токены с `-ngl 0` (`tools greedy`), чтобы быстрый прогон не был неверным. GEMM-kernel (`matmul_mat_q8_0`, thread-per-output) есть только у Q8_0; остальные quant по-прежнему крутят matvec - бенчить их отдельно и не сравнивать со строкой Q8_0. Измеренные числа вписать в этот раздел, когда будут.

## `greedy`

Greedy decode N токенов в JSON (token IDs) для сверки с golden.

```bash
go run ./cmd/tools greedy -m models/Qwen3-4B-Q8_0.gguf --chat "Привет" -n 50
```

## `debuglayers`

Послойный RMS после embed/каждого слоя + итоговые top logits.

```bash
go run ./cmd/tools debuglayers -m ./models/Qwen3-4B-Q8_0.gguf -p "Привет"
```

## `layerlogits`

Greedy next и top-k logits по слоям (генератор JSON fixture).

```bash
go run ./cmd/tools layerlogits -m models/Qwen3-4B-Q8_0.gguf --chat -p "Привет" -top 5
```

## `dumplogits`

Полный vocab logits после prefill -> `prefix.bin` + `prefix.json`.

```bash
go run ./cmd/tools dumplogits -m models/Qwen3-4B-Q8_0.gguf -p Привет -o test/fixtures/qwen3_raw_hello_logits
```

## `comparelogits`

Сверка двух dump или CPU vs GPU (полный vocab).

```bash
go run ./cmd/tools comparelogits -a test/fixtures/qwen3_raw_hello_logits -b test/fixtures/qwen3_raw_hello_logits

CGO_ENABLED=1 go run -tags cuda ./cmd/tools comparelogits -m models/Qwen3-4B-Q8_0.gguf -p Привет -tol 0.01 -align
```

## `dumplayers`

Embed + hidden после каждого слоя -> `prefix.bin` + `prefix.json`.

```bash
go run ./cmd/tools dumplayers -m models/Qwen3-4B-Q8_0.gguf -p Привет -o test/fixtures/qwen3_raw_hello_layers

go run ./cmd/tools dumplayers -m models/Qwen3-4B-Q8_0.gguf --chat -p Привет -o test/fixtures/qwen3_chat_hello_layers
```

## `comparelayers`

Сверка двух dump или CPU vs GPU (hidden по слоям).

```bash
go run ./cmd/tools comparelayers -a test/fixtures/qwen3_raw_hello_layers -b test/fixtures/qwen3_raw_hello_layers

CGO_ENABLED=1 go run -tags cuda ./cmd/tools comparelayers -m models/Qwen3-4B-Q8_0.gguf -p Привет -tol 0.01
```

## Qwen4 (`qwen4exp`)

```bash
gogguf run -m Qwen4-...Q4_K_M.gguf -p "Привет" -n 32 -b 32
gogguf run -m micro-qwen4exp-realqsa-Q4_K_M.gguf -ngl 999   # partial GPU matmul/MoE; GDN/QSA/PLE на host
gogguf run -m model.gguf -mtp                              # draft logits из nextn head
gogguf run -m model.gguf -mmproj mmproj-....gguf             # CLIP ViT
```

Golden / micro (Lynxpda/micro-qwen4exp, случайные веса - load+детерминизм, не качество):

```bash
GOGGUF_QWEN4_GGUF=models/micro-qwen4exp-realqsa-Q4_K_M.gguf go test ./pkg/model/qwen4 -count=1
# paired vs llama.cpp на реальных весах:
./build/tools greedy -m "$GOGGUF_QWEN4_GGUF" -p "Привет" -n 8
llama-cli -m "$GOGGUF_QWEN4_GGUF" -n 8 --temp 0 -p "Привет"
```

CUDA integration: `go test -tags cuda ./pkg/model/qwen4 -run CUDA` (skip без GPU). Metal fused GDN/QSA - follow-up волны B.
