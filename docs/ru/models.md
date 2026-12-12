# Поддерживаемые модели

GoGGUF читает любой GGUF v2/v3 (`gogguf info`, `gogguf inspect`, mmap), но **полный inference** (forward +
генерация) есть только для архитектур по полю `general.architecture` в метаданных GGUF.

## Поддерживается сейчас (end-to-end inference)

| Архитектура        | `general.architecture` | Статус         | Примечания                                                                           |
|--------------------|------------------------|----------------|--------------------------------------------------------------------------------------|
| **Qwen3**          | `qwen3`                | поддерживается | Основной эталон; full residency; `-b` batch prefill                                  |
| **Qwen3-MoE**      | `qwen3moe`             | поддерживается | QK-norm + MoE; serial resid experts внутри `-b`; CUDA `ExpertFFNAccumulate`          |
| **Qwen4**          | `qwen4exp`             | поддерживается | GDN+QSA+HC+MoE+PLE text; `-ngl` partial GPU matmul/MoE; mmproj ViT; MTP через `-mtp` |
| **Llama**          | `llama`                | поддерживается | Forward + chat; golden Llama-3.2-1B; CUDA RoPE NORM                                  |
| **Gemma / Gemma2** | `gemma` / `gemma2`     | поддерживается | GeGLU residency; softcap/post-norm; SWA; RMSNorm `1+weight` (llama.cpp)              |
| **DeepSeek**       | `deepseek`             | поддерживается | Dense lead + MoE; shared experts; CUDA resid                                         |
| **DeepSeek2**      | `deepseek2`            | поддерживается | MLA + sigmoid/group MoE + YaRN factors; skip `nextn_predict_layers`; GPU MLA/MoE     |

Удалённые arch (`qwen2` / `qwen2moe`, `llava`, `bert` / `nomic-bert` / `jina-bert-v2`, `mistral`, `phi2` / `phi3`) -> `architecture "..." is no longer supported`. Mistral/Mixtral с меткой `llama` отклоняются по метаданным.

### Arch * GPU (CUDA `-tags cuda`, `-ngl`)

| Arch                 | Dense residency     | `n_batch`        | Примечания                                                                        |
|----------------------|---------------------|------------------|-----------------------------------------------------------------------------------|
| Qwen3 dense          | full                | да (default 32)  | fused QKV/AttnFFN/logits                                                          |
| Llama                | QKV/AttnFFN         | да               | единый `CanEnableResidency`                                                       |
| Gemma 1 / Gemma2     | full GeGLU          | да               | softcap+post-norm; SWA reclaim A4                                                 |
| MoE (Qwen3/DeepSeek) | ExpertFFNAccumulate | да (serial tok)  | PrefillBatchSize>1; experts не GEMM-batched                                       |
| DeepSeek2            | MLA + MoE resid     | да (serial tok)  | без per-layer syncHidden; legacy attn_kv_b                                        |
| Qwen4 (`qwen4exp`)   | partial matmul/MoE  | serial tok/chunk | GDN/QSA/HC/PLE на host; PLE mmap; `-ngl` MatMulGPU (fused GDN/QSA CUDA - planned) |



### Проверенные модели

| Модель                | Квантизация | Статус                                                         | Ссылки                                                                      |
|-----------------------|-------------|----------------------------------------------------------------|-----------------------------------------------------------------------------|
| Qwen3-1.7B            | Q8_0        | проверено (golden, layers, logits, CLI, serve, CUDA `-ngl`)    | [Hugging Face](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF)                 |
| Llama-3.2-1B-Instruct | Q8_0        | проверено (golden, layer logits, CLI; CUDA `-ngl` с RoPE NORM) | [Hugging Face](https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF) |

Другие размеры Qwen3 (0.6B, 4B, 8B, ...) с `general.architecture: qwen3` **должны работать**, если веса в поддерживаемой
квантизации (см. ниже). Golden-фикстуры в CI - **1.7B-Q8_0**; в примерах документации часто **4B**.

### Возможности Qwen3

- Prefill + autoregressive decode, KV-cache
- **`n_batch` (`-b`)**: multi-token prefill (default CLI **32**). Dense - chunk GEMM/attn; MoE/DeepSeek2 MLA - serial per-token resid в чанке (`PrefillBatchSize` = `-b`). См. [cli.md](cli.md).
- Полная device residency при `-ngl` = все слои и нативных quant - запуск GPU: [platforms.md](platforms.md), детали: [build.md](build.md)
- Tokenizer BPE (`tokenizer.ggml.model` gpt2/llama)
- Chat template: Jinja из GGUF + fallback ChatML/Qwen
- Thinking-блок (`--thinking`)
- Sampling: greedy, temperature, top-k, top-p, min-p, repeat penalty
- HTTP API (`gogguf serve`), REPL (`-i`)

### Возможности Qwen4 (`qwen4exp`)

- Text forward: GDN + QSA + hybrid cache + MoE + PLE (PLE - mmap, без полной загрузки)
- Prefill: serial tok/chunk (`-b`); GDN/QSA/HC/PLE на host
- GPU (`-ngl`): partial - MatMulGPU / MoE experts; не полный fused residency как у Qwen3
- MTP: CLI `-mtp` / `LoadOptions.EnableMTP` / `GenerateParams.EnableMTP`
- Vision: CLIP/mmproj GGUF (`-mmproj` / `LoadOptions.MMProj`); `EncodeImageTokens`; serve `image_url` (data:) -> visual prefill при `HasVision`
- Golden/micro и CUDA smoke: [tools.md](tools.md#qwen4-qwen4exp). Metal fused GDN/QSA - follow-up

### Vision (Qwen4)

- Интерфейсы: `model.VisionCapable` / `VisualPrefill`; mmproj в [`pkg/model/mmproj`](../../pkg/model/mmproj)
- **qwen4exp** + `-mmproj`: encode -> `ForwardEmbeddings` -> text decode
- Serve: multimodal при `Engine.HasVision()`; только `data:` base64 `image_url`
- Follow-up: GPU ViT encoder; numeric parity vs llama.cpp на реальных mmproj CKPT

### Embeddings

- Generative модели: `/v1/embeddings` - last-token hidden (см. [api.md](api.md))

### Поддерживаемые квантизации весов

| Тип                                | CPU     | Native GPU + residency |
|------------------------------------|---------|------------------------|
| F16, F32                           | dequant | путь FP32              |
| BF16                               | dequant | Floats (без fused)     |
| Q8_0, Q8_1, Q4_0, Q4_1, Q5_0, Q5_1 | да      | fused                  |
| Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K | да      | fused                  |

Также: Legacy / K-quants / без квантизации - Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q2_K...Q8_K, F16, F32, BF16.

### Реестр dtype (Load) без fused residency

ID типов GGUF зарегистрированы для `Load` / `inspect` / mmap. CPU `ToFloat32` для IQ-* / MXFP4 - stub (ошибка). Не входят в `FusedQuantSupported`.

- IQ-quants: IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS
- MXFP4

### Планируемые квантизации весов

- Native fused CUDA / полный CPU dequant для IQ-* и MXFP4

## GGUF только чтение (без inference)

Для **любой** GGUF-модели:

- `gogguf info` - метаданные, размер, длина контекста
- `gogguf inspect` - список тензоров и типы
- `Load` / `LoadMapped` - разбор и mmap

Если `general.architecture` не поддерживается, inference `Load` возвращает ошибку вида `architecture "..." is not supported`.

## Планируется

| Область                                         | Статус      |
|-------------------------------------------------|-------------|
| llama.cpp golden (MoE / Gemma / DS)             | планируется |
| GPU ViT encoder; mmproj parity на реальных CKPT | планируется |
| Metal kernels; fused GDN/QSA CUDA               | планируется |
| Batched MoE / полный residency всех arch        | планируется |

### Сквозные задачи (не привязаны к одной модели)

ОС / GPU и запуск: **[platforms.md](platforms.md)**.

| Задача                                      | Статус                                                                          |
|---------------------------------------------|---------------------------------------------------------------------------------|
| CUDA Graphs (matmul / layer)                | сделано                                                                         |
| Реестр архитектур (`pkg/model/<arch>/`)     | пятёрка семейств (`qwen3`, `qwen4`, `llama`, `gemma`, `deepseek` / `deepseek2`) |
| Multi-GPU layer-split + async P2P / overlap | да (без tensor-parallel)                                                        |
| `forwardBatch` на dense arch                | сделано                                                                         |
| Quant GEMM (`MatMulMat*`, fused quants)     | сделано; F32 batch ещё loop-B                                                   |

## Добавление новой архитектуры

1. Реализация в `pkg/model/<arch>/` (config, forward, KV-cache)
2. Регистрация в `pkg/model/model.go` (`switch` по `general.architecture`)
3. Golden-тесты против llama.cpp (см. [testing.md](testing.md))

## Скачать тестовые модели

См. [testing.md](testing.md) - golden/integration-модель и запуск тестов.
