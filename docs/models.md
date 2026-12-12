# Supported models

GoGGUF can read any GGUF v2/v3 file (`gogguf info`, `gogguf inspect`, mmap), but **full inference** (forward pass +
generation) is implemented only for specific architectures - selected by `general.architecture` in GGUF metadata.

## Supported today (end-to-end inference)

| Architecture       | `general.architecture` | Status    | Notes                                                                              |
|--------------------|------------------------|-----------|------------------------------------------------------------------------------------|
| **Qwen3**          | `qwen3`                | supported | Primary reference; full residency; `-b` batch prefill                              |
| **Qwen3-MoE**      | `qwen3moe`             | supported | QK-norm + MoE; serial resid experts inside `-b`; CUDA `ExpertFFNAccumulate`        |
| **Qwen4**          | `qwen4exp`             | supported | GDN+QSA+HC+MoE+PLE text; `-ngl` partial GPU matmul/MoE; mmproj ViT; MTP via `-mtp` |
| **Llama**          | `llama`                | supported | Forward + chat; golden Llama-3.2-1B; CUDA RoPE NORM                                |
| **Gemma / Gemma2** | `gemma` / `gemma2`     | supported | GeGLU residency; softcap/post-norm; SWA; RMSNorm `1+weight` (llama.cpp)            |
| **DeepSeek**       | `deepseek`             | supported | Dense lead + MoE; shared experts; CUDA resid                                       |
| **DeepSeek2**      | `deepseek2`            | supported | MLA + sigmoid/group MoE + YaRN factors; skip `nextn_predict_layers`; GPU MLA/MoE   |

Removed arches (`qwen2` / `qwen2moe`, `llava`, `bert` / `nomic-bert` / `jina-bert-v2`, `mistral`, `phi2` / `phi3`) return `architecture "..." is no longer supported`. Mistral/Mixtral tagged as `llama` are rejected via metadata.

### Arch * GPU coverage (CUDA `-tags cuda`, `-ngl`)

| Arch                 | Dense residency     | `n_batch`        | Notes                                                                          |
|----------------------|---------------------|------------------|--------------------------------------------------------------------------------|
| Qwen3 dense          | full                | yes (default 32) | fused QKV/AttnFFN/logits                                                       |
| Llama                | QKV/AttnFFN         | yes              | unified `CanEnableResidency`                                                   |
| Gemma 1 / Gemma2     | full GeGLU          | yes              | softcap+post-norm; SWA reclaim A4                                              |
| MoE (Qwen3/DeepSeek) | ExpertFFNAccumulate | yes (serial tok) | PrefillBatchSize>1; experts not GEMM-batched                                   |
| DeepSeek2            | MLA + MoE resid     | yes (serial tok) | no per-layer syncHidden; legacy attn_kv_b                                      |
| Qwen4 (`qwen4exp`)   | partial matmul/MoE  | serial tok/chunk | GDN/QSA/HC/PLE host; PLE mmap; `-ngl` MatMulGPU (fused GDN/QSA CUDA - planned) |



### Verified models

| Model                    | Quantization | Status                                                           | Links                                                                         |
|--------------------------|--------------|------------------------------------------------------------------|-------------------------------------------------------------------------------|
| Qwen3-1.7B               | Q8_0         | verified (golden, layers, logits, CLI, serve, CUDA `-ngl`)       | [Hugging Face](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF)                   |
| Llama-3.2-1B-Instruct    | Q8_0         | verified (golden, layer logits, CLI; CUDA `-ngl` with RoPE NORM) | [Hugging Face](https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF)   |

Other Qwen3 sizes (0.6B, 4B, 8B, ...) with `general.architecture: qwen3` **should work** if weights use a supported
quantization (see below). Golden fixtures in CI cover **1.7B-Q8_0**; docs/examples often use **4B** for illustration.

### Qwen3 capabilities

- Prefill + autoregressive decode, KV-cache
- **`n_batch` (`-b`)**: multi-token prefill (default CLI **32**). Dense arches use chunk GEMM/attn; MoE/DeepSeek2 MLA use serial per-token resid inside each chunk (`PrefillBatchSize` still reports `-b`). See [cli.md](cli.md).
- Full device residency when `-ngl` = all layers and native quants - GPU launch: [platforms.md](platforms.md), internals: [build.md](build.md)
- BPE tokenizer (`tokenizer.ggml.model` gpt2/llama)
- Chat template: Jinja from GGUF + ChatML/Qwen fallback
- Thinking block (`--thinking`)
- Sampling: greedy, temperature, top-k, top-p, min-p, repeat penalty
- HTTP API (`gogguf serve`), REPL (`-i`)

### Qwen4 (`qwen4exp`) capabilities

- Text forward: GDN + QSA + hybrid cache + MoE + PLE (PLE via mmap, not fully loaded)
- Prefill: serial tok/chunk (`-b`); GDN/QSA/HC/PLE on host
- GPU (`-ngl`): partial - MatMulGPU / MoE experts; not full fused residency like Qwen3
- MTP: CLI `-mtp` / `LoadOptions.EnableMTP` / `GenerateParams.EnableMTP`
- Vision: CLIP/mmproj GGUF (`-mmproj` / `LoadOptions.MMProj`); `EncodeImageTokens`; serve `image_url` (data:) -> visual prefill when `HasVision`
- Golden/micro and CUDA smoke: [tools.md](tools.md#qwen4-qwen4exp). Metal fused GDN/QSA is a follow-up

### Vision (Qwen4)

- Interfaces: `model.VisionCapable` / `VisualPrefill`; mmproj in [`pkg/model/mmproj`](../pkg/model/mmproj)
- **qwen4exp** + `-mmproj`: encode -> `ForwardEmbeddings` -> text decode
- Serve: multimodal when `Engine.HasVision()`; `data:` base64 `image_url` only
- Follow-up: GPU ViT encoder; numeric parity vs llama.cpp on real mmproj CKPT

### Embeddings

- Generative models: `/v1/embeddings` returns last-token hidden (see [api.md](api.md))

### Supported weight quantizations

| Type                               | CPU     | Native GPU + residency |
|------------------------------------|---------|------------------------|
| F16, F32                           | dequant | FP32 path              |
| BF16                               | dequant | Floats path (no fused) |
| Q8_0, Q8_1, Q4_0, Q4_1, Q5_0, Q5_1 | yes     | fused                  |
| Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K | yes     | fused                  |

Also listed as Legacy / K-quants / unquantized in tooling: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q2_K...Q8_K, F16, F32, BF16.

### Dtype registry (Load) without fused GPU residency

Registered GGUF type IDs so `Load` / `inspect` / mmap sizing works. CPU `ToFloat32` for IQ-* / MXFP4 is a stub (error); use a fused quant or BF16/F16 for inference. Not in `FusedQuantSupported`.

- IQ-quants: IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS
- MXFP4

### Planned weight quantizations

- Native fused CUDA / full CPU dequant for IQ-* and MXFP4

## GGUF read-only (no inference)

For **any** GGUF model:

- `gogguf info` - metadata, size, context length
- `gogguf inspect` - tensor list and types
- `Load` / `LoadMapped` - parsing and mmap

If `general.architecture` is not supported, inference `Load` returns an error like `architecture "..." is not supported`.

## Planned

| Area                                         | Status  |
|----------------------------------------------|---------|
| llama.cpp golden fixtures (MoE / Gemma / DS) | planned |
| GPU ViT encoder; mmproj parity on real CKPT  | planned |
| Metal kernels; fused GDN/QSA CUDA            | planned |
| Batched MoE / full residency for all arches  | planned |

### Cross-cutting (not tied to one model)

OS / GPU support and launch: **[platforms.md](platforms.md)**.

| Task                                        | Status                                                                       |
|---------------------------------------------|------------------------------------------------------------------------------|
| CUDA Graphs (matmul / layer)                | done                                                                         |
| Architecture registry (`pkg/model/<arch>/`) | five families (`qwen3`, `qwen4`, `llama`, `gemma`, `deepseek` / `deepseek2`) |
| Multi-GPU layer-split + async P2P / overlap | yes (no tensor-parallel)                                                     |
| `forwardBatch` on dense arches              | done                                                                         |
| Quant GEMM (`MatMulMat*`, fused quants)     | done; F32 batch still loop-B                                                 |

## Adding a new architecture

1. Implement `pkg/model/<arch>/` (config, forward, KV-cache)
2. Register in `pkg/model/model.go` (`switch` on `general.architecture`)
3. Golden tests vs llama.cpp (see [testing.md](testing.md))

## Download test models

See [testing.md](testing.md) for the golden/integration model and how to run tests.
