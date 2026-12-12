# HTTP API

Start the server with `gogguf serve` (see [CLI](cli.md)).

## Auth and rate limit

| Flag           | Default | Description                                          |
|----------------|---------|------------------------------------------------------|
| `--api-key`    | empty   | require `Authorization: Bearer <key>` or `X-API-Key` |
| `--rate-limit` | `0`     | max requests per minute per IP (`0` = off)           |

```bash
./build/gogguf serve -m model.gguf --api-key secret --rate-limit 60

# Multi-model: repeat -m (first path is the default when request `model` is empty)
./build/gogguf serve -m ./models/a.gguf -m ./models/b.gguf --host 127.0.0.1:8000

curl -s 127.0.0.1:8000/v1/models -H "Authorization: Bearer secret"
curl -s 127.0.0.1:8000/v1/models -H "X-API-Key: secret"
```

On failure: `401` (`authentication_error`) or `429` (`rate_limit_error`) with `{"error":{"message":"...","type":"..."}}`.

Every response includes `X-Request-Id` (echoes the request header or a generated id). With `--rate-limit`, responses also set `X-RateLimit-Limit-Requests`, `X-RateLimit-Remaining-Requests`, and `X-RateLimit-Reset-Requests`.

## Errors

All non-success HTTP responses use the OpenAI error envelope (handlers and mux 404/405):

```json
{"error":{"message":"...","type":"invalid_request_error"}}
```

| Status | Typical `type`          | Examples                                      |
|--------|-------------------------|-----------------------------------------------|
| 400    | `invalid_request_error` | validation, unknown `model`, bad tools/schema |
| 401    | `authentication_error`  | missing/wrong API key                         |
| 404    | `invalid_request_error` | unknown route or unknown model id             |
| 405    | `invalid_request_error` | wrong HTTP method                             |
| 429    | `rate_limit_error`      | `--rate-limit` exceeded                       |
| 500    | `server_error`          | engine/generation failure                     |

After an SSE stream has started, mid-flight errors are emitted as an SSE `data:` JSON object with the same `error` shape (not a separate HTTP status). Clients should prefer validating the request so errors return before streaming.

## Multi-model

All GGUF paths given to `serve` are loaded at startup. `GET /v1/models` lists every loaded id (`general.name` or file basename). Chat / completions / embeddings pick an engine via the request `model` field (empty -> first `-m`). Unknown id -> **400**. Sessions and KV are **per model**; one process-wide lock still serializes generation across models (no parallel multi-engine infer). No hot-reload / unload.

## Sessions and concurrency

Each loaded model has its own KV-cache and session map; concurrent generation is serialized across all models. For multi-turn history:

| Session key                | Behavior                                       |
|----------------------------|------------------------------------------------|
| Header `X-Session-Id`      | preferred; Conversation kept in the server map |
| JSON `user` (if no header) | key `user:<id>`                                |
| Neither                    | new Conversation per request (stateless)       |

Embeddings do not `Reset()` another session’s chat KV; the next chat/completions may reload KV from that session’s tokens (`LoadKVCache`).

## Endpoints

| Method | Path                   | Description                             |
|--------|------------------------|-----------------------------------------|
| GET    | `/v1/models`           | list loaded models                      |
| GET    | `/v1/models/{model}`   | retrieve one model                      |
| POST   | `/v1/chat/completions` | chat completions (messages + stream)    |
| POST   | `/v1/completions`      | legacy completions (prompt -> generate) |
| POST   | `/v1/embeddings`       | last-token hidden embeddings            |

## `GET /v1/models`

```json
{
  "object": "list",
  "data": [
    {
      "id": "Qwen3-4B",
      "object": "model",
      "created": 1710000000,
      "owned_by": "gogguf",
      "architecture": "qwen3",
      "context_length": 40960,
      "embedding_length": 2560
    }
  ]
}
```

Extra fields come from GGUF metadata when present (`architecture`, `context_length`, `embedding_length`).

## `GET /v1/models/{model}`

Same object as in the list, or `404` if the id is not among the loaded models.

## `POST /v1/chat/completions`

`Content-Type: application/json`

| Field                   | Type          | Default    | Description                                                                                             |
|-------------------------|---------------|------------|---------------------------------------------------------------------------------------------------------|
| `messages`              | array         | -          | `{role, content}` (required)                                                                            |
| `model`                 | string        | first `-m` | loaded model id; unknown -> 400                                                                         |
| `max_tokens`            | int           | `128`      | max new tokens                                                                                          |
| `max_completion_tokens` | int           | -          | alias for `max_tokens` (preferred by OpenAI)                                                            |
| `temperature`           | float         | `0`        | `0` = greedy                                                                                            |
| `top_p`                 | float         | `1`        | nucleus sampling                                                                                        |
| `frequency_penalty`     | float         | `0`        | OpenAI frequency: `logit -= count(token)*penalty` (−2...2); not CLI `--repeat-penalty`                  |
| `presence_penalty`      | float         | `0`        | OpenAI presence: subtract once if token seen (−2...2)                                                   |
| `n`                     | int           | `1`        | only `1` supported (`n > 1` -> 400)                                                                     |
| `stop`                  | string/array  | -          | stop sequences                                                                                          |
| `stream`                | bool          | `false`    | SSE streaming (`data: [DONE]` at end)                                                                   |
| `stream_options`        | object        | -          | `{ "include_usage": true }` for usage in stream                                                         |
| `seed`                  | int           | -          | sampler RNG seed                                                                                        |
| `user`                  | string        | -          | session key when `X-Session-Id` is absent                                                               |
| `logit_bias`            | object        | -          | `{"token_id": bias, ...}` added to logits                                                               |
| `response_format`       | object        | -          | `text` / `json_object` / `json_schema` (see below; soft post-validate, no grammar decoding)             |
| `logprobs`              | bool          | `false`    | per-token logprobs in `choices[0].logprobs` (non-stream full list; stream: one entry per content chunk) |
| `top_logprobs`          | int           | `0`        | `0..20` alternatives per token (requires `logprobs=true`; works with stream)                            |
| `tools`                 | array         | -          | OpenAI-style tool definitions (`type` must be `function`; `function.name` required)                     |
| `tool_choice`           | string/object | `auto`     | `auto` / `none` / `required` / named `{"type":"function","function":{"name":"..."}}`                    |
| `parallel_tool_calls`   | bool          | `false`    | when `false`, at most one `tool_call` is kept (first after named filter)                                |

### Native tools

- Invalid `tools` / `tool_choice` -> **400** (`invalid_request_error`).
- Prompt: GGUF `tokenizer.chat_template` (or `.tool_use` when tools are set). If tools are set and Jinja render fails -> **400** (no silent ChatML fallback). Without a chat template in metadata, Hermes/ChatML preamble is used.
- `tool_choice=none` omits tools from the prompt. `required` is passed to Jinja; if the model returns no calls, content is still returned (`finish_reason` is not forced to `tool_calls`). Named choice filters parsed calls to that function name.
- `parallel_tool_calls=false` truncates to the first call; `finish_reason` stays `tool_calls` when any remain.
- Stream: generation is buffered when `tools` are present; then content (if any), then incremental `delta.tool_calls` (id/type/name, then `arguments`), then finish + `[DONE]`.

`content` may be a string or an array of `{type:"text", text:"..."}` parts. Non-text parts (e.g. `image_url`) -> **400** unless the loaded model `HasVision` (qwen4exp with `-mmproj`). Then `data:` base64 images are encoded and prepended as visual tokens before text prefill.

Messages may include `tool_calls` (assistant) and `tool_call_id` / `name` (tool role).

Non-streaming response:

```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion",
  "created": 1710000000,
  "model": "Qwen3-4B",
  "system_fingerprint": "fp_gogguf_...",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "..."
      },
      "finish_reason": "stop",
      "logprobs": null
    }
  ],
  "usage": {
    "prompt_tokens": 10,
    "completion_tokens": 5,
    "total_tokens": 15
  }
}
```

### `response_format`

- `text` (default): free-form.
- `json_object`: prompt nudge + post-check that the completion is a JSON object or array (markdown fences stripped). Invalid -> **400**.
- `json_schema`: OpenAI shape `{ "type":"json_schema", "json_schema": { "name":"...", "schema":{...}, "strict": true|false } }`. `name` and object `schema` required (else **400**). Schema is appended to the prompt; completion is post-validated against a Draft 2020-12 **subset** (`type`, `properties`, `required`, `items`, `enum`, `const`, `additionalProperties`, length/numeric bounds, `anyOf`/`oneOf`/`allOf`). `strict` is accepted but does **not** enable constrained/grammar decoding - only post-validate. Invalid JSON or schema mismatch -> **400**. Stream is buffered like `json_object`.

Streaming uses SSE chunks with `finish_reason` on the last chunk, then `data: [DONE]`. With `logprobs: true`, each content chunk also carries `choices[0].logprobs.content` (one new token); `top_logprobs` fills `top_logprobs` inside that entry. Role / finish chunks omit `logprobs`. When output is buffered (`tools` or `response_format` json_object/json_schema), logprobs are attached once on the flushed content chunk (full `content[]`).

```bash
curl -s 127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":32}'

curl -N 127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":32,"stream":true,"logprobs":true,"top_logprobs":5}'

curl -s 127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages":[{"role":"user","content":"Weather in Moscow?"}],
    "max_tokens":128,
    "tools":[{
      "type":"function",
      "function":{
        "name":"get_weather",
        "description":"Get weather",
        "parameters":{"type":"object","properties":{"location":{"type":"string"}},"required":["location"]}
      }
    }],
    "tool_choice":"auto",
    "parallel_tool_calls":false
  }'

curl -s 127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages":[{"role":"user","content":"Return answer 42 as JSON"}],
    "max_tokens":64,
    "response_format":{
      "type":"json_schema",
      "json_schema":{
        "name":"math",
        "strict":true,
        "schema":{
          "type":"object",
          "properties":{"answer":{"type":"string"}},
          "required":["answer"],
          "additionalProperties":false
        }
      }
    }
  }'
```

## `POST /v1/completions`

Legacy Completions API. Prefer `/v1/chat/completions` for chat templates.

| Field                                     | Type                          | Default | Description                                                                                                                                                                                       |
|-------------------------------------------|-------------------------------|---------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `prompt`                                  | string / `[]string` / `[]int` | -       | text, joined string array, or token IDs (`[][]int` batch -> 400)                                                                                                                                  |
| `suffix`                                  | string                        | -       | appended to prefill only (not echoed; not OpenAI insert semantics)                                                                                                                                |
| `max_tokens`                              | int                           | -       | generation length                                                                                                                                                                                 |
| `stream`                                  | bool                          | `false` | SSE                                                                                                                                                                                               |
| `echo`                                    | bool                          | `false` | prepend original prompt text (token prompts: decoded) to `text`                                                                                                                                   |
| `logprobs`                                | int                           | -       | `0..5`; omit to disable. Parallel arrays on `choices[0].logprobs` (`tokens`, `token_logprobs`, `top_logprobs`, `text_offset`) for **generated** tokens only; stream = one index per content chunk |
| `stop` / sampling / `logit_bias` / `seed` | -                             | -       | same idea as chat                                                                                                                                                                                 |

```bash
curl -s 127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Once upon a time","max_tokens":32,"logprobs":5}'

curl -s 127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":[1,2,3],"max_tokens":16,"suffix":"\n"}'
```

## `POST /v1/embeddings`

Last-token hidden state after output norm (before lm_head). Generative GGUF models - not dedicated embedding models.

| Field             | Type   | Default | Description                                   |
|-------------------|--------|---------|-----------------------------------------------|
| `input`           | any    | -       | string, `[]string`, `[]int`, or `[][]int`     |
| `model`           | string | GGUF    | model id                                      |
| `encoding_format` | string | `float` | `float` (JSON array) or `base64` (LE float32) |

```bash
curl 127.0.0.1:8000/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"input":"Hello world"}'

curl 127.0.0.1:8000/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"input":"Hello","encoding_format":"base64"}'
```
