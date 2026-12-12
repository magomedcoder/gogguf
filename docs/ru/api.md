# HTTP API

Сервер запускается через `gogguf serve` (см. [CLI](cli.md)).

## Auth и rate limit

| Флаг           | По умолчанию | Описание                                                |
|----------------|--------------|---------------------------------------------------------|
| `--api-key`    | пусто        | требовать `Authorization: Bearer <key>` или `X-API-Key` |
| `--rate-limit` | `0`          | макс. запросов в минуту на IP (`0` = выкл.)             |

```bash
./build/gogguf serve -m model.gguf --api-key secret --rate-limit 60

# Multi-model: повторять -m (первый путь - default, если в запросе нет `model`)
./build/gogguf serve -m ./models/a.gguf -m ./models/b.gguf --host 127.0.0.1:8000

curl -s 127.0.0.1:8000/v1/models -H "Authorization: Bearer secret"
curl -s 127.0.0.1:8000/v1/models -H "X-API-Key: secret"
```

При ошибке: `401` (`authentication_error`) или `429` (`rate_limit_error`) с телом `{"error":{"message":"...","type":"..."}}`.

В каждом ответе есть `X-Request-Id` (эхо заголовка запроса или сгенерированный id). При `--rate-limit` также: `X-RateLimit-Limit-Requests`, `X-RateLimit-Remaining-Requests`, `X-RateLimit-Reset-Requests`.

## Errors

Все неуспешные HTTP-ответы - OpenAI envelope (handlers и mux 404/405):

```json
{"error":{"message":"...","type":"invalid_request_error"}}
```

| Status | Типичный `type`         | Примеры                                          |
|--------|-------------------------|--------------------------------------------------|
| 400    | `invalid_request_error` | валидация, неизвестный `model`, bad tools/schema |
| 401    | `authentication_error`  | нет/неверный API key                             |
| 404    | `invalid_request_error` | неизвестный route или model id                   |
| 405    | `invalid_request_error` | неверный HTTP method                             |
| 429    | `rate_limit_error`      | превышен `--rate-limit`                          |
| 500    | `server_error`          | сбой engine/generation                           |

После старта SSE mid-flight ошибки идут как SSE `data:` с тем же `error` (не отдельный HTTP status). Лучше валидировать запрос до stream.

## Multi-model

Все пути GGUF для `serve` грузятся при старте. `GET /v1/models` - все id (`general.name` или basename файла). Chat / completions / embeddings выбирают engine по полю `model` (пусто -> первый `-m`). Неизвестный id -> **400**. Сессии и KV - **на модель**; один process-wide lock сериализует генерацию между моделями (без параллельного multi-engine infer). Без hot-reload / unload.

## Сессии и конкурентность

У каждой загруженной модели свой KV-cache и session map; параллельная генерация сериализуется между всеми моделями. Для multi-turn истории:

| Ключ сессии                             | Поведение                                       |
|-----------------------------------------|-------------------------------------------------|
| Заголовок `X-Session-Id`                | приоритет; Conversation в map сервера           |
| Поле `user` в JSON (если заголовка нет) | ключ `user:<id>`                                |
| Ни того ни другого                      | новый Conversation на каждый запрос (stateless) |

Embeddings не делают `Reset()` чужого chat KV: после embeddings следующий chat/completions при необходимости перезагружает KV из токенов сессии (`LoadKVCache`).

## Эндпоинты

| Метод | Путь                   | Описание                                |
|-------|------------------------|-----------------------------------------|
| GET   | `/v1/models`           | список загруженных моделей              |
| GET   | `/v1/models/{model}`   | одна модель                             |
| POST  | `/v1/chat/completions` | chat completions (messages + stream)    |
| POST  | `/v1/completions`      | legacy completions (prompt -> generate) |
| POST  | `/v1/embeddings`       | embeddings (hidden последнего токена)   |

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

Доп. поля из GGUF metadata при наличии: `architecture`, `context_length`, `embedding_length`.

## `GET /v1/models/{model}`

Тот же объект, что в списке, либо `404`, если id нет среди загруженных моделей.

## `POST /v1/chat/completions`

`Content-Type: application/json`

| Поле                    | Тип           | По умолчанию | Описание                                                                                       |
|-------------------------|---------------|--------------|------------------------------------------------------------------------------------------------|
| `messages`              | array         | -            | `{role, content}` (обязательно)                                                                |
| `model`                 | string        | первый `-m`  | id загруженной модели; неизвестный -> 400                                                      |
| `max_tokens`            | int           | `128`        | максимум новых токенов                                                                         |
| `max_completion_tokens` | int           | -            | алиас `max_tokens` (предпочтителен в OpenAI)                                                   |
| `temperature`           | float         | `0`          | `0` = greedy                                                                                   |
| `top_p`                 | float         | `1`          | nucleus sampling                                                                               |
| `frequency_penalty`     | float         | `0`          | OpenAI frequency: `logit -= count(token)*penalty` (−2...2); не CLI `--repeat-penalty`          |
| `presence_penalty`      | float         | `0`          | OpenAI presence: вычесть один раз, если токен уже был (−2...2)                                 |
| `n`                     | int           | `1`          | только `1` (`n > 1` -> 400)                                                                    |
| `stop`                  | string/array  | -            | стоп-последовательности                                                                        |
| `stream`                | bool          | `false`      | SSE (`data: [DONE]` в конце)                                                                   |
| `stream_options`        | object        | -            | `{ "include_usage": true }`                                                                    |
| `seed`                  | int           | -            | seed sampler RNG                                                                               |
| `user`                  | string        | -            | ключ сессии без `X-Session-Id`                                                                 |
| `logit_bias`            | object        | -            | `{"token_id": bias, ...}`                                                                      |
| `response_format`       | object        | -            | `text` / `json_object` / `json_schema` (soft post-validate, без grammar decoding)              |
| `logprobs`              | bool          | `false`      | logprobs в `choices[0].logprobs` (non-stream: весь список; stream: один entry на content-чанк) |
| `top_logprobs`          | int           | `0`          | `0..20` альтернатив (нужен `logprobs=true`; работает со stream)                                |
| `tools`                 | array         | -            | OpenAI-описания (`type` = `function`; обязателен `function.name`)                              |
| `tool_choice`           | string/object | `auto`       | `auto` / `none` / `required` / named `{"type":"function","function":{"name":"..."}}`           |
| `parallel_tool_calls`   | bool          | `false`      | при `false` остаётся не больше одного `tool_call` (первый после named-фильтра)                 |

### Native tools

- Невалидные `tools` / `tool_choice` -> **400** (`invalid_request_error`).
- Промпт: GGUF `tokenizer.chat_template` (или `.tool_use`, если есть tools). Если tools заданы и Jinja падает -> **400** (без тихого ChatML fallback). Без chat_template в metadata - Hermes/ChatML preamble.
- `tool_choice=none` не кладёт tools в промпт. `required` уходит в Jinja; если модель не вернула calls - отдаётся content (`finish_reason` не форсируется в `tool_calls`). Named choice фильтрует parsed calls по имени функции.
- `parallel_tool_calls=false` обрезает до первого call; `finish_reason` остаётся `tool_calls`, если calls есть.
- Stream: при `tools` вывод буферизуется; затем content (если есть), incremental `delta.tool_calls` (id/type/name, потом `arguments`), finish + `[DONE]`.

`content` - строка или массив `{type:"text", text:"..."}`. Не-text части (например `image_url`) -> **400**, если у модели нет `HasVision` (qwen4exp с `-mmproj`). Иначе `data:` base64 images кодируются и идут visual prefill перед текстом.

В messages поддерживаются `tool_calls` (assistant) и `tool_call_id` / `name` (role `tool`).

Ответ без stream:

```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion",
  "created": 1710000000,
  "model": "Qwen3-4B",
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

- `text` (по умолчанию): свободный текст.
- `json_object`: nudge в промпт + post-check, что ответ - JSON object/array (markdown fences снимаются). Невалидно -> **400**.
- `json_schema`: форма OpenAI `{ "type":"json_schema", "json_schema": { "name":"...", "schema":{...}, "strict": true|false } }`. Нужны `name` и object `schema` (иначе **400**). Схема дописывается в промпт; ответ post-validate против **subset** Draft 2020-12 (`type`, `properties`, `required`, `items`, `enum`, `const`, `additionalProperties`, length/numeric bounds, `anyOf`/`oneOf`/`allOf`). `strict` принимается, но **не** включает constrained/grammar decoding - только post-validate. Невалидный JSON или несоответствие схеме -> **400**. Stream буферизуется как у `json_object`.

Streaming: SSE-чанки, `finish_reason` в последнем чанке, затем `data: [DONE]`. При `logprobs: true` каждый content-чанк несёт `choices[0].logprobs.content` (один новый токен); `top_logprobs` заполняет `top_logprobs` внутри entry. Role / finish чанки без `logprobs`. При буферизации вывода (`tools` или `response_format` json_object/json_schema) logprobs один раз на flushed content-чанке (полный `content[]`).

```bash
curl -s 127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Привет"}],"max_tokens":32}'

curl -N 127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Привет"}],"max_tokens":32,"stream":true,"logprobs":true,"top_logprobs":5}'

curl -s 127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages":[{"role":"user","content":"Погода в Москве?"}],
    "max_tokens":128,
    "tools":[{
      "type":"function",
      "function":{
        "name":"get_weather",
        "description":"Узнать погоду",
        "parameters":{"type":"object","properties":{"location":{"type":"string"}},"required":["location"]}
      }
    }],
    "tool_choice":"auto",
    "parallel_tool_calls":false
  }'

curl -s 127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages":[{"role":"user","content":"Верни answer 42 как JSON"}],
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

Legacy Completions API. Для chat templates предпочтительно `/v1/chat/completions`.

| Поле                                      | Тип                           | По умолчанию | Описание                                                                                                                                |
|-------------------------------------------|-------------------------------|--------------|-----------------------------------------------------------------------------------------------------------------------------------------|
| `prompt`                                  | string / `[]string` / `[]int` | -            | текст, склеенный массив строк или token IDs (`[][]int` batch -> 400)                                                                    |
| `suffix`                                  | string                        | -            | только в prefill (не в echo; не OpenAI insert)                                                                                          |
| `max_tokens`                              | int                           | -            | длина генерации                                                                                                                         |
| `stream`                                  | bool                          | `false`      | SSE                                                                                                                                     |
| `echo`                                    | bool                          | `false`      | префикс исходного prompt в `text` (для token prompt - decode)                                                                           |
| `logprobs`                                | int                           | -            | `0..5`; без поля = выкл. Parallel arrays в `choices[0].logprobs` только для **generated** токенов; stream = один индекс на content-чанк |
| `stop` / sampling / `logit_bias` / `seed` | -                             | -            | как в chat                                                                                                                              |

```bash
curl -s 127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Переведи фразу Привет мир на английский:","max_tokens":32,"logprobs":5}'

curl -s 127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":[1,2,3],"max_tokens":16,"suffix":"\n"}'
```

## `POST /v1/embeddings`

Hidden state последнего токена после output norm (до lm_head). Это генеративные GGUF-модели - не отдельные embedding-модели.

| Поле              | Тип    | По умолчанию | Описание                                    |
|-------------------|--------|--------------|---------------------------------------------|
| `input`           | any    | -            | строка, `[]string`, `[]int` или `[][]int`   |
| `model`           | string | GGUF         | id модели                                   |
| `encoding_format` | string | `float`      | `float` (JSON-массив) или `base64` (LE f32) |

```bash
curl 127.0.0.1:8000/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"input":"Привет мир"}'
```
