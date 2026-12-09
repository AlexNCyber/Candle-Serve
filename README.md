# candle-serve

A fast embedding inference server in Rust. It loads a Hugging Face BERT-family encoder with
[Candle](https://github.com/huggingface/candle) and serves it over HTTP with
[axum](https://github.com/tokio-rs/axum). There is no Python at runtime, the binary is about
15 MB, and the model is ready in under 100 ms.

```
cargo run --release                                  # all-MiniLM-L6-v2 from the Hub
curl localhost:8080/v1/embeddings -H 'content-type: application/json' \
     -d '{"input": ["hello world", "rust is fast"]}'
```

## API

| Route | Body | Returns |
|---|---|---|
| `POST /v1/embeddings` | `{"input": str \| [str], "model"?, "encoding_format"?: "float" \| "base64"}` | OpenAI embeddings response, including `usage` |
| `POST /embed` | `{"inputs": str \| [str]}` | `[[f32]]` (same shape as text-embeddings-inference) |
| `GET /health` | | `{"status","model","dimensions"}` |
| `GET /metrics` | | Prometheus counters: requests, rejections, batches, forward passes, tokens, inference and queue time |

Because `/v1/embeddings` is OpenAI-compatible, the official SDKs work against it unchanged. The
Python client requests `base64` by default, which is why the server supports it:

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8080/v1", api_key="unused")
client.embeddings.create(model="minilm", input=["hello"]).data[0].embedding
```

Errors use the OpenAI shape (`{"error": {"message", "type"}}`). When the queue is full the server
returns `503` with `Retry-After: 1` rather than letting latency grow without bound.

## How it works

```
 axum handlers ──try_send──▶ bounded queue ──▶ inference thread (owns the model)
      ▲                                           │ collect ≤ max_wait / max_batch_size
      └──────────── oneshot reply ◀───────────────┘ tokenize (rayon) → sort by length
                                                    → forward pass per chunk → pool → L2 norm
```

- **Dynamic batching** (`src/batcher.rs`). Concurrent requests are merged into a single forward
  pass. Inputs are sorted by token length before chunking, so each pass pads only to the longest
  input in its chunk. Jobs whose client has already disconnected are skipped.
- **Dedicated inference thread.** The model is CPU- or GPU-bound and already parallel inside
  (gemm / CUDA), so one owner thread running one batch at a time gives the best throughput and
  keeps the tokio runtime free for I/O.
- **Memory-mapped safetensors.** Weights are mmapped rather than read and copied, which is what
  keeps cold start low. `pytorch_model.bin` is supported as a fallback.
- **Correct pooling.** Mean pooling is masked, so padding never changes a vector (a test checks
  this). Pooling is read from the repo's sentence-transformers `1_Pooling/config.json`, so BGE
  models get CLS pooling automatically. Override with `--pooling`.
- **Production basics.** Request body limit, per-request timeout (504), queue backpressure (503),
  request tracing, warmup pass, and graceful shutdown on SIGTERM/Ctrl-C.

## Models

Any BERT-architecture encoder that ships a `tokenizer.json`, for example:

| Model | Dim | Pooling (auto-detected) |
|---|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` (default) | 384 | mean |
| `BAAI/bge-small-en-v1.5` / `bge-base-en-v1.5` | 384 / 768 | CLS |
| `intfloat/e5-small-v2` (prefix inputs with `query: ` / `passage: `) | 384 | mean |

```
cargo run --release -- --model-id BAAI/bge-small-en-v1.5 --revision main
```

Pin `--revision` to a commit hash in production. Private or gated models read `HF_TOKEN`.

## Configuration

Every flag can also be set as an environment variable. Run `--help` for the full list.

| Flag / env | Default | |
|---|---|---|
| `--model-id` / `MODEL_ID` | `sentence-transformers/all-MiniLM-L6-v2` | Hub repo |
| `--model-dir` / `MODEL_DIR` | | Load from local files (`config.json`, `tokenizer.json`, `model.safetensors`) |
| `--max-batch-size` | 32 | Inputs per forward pass |
| `--max-wait-ms` | 2 | How long a batch waits to fill. Trades a little latency for throughput |
| `--queue-capacity` | 1024 | Queued requests before returning 503 |
| `--max-length` | 512 | Tokens per input (truncates) |
| `--dtype` | f32 | `f16`/`bf16` for GPU |
| `--cpu` | | Force CPU in a GPU build |

## Hardware backends

```
cargo build --release --features cuda        # NVIDIA
cargo build --release --features metal       # Apple Silicon
cargo build --release --features mkl         # Intel CPUs (faster BLAS)
cargo build --release --features accelerate  # macOS CPU
```

The GPU is used automatically when the binary was built for it and a device is present.

## Numbers

These were measured in a 2-vCPU cloud sandbox with a random-weight model that has exactly the
shape of all-MiniLM-L6-v2 (6 layers, 384 hidden, 87 MB of safetensors; same compute as the real
weights). The load generator was running on the same two cores. Expect a lot more on real hardware.

| | |
|---|---|
| Process start → listening (load + warmup) | **92 ms** (load 81 ms, warmup 10 ms) |
| Single client, 1 sentence/request | p50 10.9 ms, 89 req/s |
| 32 clients, batching on (defaults) | **223 req/s**, p50 158 ms; about 3.7 requests per forward pass |
| 32 clients, batching off (`--max-batch-size 1 --max-wait-ms 0`) | 102 req/s, p50 309 ms |

Reproduce with `python3 scripts/bench.py --concurrency 32`.

## Development

```
cargo test                                    # e2e tests on a tiny random model, no network
cargo run --example make-tiny-model -- ./tiny               # toy model
cargo run --example make-tiny-model -- ./minilm --minilm    # MiniLM-shaped, for benchmarks
cargo run --release -- --model-dir ./minilm
python3 scripts/parity.py                     # compare against sentence-transformers (needs real weights)
```

The tests cover: padding invariance for both pooling modes, the OpenAI float and base64
encodings (which must agree), token usage counts, validation errors, 64 concurrent requests each
getting their own correct vector while being batched, and load shedding under overload.

## Docker

```
docker build -t candle-serve .
docker run -p 8080:8080 -v hf-cache:/home/app/.cache/huggingface candle-serve
```

For the fastest cold start (serverless), bake the weights into the image. Run
`hf download sentence-transformers/all-MiniLM-L6-v2 --local-dir model`, then uncomment the
`COPY model/` and `MODEL_DIR` lines in the Dockerfile.

## Ideas for next steps

- Token-budget batching (cap `batch × seq_len` rather than input count)
- Rerankers (`BertForSequenceClassification`) behind `/rerank`
- More architectures: ModernBERT, XLM-RoBERTa, Jina, and Qwen3-Embedding, which Candle already ships
- A latency histogram in `/metrics`; OpenTelemetry traces
