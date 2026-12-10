# Chapter 4 — Your First Serving Stack: Frameworks, APIs and Sampling

> **Level:** Junior · **Goal:** deploy an LLM behind a production-shaped API, and know which tool to reach for.

## 4.1 What an inference engine gives you

Writing `model.generate()` in a Flask handler serves one request at a time and wastes >90% of the GPU. A real inference engine provides:

- **Continuous batching scheduler** — many requests share each forward pass (Ch. 6)
- **KV-cache manager** — paged memory, prefix caching (Ch. 6–7)
- **Optimized kernels** — FlashAttention, fused ops, CUDA graphs (Ch. 9)
- **Quantization support** (Ch. 8), **speculative decoding** (Ch. 10)
- **Multi-GPU parallelism** (Ch. 11)
- **OpenAI-compatible HTTP server**, streaming, metrics endpoint

## 4.2 The landscape

| Engine | Strengths | Consider when |
|---|---|---|
| **vLLM** | Broad model + hardware support (NVIDIA, AMD, TPU, CPU…), PagedAttention, huge community, OpenAI API | Default choice for most teams |
| **SGLang** | RadixAttention prefix caching, fast structured output, strong for agentic/multi-call workloads, strong DeepSeek/MoE support | Heavy prefix reuse, structured generation, large MoE |
| **TensorRT-LLM** (NVIDIA) | Peak performance on NVIDIA GPUs, FP8/FP4, in-flight batching | Max efficiency on NVIDIA, willing to accept more build complexity |
| **NVIDIA Dynamo / Triton Inference Server** | Orchestration, disaggregated serving, multi-framework backends | Large fleets, multi-model serving |
| **Hugging Face TGI** | Simple deployment, HF ecosystem integration | Quick HF-centric deployments |
| **llama.cpp / Ollama** | CPU, Apple Silicon, consumer GPUs, GGUF quantization | Edge, laptops, local dev |
| **MLC-LLM, ExecuTorch, Core ML** | Mobile/browser/on-device | On-device inference |
| **ONNX Runtime / OpenVINO** | Classic models, CPU/Intel optimizations | Non-LLM models, Intel hardware |

The field moves fast; benchmark on **your** model, hardware and traffic before committing.

## 4.3 Hands-on: serving with vLLM

```bash
pip install vllm

vllm serve meta-llama/Llama-3.1-8B-Instruct \
    --dtype bfloat16 \
    --max-model-len 16384 \
    --gpu-memory-utilization 0.90 \
    --port 8000
```

Query it with any OpenAI-compatible client:

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")

stream = client.chat.completions.create(
    model="meta-llama/Llama-3.1-8B-Instruct",
    messages=[{"role": "user", "content": "Give me three facts about HBM memory."}],
    max_tokens=256,
    temperature=0.7,
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

Key flags (names vary slightly across versions — check `--help`):

| Flag | Meaning | Tuning advice |
|---|---|---|
| `--gpu-memory-utilization` | Fraction of HBM the engine may claim (weights + KV) | 0.85–0.95; leave headroom if other processes share the GPU |
| `--max-model-len` | Max context per request | Lower it if you don't need long context → more room for concurrent requests |
| `--max-num-seqs` | Max concurrent sequences in a batch | Raise for throughput, lower for latency |
| `--max-num-batched-tokens` | Token budget per scheduler step | Controls prefill chunking vs. decode latency |
| `--tensor-parallel-size` | Number of GPUs to shard across | Needed when the model doesn't fit |
| `--quantization` | e.g. `fp8`, `awq`, `gptq` | See Chapter 8 |
| `--enable-prefix-caching` | Reuse KV for shared prefixes | Usually on by default in recent versions |

On startup the engine logs how much memory went to KV cache and how many tokens it can hold ("# GPU blocks"). **Read that line** — it tells you your concurrency ceiling.

## 4.4 Hands-on: SGLang

```bash
pip install "sglang[all]"
python -m sglang.launch_server --model-path meta-llama/Llama-3.1-8B-Instruct --port 30000
```

Same OpenAI-compatible API at `http://localhost:30000/v1`.

## 4.5 Containerizing

```dockerfile
FROM vllm/vllm-openai:latest
ENV HF_HOME=/models
# Weights are usually mounted or pulled at startup, not baked in (they're huge)
ENTRYPOINT ["vllm", "serve", "meta-llama/Llama-3.1-8B-Instruct", "--port", "8000"]
```

```bash
docker run --gpus all --ipc=host -p 8000:8000 \
  -v ~/.cache/huggingface:/models \
  -e HF_TOKEN=$HF_TOKEN my-vllm-image
```

Production notes:
- `--ipc=host` (or a large `--shm-size`) is needed for multi-GPU communication.
- **Cold start** is dominated by downloading and loading weights (tens to hundreds of GB). Pre-stage weights on local NVMe, use fast formats (safetensors), and consider streaming loaders.
- Add a **readiness probe** that only passes after the model is loaded and a warm-up request succeeds.

## 4.6 The OpenAI-compatible API surface

The de-facto standard. Know these endpoints and fields:

- `POST /v1/chat/completions` — messages, `max_tokens`, `temperature`, `top_p`, `stop`, `stream`, `n`, `logprobs`, `tools`, `response_format`
- `POST /v1/completions` — raw prompt (no chat template)
- `POST /v1/embeddings` — for embedding models
- `GET /v1/models`
- `GET /metrics` — Prometheus metrics (engine-specific)
- Response `usage`: `prompt_tokens`, `completion_tokens` (and cached tokens in some servers) — the basis for billing.

## 4.7 Structured output and tool calling

Applications often need valid JSON. Engines support **constrained decoding**: at each step, mask logits so only tokens that keep the output valid under a JSON schema/regex/grammar can be chosen.

```python
resp = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "Extract name and age: 'Ana is 31.'"}],
    response_format={
        "type": "json_schema",
        "json_schema": {"name": "person", "schema": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
            "required": ["name", "age"]}}},
)
```

Backends: XGrammar, Outlines, llguidance. Grammar mask computation runs on the CPU and can bottleneck throughput if not overlapped with GPU work — a performance issue to watch.

## 4.8 Common junior pitfalls

| Symptom | Likely cause |
|---|---|
| CUDA OOM at startup | `max-model-len` too large for the KV budget, or other processes on the GPU |
| Garbage or repetitive output | Wrong chat template, wrong dtype, wrong tokenizer revision |
| Great single-request speed, terrible under load | Benchmarking with batch=1 only; `max-num-seqs` too low |
| First request very slow | Warm-up: CUDA graph capture, kernel autotuning, JIT compilation |
| Requests queued while GPU memory is "free" | KV cache is full (engine pre-allocates it — free memory in `nvidia-smi` is misleading) |
| Output differs from Hugging Face | Different sampling defaults (e.g. generation_config temperature), precision, or template |

## 4.9 Non-LLM models

Not everything is an LLM. Embedding models, rerankers, classifiers, speech (ASR/TTS), and diffusion models are also served:
- **Embeddings/rerankers:** single forward pass, no decode → batching by padding/sorting by length; very high request rates; CPU tokenization often the bottleneck.
- **Diffusion (images/video):** many denoising steps over the same input → compute-bound; optimizations include step reduction (distillation), caching across steps, and compilation.
- **Speech:** streaming encoders, small decoders, strict real-time latency.

The principles in this guide (memory vs. compute bound, batching, quantization) apply to all of them.

## Key takeaways

- Never serve LLMs with a naive `generate()` loop in production; use an engine.
- Start with vLLM or SGLang; consider TensorRT-LLM when you need the last 20–40% on NVIDIA.
- Engine startup logs tell you KV-cache capacity — your concurrency ceiling.
- The OpenAI-compatible API is the lingua franca.

## Exercises

1. Serve an 8B model with vLLM. Find the startup log line for KV-cache capacity. Halve `--max-model-len` — does capacity in tokens change? Does max concurrency?
2. Send 50 concurrent requests with a Python `asyncio` script and compare total time vs. sending them sequentially.
3. Use `response_format` with a JSON schema and verify 100 generations all parse.
