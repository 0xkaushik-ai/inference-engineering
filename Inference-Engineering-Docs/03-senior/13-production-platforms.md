# Chapter 13 — Production Platforms: Routing, Autoscaling, Multi-Tenancy, Reliability, Observability

> **Level:** Senior · **Goal:** run inference as a reliable, observable, multi-tenant service at fleet scale.

## 13.1 Reference architecture

```
Clients
  │
  ▼
API Gateway ── auth, API keys, quotas, rate limits (RPM + TPM), request validation, usage metering
  │
  ▼
Model Router ── model/version resolution, tenant priority, cache-aware & load-aware routing,
  │              retries, fallback models, admission control / load shedding
  ▼
Inference Pools (per model, per region, per hardware type)
  ├─ replica 1: engine (TP=k) ── metrics, KV events
  ├─ replica 2
  └─ ...  (optionally prefill pool / decode pool)
  │
  ▼
Shared services: model registry & weight store, distributed KV cache, config/flags,
                 observability (metrics, logs, traces), billing pipeline
```

Control plane: deployments, autoscaling, rollouts, capacity management. Data plane: the request path, which must stay fast and simple.

## 13.2 Load balancing for LLMs is different

Round-robin assumes requests are similar. LLM requests vary by 1,000× in cost. Better signals:

| Strategy | Signal | Notes |
|---|---|---|
| Least outstanding requests | in-flight count | Simple, decent |
| Least outstanding **tokens** | queued prefill tokens + running decode tokens | Accounts for request size |
| KV-utilization-aware | engine KV cache % used | Avoids preemption |
| **Prefix/cache-aware** | prefix overlap with worker's cache | Huge TTFT and cost win for chat/agents |
| Session affinity | conversation ID → replica (consistent hashing) | Cheap approximation of cache-aware |
| Power-of-two choices | sample 2 workers, pick the better | Scales well, avoids herd behavior |

Cache-aware scoring example: `score(w) = α · cached_prefix_tokens(w) − β · pending_tokens(w) − γ · kv_util(w)`. Pure cache affinity creates hotspots; always blend with load.

Implementations: Kubernetes Gateway API Inference Extension, llm-d, NVIDIA Dynamo router, SGLang router, vLLM production-stack router, or custom Envoy filters.

## 13.3 Admission control and overload

When demand exceeds capacity, queues grow without bound and **everyone's** latency fails. Prefer controlled degradation:

1. **Bounded queues** with timeouts; reject early with HTTP 429 + `Retry-After` instead of accepting work you can't serve in time.
2. **Priority tiers**: interactive > standard > batch; shed batch first; preempt low priority.
3. **Per-tenant token-bucket rate limits** on both requests and tokens.
4. **Degradation modes**: cap `max_tokens`, disable expensive features (speculation at high load, very long contexts), route to a smaller fallback model.
5. **Client retries with exponential backoff and jitter** — and server-side retry budgets to avoid retry storms.

## 13.4 Autoscaling

Challenges unique to GPUs:
- **Slow cold start**: node provisioning (minutes) + container pull (GBs) + weight load (tens to hundreds of GB) + compilation/CUDA-graph capture. Can be 5–20+ minutes for big models.
- **Scarce capacity**: you may not get GPUs when you ask for them.

Signals to scale on (not CPU%!):
- Queue depth / waiting requests
- KV-cache utilization
- Token throughput vs. measured per-replica capacity at SLO
- SLO attainment (p95 TTFT/ITL)

Techniques:
- **Predictive scaling** from daily/weekly traffic patterns; scale ahead of peaks.
- **Warm pools**: pre-provisioned nodes with weights on local disk; idle replicas kept loaded but cheap.
- **Fast weight loading**: local NVMe cache, parallel/streaming safetensors loading, GPU-direct storage, peer-to-peer distribution, and checkpoint/restore of the whole engine process state.
- **Scale-to-zero** only for low-value/low-traffic models where multi-minute cold starts are acceptable.
- **Hysteresis**: scale up fast, scale down slowly; drain replicas (stop routing new requests, let in-flight finish) before termination.

## 13.5 Fleet efficiency: filling the valleys

Interactive traffic has peaks and valleys; GPUs cost the same either way.
- **Batch/offline APIs** (24-hour SLA, discounted) fill off-peak capacity.
- **Preemptible/low-priority workloads** (evals, synthetic data generation, RL rollouts) run on spare capacity and yield instantly.
- **Multi-model bin-packing**: co-locate models with complementary traffic patterns.
- **Region shifting**: route to regions with spare capacity where latency allows.

Fleet utilization is the single biggest driver of cost per token at scale.

## 13.6 Multi-tenancy and isolation

- **Noisy neighbors**: one tenant's 100K-token prompts can wreck others' TTFT → per-tenant fair scheduling, token quotas, separate long-context pools.
- **Security**: prefix caches must be scoped so tenants cannot infer each other's prompts via timing side channels (cache hit → faster TTFT). Salt or partition cache keys per tenant when needed.
- **Data handling**: logging of prompts/outputs off by default or redacted; retention policies; zero-data-retention modes; encryption in transit and at rest.
- **Dedicated capacity** (provisioned throughput) for large customers needing guaranteed performance.

## 13.7 Deployments and rollouts

A new model version, engine version, quantization, or kernel change is a risky deploy:
1. **Offline gates**: quality evals + performance benchmarks vs. baseline.
2. **Shadow traffic**: mirror real requests, compare outputs and latency, don't return results.
3. **Canary**: 1% → 5% → 25% → 100%, with automatic rollback on SLO or quality regression.
4. **Versioned model IDs** and pinned engine images; ability to roll back in minutes.
5. **Config as code** for engine flags; every production flag change reviewed.

Common silent regressions: tokenizer/chat-template changes, changed default sampling params, a kernel bug at a specific batch size, quantization degrading one language or task.

## 13.8 Reliability engineering

Failure modes specific to GPU inference:

| Failure | Detection | Mitigation |
|---|---|---|
| GPU hardware fault (Xid errors, ECC, NVLink down, fell off bus) | DCGM health checks, Xid log monitoring | Cordon node, auto-replace, drain replica |
| Engine hang (deadlock, NCCL hang) | Watchdog: no progress in N seconds while requests pending | Kill and restart, alert |
| Memory leak / fragmentation | KV capacity creeping down, OOM | Periodic restarts, fix |
| Slow GPU (thermal throttling, bad link) | Per-replica latency outliers | Outlier ejection in router |
| Degenerate outputs (NaN, repetition, garbage) | Output-health checks, canary prompts | Auto-rollback, quarantine replica |
| Dependency failures (weight storage, auth) | Synthetic probes | Local caches, graceful degradation |

Health checks must be **deep**: a liveness endpoint that returns 200 while the engine is hung is useless. Use a periodic tiny generation as a readiness probe.

**Streaming and failures**: a replica dying mid-stream breaks the response. Options: client resume, server-side retry of the remaining generation from the stored prefix on another replica, or surfacing a clean error.

## 13.9 Observability

Three layers:

**1. Service/SLO metrics** (per model, per tenant tier, per region):
- Request rate, error rate (by code), TTFT/ITL/E2E histograms, goodput/SLO attainment
- Input/output token rates, cache-hit token rates

**2. Engine metrics** (per replica):
- Running/waiting requests, batch size distribution, KV utilization, preemptions
- Prefix-cache hit rate, speculative acceptance rate, scheduler step time, CPU overhead

**3. Hardware metrics** (per GPU, via DCGM exporter):
- SM active, tensor-core active, DRAM bandwidth util, HBM used, power, temperature, clocks, Xid/ECC errors, NVLink/PCIe throughput

Plus **tracing**: OpenTelemetry spans for gateway → router → queue → prefill → decode → stream end, so you can answer "why was *this* request slow?" (queueing? long prompt? preemption? slow replica?).

**SLO example:**
- 99% of interactive requests: TTFT < 800 ms for prompts < 8K tokens
- 99% of streamed tokens: ITL < 80 ms
- Availability (non-5xx) ≥ 99.9% per month
- Alert on error-budget burn rate, not instantaneous blips.

## 13.10 Cost observability

Attribute GPU-hours to models, tenants and features. Track:
- **Cost per 1M input tokens / output tokens** per model and hardware type
- Fleet utilization (useful tokens / theoretical capacity)
- Cost of idle and warm-pool capacity
- Cache savings (prefill tokens avoided)

Without cost attribution, no one can make good trade-offs.

## Key takeaways

- Route by **tokens, KV load and cache locality**, not request count.
- Shed load early and deliberately; queues without bounds turn overload into total outage.
- Autoscale on queue/KV/SLO signals; invest heavily in fast cold starts.
- Treat model/engine/quantization changes as risky deploys with evals, shadowing and canaries.
- Observe service, engine and hardware layers, and connect them with traces.

## Exercises

1. Design a routing score using prefix overlap and pending tokens. Simulate 3 replicas with a trace of multi-turn conversations and compare cache hit rates vs. round-robin.
2. Write a runbook for "p99 TTFT doubled in one region" with the first five dashboards you'd check.
3. Measure the full cold-start timeline of your engine (container start → weights loaded → graphs captured → first token). Identify the largest component and propose a fix.
