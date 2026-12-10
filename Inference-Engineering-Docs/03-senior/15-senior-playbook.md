# Chapter 15 — The Senior Playbook: Debugging, Case Studies and Technical Leadership

> **Level:** Senior · **Goal:** combine everything into judgment — diagnose problems quickly, make sound architectural decisions, and lead others.

## 15.1 A systematic performance-debugging method

1. **Define the symptom precisely.** Which metric (TTFT, ITL, throughput, errors), which percentile, which model/region/tenant, since when?
2. **Correlate with changes.** Deploys, config flags, traffic mix shifts (longer prompts? new customer?), hardware events.
3. **Locate the layer.** Gateway → router → queue → engine scheduler → GPU kernels → hardware. Traces tell you where time is spent.
4. **Form a hypothesis with a back-of-envelope number.** "If decode were bandwidth-limited we'd expect ~9 ms/step; we see 20 ms."
5. **Measure to confirm** (profiles, metrics, controlled reproduction).
6. **Fix, verify, and write it down** (postmortem, runbook, regression test/benchmark).

## 15.2 Symptom → likely cause table

| Symptom | Likely causes | First checks |
|---|---|---|
| High TTFT, low GPU util | Queueing at router, CPU-bound tokenization, cold replicas | Queue depth, router metrics, CPU profile |
| High TTFT, high GPU util | Overloaded; long prompts; cache hit rate dropped | Prompt length distribution, prefix hit rate, capacity |
| ITL spikes (stutter) | Large prefills interrupting decode; preemptions; GC pauses | Chunked prefill settings, preemption count, scheduler step time |
| Throughput lower than estimate | Small batches (low KV budget), CPU overhead gaps, bad kernels, comms | Batch size distribution, nsys timeline, MBU |
| Throughput falls over hours | Memory fragmentation/leak, cache pollution, thermal throttling | KV capacity over time, clocks/temps |
| One replica slow | Bad GPU/link, throttling, noisy co-tenant process | Per-GPU DCGM metrics, nvidia-smi, Xid logs |
| Quality regression after optimization | Quantization, wrong template, kernel bug at certain shapes, sampling defaults | Golden-set diff, greedy comparison by batch size |
| OOM under load | max-model-len too high, activation spikes for big prefills, LoRA/encoder memory | Memory breakdown at startup, peak batched tokens |
| Errors only on multi-node replicas | NCCL timeouts, network flaps | NCCL logs, IB counters, nccl-tests |

## 15.3 Case studies

### Case 1 — "We added GPUs and TTFT got worse"
*Situation:* A chat service scaled from 4 to 12 replicas behind round-robin. Throughput rose but p50 TTFT increased 40%.
*Diagnosis:* Prefix-cache hit rate dropped from 72% to 26% — conversations' turns were now scattered across 12 replicas, each re-prefilling the full history.
*Fix:* Session-affinity + cache-aware routing blended with load. Hit rate returned to ~70%, TTFT dropped below the original, and 3 replicas became unnecessary.
*Lesson:* At scale, **routing is a cache-management decision**.

### Case 2 — "FP8 is slower than BF16"
*Situation:* After FP8 quantization, decode at batch 1 was 10% slower.
*Diagnosis:* The engine fell back to a generic dequantize-then-GEMM path for this architecture's unusual hidden size; the fast FP8 kernels were not selected. Nsight Compute showed 35% of peak bandwidth.
*Fix:* Upgraded the engine version with tuned kernels for that shape; result 1.7× faster than BF16.
*Lesson:* A format is only as fast as the kernel that runs it. **Profile before concluding.**

### Case 3 — "p99 ITL violates SLO once a minute"
*Situation:* Smooth streaming, except periodic 600 ms stalls.
*Diagnosis:* RAG customers sent 60K-token documents; prefill wasn't chunked (feature disabled by a stale config). Each long prefill blocked all decodes.
*Fix:* Enabled chunked prefill with a 4K-token budget; routed >32K prompts to a dedicated long-context pool.
*Lesson:* Tail latency is usually caused by **heterogeneity** — isolate or chunk outliers.

### Case 4 — "Speculative decoding made the batch API slower"
*Situation:* EAGLE speculation gave 2.3× lower latency for interactive traffic but reduced throughput on the shared batch-processing deployment by 15%.
*Diagnosis:* Batch deployment ran at batch sizes > 200 — compute-bound, so rejected draft tokens wasted FLOPs.
*Fix:* Dynamic speculation disabled above a batch-size threshold; separate configs per traffic class.
*Lesson:* Optimizations are **regime-dependent**. Always test at real operating points.

### Case 5 — "Outputs differ between staging and production"
*Situation:* Greedy outputs for a test suite differed in ~3% of prompts.
*Diagnosis:* Production ran larger batches → different GEMM split-K / attention tiling → different float rounding → divergent argmax on near-ties.
*Fix:* Accept tolerance-based comparison for regression tests; for the RL pipeline needing exact reproducibility, enabled batch-invariant kernels on dedicated replicas.
*Lesson:* **Floating point is not associative.** Define what "correct" means up front.

### Case 6 — Reasoning model launch blows the capacity plan
*Situation:* A new reasoning model averaged 3,800 output tokens vs. 450 for the previous model. KV utilization pinned at 100%, preemptions soared, cost per request rose 7×.
*Fix:* FP8 KV cache, MTP-based speculative decoding, migrating to higher-HBM GPUs, prefill/decode disaggregation for the decode-heavy mix, and a reasoning-effort parameter exposed to customers.
*Lesson:* Model changes are capacity events. **Co-plan with research teams** before launches.

## 15.4 Architecture review checklist

When reviewing an inference design, ask:

**Workload**
- [ ] Input/output length distributions, arrival patterns, cache-reuse structure known?
- [ ] SLOs defined per traffic class, with goodput as the target metric?

**Model & engine**
- [ ] Precision/quantization chosen with evals? KV cache dtype?
- [ ] Parallelism chosen by analysis + benchmark? Smallest config meeting latency?
- [ ] Scheduler settings (batch limits, chunked prefill budget, priorities) tuned on realistic traces?
- [ ] Speculative decoding evaluated at operating batch sizes?

**System**
- [ ] Routing: load + cache aware? Session affinity?
- [ ] Admission control, rate limits, load shedding, fallbacks?
- [ ] Autoscaling signals, cold-start time, warm capacity?
- [ ] Failure handling: GPU faults, engine hangs, mid-stream failures, multi-node failure domains?

**Operations**
- [ ] Metrics at service, engine and hardware layers; traces end-to-end?
- [ ] Release process: eval gates, shadow, canary, rollback?
- [ ] Cost attribution and $/1M-token tracking?
- [ ] Security: tenant isolation of caches, data retention, logging policies?

## 15.5 Making decisions under uncertainty

- **Estimate first, benchmark second, ship third.** Back-of-envelope models catch 80% of bad ideas in minutes.
- **Prefer reversible decisions** (engine flags, routing policies) quickly; slow down on irreversible ones (hardware purchases, multi-year contracts, custom engine forks).
- **Build vs. contribute upstream**: forking an engine gives speed now and a merge tax forever. Contribute upstream when possible.
- **Beware benchmark theater**: vendor and paper numbers use favorable workloads. Re-measure on yours.
- **Keep a performance regression suite** in CI: fixed traces, fixed hardware, alert on >3–5% regressions.

## 15.6 Leading an inference team

- **Set clear north-star metrics**: goodput per dollar at SLO, availability, quality parity.
- **Create shared tooling**: standard benchmark harness, trace replayer, dashboards, eval gates. Teams that can measure quickly improve quickly.
- **Write design docs** with explicit trade-offs and back-of-envelope numbers.
- **Mentor through reviews**: ask "what's the bottleneck?" and "what number would prove this?" rather than giving answers.
- **Partner across boundaries**: research (model architecture choices like GQA/MLA/MTP drastically change serving cost — get involved early), product (SLO and pricing), infra/SRE (capacity, on-call), finance (GPU contracts).
- **Own on-call quality**: runbooks for every alert, blameless postmortems, fix classes of problems not instances.

## 15.7 Staying current

The field changes monthly. Habits:
- Follow release notes of vLLM, SGLang, TensorRT-LLM, FlashInfer, FlashAttention, PyTorch.
- Read systems papers (OSDI, SOSP, MLSys, NSDI, EuroSys, arXiv cs.DC/cs.LG).
- Reproduce one new technique per quarter on your own workload.
- Keep your mental model grounded in **first principles** — bytes moved, FLOPs, bandwidth, latency, queues. Techniques change; the physics doesn't.

## Key takeaways

- Debug top-down with numbers: symptom → layer → hypothesis with estimate → measurement → fix.
- Most production surprises come from **workload heterogeneity, cache locality, regime-dependent optimizations, and model changes**.
- Senior impact is judgment: choosing what to optimize, setting up measurement, and aligning research, product and infrastructure.

## Exercises

1. Write a postmortem for one of the case studies as if it happened to your team, including timeline, impact, root cause, and action items.
2. Run the architecture review checklist against a system you operate. Which items are missing?
3. Build a CI performance-regression job: fixed trace, fixed model, alert if goodput drops >5%.
