# Appendix B — Formula Cheat Sheet

## Model size and compute

```
Weight memory (bytes)        = P × bytes_per_param
FLOPs per token (forward)    ≈ 2 × P_active                 (+ attention: ≈ 4 × L × d × S_context)
Prefill FLOPs per request    ≈ 2 × P × S_prompt              (+ attention: ≈ 2 × L × d × S_prompt²)
```

## KV cache

```
KV bytes per token           = 2 × L × H_kv × D_head × bytes_per_value
KV bytes per request         = KV_per_token × (S_prompt + S_output)
KV tokens available          = (HBM × util − weights − overhead) / KV_per_token
Max concurrent sequences     ≈ KV tokens available / avg sequence length
```

## Roofline

```
Arithmetic intensity (AI)    = FLOPs / bytes moved
Ridge point                  = peak FLOP/s / peak bandwidth        (H100 BF16 ≈ 295)
Linear layer AI (16-bit wts) ≈ tokens in batch                     (8-bit weights: ≈ 2 × tokens)
Memory-bound time            = bytes / bandwidth
Compute-bound time           = FLOPs / peak FLOP/s
Kernel time                  ≈ max(memory time, compute time)
```

## Decode estimates

```
Decode step time             ≈ (weights/TP + KV_read/TP) / BW  +  comm  +  overhead
Per-user tokens/s            ≈ 1 / step time
Aggregate tokens/s           ≈ batch / step time
Single-user upper bound      ≈ BW / weight_bytes
```

## Latency

```
E2E latency                  = TTFT + TPOT × (N_output − 1)
TTFT                         = queue time + prefill time + network
TPOT                         = (E2E − TTFT) / (N_output − 1)
```

## Utilization

```
MFU = achieved FLOP/s / peak FLOP/s
MBU = (bytes read per step / step time) / peak bandwidth
```

## Queueing

```
Little's law:  concurrency L = arrival rate λ × time in system W
Utilization ρ = λ / μ  (μ = service capacity); latency explodes as ρ → 1
```

## Speculative decoding

```
Expected tokens per target pass  = (1 − α^(γ+1)) / (1 − α)
Speedup ≈ E[tokens] × t_step / (t_verify(γ+1) + γ × t_draft)
```

## Tensor-parallel communication

```
All-reduce time (ring) ≈ 2 × (N−1)/N × message_bytes / link_BW  +  latency
All-reduces per forward (Megatron TP) = 2 × L
Message size per all-reduce (decode) = batch × d × bytes
```

## Cost

```
$ per 1M output tokens = ($/GPU-hour × GPUs per replica) / (tokens per hour per replica at SLO) × 10⁶
Effective cost         = cost at full load / average utilization
Replicas needed        = ceil(peak load / goodput per replica × (1 + headroom)) + redundancy
```

## Quick reference numbers (approximate)

| Item | Value |
|---|---|
| H100 SXM | 80 GB, 3.35 TB/s, ~989 BF16 TFLOPS, ~1979 FP8 TFLOPS |
| H200 | 141 GB, 4.8 TB/s |
| B200 | ~180–192 GB, ~8 TB/s |
| MI300X | 192 GB, 5.3 TB/s |
| A100 80GB | 2.0 TB/s, 312 BF16 TFLOPS |
| NVLink (H100) | ~900 GB/s bidirectional per GPU |
| PCIe Gen5 x16 | ~64 GB/s per direction |
| Kernel launch overhead | ~5–10 µs |
| Llama-3.1-8B KV (BF16) | 128 KiB / token |
| Llama-3.1-70B KV (BF16) | 320 KiB / token |
| Tokens per English word | ~1.3 |
