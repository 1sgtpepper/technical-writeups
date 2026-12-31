---
title: "Launching causal SM120 deterministic dQ tiles longest-first"
---

# Launching causal SM120 deterministic `dQ` tiles longest-first

In causal `SM120DetDqGemmKernel`, the amount of key/value work each query tile performs grows linearly with `q_block`. The old launch grid `(num_q_tiles, H_q, B)` launched `q_block = 0` first and left the heaviest tiles for the end, after other SMs had already drained:

![Illustrative 3-SM wave packing comparing shortest-first tail imbalance against longest-first scheduling](../../assets/figures/sm120-causal-dq-wave-packing.svg)

For causal launches with `num_q_tiles <= 65535`, switching the grid to `(H_q, B, num_q_tiles)` with reversed `q_block = num_q_tiles - 1 - z` schedules the heaviest query tiles first across all heads and batches. Ascending KV accumulation order, workspace size, and non-causal launches stay unchanged. Keeping `cutlass.range(num_kv_blocks, unroll=1)` on the compute loop prevents LLVM from unrolling across cross-role barrier 2.

CTA-ID reads in `SM120DetDqGemmKernel` (BF16 `D=128` causal) swap axes directly:

```text
# before: grid = (num_q_tiles, H_q, B)
S2UR UR19, SR_CTAID.X   # q_block
S2UR UR13, SR_CTAID.Z   # batch
S2UR UR20, SR_CTAID.Y   # q_head

# after: grid = (H_q, B, num_q_tiles), q_block = num_q_tiles - 1 - z
S2UR UR5,  SR_CTAID.Z   # q_block (reversed)
S2UR UR13, SR_CTAID.Y   # batch
S2UR UR20, SR_CTAID.X   # q_head
```

In `nsys`, `SM120DetDqGemmKernel` itself dropped 26.9%–29.6%. End-to-end causal backward via `benchmark_single_sdpa.py --sdpa_backend cudnn_oss` dropped 3.3%–8.8% (custom CUDA Graph ABBA 1.2%–8.0% across 8 shapes), with 0.0% change on the dense control and one fewer register on SM120 `D=128` (`167 → 166`, `STACK:0`).

---

*Reference: [`NVIDIA/cudnn-frontend#3872`](https://github.com/NVIDIA/cudnn-frontend/pull/3872).*
