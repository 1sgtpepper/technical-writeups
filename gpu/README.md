---
title: "GPU"
---

# GPU

- [`cudnn-frontend`](cudnn-frontend/sm120-fp8-mxfp8-cp-async-ldmatrix.md) — Replacing single-warp SM120 FP8 and MXFP8 attention backward with tiled `cp.async` and `ldmatrix`
- [`cudnn-frontend`](cudnn-frontend/sm120-fp8-nonreciprocal-s-scaling.md) — Why reciprocal scale tests hid an FP8 attention backward bug
- [`cudnn-frontend`](cudnn-frontend/sm120-fwd-register-release-and-kv-reuse.md) — Ordering hazards in warp-specialized SM120 forward attention
- [`cudnn-frontend`](cudnn-frontend/sm120-direct-dbias-stores.md) — Writing per-batch SM120 `dBias` directly without FP32 scratch
- [`cudnn-frontend`](cudnn-frontend/sm120-causal-dq-longest-first.md) — Launching causal SM120 deterministic `dQ` tiles longest-first
- [`cudnn-frontend`](cudnn-frontend/sm120-register-spills-and-barriers.md) — Register spills and cross-warp barrier fixes in SM120 attention backward
- [`triton`](triton/tmem-selected-descriptor-liveness.md) — When two analyses disagree about `arith.select` in Triton's TMEM allocator
- [`cutlass`](cutlass/blackwell-gqa-scratch-and-mailbox-races.md) — Two independent synchronization races in Blackwell low-latency GQA
- [`cccl`](cccl/tested-cuda-docs-cccl.md) — Keeping C++ and CUDA documentation examples compiled with `literalinclude`

[Back to index](../README.md)
