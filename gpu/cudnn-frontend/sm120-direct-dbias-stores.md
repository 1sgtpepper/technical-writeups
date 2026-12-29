---
title: "Writing per-batch SM120 dBias directly without FP32 scratch"
---

# Writing per-batch SM120 `dBias` directly without FP32 scratch

At `B=1, H=8, S=4096`, SM120 attention backward in `NVIDIA/cudnn-frontend` allocated `512 MiB` of FP32 scratch just to run `red.global.add.f32` atomics on a per-batch `dBias` tensor where every element had exactly one writer.

When attention bias is broadcast across a batch (`bias_batch == 1` with `B > 1`), multiple batches accumulate into the same `dBias` element, so an FP32 atomic reduction is genuinely required. When bias is per-batch (`bias_batch == B`), each element is written once. SM120 previously took the atomic path for both: zero an FP32 scratch buffer, emit `red.global.add.f32`, and run `convert_dbias_kernel` afterward.

For `bias_batch == B`, writing `dBias` directly in the output dtype eliminates the scratch buffer, the atomic reductions, and the conversion kernel, and skips `_zero_bias` whenever no mask can skip tiles. One numerical detail mattered: `red.global.add.f32` flushes subnormal FP32 values to zero, so direct stores round through `add.rn.ftz.f32` to `+0` to match it for both half and FP32 outputs. Scalar `STG.E.U16` and `STG.E` match the 2-byte and 4-byte alignment guaranteed by the binder.

In `SM120FusedMultiHeadAttentionFP16Backward` (BF16 `D=128` per-batch `dBias`), the SASS drops every global atomic:

```text
# before (16 REDG instructions; FP32 scratch + convert_dbias_kernel)
REDG.E.ADD.F32.FTZ.RN.STRONG.GPU desc[UR22][R198.64], R194

# after (half: 0 REDG, 16 STG.E.U16; fp32: 0 REDG, 16 STG.E)
F2FP.BF16.F32.PACK_AB R185, RZ, R192
STG.E.U16 desc[UR22][R194.64], R174
```

Per-batch half backward dropped 47.6%–53.2% in latency (end-to-end MHA block 28.2%–30.0% faster), with 32–512 MiB less workspace. Per-batch FP32 backward dropped 33.0% (dense) and 18.1% (causal). Broadcast bias keeps the existing FP32 atomic reduction and `convert_dbias_kernel`.

---

*Reference: [`NVIDIA/cudnn-frontend#3871`](https://github.com/NVIDIA/cudnn-frontend/pull/3871).*
