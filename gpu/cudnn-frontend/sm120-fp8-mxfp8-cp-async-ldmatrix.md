---
title: "Replacing single-warp SM120 FP8 and MXFP8 attention backward with tiled cp.async and ldmatrix"
---

# Replacing single-warp SM120 FP8 and MXFP8 attention backward with tiled `cp.async` and `ldmatrix`

The first SM120 backward kernels for per-tensor FP8 and MXFP8 in `NVIDIA/cudnn-frontend` ran with a single warp reading straight from global memory. On per-tensor FP8, Tensor Cores stayed active only 25%–32% of the time and `D=512` sliding-window backward spilled up to `220.46 MB` of local loads and `156.24 MB` of local stores (slow enough to lose to BF16 on every shape I tested). On MXFP8, Tensor Core activity dropped to 10%–13%, with up to `1,465.39 MB` of local loads and `491.06 MB` of local stores on `d256_qwen35`.

Replacing both with 8-warp shared-memory-tiled kernels built around `cp.async`, XOR-swizzled `ldmatrix.m8n8.x4.b16`, and transposed `ldmatrix.m16n16.x2.trans.b8` (`LDSM.8.MT1616`) cleared every stack and local spill across all compiled main kernels. Locked-clock speedups reached 3.17×–5.64× on per-tensor FP8 and 2.91×–5.39× on MXFP8 on an RTX 5070 Laptop (`3.71×–7.59×` and `2.95×–5.59×` warm on RTX PRO 6000).

## Shared tile geometry and keeping registers clear

Each CTA owns the full head dimension `D` and picks tile dimensions based on width: `(W_M=2, W_C=4, TILE_N=64)` for `D_QK <= 128`, and `(2, 4, 32)` for `D_QK > 128`. On per-tensor FP8, the `cp.async` copy width matches head-dimension alignment: 16 bytes (`CG`) when `D % 16 == 0`, and 8 bytes (`CA`) when `D % 16 == 8`.

For the transposed `dQ`/`dK`/`dV` matrix multiplies, the kernel loads the operand directly in column-major layout with 8-bit transposed `ldmatrix`:

```python
av = nvvm.ldmatrix(a_ptr, 4, nvvm.MMALayout.ROW)
bv = nvvm.ldmatrix(
    b_ptr, 4, nvvm.MMALayout.COL,
    shape=nvvm.LoadShape.M16N16,
    src_format=nvvm.LoadSrcFormat.B8,
)
```

To keep all 8 warps from spilling, I moved three pieces of work out of the inner loop:

- On `dK`/`dV`, `lse` and `delta` are staged once per partner tile in `sLD`.
- Loop-invariant scaling constants (`log2e`, `score_scale_log2`, and `delta_scale` on FP8; `log2e` and `scale_log2` on MXFP8) are hoisted above the softmax loop.
- On per-tensor FP8, epilogue-only scalar loads wait until after the mainloop.

Together, that keeps all 28 compiled FP8 main kernels and all 14 MXFP8 main kernels at `STACK=0` and `LOCAL=0`.

## Fitting MXFP8 block scales inside shared memory

MXFP8 attaches `F8_128x4` block scales to each operand, which would blow past shared memory if every tile kept its own copy. Instead, the kernel reuses partner-tile storage across two phases:

```text
Phase A:  Q/dO  -> qt/dot     |  sSFOtherA/B -> sf_qt/sf_dot
            |-- mb_empty[0] --|
Phase B:  K/V   -> kt         |  sSFOtherA/B -> sf_kt
            |-- mb_empty[1] --|  (next iteration)
```

For the cross-warp `sMax` and `sf_ds` reduction per 32-key block, generalizing `warps_per_k32 = 32 // n_w` and indexing `sf_ds[r * k32_steps + k32_idx]` keeps the `(2, 4, 64)` tile (`n_w=16, k32_steps=2`) identical to the baseline block-scaling math.

## Proving shared-memory refills cannot outrun `ldmatrix`

Reusing shared memory between `cp.async` fills and `ldmatrix` reads only holds if every lane finishes reading before the next copy begins. Both kernels reuse `consume_then_arrive` and `release_zero` from `cudnn.frost.tile_dsl.consume`, tying one final accumulator word per independent `m16n8` chain to the `mbarrier.arrive` site with `mbarrier_init(..., nt)` and unpredicated arrives.

On per-tensor FP8, those barriers gate refills of `sOtherA`, `sOtherB`, `sdS`, and `sP`. On MXFP8, `mb_empty[0]` and `mb_empty[1]` gate the Phase A/B handoffs above.

Rather than trusting runtime luck, both test files (`test_sdpa_bwd_fp8_sm120.py` and `test_sdpa_bwd_mxfp8_sm120.py`) walk the generated PTX def-use chains. They assert that every `mbarrier.arrive` depends on both a kernel-parameter mask and the stage loads (`ldmatrix` or `ld.shared`).

On hardware, `compute-sanitizer` reported zero errors and zero hazards across all 7 head dimensions under `memcheck`, `racecheck`, and `synccheck`. Warm-refill stress runs logged `0/150` mismatches warm and `0/150` poisoned on RTX 5070 Laptop (`0/200` on RTX PRO 6000), while the unsafe control failed `200/200`.

| Metric | Per-tensor FP8 | MXFP8 |
|---|---:|---:|
| Main kernel spills (`cuobjdump`) | `STACK=0, LOCAL=0` (28 kernels) | `STACK=0, LOCAL=0` (14 kernels) |
| Bit-identical goldens / parity | 6/6 goldens | 33/33 tensors vs `origin/develop` |
| Locked-clock speedup (RTX 5070 Laptop) | 3.17×–5.64× | 2.91×–5.39× |
| Warm speedup (RTX PRO 6000) | 3.71×–7.59× | 2.95×–5.59× |

---

*Reference: [`NVIDIA/cudnn-frontend#4169`](https://github.com/NVIDIA/cudnn-frontend/pull/4169) (per-tensor FP8) and [`#4170`](https://github.com/NVIDIA/cudnn-frontend/pull/4170) (MXFP8).*
