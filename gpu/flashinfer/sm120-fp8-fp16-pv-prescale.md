---
title: "Doubling SM120 FP8 attention PV throughput with a four-instruction prescale"
---

# Doubling SM120 FP8 attention PV throughput with a four-instruction prescale

On Blackwell SM120, FP8 matrix multiplication with FP16 accumulation (`QMMA.16832.F16.E4M3.E4M3`) runs at twice the peak rate of FP8 with FP32 accumulation (`QMMA.16832.F32.E4M3.E4M3`). In the FP8 TMA forward attention kernel (`SM120FusedMultiHeadAttentionFP8ForwardTMA`), both `QK^T` and `PV` used FP32 accumulation, which left half of the `PV` tensor-core throughput unused.

Moving `PV` to FP16 accumulation looks straightforward until you pick a scale factor for the attention probabilities `P` before converting them to FP8 E4M3FN. A fixed multiplier fails at both ends:

- Scale by `256` and a uniform row multiplied by `V = 448.0` (the maximum finite E4M3FN value) overflows FP16 (`65,504`).
- Leave `P` unscaled at `1x` and small, diffuse probabilities round down to zero in E4M3FN.

I solved that with a per-row, per-tile power-of-two prescale computed in four integer instructions, with no division and no `MUFU.RCP`.

All measurements below were run on an RTX 5070 Laptop GPU (`sm_120`, 36 SMs, driver `620.70.10`) with CUDA `13.5` (`nsys 2026.5.2.448`, `ncu 2026.4.1.0`), PyTorch `2.15.0+cu132`, and `nvidia-cutlass-dsl 4.8.1`.

## Online softmax and FP8 range limits

FlashAttention avoids materializing the full `S x S` attention matrix by looping over K/V tiles one at a time. For each query row, the kernel keeps a running maximum logit `m`, a running normalization sum, and an FP32 output accumulator `o_f32`.

When a new K/V tile arrives, the kernel computes `QK^T`, finds the tile's local row maximum `cur_max`, and forms unnormalized weights `u_k = exp2((s_k - cur_max) * softmax_scale_log2)`. It then rescales the previous `o_f32` if `cur_max > m` and adds the new tile's `P * V` contribution.

To run that loop in FP8 on SM120, `P` and `V` use the E4M3FN format (4 exponent bits, 3 mantissa bits). Its largest finite value is `448.0`, its smallest normal value is `2^-6` (`0.015625`), and its smallest subnormal is `2^-9` (`0.00195`). That narrow low end is why small weights disappear if `P` is left near `1 / N` before casting to FP8.

On the accumulator side, `QK^T` stays in FP32 because raw attention scores feed `exp2` and need wide range. By contrast, `PV` only needs to accumulate inside a single K/V tile before being added into the running FP32 `o_f32`. On SM120, swapping that single-tile `PV` accumulator from FP32 to FP16 (max finite `65,504`) doubles its tensor-core throughput.

## Keeping `P` inside both E4M3FN and FP16 ranges

Within a single K/V tile, every unnormalized weight `u_k` lies in `[0, 1]`, and the sum `tile_sum_u = sum(u_k)` tells me how spread out the row is on that tile. A peaked row has `tile_sum_u` near `1.0`. A completely uniform 128-key tile has `tile_sum_u = 128.0`.

If I multiply every `u_k` by a power-of-two factor `p_scale` such that `p_scale * tile_sum_u <= 128`, two things hold at the same time:

1. The scaled row sum stays small enough that even when every `V` entry equals `448.0`, the worst-case FP16 `PV` accumulator satisfies `((1.0625 * 128) + 0.125) * 448 = 60,984 < 65,504`, leaving headroom for E4M3FN rounding of `P`.
2. Diffuse tiles still fill most of E4M3FN's exponent range instead of collapsing toward zero.

Because `p_scale` is an exact power of two, multiplying by it only shifts the float exponent. A peak weight of `1.0` keeps exact mantissa bits with zero extra quantization error.

## Computing `p_scale` and its inverse in four integer ops

I want `p_scale = 128 / ceil_pow2(max(tile_sum_u, 0.5))` and `inv_p_scale = 1 / p_scale`. Clamping the denominator at `0.5` keeps `p_scale <= 256`, which fits in E4M3FN. In IEEE-754 float32 bits, rounding up to the next power of two and taking its reciprocal reduces to one add, one mask, and two subtractions:

```python
safe_sum = cute.arch.fmax(tile_sum_u, cutlass.Float32(0.5))
return cute.arch.inline_ptx(
    (
        "{\n"
        "  .reg .u32 bits, b, ps_bits, inv_bits;\n"
        "  mov.b32 bits, $2;\n"
        "  add.u32 b, bits, 0x007fffff;\n"
        "  and.b32 b, b, 0x7f800000;\n"
        "  sub.u32 ps_bits, 0x82800000, b;\n"
        "  sub.u32 inv_bits, b, 0x03800000;\n"
        "  mov.b32 $0, ps_bits;\n"
        "  mov.b32 $1, inv_bits;\n"
        "}"
    ),
    write_only_types=[cutlass.Float32, cutlass.Float32],
    read_only_args=[safe_sum],
)
```

Tracing four concrete inputs makes the two magic constants obvious:

| `tile_sum_u` | `b = ceil_pow2` (hex) | `p_scale` | `inv_p_scale` | `p_scale * tile_sum_u` |
|---:|---|---:|---:|---:|
| 0.5 | `2^-1` (`0x3f000000`) | 256.0 | 0.003906 | 128.0 |
| 1.0 | `2^0` (`0x3f800000`) | 128.0 | 0.007812 | 128.0 |
| 1.5 | `2^1` (`0x40000000`) | 64.0 | 0.015625 | 96.0 |
| 128.0 | `2^7` (`0x43000000`) | 1.0 | 1.000000 | 128.0 |

`0x007fffff` is the 23-bit mantissa mask, so adding it pushes any non-exact value into the next exponent before `0x7f800000` clears the mantissa. Subtracting from `0x82800000` (biased exponent `2 * 127 + 7`) computes `128 / b`, and subtracting `0x03800000` (`7 << 23`) computes `b / 128`.

![Comparison of fixed 1x underflow, fixed 256x overflow, and dynamic power-of-two p_scale with IEEE-754 float32 bit math](../../assets/figures/sm120-fp8-pv-prescale-range.svg)

Once the `PV` matmul finishes in FP16, the kernel unpacks pairs of FP16 outputs with `cvt.f32.f16`, multiplies by `tile_scale * inv_p_scale`, and accumulates into the running FP32 `o_regs` via `fma.rn.f32`:

```text
per row in KV tile:
  tile_sum_u -> max(0.5) -> ceil_pow2 -> (p_scale, inv_p_scale)
  P_fp8   = e4m3(u_k * p_scale)
  acc_f16 = QMMA.16832.F16(P_fp8, V_fp8)
  o_f32  += cvt_f32(acc_f16) * (tile_scale * inv_p_scale)
```

## Real prefill latency: why `D=128` wins big and `D=256` wins less

Benchmarking seeded normal FP8 inputs with 8 warmup and 20 timed iterations (unlocked boost clocks) gives 25% to 30% speedups at `D=128`, compared to 9% to 12% at `D=256`:

| Workload shape | Baseline ms (TFLOPS) | Patched ms (TFLOPS) | Speedup |
|---|---:|---:|---:|
| Ragged `B=2 Hq=32/4 S=4096 D=128 c=1` | 3.450 (79.67) | 2.758 (99.67) | 1.25× |
| Ragged `B=2 Hq=32/4 S=4096 D=128 c=0` | 6.447 (85.27) | 4.945 (111.18) | 1.30× |
| Ragged `B=1 Hq=32/4 S=8192 D=128 c=1` | 6.603 (83.26) | 5.117 (107.45) | 1.29× |
| Paged `B=2 Hq=32/4 S=4096 D=128 c=1 p=32` | 3.446 (79.77) | 2.757 (99.70) | 1.25× |
| Ragged `B=1 Hq=24/4 S=4096 D=256 c=1` | 2.540 (81.18) | 2.329 (88.52) | 1.09× |
| Ragged `B=1 Hq=24/4 S=4096 D=256 c=0` | 4.833 (85.31) | 4.332 (95.19) | 1.12× |

In `nsys`, total GPU kernel time across the four causal shapes dropped from `549.84 ms` to `425.40 ms` (-22.6%), while median `cudaLaunchKernelExC` overhead stayed flat (`3.45 us` to `3.58 us`).

The gap between `D=128` and `D=256` shows up immediately in `cuobjdump`:

| Kernel | `REG` | `STACK` (B) | `QMMA.F32` | `QMMA.F16` | `STL+LDL` |
|---|---:|---:|---:|---:|---:|
| `D=128 c=1` | 168 → 168 | 0 → 0 | 384 → 192 | 0 → 192 | 0 → 0 |
| `D=128 c=0` | 168 → 168 | 0 → 0 | 256 → 128 | 0 → 128 | 0 → 0 |
| `D=256 c=0` | 168 → 168 | 72 → 168 | 768 → 384 | 0 → 384 | 38 → 155 |

At `D=128`, converting half the `QMMA.16832` instructions to `.F16` keeps `REG` at `168` and `STACK` at `0`, with zero extra `MUFU.EX2` or `MUFU.RCP` instructions.

At `D=256`, the unified one-shuffle causal `P` packing cuts `PRMT` in half (`96 → 48`) and trims `SHFL` (`190 → 142`). However, the kernel is already sitting against the `168`-register cap, so the live state for prescaling and FP16-to-FP32 scaling pushes `STACK` from `72 B` to `168 B`.

## What the hardware counters show

To verify what actually shifted inside the SM, I captured back-to-back `ncu 2026.4.1.0` profiles at a locked `1.42 GHz` base clock. Locking the clock changes the absolute speedup ratios slightly compared to the boost-clock table above, so I use these numbers for bottleneck attribution only:

| Shape | `math_pipe_throttle` | `issue_active` | Local LD / ST sectors |
|---|---:|---:|---:|
| `D=128 c=1` | 6.88 → 2.49 | 0.19 → 0.33 | 0 → 0 / 0 → 0 |
| `D=128 c=0` | 7.72 → 2.59 | 0.18 → 0.33 | 0 → 0 / 0 → 0 |
| `D=256 c=1` | 8.68 → 4.25 | 0.14 → 0.21 | 836K → 4.76M / 1.17M → 5.17M |
| `D=256 c=0` | 9.78 → 4.56 | 0.13 → 0.20 | 0 → 6.02M / 0 → 6.12M |

On `D=128`, doubling `PV` throughput cuts `math_pipe_throttle` by 64% to 67%, nearly doubles warp issue rate (`0.18–0.19` to `0.33` inst/cycle), and executes zero local-memory operations. The remaining time moves to per-tile FP32 accumulation (`fma` active rises from `~5%` to `~14%`), softmax exponentials (`xu` active rises from `~12%` to `~17%`), and memory throughput (`27%–37%` to `38%–53%`).

On `D=256`, `math_pipe_throttle` still drops by half, but dynamic local traffic climbs into the millions of sectors (`51K → 814K` causal L1 local-load misses) while `short_scoreboard` sits at `1.03–1.35`. That spill pressure eats about half of the potential gain.

That also explains why `D=128` does not approach a 2× end-to-end speedup: `QK^T` remains FP32-accumulated (half of all `QMMA` instructions in the kernel), and softmax `MUFU.EX2` plus per-tile output rescaling stay on the non-matmul path.

## Pinning the two failure modes in tests

The regression tests in `tests/attention/test_sm120_prims_prefill_backend.py` target the exact inputs that break fixed prescaling.

`test_fp16_pv_accum_extreme_v_no_overflow` constructs rows with uniform logits (`tile_sum_u == 128`, forcing `p_scale == 1`) alongside peaked rows (`tile_sum_u == 1.0`, forcing `p_scale == 128`) against extreme `V = 448.0`, confirming the FP16 accumulator never clips.

`test_p_prescale_keeps_diffuse_tail` verifies that small diffuse probabilities survive E4M3FN conversion instead of flushing to zero. `test_p_prescale_intra_tile_and_d256_sink` covers intra-tile masking and `D=256` attention sinks.

---

*Reference: [`flashinfer-ai/flashinfer#10309`](https://github.com/flashinfer-ai/flashinfer/pull/10309) (open PR; head `c9d9f933`).*
