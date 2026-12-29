---
title: "Register spills and cross-warp barrier fixes in SM120 attention backward"
---

# Register spills and cross-warp barrier fixes in SM120 attention backward

When a CUDA kernel runs slower than expected, occupancy is usually the first number people check. On three Blackwell SM120 scaled dot-product attention backward fixes I landed in `NVIDIA/cudnn-frontend`, occupancy never changed at all. It sat at `18.7%` before and after on `d256`, and at `4.17%` before and after on `d512`.

Despite that, fused `d256` backward became 1.12×–1.19× faster, and wide `d512` backward became 6.97×–8.04× faster. While validating the first patch, I also ran `compute-sanitizer --tool synccheck` and turned up 384 pre-existing barrier errors that `racecheck` had not reported.

All measurements below were run on an RTX 5070 Laptop GPU (`sm_120`, cc 12.0) with CUDA 13.5 (`dsl_cuda 13.4`), cuDNN `92600`, PyTorch `2.15.0+cu132`, and CUTLASS DSL `4.8.1`. (`LDL`/`STL` are local-memory loads and stores; Tensor SOL is Nsight Compute Tensor Core speed-of-light throughput.)

## Why occupancy stayed flat while the kernel slowed down

Occupancy only tells you how many warps can reside on an SM at once. It does not tell you whether those warps are issuing Tensor Core math or waiting on memory. When a kernel asks for more registers than the hardware budget allows, the compiler moves the extra state into thread-local memory. The code still compiles and runs without a warning, and the warp count often stays the same. Meanwhile, those `LDL` and `STL` accesses travel through L1, L2, and DRAM, which pushes up long-scoreboard stalls and lowers Tensor SOL.

Nsight Compute `2026.4.1` made the spill traffic easy to spot once I looked at the local-memory counters:

| Kernel | Reason for register overflow | Local L1 traffic | Stack frame |
|---|---|---:|---:|
| Fused `d256` | All 16 `V` chunks held in registers; only 4 overlap `sdS`/`sP` | 13.23 GB (causal) / 29.14 GB (non-causal) | 152 B |
| Wide `d512` / `d576x512` | `K`/`V` fragments kept live alongside the full `dQ` accumulator | 143.58 GB (`d512`) / 145.91 GB (`d576x512`) | 4,024 B / 4,664 B |

With that much traffic going through local memory, tuning tile launch order or scheduling would not help much. The first thing to fix was how much state stayed live in registers at the same time.

## Keeping only overlapping `V` chunks in registers for `d256`

Once local memory stood out as the main cost, I checked which tensors were actually live during the busiest part of `python/cudnn/sdpa/bwd/kernels/sm120/f16_fused/kernel.py`. The kernel was holding all 16 `V` chunks in registers, even though only the first 4 overlap with `sdS` and `sP`. The other 12 did not need to be in registers until GEMM 2, so keeping them live just consumed 48 extra registers per thread:

```text
Before:  V[0..3] V[4..15] live in regs with sdS, sP -> 152 B stack
After:   V[0..3]          live in regs with sdS, sP
                 V[4..15] read from SMEM in GEMM 2  -> 0 B (-48 regs)
```

Keeping only `V[0..3]` in registers cleared the main spill. On a later CUTLASS DSL `4.9.0` re-check (separate from the `4.8.1` baseline above), an 8 B stack frame still remained until I moved role-specific setup after `setmaxregister`. With the stack frame down to zero, I removed the kernel's `160 B` spill allowance from `test/python/sdpa/frost/test_frost_no_spill_host_only.py`, so future spills now fail CPU-only CI instead of going unnoticed.

I benchmarked the change with `benchmark_single_sdpa.py --sdpa_backend cudnn_oss` at `B=2, S=4096, Hq=32, Hkv=8` (bf16 unless noted). The runs used ABBA ordering, which interleaves baseline and patched measurements to reduce clock and thermal drift. Dashes mark configurations where I did not capture a separate single-launch Nsight Compute profile:

| Mode | ABBA latency | Speedup | Local L1 | `LDL` / `STL` | Tensor SOL | Long scoreboard |
|---|---:|---:|---:|---:|---:|---:|
| causal bwd | 45.08 → 40.31 ms | 1.12× | 13.23 → 0.00 GB | 80.97M / 9.44M → 0 / 0 | 79.2% → 89.7% | 9.3% → 0.4% |
| non-causal bwd | 87.05 → 74.32 ms | 1.17× | 29.14 → 0.00 GB | 155.22M / 30.28M → 0 / 0 | 74.4% → 90.8% | 9.8% → 1.3% |
| causal fp16 bwd | 45.22 → 38.04 ms | 1.19× | — | — | — | — |
| causal `fwd+bwd` | 63.32 → 53.65 ms | 1.18× | — | — | — | — |

As a control, the non-spilling `d128` causal kernel stayed virtually unchanged at `19.83 → 19.86 ms` (1.00×, 91.7% Tensor SOL).

## Streaming `K` and `V` for wider heads

The same counter pattern appeared more severely on the wider shapes in `python/cudnn/sdpa/bwd/kernels/sm80/f16_two_subgroup/kernel.py`, which SM120 still dispatches to for head dimensions above 256. Keeping the `K`/`V` fragments live alongside the full `dQ` accumulator exceeded the register budget by so much that the compiler gave up on fitting them on-chip, clamping both `d512` and `d576x512` to 40 registers per thread and spilling more than 4 KB to the stack.

To bring those shapes back inside the register budget, the patch streams `K` and `V` from shared memory instead of holding full fragments live, and it computes `dQ` in 16-column strips so the deterministic reduction order stays the same. It also sets `min_blocks_per_mp=1`, which prevents CUTLASS DSL `4.8.0` and `4.8.1` from capping deterministic `d512` at 168 registers.

Once the stack frames dropped to zero, runtime fell sharply across every wide configuration I tested:

| Shape | `S` | Mode | Baseline | Patched | Speedup |
|---|---:|---|---:|---:|---:|
| `d512` | 4096 | causal bwd | 2,870.80 ms | 412.07 ms | 6.97× |
| `d512` | 2048 | non-causal bwd | 1,338.89 ms | 166.51 ms | 8.04× |
| `d512` | 2048 | causal fp16 bwd | 710.26 ms | 103.67 ms | 6.85× |
| `d512` | 1024 | det causal bwd | 92.73 ms | 25.85 ms | 3.59× |
| `d512` | 2048 | THD causal bwd | 742.70 ms | 106.73 ms | 6.96× |
| `d576x512` | 2048 | causal `fwd+bwd` | 711.05 ms | 123.79 ms | 5.74× |

In Nsight Compute at `S=1024`, bf16 causal `d512` went from 40 to 218 registers per thread (higher register usage is the win here, because once live state fit back in the budget the compiler stopped clamping registers and force-spilling to local memory). DRAM traffic dropped 30.0× (`16.96 → 0.57 GB`), Tensor SOL rose from `5.39%` to `23.60%` (4.38×), and long-scoreboard stalls fell from `79.1%` to `20.4%`. `d576x512` followed the same trend: registers rose from 40 to 246, DRAM traffic dropped 26.0× (`19.81 → 0.76 GB`), Tensor SOL went from `5.88%` to `23.23%`, and stalls fell from `77.0%` to `19.3%`.

## Fixing the `synccheck` errors caught during validation

After the spills were gone, I ran the compute sanitizers on the `d256` fix. `racecheck` came back clean with zero hazards, which is often where people stop. Running `synccheck` afterward turned up a different issue: 384 pre-existing barrier errors on threads `256–287` on `develop` (`0bc0be6`).

All three problems I found involved warp-specialized roles sharing low-level primitives without matching their actual control flow:

```text
producer warps ──┐
                 ├─> aligned bar.sync (384 synccheck errors)
compute warps  ──┘
```

```python
# Before (bprop_chain_f16.py)
cute.arch.barrier(barrier_id=2, number_of_threads=self.threads_pipeline)

# After
named_barrier_sync_unaligned(2, self.threads_pipeline)
```

An aligned `bar.sync` assumes participating threads reach it from the same instruction site. Because producer and compute warps follow different branches, those cross-role subset barriers (`(3, 288)`, `(4, 288)`, `(5, 288)` in `f16_fused/kernel.py`; `(2, 160)`, `(2, 288)` in `bprop_chain_f16.py`) need `named_barrier_sync_unaligned`. Fixing only `f16_fused/kernel.py` immediately exposed a second 384-error `synccheck` failure in `SM120DetDqGemmKernel`, so I updated `bprop_chain_f16.py` in the same pull request.

Two nearby issues needed fixing at the same time:

- Generic-proxy reads of `sQ`, `sdO`, `sK`, and `sDS` do not automatically order against async TMA writes into those shared-memory stages. Each stage release now emits `fence.proxy.async.shared::cta` before handing the stage back to TMA refill.
- The service warpgroup (warps `8..11`) had split `USETMAXREG.DEALLOC` across two sites. Hoisting `setmaxregister(24, DECREASE)` to one collective site before loader dispatch restored a single uniform deallocation.

On the unpatched baseline, `test_sdpa_bwd_sm120_barriers_host_only.py` failed all 10 checks; after the barrier fix, all 10 passed. Across 7 FP16 and BF16 configurations (causal, non-causal, atomic, deterministic split, and deterministic relay), `synccheck`, `memcheck`, and `racecheck` each reported zero errors and zero hazards. A warm-refill stress run also executed 24,000 warm and poisoned launches across 4 shapes with zero mismatches, whereas the unsafe control failed 200 out of 200.

---

*Reference: [`NVIDIA/cudnn-frontend#3814`](https://github.com/NVIDIA/cudnn-frontend/pull/3814), [`#3815`](https://github.com/NVIDIA/cudnn-frontend/pull/3815), and [`#3829`](https://github.com/NVIDIA/cudnn-frontend/pull/3829).*
