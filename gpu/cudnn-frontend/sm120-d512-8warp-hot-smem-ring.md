---
title: "Reversing Phase B to reuse hot shared memory in 8-warp SM120 D=512 backward"
---

# Reversing Phase B to reuse hot shared memory in 8-warp SM120 `D=512` backward

Even after I eliminated register spills on the SM120 wide-head attention backward path (`D=512` and DeepSeek-V3/MLA-style `576x512`), performance stayed far below what the hardware can do. On causal BF16 `B=1, Hq=8, Hkv=2, S=2048`, a single backward call still took `19.5968 ms` at a locked clock, ran 6 separate kernel launches, and allocated `67,174,400 B` of scratch workspace.

The bottleneck was no longer spilling. Dense SM120 wide graphs still dispatched to an inherited SM80 two-warp `16x16` kernel.

Because `68.10 KB` of dynamic shared memory already limits SM120 (`101,376 B` opt-in SMEM/SM) to 1 CTA per SM, only 2 warps (`4.16%` active warps) could ever occupy each SM. Tensor Core cycles stalled at `24.74%`, and shared memory hit `1,056,768` load and `1,056,768` store bank conflicts.

All SM120 measurements below come from an RTX 5070 Laptop GPU (`cc 12.0`, 36 SMs, `8151 MiB`) with CUDA `13.5` (`nsys 2026.5.2`, `ncu 2026.4.1`), cuDNN `9.26.0`, PyTorch `2.15.0+cu132`, and `nvidia-cutlass-dsl 4.8.1`.

Cross-architecture parity checks ran on Modal `A100 80GB PCIe`, `H100 80GB HBM3`, and `B200` GPUs.

## Why wide-head backward hits a wall on SM120

Scaled dot-product attention backward computes gradients `dQ`, `dK`, and `dV` from `Q`, `K`, `V`, `dO`, and the forward softmax log-sum-exp. First, a small pre-pass computes `delta = rowsum(dO * O)` once per query row. Then the main backward loop processes tile pairs `(own, other)` in two phases over the head dimension `D`:

- Phase A recomputes attention scores `S = Q K^T`, probabilities `P`, and `dS = P * (dO V^T - delta)`.
- Phase B multiplies `dS` and `P` against the partner tile (`K`/`V` for `dQ`, or `Q`/`dO` for `dK`/`dV`) to accumulate the gradients.

At `D=128`, a whole pair of tiles fits comfortably inside shared memory.

At `D=512` (used by Gemma-4-style global attention) or `D_QK=576, D_V=512` (used by DeepSeek-V3 MLA), holding all four tile buffers (`sOwnA`, `sOwnB`, `sOtherA`, `sOtherB`) at once requires `128–136 KB`.

SM120 has no `tcgen05` tensor memory (unlike B200/SM100) and caps opt-in dynamic shared memory at `101,376 B` per SM. The kernel cannot keep the entire partner tile resident, so it has to stream it in chunks.

The previous dense SM120 fallback used an SM80 two-warp `16x16` kernel that hit that shared-memory wall with 1 CTA per SM and 2 warps active. Because it also relied on atomic scratch reductions, each backward call launched 6 kernels: `_zero_regions`, `_do_dot` (`delta`), `_bprop`, `_unpermute_dq`, and two `_dkv_reduce` passes.

## Step 1: 8 warps, fixed row ownership, and half the launches

I replaced the dense SM120 wide backward path with `python/cudnn/sdpa/bwd/kernels/sm120/d512_half/kernel.py`, splitting the work into two kernels: a small `delta_half_kernel` pre-pass and an 8-warp (`2x4`) `32x32` `bwd_wide_8warp_kernel` launched once for `dK`/`dV` and once for `dQ`.

That layout fixes three things at once before any loop-schedule tuning:

- Going from 2 warps to 8 quadruples active warps per SM (`4.16%` to `16.67%`) at the same 1 CTA/SM limit.
- Fixed row ownership and ascending `(rh, other, K-step)` MMA order remove all global atomics, which eliminates zeroing and reduction passes and cuts kernel launches per call from 6 to 3.
- Workspace drops to the `delta` tensor alone (`65,536 B` at `S=2048` instead of `67.17 MB`).

That first integrated 8-warp version (`v2`) already cut locked-clock latency from `19.5968 ms` to `7.2880 ms` (2.69×) and lifted Tensor Core cycles to `70.31%` on `dK`/`dV` and `67.74%` on `dQ`.

## Step 2: Reversing Phase B to reuse hot shared memory

Each iteration of `bwd_wide_8warp_kernel` runs two passes over the head dimension `D` in chunks of 64: Phase A computes scores and probabilities (`S`, `P`, `dS`), and Phase B computes the gradient matmuls (`dK`/`dV` or `dQ`).

Since all four tile buffers do not fit in `101,376 B` of shared memory, the kernel streams partner-tile chunks (`dc = 0 .. d_chunks - 1`) through a 3-slot shared-memory ring (`<= 94,464 B` at `D=512`, `<= 98,560 B` at `576x512`).

In `v2`, Phase B walked chunks forward starting at `dc = 0`. That immediately evicted the last 3 chunks that Phase A had just loaded into the ring (`dc = 5, 6, 7` at `D=512`).

Walking Phase B in reverse flips that waste into free cache hits. At `D=512` (8 chunks), Phase A exits with `dc = 5, 6, 7` still sitting intact in slots `2, 0, 1`:

![3-slot shared-memory ring at D=512 showing Phase A exit chunks reused across reversed Phase B steps 0 through 7](../../assets/figures/sm120-d512-reverse-phase-b-ring.svg)

The first 3 steps of Phase B consume straight from shared memory with zero global or L1 reload (3 of 8 chunks, or 37.5%, at `D=512`; 3 of 9, or 33.3%, at `576x512`). Meanwhile, starting at `step 1`, each step prefetches `step + 2` into the slot retired by `step - 1`'s `bar.sync`, giving every `cp.async` two steps of latency hiding before it is read.

```python
pb_chunks = cutlass.const_expr(d_chunks_qk if dq else d_chunks_max)
for step in cutlass.range_constexpr(pb_chunks):
    if cutlass.const_expr(step >= 1 and step + 2 < pb_chunks):
        pf_step = cutlass.const_expr(step + 2)
        pf_a = cutlass.const_expr(d_chunks_qk - 1 - pf_step)
        if cutlass.const_expr(pf_a >= 0):
            _stage_half_cp_async(
                sOtherA, oth_a, batch, oth_head,
                other * _TILE, other_live, pf_a * _D_CHUNK, tid,
                cols_elems=_D_CHUNK, d_actual=d_qk,
                cache=nvvm.LoadCacheModifier.CA,
                stage_byte_off=(pf_a % 3) * _STAGE_B,
            )
```

After the prefetch commit, the same loop body consumes `cur_a = d_chunks_qk - 1 - step` from slot `(cur_a % 3) * _STAGE_B` and waits with `cp_async_wait_group(1)` while another prefetch is in flight (or `0` for the final drain).

## Measuring each step

On `B=1, Hq=8, Hkv=2, S=2048` causal BF16, locked-clock `ncu 2026.4.1` isolates the impact of Step 1 (`v2`) and Step 2 (`v3`):

| Variant | Total ms | `dK/dV` tc% | `dQ` tc% | `dK/dV` gld | Spills |
|---|---:|---:|---:|---:|---:|
| Baseline (6 launches) | 19.5968 | 24.74% | (fused) | — | 0 |
| `v2` forward Phase B | 7.2880 | 70.31% | 67.74% | 2.194 GB | 0 |
| `v3` reverse Phase B | 6.6051 | 77.19% | 75.72% | 1.785 GB | 0 |

Reversing Phase B cut global/L1 loads by 18.6% on `dK`/`dV` (`2.194 → 1.785 GB`) and 12.2% on `dQ` (`1.670 → 1.465 GB`), lifting Tensor Core cycles to `77.19%` and `75.72%`. All three kernels stay at `STACK:0` and `LOCAL:0` (`dK`/`dV` uses 208 registers, `dQ` uses 126, `delta_half` uses 20).

Shared-memory loads show zero bank conflicts on both kernels. `dK`/`dV` still retains `42,162` shared-store bank conflicts (`dQ` has 0).

In `nsys` over 3 back-to-back `S=2048` calls (unlocked boost clock), span per call dropped from `11.7463 ms` (18 launches total) to `4.3025 ms` (9 launches total, 2.73× faster, 99.98% GPU busy).

On a full Gemma-4-style BF16 transformer layer (`B=1, Hq=8, Hkv=2, d_model=4096, d_ff=11008`):

| Workload | Baseline bwd (ws) | `v3` bwd (ws) | Speedup |
|---|---:|---:|---:|
| `d512` `S=2048` | 11.461 ms (67.17 MB) | 4.812 ms (65.5 KB) | 2.38× bwd |
| `d512` `S=4096` | 55.042 ms (134.35 MB) | 17.488 ms (131.1 KB) | 3.15× bwd |
| `d512` `S=8192` | 250.861 ms (268.70 MB) | 75.839 ms (262.1 KB) | 3.31× bwd |
| `d576x512` `S=2048` | 13.281 ms (73.47 MB) | 5.186 ms (65.5 KB) | 2.56× bwd |
| `d576x512` `S=4096` | 59.042 ms (146.93 MB) | 18.964 ms (131.1 KB) | 3.11× bwd |

At `S=8192`, cutting `175.0 ms` from backward turns into a `1.36x` speedup on the entire transformer layer, even with laptop TDP nudging the non-attention ops from `315.8 ms` to `337.5 ms`.

## Why this stays scoped to SM120

To check numerical parity and decide whether dispatch should widen beyond SM120, I ran the same kernel on Modal `A100`, `H100`, and `B200` instances. All three matched the reference within `0.0032–0.0043`.

On `B200` (`SM100`), however, `cudnn_fe 1.35.1`'s default `tcgen05` `role_split` plan runs `(512, 512)` in `0.22 / 0.63 / 1.92 ms` at `S=2048 / 4096 / 8192` (using `167.8–2,282.0 MB` of workspace). That beats this `mma.sync` kernel's `1.62 / 4.05 / 14.73 ms` by 6× to 7.7×, so dispatch stays strictly on SM120.

## Catching a cache bypass before submission

Before opening the pull request, I tested persistent `compiled_cache` behavior in a fresh process. Both launches returned `bypassed: 2`, which meant every new process would recompile from scratch instead of hitting the cache.

The cause was a missing `FROST_SOURCE_DIGEST` export in `d512_half/kernel.py`, which made `template_key()` return `None`. Exporting a hash of `kernel.py` and `host.py` fixed keying:

```python
FROST_SOURCE_DIGEST = hashlib.sha256(
    Path(__file__).read_bytes()
    + (Path(__file__).parent / "host.py").read_bytes()
).hexdigest()[:16]
```

Fresh-process `d=(576, 512)` build and execute time fell from `1.763 s` to `0.013 s` (`hits=2, misses=0, bypassed=0`, bitwise exact). On `compute-sanitizer`, `memcheck`, `racecheck`, and `synccheck` all reported zero errors and zero hazards.

---

*Reference: [`NVIDIA/cudnn-frontend#4254`](https://github.com/NVIDIA/cudnn-frontend/pull/4254) (open PR; head `edf14f1b`, milestone `Frontend 1.36.0`).*
