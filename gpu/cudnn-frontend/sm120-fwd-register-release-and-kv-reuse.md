---
title: "Ordering hazards in warp-specialized SM120 forward attention"
---

# Ordering hazards in warp-specialized SM120 forward attention

Removing the async-proxy fences in the SM120 general forward attention kernels (`f16_general`, `fp8_general`, and `mxfp8_general`) immediately failed all three dense Q128 refill checks in `test_sdpa_fwd_sm120_stage_refill.py`. The reason sits in how warp-specialized CUDA kernels divide a thread block: producer warps fill shared-memory tiles with TMA (`cp.async.bulk`), and compute warps read those tiles to run matrix multiplies. Two pieces of bookkeeping drifted out of order: releasing a shared-memory tile back to TMA, and trading registers between the two warpgroups.

## Reading through one pipeline, writing through another

On Hopper and Blackwell, compute warps read `sK` and `sV` from shared memory through the generic memory proxy inside `mma_qk` and `mma_pv`. When a tile is finished, they arrive on a barrier (`bar_k_consumed` or `bar_v_consumed`) to tell the producer warp that the shared-memory slot is free.

The producer refills that same slot through TMA, which goes through the async memory proxy. Without a cross-proxy fence between the last shared read and the barrier arrival, nothing stops the refill from racing with the tail end of the compute warp's read:

```text
Compute warps (generic proxy)       Producer warp (async proxy / TMA)
-----------------------------       ---------------------------------
read sK in mma_qk()
arrive(bar_k_consumed)  ----------> receives credit, issues TMA refill
   [prior read may still            overwrites sK in shared memory
    be visible out of order]
```

Putting `cute.arch.fence_proxy("async.shared", space="cta")` right before each `barrier_cta_arrive` forces the compute warps' generic-proxy shared reads to complete before the producer receives permission to overwrite the buffer:

```python
s_regs = self.mma_qk(basic_params, mma_params, q_regs)
if cutlass.const_expr(mma_params.consume_scratch is not None):
    self.store_consumed_result(
        s_regs, self.qk_k_frags * 4, mma_params.consume_scratch
    )
if cutlass.const_expr(self.page_size == 0):
    cute.arch.fence_proxy("async.shared", space="cta")
prims.barrier_cta_arrive(self.bar_k_consumed, self.threads_kv_pipeline)
```

The same fence goes immediately before `bar_v_consumed` after `mma_pv`. In `f16_general/kernel.py`, paged copies (`self.page_size != 0`) already carry result-dependent stores before the credits, so the fence is guarded by `self.page_size == 0`. In `mxfp8_general/kernel.py`, the same barriers and fences also cover the `sKSF` and `sVSF` block-scale tiles read alongside `sK` and `sV`.

## Releasing registers once for the whole service warpgroup

The second hazard is subtler. Inside `_run_unit`, the non-compute warps split into load warps and unused empty warps. Previously, the load branch and the empty-warp `else` branch each called `prims.setmaxregister(self.load_regs, prims.SetMaxRegisterAction.DECREASE)` on their own.

Register redistribution (`setmaxregister`) operates across an entire warpgroup, not independently per warp branch. Splitting the release into separate control-flow paths inside `_run_unit` breaks the guarantee that all four service warps execute the exact same release together.

Hoisting that single `DECREASE` ahead of role dispatch (and before any persistent THD loop) makes all four service warps release registers once right after CTA barrier initialization:

```python
# Before: split across load and empty branches inside _run_unit
if warp >= self.load_warp_id and warp < self.load_warp_id + n_load:
    prims.setmaxregister(self.load_regs, action=DECREASE)
...
else:
    prims.setmaxregister(self.load_regs, action=DECREASE)

# After: one collective release before role dispatch
prims.fence_mbarrier_init()
prims.barrier_cta_sync(0)

if warp >= self.load_warp_id:
    prims.setmaxregister(
        self.load_regs, prims.SetMaxRegisterAction.DECREASE
    )
```

Compute warps (`warp < self.load_warp_id`) keep their `INCREASE` inside `_run_unit`.

## Catching ordering bugs without relying on luck

The kernel diff itself is tiny (`+34/-27` lines, net `+7`), and neither host inspection nor runtime stress catches every regression on its own. I added two separate tests:

- `test/python/sdpa/frost/test_sdpa_fwd_sm120_barriers_host_only.py` (11 host-only compilation checks) inspects the generated PTX/SASS without needing an exclusive GPU.
- `test/python/sdpa/frost/test_sdpa_fwd_sm120_stage_refill.py` (3 hardware stress cases) hammers stage reuse; all three dense Q128 checks failed when the fences were removed.

On an RTX 5070 Laptop (SM120, PyTorch 2.15.0+cu132, cuDNN 9.26, CuTe DSL 4.8.1), each D128 path passed 3,000 warm launches and 3,000 poisoned launches. `compute-sanitizer` reported no errors under `memcheck` or `synccheck` and no hazards under `racecheck`. Six new half THD and quantized replay goldens matched the parent commit.

---

*Reference: [`NVIDIA/cudnn-frontend#3932`](https://github.com/NVIDIA/cudnn-frontend/pull/3932) (merged December 25, 2026).*
