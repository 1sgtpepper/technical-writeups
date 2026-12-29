---
title: "Why reciprocal scale tests hid an FP8 attention backward bug"
---

# Why reciprocal scale tests hid an FP8 attention backward bug

Suppose you test an FP8 attention backward kernel with `scale_s = 0.5` and `descale_s = 2.0`. Those two numbers are reciprocals, so their product is `1.0`. If the kernel accidentally multiplies an extra `scale_s * descale_s` into `dQ` and `dK`, every single reciprocal-scale test still agrees with the reference down to the last bit.

Now change `descale_s` from `2.0` to `4.0`, keeping `scale_s = 0.5`. The product is now `2.0`. Because `descale_s` only rescales the output of the `P^T @ dO` product into `dV`, doubling `descale_s` should double `dV` (and `amax_dV`) while leaving `dQ` and `dK` completely unchanged. On the old SM120 per-tensor FP8 backward kernel in `NVIDIA/cudnn-frontend`, doubling `descale_s` doubled `dQ` and `dK` too.

## Where the extra factor crept in

In per-tensor FP8 attention backward, `P` is the softmax probability matrix, stored in FP8 with scale `scale_s` when it is consumed as an operand to compute `dV`. Computing `dS` for `dQ` and `dK`, however, expects unscaled probabilities.

The kernel applied `s_scale` too early (right inside the `exp2` line that produced `prob`), then tried to balance the books on `delta_scale` by multiplying in `ds_descale`:

```python
# Before (python/cudnn/sdpa/bwd/kernels/sm120/fp8/kernel.py)
delta_scale = scale * ds_descale * dp_scale
```

```python
prob = (
    cute.math.exp2(
        (scores[idx] * score_scale - lse[batch, hq, qi])
        * cutlass.Float32(1.4426950408889634),
        fastmath=True,
    )
    * s_scale
)
ps.append(prob)
```

Written as a quick comparison, the bug is easy to spot:

| Tensor | Expected scale factor from `S` | Actual before fix |
| --- | --- | --- |
| `dQ`, `dK` (via `dS`) | `1` | `scale_s * descale_s` |
| `dV` | `scale_s` (paired with `descale_s` on store) | `scale_s` (paired with `descale_s` on store) |

Whenever `scale_s * descale_s == 1.0`, the middle row matches the right column. The moment a caller passes non-reciprocal scales, or mutates `descale_s` on the device between CUDA Graph replays, `dQ` and `dK` drift by the exact factor `scale_s * descale_s`.

## Moving `s_scale` to its only consumer

The fix moves five lines around inside `python/cudnn/sdpa/bwd/kernels/sm120/fp8/kernel.py`:

```python
# After
# Delta and P are unscaled; apply s_scale only for dV.
delta_scale = scale * dp_scale
```

```python
prob = cute.math.exp2(
    (scores[idx] * score_scale - lse[batch, hq, qi])
    * cutlass.Float32(1.4426950408889634),
    fastmath=True,
)
if cutlass.const_expr(not dq):
    ps.append(prob * s_scale)
```

`prob` stays unscaled on the `dS` path so `dQ` and `dK` never see `scale_s` or `descale_s`. Only on the `dV` path (`not dq`) does `ps` receive `prob * s_scale`, which matches the `descale_s` applied on the `dV` store.

## What finally caught it

The existing reciprocal-scale goldens for D192 and D512 did not move a single byte after this change. That is why the bug survived. What did fail on the parent commit and pass after the fix were:

- Four D128 backward cases with non-reciprocal scale products (`0.25` and `2`, across BF16 and E4M3 gradients) in `test/python/sdpa/frost/test_sdpa_bwd_fp8_sm120.py`.
- A CUDA Graph replay test that mutates `descale_s` in device memory and asserts that only `dV` and `amax_dV` double.

All 85 FP8 backward cases in that suite and the existing D512 E4M3 forward replay check passed on an RTX 5070 Laptop (SM120) with PyTorch 2.15.0+cu132, cuDNN 9.26, and CuTe DSL 4.8.1.

---

*Reference: [`NVIDIA/cudnn-frontend#3933`](https://github.com/NVIDIA/cudnn-frontend/pull/3933) (merged December 25, 2026).*
