---
title: "Two independent synchronization races in Blackwell low-latency GQA"
---

# Two independent synchronization races in Blackwell low-latency GQA

On B200 (`CUTLASS_NVCC_ARCHS=100a`, CUDA `13.1.1`), the Blackwell low-latency GQA example in `examples/93_blackwell_low_latency_gqa/tgv_gqa.cuh` hit two independent bugs: repeated reductions triggered eight `compute-sanitizer --tool racecheck` hazards, and mailbox initialization produced 54 wrong values on active split-KV producers. Because both lived in the same header, isolating each fix with its own minimal reproducer was the only clean way to prove neither was masking the other.

## Overwriting reduction scratch before readers finish

In `cta_reduce`, a 128-thread barrier already ordered publishing each value before reading it. What it did not order was the *end* of those reads before the next reduction iteration reused the same scratch buffer:

```text
Wave A (faster threads)             Wave B (slower threads)
-----------------------             -----------------------
read scratch[i]
loop to next reduction
write new scratch[i]   ---------->  still reading old scratch[i]
```

Adding a second arrival on that same 128-thread barrier closes the loop so no thread can reuse the scratch slot until every thread has finished reading it:

```cpp
    out(i) = acc;
  }
  // Complete all scratch reads before another reduction reuses it.
  warp_reduce_barrier.arrive_and_wait();
}
```

An isolated target, `test_cta_reduce.cu` (`93_blackwell_low_latency_gqa_cta_reduce`), triggers the race by running repeated reductions back-to-back. On the original header, it produced wrong values and eight `racecheck` hazards; with the second arrival in place, both disappeared.

## Clearing mailboxes that active producers already filled

A second race sat in `EPILOG_warp`, shared by both contiguous and paged GQA. When a receiving CTA reached mailbox initialization, active split producers could already have written their contributions into those entries. Clearing every mailbox unconditionally replaced real producer outputs with sentinel values (`-infinity`, `zero`, `zero`).

Restricting initialization to inactive split mailboxes (`split >= NumSplits`) fixes the overwrite while keeping sentinel values for unused slots:

```cpp
// Before: wipes active splits too
if (tid < MaxSplits) {
  fill(sFmaxMailbox(tid, _), -infinity);
  clear(sFsumMailbox(tid, _));
}
if (tid < CTA_dH) {
  clear(sAcc2Mailbox(tid, _, _));
}

// After: touch only inactive splits
if (tid >= NumSplits && tid < MaxSplits) {
  fill(sFmaxMailbox(tid, _), -infinity);
  clear(sFsumMailbox(tid, _));
}
if (tid < CTA_dH) {
  CUTE_UNROLL
  for (int split = 0; split < MaxSplits; ++split) {
    if (split >= NumSplits) {
      clear(sAcc2Mailbox(tid, _, split));
    }
  }
}
```

`test_mailboxes.cu` (`93_blackwell_low_latency_gqa_mailboxes`) keeps each active split to a single tile so it never triggers the `cta_reduce` scratch-reuse race above. On the original header, it produced 54 wrong values (the exact count shifts with scheduling). After the fix, all-active, one-active, and partial-tail cases pass with zero `racecheck` hazards.

---

*Reference: [`NVIDIA/cutlass#3600`](https://github.com/NVIDIA/cutlass/pull/3600) (fixing [`#3597`](https://github.com/NVIDIA/cutlass/issues/3597)) and [`#3601`](https://github.com/NVIDIA/cutlass/pull/3601) (fixing [`#3598`](https://github.com/NVIDIA/cutlass/issues/3598)).*
