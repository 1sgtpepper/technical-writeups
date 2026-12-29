---
title: "Why removing Pure from array.new in LLZK needed a new cleanup pass"
---

# Why removing `Pure` from `array.new` in LLZK needed a new cleanup pass

In `test/Dialect/Array/array_new_cse_preservation.llzk`, two identical `array.new` operations allocate separate mutable arrays, write `%b` to the first, and read back from the second:

```mlir
%x = array.new %a : !array.type<1 x !felt.type<"babybear">>
%y = array.new %a : !array.type<1 x !felt.type<"babybear">>
array.write %x[%i] = %b
%r = array.read %y[%i]
struct.writem %self[@out] = %r
```

Because `LLZK_CreateArrayOp` (`array.new`) carried MLIR's `Pure` trait, running `llzk-opt --pass-pipeline='builtin.module(cse, canonicalize)'` allowed `--cse` to merge `%x` and `%y` into one shared allocation. Writing `%b` into `%x[%i]` then changed `%r` from `%a` to `%b`.

Removing `Pure` immediately stops `--cse` from collapsing two separate mutable arrays into one. The catch is that `Pure` was doing double duty: MLIR's dead-code cleanup relied on it to erase genuinely unread `array.new` allocations left behind after promotion and flattening.

A naive one-line fix that only drops `Pure` fixes the aliasing bug while leaving dead allocations behind. To preserve cleanup without pretending allocation is side-effect free, I replaced `Pure` on `LLZK_CreateArrayOp` with an explicit allocation effect and added `DiscardableAllocationAccessorOpInterface` plus `--llzk-remove-unused-discardable-allocations`:

```tablegen
// Before (include/llzk/Dialect/Array/IR/Ops.td)
[Pure, AttrSizedOperandSegments, ...]

// After
[MemoryEffects<[MemAlloc<DiscardableAllocationResource>]>,
 AttrSizedOperandSegments, ...]
```

Each array accessor reports whether it loads from a discardable allocation via `loadsFromDiscardableAllocation`. The cleanup pass can then erase unread allocations and their dead stores explicitly, while `--cse` leaves distinct live allocations alone (`test/Dialect/Array/array_new_cse_preservation.llzk`).

---

*Reference: [`project-llzk/llzk-lib#535`](https://github.com/project-llzk/llzk-lib/pull/535).*
