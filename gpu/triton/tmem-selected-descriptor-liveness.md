---
title: "When two analyses disagree about arith.select in Triton's TMEM allocator"
---

# When two analyses disagree about `arith.select` in Triton's TMEM allocator

In Triton's Blackwell Tensor Memory (TMEM) allocator (`TensorMemoryAllocation.cpp`), two pieces of the same pass disagreed about a single operation: `arith.select`. Origin analysis already looked through `arith.select` to find which TMEM allocations could feed a selected descriptor, while `MemoryBitMap`'s lifetime walk only followed `MemDescViewTrait` views and stopped at `arith.select`.

In `@tmem_select_extends_liveness`, that gap lets `%temp` overwrite `%a` or `%b` while `%selected` is still live:

```mlir
%a = ttng.tmem_alloc : () -> !tmem_desc        ; col_offset = 0
%b = ttng.tmem_alloc : () -> !tmem_desc        ; col_offset = 32
%selected = arith.select %pred, %a, %b
; Both sources must stay live until %selected's last use:
%temp = ttng.tmem_alloc : () -> !tmem_desc     ; col_offset = 64
"use"(%temp)
"use"(%selected)
; Only now may col_offset = 0 be reused:
%after = ttng.tmem_alloc : () -> !tmem_desc    ; col_offset = 0
```

Without the fix, the kernel still compiles and runs without crashing. `%temp` simply claims the exact same TMEM columns as `%a` or `%b` before `"use"(%selected)` reads them.

## Why walking `arith.select` also needs a `seen` set

Extending `MemoryBitMap` to follow `arith::SelectOp` fixes the missing edge, though a plain recursion would risk revisiting the same downstream ops when select and view chains converge on a shared user. Tracking visited ops in a `DenseSet<Operation *>` keeps the traversal linear:

```cpp
// Before: stops at arith.select
if (!user->hasTrait<OpTrait::MemDescViewTrait>())
  continue;

// After: follow both views and selects, skipping revisits
DenseSet<Operation *> seen;
...
if (!user->hasTrait<OpTrait::MemDescViewTrait>() &&
    !isa<arith::SelectOp>(user))
  continue;
if (!seen.insert(user).second)
  continue;
```

All four new lit tests in `test/TritonNvidiaGPU/test_tensor_memory_allocation.mlir` (including `@tmem_select_extends_liveness`) failed on the original traversal and passed with this change. They cover direct selects, chained selects, views taken before and after selection, and reuse after the final selected use (`%after` landing back on `col_offset = 0`, confirming the fix does not leak allocations forever).

That is the catch with teaching one analysis pass to look through `arith.select`: if the liveness walk downstream stops at the select instead of following the same edges, the allocator happily hands back TMEM that is still reachable.

---

*Reference: [`triton-lang/triton#11636`](https://github.com/triton-lang/triton/pull/11636) (fixing [`#11634`](https://github.com/triton-lang/triton/issues/11634)).*
