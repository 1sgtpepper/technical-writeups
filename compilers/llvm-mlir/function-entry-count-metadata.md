---
title: "Why MLIR round-trips need a single attribute for LLVM entry counts"
---

# Why MLIR round-trips need a single attribute for LLVM entry counts

Importing `!prof = !{!"function_entry_count", i64 7, i64 1234, i64 -1, i64 4}` through MLIR's LLVM importer dropped both the `synthetic` count kind and every trailing import GUID without raising an error. The function lowered cleanly, tests passed, and profile-guided optimization simply lost the metadata it expected.

```text
!prof = !{!"function_entry_count", i64 42, i64 123456, ...}
          ^                          ^       ^
          count kind                 count   trailing import GUIDs
          (regular or synthetic)
```

Before this change, MLIR's LLVM importer stored only a bare integer attribute (`4242 : i64`). That representation had nowhere to put `synthetic_function_entry_count` or trailing import GUIDs, so anything past the count itself was lost on import:

```mlir
; Before
attributes {function_entry_count = 4242 : i64}

; After
attributes {function_entry_count =
  #llvm.function_entry_count<entry_count = 4242>}
```

## Preserving kind, unsigned 64-bit GUIDs, and atomic validation

Replacing the bare integer with one `#llvm.function_entry_count` attribute keeps the count, `count_type`, and trailing `imports` together so export can call `llvm::Function::setEntryCount` directly without reconstructing missing pieces from separate attributes:

```llvm
!3 = !{!"function_entry_count", i64 7, i64 1234, i64 -1, i64 4}
; imports = 1234, 18446744073709551615, 4

!4 = !{!"synthetic_function_entry_count", i64 7, i64 1234}
; count_type = synthetic, imports = 1234
```

One easy mistake with LLVM metadata is treating GUID operands as signed integers. In `!3` above, `i64 -1` has to survive import as the raw unsigned bit pattern `18446744073709551615`.

Validation also has to finish before mutating the MLIR op. In `mlir/test/Target/LLVMIR/Import/function-attributes.ll`, `@entry_count_malformed_import` feeds `!{!"function_entry_count", i64 7, !"bad"}` and verifies it warns `unhandled function metadata` with no partial `function_entry_count` attribute attached, while `@entry_count_imports` and `@synthetic_entry_count_imports` failed on the parent commit and pass with the bundled attribute.

---

*Reference: [`llvm/llvm-project#204707`](https://github.com/llvm/llvm-project/pull/204707) (fixing [`#202374`](https://github.com/llvm/llvm-project/issues/202374)).*
