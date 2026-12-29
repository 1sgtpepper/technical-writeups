---
title: "Dropping the top byte of a 24-bit AUIPC immediate in OpenVM AOT"
---

# Dropping the top byte of a 24-bit `AUIPC` immediate in OpenVM AOT

Passing `AUIPC` with immediate `0x10000` through OpenVM's RV32IM ahead-of-time backend produced `rd = pc + 0` instead of `rd = pc + (0x10000 << 8)`. In `extensions/rv32im/circuit/src/auipc/execution.rs`, `generate_x86_asm` narrowed the transpiled 24-bit immediate through `i16` before shifting:

```rust
// Before: 0x10000 truncates to 0 when cast to i16
let to_i16 = |c: F| -> i16 {
    let c_u24 = (c.as_canonical_u64() & 0xFFFFFF) as u32;
    let c_i24 = ((c_u24 << 8) as i32) >> 8;
    c_i24 as i16
};
let c: i16 = to_i16(inst.c);
let rd = pc.wrapping_add((c as u32) << RV32_CELL_BITS);

// After: preserve the full 24-bit immediate
let c = inst.c.as_canonical_u32();
let rd = pc.wrapping_add(c << RV32_CELL_BITS);
```

Any immediate outside signed 16-bit range lost its upper bits before `<< RV32_CELL_BITS` (`8`) ever ran. Using `as_canonical_u32()` directly preserves the full 24-bit immediate without altering the surrounding RV32IM circuit.

The regression test `aot_uses_full_24_bit_auipc_immediate` inside `openvm-rv32im-circuit` (`--features aot`) constructs an `AUIPC` instruction with `0x10000`, failed with `to_i16` in place, and passes after the fix.

---

*Reference: [`openvm-org/openvm#2855`](https://github.com/openvm-org/openvm/pull/2855) (fixing [`#2851`](https://github.com/openvm-org/openvm/issues/2851)).*
