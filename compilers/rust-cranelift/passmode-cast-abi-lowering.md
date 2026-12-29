---
title: "Stack-spill ABI mismatches and guarded-memory loads in rustc_codegen_cranelift"
---

# Stack-spill ABI mismatches and guarded-memory loads in `rustc_codegen_cranelift`

On macOS AArch64, `SingleVariantUnion::conv_c::repr_c` in `abi-cafe` failed inside `rustc_codegen_cranelift` once arguments spilled past the register bank onto the stack. The culprit was `cast_target_to_abi_params` in `src/abi/pass_mode.rs`: when lowering a `PassMode::Cast` argument whose total `rest` size was not a multiple of the ABI unit size, it emitted a narrower trailing integer parameter for the leftover bytes:

```rust
// Before: split off a narrower final integer for rem_bytes
let (rest_count, rem_bytes) = if cast.rest.unit.size.bytes() == 0 {
    (0, 0)
} else {
    (
        cast.rest.total.bytes() / cast.rest.unit.size.bytes(),
        cast.rest.total.bytes() % cast.rest.unit.size.bytes(),
    )
};
...
if rem_bytes != 0 {
    res.push((offset, reg_to_abi_param(Reg {
        kind: RegKind::Integer,
        size: Size::from_bytes(rem_bytes),
    })));
}
```

Once a trailing field was emitted narrower than its full ABI unit, stack-slot placement stopped matching the platform calling convention. Replacing division-and-remainder with `div_ceil` emits every integer rest field in full ABI units (and asserts `RegKind::Integer` only when `total` is not a multiple of `unit`):

```rust
// After: round up to full ABI units
let rest_count = if cast.rest.total == Size::ZERO {
    0
} else {
    assert_ne!(cast.rest.unit.size, Size::ZERO);
    if !cast.rest.total.bytes()
        .is_multiple_of(cast.rest.unit.size.bytes())
    {
        assert_eq!(cast.rest.unit.kind, RegKind::Integer);
    }
    cast.rest.total.bytes().div_ceil(cast.rest.unit.size.bytes())
};
```

## Avoiding out-of-bounds reads on partial final integers

Rounding the ABI parameter *up* to a full unit introduces a second hazard if lowering loads a full word directly from memory. For a 5-byte struct sitting against an unmapped page boundary, an 8-byte load reads three bytes that do not belong to the object:

```text
object bytes:   [ b0 | b1 | b2 | b3 | b4 ] | <guard page>
unbounded load: [ b0 | b1 | b2 | b3 | b4 | ?? | ?? | ?? ] (OOB)
bounded load:   [ b0 | b1 | b2 | b3 | b4 ]                (safe)
```

So the same change reuses the cast argument's existing storage and loads partial final integers by pulling power-of-two chunks that fit inside `remaining`, then placing each chunk according to target endianness:

```rust
let mut loaded = 0;
while loaded < remaining {
    let load_bytes = (remaining - loaded).isolate_highest_one();
    let load_ty =
        Type::int_with_byte_size(load_bytes as u16).unwrap();
    let part = ptr.offset_i64(fx, loaded as i64)
        .load(fx, load_ty, MemFlagsData::new());
    let part = fx.bcx.ins().uextend(ty, part);
    let shift = match fx.tcx.data_layout.endian {
        Endian::Little => loaded,
        Endian::Big => u64::from(ty.bytes()) - loaded - load_bytes,
    };
    let part = fx.bcx.ins().ishl_imm_u(part, (shift * 8) as i64);
    value = fx.bcx.ins().bor(value, part);
    loaded += load_bytes;
}
```

To catch both defects together, I re-enabled `SingleVariantUnion::conv_c::repr_c` in `scripts/abi-cafe-rules.toml` and added `example/abi_cast.rs` (`aot.abi_cast`), passing `#[repr(C)] struct Bytes<const N: usize>([u8; N]);` across every width from 1 to 16 bytes against guarded memory on Linux.

---

*Reference: [`rust-lang/rustc_codegen_cranelift#1659`](https://github.com/rust-lang/rustc_codegen_cranelift/pull/1659) (fixing [`#1477`](https://github.com/rust-lang/rustc_codegen_cranelift/issues/1477)).*
