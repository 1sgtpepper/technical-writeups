---
title: "When (1, 2) != (1, 3) failed assert_neq in Leo"
---

# When `(1, 2) != (1, 3)` failed `assert_neq` in Leo

On `(1, 2)` vs `(1, 3)`, Leo's `assert_neq` rejected two tuples that were unequal. Because the compiler lowered tuple `assert_neq` into one `assert.neq` instruction per component, matching on the first element (`1 == 1`) caused the assertion to fail:

```text
// Before (tuple_destructure.out)
assert_neq(t1#tuple0$6, t2#tuple0$8);
assert_neq(t1#tuple1$7, t2#tuple1$9);

expected:  a != c  ||  b != d
actual:    a != c  &&  b != d
```

In `crates/passes/src/destructuring/ast.rs`, I introduced `reconstruct_tuple_comparison`, folding element-wise comparisons with `And` for equality and `Or` for inequality before asserting the resulting Boolean:

```rust
let fold_operation = match operation {
    Eq => And,
    Neq => Or,
    _ => unreachable!(
        "tuple comparisons only support equality and inequality"
    ),
};
```

In `tests/expectations/execution/tuple_assert_neq.out`, `(1u32, 2u32)` compared against `(1u32, 3u32)`, `(9u32, 2u32)`, and `(9u32, 8u32)` now pass, while `(1u32, 2u32)` vs `(1u32, 2u32)` fails.

---

*Reference: [`aleo-labs-protocol/leo#29605`](https://github.com/aleo-labs-protocol/leo/pull/29605).*
