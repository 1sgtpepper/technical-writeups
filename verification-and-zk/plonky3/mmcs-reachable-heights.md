---
title: "Why a height-5 matrix has nowhere to live in a height-7 Merkle tree"
---

# Why a height-5 matrix has nowhere to live in a height-7 Merkle tree

In Plonky3's mixed-matrix commitment scheme (`MerkleTreeMmcs`), matrices of different heights share one binary Merkle tree. The tallest matrix forms the leaf layer, and shorter matrices are folded in at higher levels whenever their row count matches the width of that layer.

Take a batch whose tallest matrix has `7` rows. Moving up the tree, each level pairs adjacent nodes and rounds up odd counts:

```text
depth 0 (leaves):  7 rows
depth 1:           4 rows   (ceil(7 / 2))
depth 2:           2 rows   (ceil(7 / 4))
depth 3 (root):    1 row    (ceil(7 / 8))
```

A matrix with `4`, `2`, or `1` rows lines up cleanly with a layer of this tree, so every global leaf index maps to a real row in that matrix. A matrix with `5` or `6` rows has no layer at all; it cannot be committed.

Commit-time code in `merkle-tree/src/mmcs.rs` already rejected unreachable heights. The problem was that verifier-side batch-opening replay did not run the same check, so a verifier would accept matrix dimension claims that no honest commitment could ever have produced.

## Sharing one zero-allocation check

To keep commit and verify from drifting apart, I pulled the reachability rule into a single helper, `validate_commit_reachable_heights`:

```rust
fn validate_commit_reachable_heights<I>(
    heights: I,
) -> Result<usize, MerkleTreeError>
where
    I: IntoIterator<Item = usize>,
    I::IntoIter: Clone,
{
    let heights = heights.into_iter();
    let max_height = heights
        .clone()
        .max()
        .filter(|&height| height > 0)
        .ok_or(EmptyBatch)?;
    let log_max_height = log2_ceil_usize(max_height);

    for height in heights {
        let bits_reduced = log_max_height - log2_ceil_usize(height);
        let expected_height = ((max_height - 1) >> bits_reduced) + 1;

        if height != expected_height {
            return Err(IncompatibleHeights {
                height,
                max_height,
                expected_height,
                bits_reduced,
            });
        }
    }

    Ok(max_height)
}
```

The math does two passes over the iterator with no heap allocation:

- Pass 1 finds `max_height` and rejects an empty batch or a batch containing only zero-height matrices.
- Pass 2 computes the depth `bits_reduced = log2_ceil(max_height) - log2_ceil(height)` that each matrix claims, then checks that its height equals `ceil(max_height / 2^bits_reduced)`. Writing that as `((max_height - 1) >> bits_reduced) + 1` avoids shift overflow on large heights.

A subtle edge case is `height == 0` alongside a non-zero `max_height`. In that case `log2_ceil_usize(0)` returns `0`, which sets `bits_reduced` to `log_max_height`. That makes `expected_height` equal `1`, so the check rejects `0` cleanly with `IncompatibleHeights`.

## Reporting the rung that failed

Previously, `MerkleTreeError::IncompatibleHeights` was a bare unit variant, which gave callers no hint which matrix broke the tree. Expanding it into a struct makes the failure self-explanatory:

```rust
// Before
IncompatibleHeights,

// After
IncompatibleHeights {
    height: usize,
    max_height: usize,
    expected_height: usize,
    bits_reduced: usize,
},
```

For `height = 5` and `max_height = 7`, it reports that depth `0` expects `7`, not `5`.

The regression test `verifier_rejects_dimensions_that_commit_cannot_produce` in `p3-merkle-tree` locks the commit and verifier rules together.

---

*Reference: [`Plonky3/Plonky3#1768`](https://github.com/Plonky3/Plonky3/pull/1768) (fixing [`#1766`](https://github.com/Plonky3/Plonky3/issues/1766), merged June 7, 2026).*
