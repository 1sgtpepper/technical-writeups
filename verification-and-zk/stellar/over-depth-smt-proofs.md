---
title: "Rejecting over-depth ASP non-membership proofs in Stellar Private Payments"
---

# Rejecting over-depth ASP non-membership proofs in Stellar Private Payments

When a policy circuit expects `smt_depth = 2` and the RPC returns 3 siblings (`vec![field(1), field(2), field(3)]`), `StateFetcher` in `sdk/stellar/src/contract_state.rs` truncated the path down to 2 siblings instead of rejecting it. Shorter paths should be padded with zeros; longer paths must fail immediately:

```rust
// Before
if siblings.len() < smt_depth {
    siblings.extend(core::iter::repeat_n(Field::ZERO, pad));
} else if siblings.len() > smt_depth {
    siblings.truncate(smt_depth);
}

// After
if siblings.len() > smt_depth {
    return Err(anyhow!(
        "ASP non-membership proof has {} sibling(s), \
         but the configured policy SMT depth is {}",
        siblings.len(),
        smt_depth
    ));
}
let padding = smt_depth.saturating_sub(siblings.len());
siblings.extend(core::iter::repeat_n(Field::ZERO, padding));
```

Truncating a deeper on-chain SMT path leaves the current ASP root untouched while altering the path itself, deferring the failure until policy proof generation fails on a mismatched root. Extracting `nonmembership_proof_from_find_result` rejects over-depth paths before transaction artifacts are built. The regression test `non_membership_proof_rejects_over_depth_find_result` asserts the exact error message for 3 siblings against `smt_depth = 2`.

---

*Reference: [`NethermindEth/stellar-private-payments#274`](https://github.com/NethermindEth/stellar-private-payments/pull/274) (fixing [`#272`](https://github.com/NethermindEth/stellar-private-payments/issues/272)).*
