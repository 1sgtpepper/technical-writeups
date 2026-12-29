---
title: "A one-character exponent narrowing bug in Z3's unsigned BV-to-FP converter"
---

# A one-character exponent narrowing bug in Z3's unsigned BV-to-FP converter

Converting a 13-bit unsigned bit-vector like `#b1111111111110` or `#b1111111111111` into `(_ to_fp_unsigned 2 11)` hits an exact boundary where `exp_sz == exp_worst_case_sz`. In `src/ast/fpa/fpa2bv_converter.cpp`, `fpa2bv_converter::mk_to_fp_unsigned` used strict `<` instead of `<=`:

```cpp
unsigned exp_worst_case_sz =
    (unsigned)((log((double)bv_sz) / log((double)2)) + 1.0);

// Before: skips equal-width boundary (exp_sz == exp_worst_case_sz)
if (exp_sz < exp_worst_case_sz) {
    // Take the maximum legal exponent.
```

That omission matters because `round()` interprets the narrowed exponent as a signed value. When a positive exponent sits at the exact boundary width, skipping saturation lets `round()` read its top bit as a sign bit and treat a large positive exponent as negative.

Changing `<` to `<=` ensures positive exponents that cannot fit in signed form are replaced with the maximum legal exponent before rounding consumes them:

```cpp
// After
if (exp_sz <= exp_worst_case_sz) {
    // round() interprets exp as signed; replace positive values
    // that cannot be represented before it consumes the exponent.
```

To pin down both sides of the boundary, I added `test_to_fp_unsigned_exponent_width_boundary` and `test_to_fp_unsigned_common_widths` in `src/test/fpa.cpp` using `QF_BVFP` with `:model_validate true`:

```lisp
(declare-const high (_ BitVec 13))
(assert (or (= high #b1111111111110) (= high #b1111111111111)))
(assert (= ((_ to_fp_unsigned 2 11) RTN high)
           (fp #b0 #b10 #b1111111111)))
(assert (= ((_ to_fp_unsigned 2 11) RTP high) (_ +oo 2 11)))
```

All five rounding modes are pinned (`RTN` and `RTZ` produce the largest finite value; `RTP`, `RNE`, and `RNA` overflow to `+oo`), while small in-range values (`#b0000000000001`, `#b0000000000010`) verify they never take the overflow path. Beyond the unit tests (`./build-review/test-z3 fpa` and `./build-review/test-z3 /a`, 92 passed), a 50-case symbolic-versus-numeral differential matrix across five width boundaries and all rounding modes passed.

---

*Reference: [`Z3Prover/z3#10189`](https://github.com/Z3Prover/z3/pull/10189) (fixing [`#7135`](https://github.com/Z3Prover/z3/issues/7135)).*
