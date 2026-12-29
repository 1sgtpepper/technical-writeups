---
title: "Keeping C++ and CUDA documentation examples compiled with literalinclude"
---

# Keeping C++ and CUDA documentation examples compiled with `literalinclude`

The docstring in `cub/cub/device/device_adjacent_difference.cuh` inside `NVIDIA/cccl` (which houses CUB, Thrust, and libcudacxx) told readers to define this custom functor:

```cpp
struct CustomDifference
{
  template <typename DataType>
  __host__ DataType operator()(DataType &lhs, DataType &rhs)
  {
    return lhs - rhs;
  }
};
```

There are two bugs here. First, `operator()` is marked `__host__`, even though `DeviceAdjacentDifference` invokes it on the device (`__device__`). Second, its parameters are mutable references (`DataType &lhs, DataType &rhs`), which does not work with `const` inputs and misrepresents the callable contract. Neither mistake would survive a single `nvcc` build; both stayed in the docs only because Doxygen `//!` comments are never compiled.

`NVIDIA/cccl`'s Sphinx build wraps `//!` comment bodies in `@rst` / `@endrst` blocks so reStructuredText directives like `.. literalinclude::` are parsed directly by Sphinx. Replacing the copied inline examples for `cub::DeviceAdjacentDifference` pulls them straight from a compiled, CI-tested Catch2 file: `cub/test/catch2_test_device_adjacent_difference_api.cu`.

In that Catch2 test file, the compiled version uses `__device__`, `const` references, and a `const` call operator:

```cpp
// example-begin custom-difference
struct custom_difference
{
  template <typename DataType>
  __device__ DataType
  operator()(const DataType& lhs, const DataType& rhs) const
  {
    return lhs - rhs;
  }
};
// example-end custom-difference
```

## Referencing the Catch2 test instead

Simply correcting the six lines in the comment fixes today's documentation, but leaves the next refactor free to break it again. Pulling named regions with Sphinx `.. literalinclude::` removes the duplicate completely:

```rst
.. literalinclude::
   ../../../cub/test/catch2_test_device_adjacent_difference_api.cu
   :language: c++
   :dedent:
   :start-after: example-begin adjacent-difference-includes
   :end-before: example-end adjacent-difference-includes

.. literalinclude::
   ../../../cub/test/catch2_test_device_adjacent_difference_api.cu
   :language: c++
   :dedent:
   :start-after: example-begin custom-difference
   :end-before: example-end custom-difference

.. literalinclude::
   ../../../cub/test/catch2_test_device_adjacent_difference_api.cu
   :language: c++
   :dedent:
   :start-after: example-begin subtract-left-copy
   :end-before: example-end subtract-left-copy
```

Each overload (left and right, copy and in-place) shares the same `adjacent-difference-includes` and `custom-difference` markers and swaps in only its own call-site block:

| Documentation section | Marker in `catch2_test_device_adjacent_difference_api.cu` |
|---|---|
| Shared headers | `adjacent-difference-includes` |
| Shared functor | `custom-difference` |
| `SubtractLeftCopy` | `subtract-left-copy` |
| `SubtractLeft` (in-place) | `subtract-left-in-place` |
| `SubtractRightCopy` | `subtract-right-copy` |
| `SubtractRight` (in-place) | `subtract-right-in-place` |

`:start-after:` and `:end-before:` leave Catch2 assertions and test scaffolding out of the rendered documentation, while `:dedent:` strips the indentation added by the surrounding test block. Because `custom-difference` is defined in one place, a future change updates every overload together (or breaks the Catch2 build until the example is fixed).

The one tradeoff is that someone reading the raw `.cuh` header on GitHub sees Sphinx directives instead of inline C++. For a library whose users primarily consult the published documentation site, that is usually worth it: the code people copy is compiled by `nvcc` on every build, and anyone browsing the header can follow the relative path directly to the working `.cu` file.

---

*Reference: [`NVIDIA/cccl#12319`](https://github.com/NVIDIA/cccl/pull/12319) (fixing [`#254`](https://github.com/NVIDIA/cccl/issues/254)).*
