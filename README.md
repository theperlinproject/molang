# molang

A standalone C++23 implementation of Minecraft Bedrock's MoLang expression language,
with a register bytecode VM, structure-of-arrays batch execution on SIMD, a native
x86-64 JIT and exact-semantics GPU kernels. No dependencies; game queries, variables
and context are supplied by the host.

## Build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Options: `MOLANG_BUILD_SHARED`, `MOLANG_BUILD_TESTS`, `MOLANG_BUILD_BENCHMARKS`,
`MOLANG_INSTALL`, `MOLANG_ENABLE_OPENCL`, `MOLANG_SANITIZE`.

Consume with `find_package(molang 0.1 REQUIRED)` after `cmake --install`, or:

```cmake
include(FetchContent)
FetchContent_Declare(molang GIT_REPOSITORY https://github.com/theperlinproject/molang.git GIT_TAG v0.1.0)
FetchContent_MakeAvailable(molang)
target_link_libraries(app PRIVATE molang::molang)
```

## Use

```cpp
#include <molang/molang.hpp>

molang::Scope scope;                       // one per entity; not shared between threads
scope.host = &myHost;                      // implements molang::Host for queries and context
scope.variables["speed"] = molang::Value::Num(2);
auto expr = molang::Expr::Parse("math.sin(q.anim_time * 90) * v.speed");
double value = expr->Number(scope);
```

Compiled expressions are immutable and thread-safe; `Expr::Parse` deduplicates them
through a bounded process-wide cache. Hot host code should set variables by symbol
(`variables.SetNumber(molang::Intern("speed"), 2)`) and may override
`Host::QueryNumber` to answer numeric queries without building `Value`s and
`Host::QueryById` to find a query by its symbol instead of its name.

### Batches

Batchable expressions (`expr->Batch()` is non-null) run over many independent lanes
from structure-of-arrays columns, with no `Scope` per lane:

```cpp
const auto& sig = *expr->Batch();          // inputs: variables, queries with constant arguments, ...
molang::BatchColumns cols;                 // one column of `count` doubles per input
cols.count = n;
cols.inputs = inputPointers;               // in sig.inputs order
cols.outputs = outputPointers;             // final values of sig.outputs (variables written)
expr->EvaluateColumns(cols, results);      // picks the fastest backend automatically
```

`Backend::Automatic` uses the SIMD kernel selected at start-up by timing every
supported instruction set (SSE2, SSE4.1, AVX, AVX-512, NEON, WASM SIMD128), switches
hot expressions to the JIT only while it measures faster, and offloads to a hardware
GPU only for large batches that measure faster including transfers. No configuration
is required; `MOLANG_SIMD=<kernel>` exists for diagnostics only.

### GPU

`molang/gpu.hpp` emits OpenCL C, GLSL and HLSL kernels for a batch program and
defines `molang::gpu::Device`, which hosts can implement over their own graphics
device. A built-in OpenCL device is loaded at run time when a driver with double
precision exists. Kernels are only emitted when results are guaranteed identical to
the CPU: library math (`sin`, `pow`, ...) and random numbers never leave the CPU, and
GLSL/HLSL exclude division and square root, which those APIs do not round correctly.

## Semantics

Behaviour follows the Bedrock documentation, including: AND before OR, comparison
before equality, right-associative ternaries, `a ? b`, `??` on missing variables,
`loop` (capped at 1024), `for_each`, `break`/`continue`, `return`, structs with copy
semantics, the `->` operator, render-controller arrays (index truncated, negative
clamped to 0, wrapped by size), case-insensitive identifiers and case-sensitive
strings. Errors evaluate to 0, including division by zero. Complex expressions
(containing `;`) return 0 unless they `return`. Temporary variables last for one
evaluation. Random numbers come from per-scope state (`Scope::random`), so results
do not depend on evaluation order or thread. Untrusted input is bounded by
`CompileOptions` (length, nesting, total loop iterations).

Numbers are IEEE doubles, as in the previous Perlin implementation (Bedrock itself
uses single precision). All backends produce bit-identical results; the
differential test checks this on random programs with NaN, infinities, signed zero
and denormals.

## Tests and benchmarks

`molang-conformance`, `molang-differential [programs] [seed]`, `molang-threads`,
`molang-fuzz` (also a libFuzzer target with `-DMOLANG_LIBFUZZER`) and
`molang-shaders --validate-glsl`. `molang-bench [--quick] [--json file]` reports
expression throughput per backend; set `MOLANG_ORIGINAL_DIR` to a previous checkout
to include it in the comparison. Throughput figures are not frame rates.

## Licence

MIT. See [LICENSE](LICENSE).
