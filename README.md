# molang

A standalone C++23 implementation of Minecraft Bedrock's MoLang expression language,
with a register bytecode VM, structure-of-arrays batch execution on SIMD, a native
x86-64 JIT and a GLSL and HLSL draw compiler. No runtime dependencies. Game queries, variables
and context are supplied by the host.

## Build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Options: `MOLANG_BUILD_SHARED`, `MOLANG_BUILD_TESTS`, `MOLANG_BUILD_BENCHMARKS`,
`MOLANG_INSTALL`, `MOLANG_SANITIZE`.

For a local checkout use `add_subdirectory(molang-main)` and link your target to
`molang::molang`. Rebuild consumers because public types and defaults changed.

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

Automatic evaluation uses CPU paths for CPU results. The default binary32 path
uses float registers and tiled scratch storage for eligible column programs.
The general expression JIT uses double mode. To opt into that precision, parse with
`Expr::Parse(source, {.bedrockNumbers = false})`. The public numeric and column
interfaces still take doubles. Internally the default rounds numeric inputs and
operations to float and maps nonfinite results to zero.

### Single draw integration

```cpp
#include <molang/gpu.hpp>
using namespace molang;
ExprPtr channels[] = {
    Expr::Parse("v.age * 2 + 1"),
    Expr::Parse("math.clamp(v.age * 2 + 1, 0, 1)")
};
auto draw = gpu::CompileDraw(channels, gpu::Language::GLSL);
```

At material creation check `*draw`. On success append `draw->source` to the
existing vertex shader before its entry point. Map each field of `draw->inputs`
to an instance attribute or other numeric input, matching its kind, symbol and
arguments. This example has one input, age. Use both outputs in the same draw.

```glsl
float sizeFactor, opacity;
molangEval(instanceAge, sizeFactor, opacity);
```

The compiler shares input loads and identical calculations across channels.
Keep the resulting graphics pipeline with the material. The library caches up to
16 recent program descriptions per thread. No OpenCL dispatch, compute shader,
synchronization or result transfer is issued by this path. Per-vertex evaluation
can repeat work on high-vertex meshes. Profile the target material on hardware.

Pass true as the third parameter to enable native shader math, including division,
trig and easing. This allows device-dependent rounding and domain behavior.
Use CPU evaluation for authoritative results, state mutation, loops, random
draws, typed callbacks and any failed compilation. Check `draw->error` for the
first rejected channel. Queries in a draw are supplied snapshots. Never bind
a volatile callback as a stable input. The renderer owns compilation and binding.
The old compute entry points are inactive compatibility stubs. Explicit
`Backend::GPU` requests for host arrays fail. Use `Backend::Automatic` for those.

## Semantics

Behaviour follows the Bedrock documentation, including: AND before OR, comparison
before equality, right-associative ternaries, `a ? b`, `??` on missing variables,
`loop` (capped at 1024), `for_each`, `break`/`continue`, `return`, structs with copy
semantics, the `->` operator, render-controller arrays (index truncated, negative
clamped to 0, wrapped by size), case-insensitive identifiers and case-sensitive
strings. Errors evaluate to 0, including division by zero. Complex expressions
(containing `;`) return 0 unless they `return`. Temporary variables last for one
evaluation. Random numbers come from per-scope state (`Scope::random`), so preserve evaluation
order within a scope. Untrusted input is bounded by
`CompileOptions` (length, nesting, total loop iterations).

### Bedrock integration

The version integer in `CompileOptions::minEngineVersion` uses major × 10000
+ minor × 100 + patch. It selects older ternary association and comparison
precedence for older packs. Historical compatibility is partial.

`q.any`, `q.all`, `q.in_range`, `q.approx_eq`, `q.count` and
`q.combine_entities` run inside the library, including with no host. These names
now take precedence over custom host implementations. In binary32 mode
`q.approx_eq` compares each rounded argument to the first for equality. Entity uniqueness uses
the host pointer and entity ID. The host must supply live references. Query and
index results support member access such as `q.bone_orientation_trs('arm').r.y`.

`include/molang/QueryList.inc` assigns 319 query IDs. The first 18 retain their
original values. Rebuild consumers because public structures and the enum count
changed. A known ID only identifies a name. Hosts supply game state, world
access, entity lifetimes, public variable filtering, pack restrictions, and
query-specific defaults and validation. Keep the unknown-name fallback for mods.
Override `QueryNumber` for hot numeric callbacks and keep `QueryById` consistent
for typed evaluation. Callbacks should be safe to repeat if a typed value causes
a VM bailout.

For an actor with several channels sharing a snapshot, enable
`scope.cacheQueries` and return false from `Host::Volatile` only for stable
argument-free queries. Clear `scope.queryCache` before changing the snapshot,
host, or volatility policy. Each scope belongs to one execution thread at a time.
For repeated or conditional callbacks, scope batches preserve scalar evaluation
order. Column batches use caller-provided snapshots.

For snapshots set `QueryValues::Set(QueryCode::LifeTime, seconds)` on a local
instance and assign its address to `scope.queryValues`. Keep it alive and stable
during evaluation. This overrides matching numeric host calls with no arguments.
Set `scope.worldTicks` for day, time of day and moon fallbacks. Invalidate cached
values when the clock changes. [QueryCoverage.csv](QueryCoverage.csv) lists the
observed names and their value providers.

See [Validation.md](Validation.md) for measurements and remaining limits.

## Tests and benchmarks

`molang-conformance`, `molang-differential [programs] [seed]`, `molang-threads`,
`molang-fuzz` (also a libFuzzer target with `-DMOLANG_LIBFUZZER`) and
`molang-shaders --validate-glsl`. `molang-bench [--quick] [--json file]` reports
expression throughput per backend; set `MOLANG_ORIGINAL_DIR` to a previous checkout
to include it in the comparison. Throughput figures are not frame rates.

Use `molang-frames` for a mixed animation workload and `molang-frames --client`
for expressions from the supplied client. `molang-bedrock` covers query dispatch,
typed results, nested calls, version rules, and rounding. Run
`molang-differential 10000 20261217 --double` for double comparisons. Use `molang-frames --entity` and `molang-particles` for the additional workload tests.

## Licence

MIT. See [LICENSE](LICENSE).

## Multi-channel snapshots

Compile once with `molang::FloatProgram::Compile(channels)`. A null return means
the host should keep its existing evaluator. Bind one float column per entry
in `Inputs()` and provide a distinct result column per original expression.
On load, call `graph->PrepareNative()` to request the x86-64 AVX float JIT.
The method returns false if the graph or platform is unsupported. Run still
works through the portable backend. The native path covers straight-line
addition, subtraction and multiplication with float columns and constants.
It uses only volatile registers, which limits scratch capacity to one vector
on Windows and eleven on System V. Generated memory becomes read-only and
executable before publication. No native instructions are read from disk.
Call `Run(count, inputs, outputs)` each time the snapshot changes. Use
`Expr::Test` for conditions that require typed truthiness.

[Results and integration notes](MolangBenchmarks/Results.md) describe the
matching Perlin and Conduit changes and the headless benchmarks.
