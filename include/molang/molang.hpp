#pragma once
#include "molang/export.hpp"

#include <array>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace molang {
    inline constexpr int VersionMajor = 0;
    inline constexpr int VersionMinor = 1;
    inline constexpr int VersionPatch = 0;

    // Identifiers are case-insensitive. Interned identifiers are lower-cased,
    // process-wide and stable for the lifetime of the process.
    using Symbol = uint32_t;
    inline constexpr Symbol NoSymbol = 0xffffffffu;
    MOLANG_API Symbol Intern(std::string_view name);
    MOLANG_API Symbol FindSymbol(std::string_view name);
    MOLANG_API const std::string& SymbolName(Symbol symbol);

    class Host;
    class VariableTable;
    struct Object;

    // A reference to another entity, used by the arrow operator and for_each.
    struct EntityRef {
        Host* host = nullptr;
        const VariableTable* variables = nullptr;
        uint64_t id = 0;
    };

    struct MOLANG_API Value {
        enum class Type : uint8_t { Number, String, Array, Struct, Entity };

        // Type tests read only the leading members, which share a cache line.
        double n = 0;
        bool isString = false;
        std::shared_ptr<Object> object;
        EntityRef entity;
        std::string s;

        static Value Num(double v) {
            Value r;
            r.n = v;
            return r;
        }
        static Value Str(std::string v) {
            Value r;
            r.s = std::move(v);
            r.isString = true;
            return r;
        }
        static Value Entity(EntityRef ref);
        static Value Array(std::vector<Value> elements);
        static Value Struct();

        Type GetType() const;
        bool IsNumber() const {
            return !isString && !object && !entity.host && !entity.id;
        }
        bool Truthy() const;
        // Struct members. MemberRef copies a shared struct before writing.
        const Value* Member(Symbol name) const;
        Value& MemberRef(Symbol name);
    };

    struct Object {
        bool array = false;
        std::vector<Value> elements;
        std::vector<std::pair<Symbol, Value>> members;
    };

    using Args = std::vector<Value>;

    // Variables keyed by interned symbol. Identifiers are stored compactly
    // apart from values: small tables are scanned linearly, larger ones use an
    // open-addressed index. The string interface is kept for host code;
    // evaluation uses only the symbol interface.
    class MOLANG_API VariableTable {
    public:
        template <bool Const> class Iterator {
            using Table = std::conditional_t<Const, const VariableTable*, VariableTable*>;
            using ValueRef = std::conditional_t<Const, const Value&, Value&>;

        public:
            using reference = std::pair<const std::string&, ValueRef>;
            struct Arrow {
                reference ref;
                const reference* operator->() const {
                    return &ref;
                }
            };
            Iterator() = default;
            Iterator(Table t, size_t i) : t(t), i(i) {}
            reference operator*() const {
                return {SymbolName(t->ids[i]), t->values[i]};
            }
            Arrow operator->() const {
                return {**this};
            }
            Iterator& operator++() {
                ++i;
                return *this;
            }
            bool operator==(const Iterator& o) const {
                return i == o.i;
            }
            Symbol id() const {
                return t->ids[i];
            }

        private:
            Table t = nullptr;
            size_t i = 0;
        };
        using iterator = Iterator<false>;
        using const_iterator = Iterator<true>;

        VariableTable() = default;
        VariableTable(std::initializer_list<std::pair<std::string_view, Value>> values);

        Value* Find(Symbol id) {
            const int i = Slot(id);
            return i < 0 ? nullptr : &values[static_cast<size_t>(i)];
        }
        const Value* Find(Symbol id) const {
            const int i = Slot(id);
            return i < 0 ? nullptr : &values[static_cast<size_t>(i)];
        }
        Value& Ref(Symbol id);
        void Set(Symbol id, Value value) {
            Ref(id) = std::move(value);
        }
        void SetNumber(Symbol id, double value);
        // Same as clear() and SetNumber() for every name, which must differ from each other.
        void AssignNumbers(std::span<const Symbol> names, std::span<const double> numbers);
        double Number(Symbol id) const {
            const Value* v = Find(id);
            return v ? v->n : 0.0;
        }

        Value& operator[](std::string_view name) {
            return Ref(Intern(name));
        }
        iterator find(std::string_view name);
        const_iterator find(std::string_view name) const;
        // Throws std::out_of_range when absent, like std::map::at.
        const Value& at(std::string_view name) const;
        std::pair<iterator, bool> emplace(std::string_view name, Value value);
        bool contains(std::string_view name) const;
        size_t count(std::string_view name) const {
            return contains(name) ? 1 : 0;
        }
        size_t erase(std::string_view name);
        void clear();
        void reserve(size_t n);
        size_t size() const {
            return ids.size();
        }
        bool empty() const {
            return ids.empty();
        }
        iterator begin() {
            return {this, 0};
        }
        iterator end() {
            return {this, ids.size()};
        }
        const_iterator begin() const {
            return {this, 0};
        }
        const_iterator end() const {
            return {this, ids.size()};
        }
        std::span<const Symbol> Ids() const {
            return ids;
        }
        std::span<const Value> Values() const {
            return values;
        }

    private:
        static constexpr size_t kLinear = 16;
        int Slot(Symbol id) const {
            if (index.empty()) {
                for (size_t i = 0; i < ids.size(); ++i)
                    if (ids[i] == id)
                        return static_cast<int>(i);
                return -1;
            }
            const size_t mask = index.size() - 1;
            for (size_t h = Hash(id) & mask;; h = (h + 1) & mask) {
                const uint32_t e = index[h];
                if (!e)
                    return -1;
                if (ids[e - 1] == id)
                    return static_cast<int>(e - 1);
            }
        }
        static size_t Hash(Symbol id) {
            return static_cast<size_t>(id) * 0x9E3779B1u;
        }
        void Rehash();

        std::vector<Symbol> ids;
        std::vector<Value> values;
        std::vector<uint32_t> index; // used once the table outgrows kLinear
    };

    using ArrayTable = std::map<std::string, std::vector<Value>, std::less<>>;

    MOLANG_API bool ItemUseQuery(std::string_view name, const Args& args, Value& out, bool usingItem, bool offhand,
                      float usedTicks, float maxTicks);

    // Common query names resolved once at compilation, so hosts can switch on
    // a number. The numbering is host independent; unknown names are Unknown.
    enum class QueryCode : int16_t {
        Unknown = -1,
#define MOLANG_QUERY(code, name) code,
#include "QueryList.inc"
#undef MOLANG_QUERY
        Count
    };
    MOLANG_API QueryCode ResolveQuery(std::string_view name);

    class MOLANG_API Host {
    public:
        virtual ~Host();
        virtual bool Query(const std::string& name, const Args& args, Value& out);
        // Same result as Query; `code` is ResolveQuery(name).
        virtual bool QueryFast(QueryCode code, const std::string& name, const Args& args, Value& out);
        // Same result as Query, for hosts that resolve names once. The default calls QueryFast.
        virtual bool QueryById(Symbol query, QueryCode code, const Args& args, Value& out);
        // Numeric fast path used by compiled programs. Return Other when the
        // result is not a number; the expression then reruns on the reference
        // interpreter before any state is committed. The default calls QueryById.
        enum class Status : uint8_t { Missing, Number, Other };
        virtual Status QueryNumber(Symbol query, QueryCode code, std::span<const double> args, double& out);
        // Whether a no-argument query may change between evaluations sharing
        // one Scope with cacheQueries set.
        virtual bool Volatile(const std::string& name) const;
        virtual bool Context(const std::string& name, Value& out);
    };

    // Per-scope random state (xoshiro256**). Each scope has an independent,
    // reproducible sequence, so batched and sequential execution agree.
    struct MOLANG_API Random {
        uint64_t state[4] = {0x9E3779B97F4A7C15ull, 0xBF58476D1CE4E5B9ull, 0x94D049BB133111EBull, 0x2545F4914F6CDD1Dull};
        void Seed(uint64_t seed);
        uint64_t Next();
        double Unit() {
            return static_cast<double>(Next() >> 11) * 0x1.0p-53;
        }
    };

    // Optional snapshot of already computed numeric channels. Supply one per
    // actor or share a read-only snapshot among workers. An absent bit falls
    // through to the regular callback, including for custom query names.
    class QueryValues {
        static constexpr size_t count = static_cast<size_t>(QueryCode::Count);
        std::array<float, count> values{};
        std::bitset<count> present;
    public:
        bool Set(QueryCode code, float value) {
            const auto index = static_cast<size_t>(code);
            if (index >= count)
                return false;
            values[index] = value;
            present[index] = true;
            return true;
        }
        bool Get(QueryCode code, double& out) const {
            const auto index = static_cast<size_t>(code);
            if (index >= count || !present[index])
                return false;
            out = values[index];
            return true;
        }
        void clear() { present.reset(); }
    };

    // Small cache for non-volatile, argument-free queries within one scope.
    class MOLANG_API QueryCache {
    public:
        const Value* Find(Symbol id) const {
            if (entries.empty())
                return nullptr;
            const size_t slot = indices[id & 15];
            if (slot < used && entries[slot].first == id)
                return &entries[slot].second;
            for (size_t j = 0; j < used; ++j)
                if (entries[j].first == id)
                    return &entries[j].second;
            return nullptr;
        }
        void Store(Symbol id, const Value& value);
        void StoreNumber(Symbol id, double value);
        void clear() {
            // Keep numeric slots constructed across frames. Drop owned objects.
            if (typed)
                entries.clear();
            typed = false;
            used = 0;
        }
        bool empty() const { return used == 0; }

    private:
        Value& Slot(Symbol id);
        std::vector<std::pair<Symbol, Value>> entries;
        size_t used = 0;
        std::array<uint8_t, 16> indices{};
        bool typed = false;
    };

    struct MOLANG_API Scope {
        Host* host = nullptr;
        VariableTable variables;
        // Read-only fallback consulted when `variables` lacks a name, e.g.
        // emitter variables shared by all of the emitter's particles.
        const VariableTable* parent = nullptr;
        ArrayTable arrays;
        // Render-controller arrays are immutable after loading. Owning a shared
        // reference keeps them alive across resource-pack replacement.
        std::shared_ptr<const ArrayTable> sharedArrays;
        // Clear queryCache when changing host, frame, or volatility rules.
        bool cacheQueries = false;
        QueryCache queryCache;
        double stateTime = 0;
        double keyFrameLerpTime = 0;
        double thisValue = 0;
        double thisVec[3] = {0, 0, 0};
        Random random;
        // Optional world clock for day/time_of_day when no host value is available.
        std::optional<int32_t> worldTicks;
        const QueryValues* queryValues = nullptr; // borrowed until evaluation finishes

        void UseArrays(const std::shared_ptr<const ArrayTable>& table) {
            arrays.clear();
            sharedArrays = table;
        }
        const std::vector<Value>* FindArray(std::string_view name) const;
        const Value* FindVariable(Symbol id) const {
            if (const Value* v = variables.Find(id))
                return v;
            return parent ? parent->Find(id) : nullptr;
        }
        double NumberVariable(Symbol id) const {
            const Value* v = FindVariable(id);
            return v ? v->n : 0.0;
        }
        Value ReadVariable(std::string_view name) const;
        double NumberVariable(std::string_view name) const;
    };

    namespace detail {
        struct Compiled;
    }

    struct CompileOptions {
        // Bound applied to `loop` counts (Bedrock uses 1024).
        int maxLoopIterations = 1024;
        // Upper bound on total loop iterations per evaluation, protecting the
        // host from untrusted packs nesting loops.
        int64_t maxTotalIterations = 1 << 20;
        // Maximum source length and nesting accepted from untrusted input.
        size_t maxSourceLength = 1 << 16;
        int maxDepth = 256;
        // Round operands and operation results to finite binary32.
        bool bedrockNumbers = true;
        // major * 10000 + minor * 100 + patch, e.g. 11810 for 1.18.10.
        // Selects the documented ternary and operator precedence rules.
        int minEngineVersion = 12651;

        bool operator==(const CompileOptions&) const = default;
    };

    // What an expression reads, writes and depends on. Hosts use this to
    // cache results and to decide whether batching is legal.
    struct Traits {
        bool constant = false;
        bool readsVariables = false;
        bool writesVariables = false;
        bool readsQueries = false;
        bool readsContext = false;
        bool readsArrays = false;
        bool random = false;
        bool loops = false;
        bool entityAccess = false;
        bool strings = false;
        bool returnsString = false;
        // Reads state/keyframe time or `this`, supplied by the animation system.
        bool readsAnimationState = false;
    };

    // One input column of a batched evaluation.
    struct BatchInput {
        enum class Kind : uint8_t { Variable, Query, Context, This, StateTime, KeyFrameLerpTime };
        Kind kind = Kind::Variable;
        Symbol id = NoSymbol;
        // Constant numeric query arguments; queries with dynamic arguments are not batchable.
        std::vector<double> args;
        QueryCode code = QueryCode::Unknown;
        // Columns for queries hold the value returned by the host for this lane.
    };

    struct BatchSignature {
        std::vector<BatchInput> inputs;
        std::vector<Symbol> outputs; // variables written, final value per lane
    };

    // Structure-of-arrays inputs. inputs[i] points to `count` values for
    // signature.inputs[i]; outputs[i] receives the final value of
    // signature.outputs[i] and may alias the matching input column.
    struct BatchColumns {
        size_t count = 0;
        std::span<const double* const> inputs;
        std::span<double* const> outputs;
    };

    enum class Backend : uint8_t { Automatic, Reference, Bytecode, Scalar, SIMD, JIT, GPU };
    MOLANG_API const char* BackendName(Backend backend);

    class MOLANG_API Expr {
    public:
        static std::shared_ptr<Expr> Parse(std::string_view text, const CompileOptions& options = {});
        static std::shared_ptr<Expr> Constant(double v);
        static std::shared_ptr<Expr> Constant(double v, const CompileOptions& options);

        Value Eval(Scope& scope) const;
        double Number(Scope& scope) const;
        // Equivalent to Eval(scope).Truthy(), including typed host results.
        bool Test(Scope& scope) const;
        // Reference tree interpreter, kept for differential testing.
        Value EvalReference(Scope& scope) const;
        double NumberInterpreted(Scope& scope) const;

        bool Ok() const;
        const std::string& Error() const;
        bool IsConstant() const;
        double ConstantValue() const;
        const Traits& GetTraits() const;
        // Structural hash; identical source after normalisation hashes equally.
        uint64_t Hash() const;
        const std::string& Canonical() const;

        // Whether the register VM handles this expression.
        bool HasBytecode() const;
        bool HasJit() const;
        std::string Disassemble() const;

        // Batch execution over independent lanes. Null when not batchable.
        const BatchSignature* Batch() const;
        // Runs signature columns. Returns false without writing output when the
        // requested backend cannot run this expression.
        bool EvaluateColumns(const BatchColumns& columns, std::span<double> result,
                             Backend backend = Backend::Automatic) const;
        // Convenience path: gathers columns from scopes, then writes results and
        // variable outputs back. Expressions that are not batchable run per scope.
        bool EvaluateBatch(std::span<Scope> scopes, std::span<double> output,
                           Backend backend = Backend::Automatic) const;

        Expr(std::shared_ptr<const detail::Compiled> compiled);
        const detail::Compiled& Impl() const {
            return *impl;
        }

    private:
        std::shared_ptr<const detail::Compiled> impl;
    };

    using ExprPtr = std::shared_ptr<Expr>;

    // Immutable, shareable graph over a numeric snapshot. No host callbacks.
    class MOLANG_API FloatProgram {
    public:
        static std::shared_ptr<const FloatProgram> Compile(std::span<const ExprPtr> channels);
        std::span<const BatchInput> Inputs() const;
        size_t Outputs() const;
        size_t Operations() const;
        // Request native code at load time, before publication to render workers.
        // Unsupported hosts or operations retain the portable graph.
        bool PrepareNative() const;
        // Columns contain count values. Outputs must not overlap other columns.
        bool Run(size_t count, std::span<const float* const> inputs, std::span<float* const> outputs) const;
    private:
        struct Data;
        explicit FloatProgram(std::shared_ptr<const Data> data) : data(std::move(data)) {}
        std::shared_ptr<const Data> data;
    };


    // Thread-safe, bounded cache that deduplicates expressions across resource
    // packs by canonical form. Expr::Parse uses the process-wide instance.
    class MOLANG_API ExpressionCache {
    public:
        explicit ExpressionCache(size_t capacity = 1 << 16);
        ~ExpressionCache();
        ExprPtr Get(std::string_view text, const CompileOptions& options = {});
        void Clear();
        struct Stats {
            uint64_t hits = 0, misses = 0, evictions = 0;
            size_t size = 0;
        };
        Stats GetStats() const;
        static ExpressionCache& Default();

    private:
        struct State;
        std::unique_ptr<State> state;
    };

    // Execution counters. Collection is disabled by default and costs one
    // relaxed load per batch when disabled.
    struct Statistics {
        uint64_t evaluations = 0;
        uint64_t referenceEvaluations = 0;
        uint64_t bytecodeEvaluations = 0;
        uint64_t batchCalls = 0;
        uint64_t batchLanes = 0;
        uint64_t scalarLanes = 0;
        uint64_t simdLanes = 0;
        uint64_t jitLanes = 0;
        uint64_t gpuLanes = 0;
        uint64_t fallbacks = 0;
        uint64_t compilations = 0;
        uint64_t jitCompilations = 0;
        uint64_t compileNanoseconds = 0;
        uint64_t batchNanoseconds = 0;
    };
    MOLANG_API void EnableStatistics(bool enabled);
    MOLANG_API Statistics GetStatistics();
    MOLANG_API void ResetStatistics();

    struct CpuFeatures {
        bool sse2 = false, sse41 = false, avx = false, avx2 = false, avx512f = false;
        bool neon = false, sve = false, wasmSimd = false;
    };
    MOLANG_API const CpuFeatures& HostCpu();
    // Name of the SIMD kernel selected for this process (after calibration).
    MOLANG_API const char* SelectedSimd();
    // Runs CPU backend calibration before first batch use.
    MOLANG_API void InitializeBackends();

    // Diagnostic access for tests and benchmarks; not needed for normal use.
    namespace diagnostics {
        MOLANG_API std::vector<std::string> SimdKernels();
        MOLANG_API bool RunSimdKernel(const Expr& expr, std::string_view kernel, const BatchColumns& columns,
                                      std::span<double> result);
    }
}
