#include "molang/molang.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace molang {
    Symbol FindSymbolLocked(std::string_view raw);
    Symbol InternLocked(std::string_view raw);

    namespace {
        // Chunked storage keeps names at stable addresses and lets SymbolName
        // read without locking: chunks are published before their ids escape.
        constexpr size_t kChunkBits = 12;
        constexpr size_t kChunkSize = size_t{1} << kChunkBits;
        constexpr size_t kMaxChunks = 4096;

        struct Interner {
            struct Hash {
                using is_transparent = void;
                size_t operator()(std::string_view s) const {
                    return std::hash<std::string_view>{}(s);
                }
            };
            std::shared_mutex mutex;
            std::unordered_map<std::string, Symbol, Hash, std::equal_to<>> ids;
            std::atomic<std::string*> chunks[kMaxChunks] = {};
            size_t count = 0;

            ~Interner() {
                for (auto& c : chunks)
                    delete[] c.load(std::memory_order_relaxed);
            }
        };

        Interner& Names() {
            static Interner interner;
            return interner;
        }

        bool NeedsLower(std::string_view s) {
            return std::any_of(s.begin(), s.end(), [](char c) { return c >= 'A' && c <= 'Z'; });
        }

        std::string Lower(std::string_view s) {
            std::string r(s);
            for (char& c : r)
                c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            return r;
        }

        const std::string kEmpty;

        // Per-thread direct-mapped cache in front of the shared table, so hot
        // host lookups by name take no lock.
        struct CacheEntry {
            uint64_t hash = 0;
            Symbol id = NoSymbol;
        };
        thread_local CacheEntry tlsCache[512];

        uint64_t HashName(std::string_view s) {
            uint64_t h = 0xcbf29ce484222325ull;
            for (char c : s) {
                h ^= static_cast<unsigned char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
                h *= 0x100000001b3ull;
            }
            return h;
        }

        bool SameName(const std::string& interned, std::string_view raw) {
            if (interned.size() != raw.size())
                return false;
            for (size_t i = 0; i < raw.size(); ++i) {
                const char c = raw[i] >= 'A' && raw[i] <= 'Z' ? static_cast<char>(raw[i] - 'A' + 'a') : raw[i];
                if (c != interned[i])
                    return false;
            }
            return true;
        }

        Symbol Cached(std::string_view raw, uint64_t hash) {
            const CacheEntry& e = tlsCache[hash & 511];
            if (e.id != NoSymbol && e.hash == hash && SameName(SymbolName(e.id), raw))
                return e.id;
            return NoSymbol;
        }
    }

    Symbol FindSymbol(std::string_view raw) {
        const uint64_t hash = HashName(raw);
        if (const Symbol cached = Cached(raw, hash); cached != NoSymbol)
            return cached;
        const Symbol id = FindSymbolLocked(raw);
        if (id != NoSymbol)
            tlsCache[hash & 511] = {hash, id};
        return id;
    }

    Symbol FindSymbolLocked(std::string_view raw) {
        std::string lowered;
        const std::string_view name = NeedsLower(raw) ? std::string_view(lowered = Lower(raw)) : raw;
        auto& in = Names();
        std::shared_lock lock(in.mutex);
        const auto it = in.ids.find(name);
        return it == in.ids.end() ? NoSymbol : it->second;
    }

    Symbol Intern(std::string_view raw) {
        const uint64_t hash = HashName(raw);
        if (const Symbol cached = Cached(raw, hash); cached != NoSymbol)
            return cached;
        const Symbol id = InternLocked(raw);
        if (id != NoSymbol)
            tlsCache[hash & 511] = {hash, id};
        return id;
    }

    Symbol InternLocked(std::string_view raw) {
        std::string lowered;
        const std::string_view name = NeedsLower(raw) ? std::string_view(lowered = Lower(raw)) : raw;
        auto& in = Names();
        {
            std::shared_lock lock(in.mutex);
            const auto it = in.ids.find(name);
            if (it != in.ids.end())
                return it->second;
        }
        std::unique_lock lock(in.mutex);
        const auto it = in.ids.find(name);
        if (it != in.ids.end())
            return it->second;
        const size_t id = in.count;
        const size_t chunk = id >> kChunkBits;
        if (chunk >= kMaxChunks)
            return NoSymbol;
        std::string* storage = in.chunks[chunk].load(std::memory_order_relaxed);
        if (!storage) {
            storage = new std::string[kChunkSize];
            in.chunks[chunk].store(storage, std::memory_order_release);
        }
        storage[id & (kChunkSize - 1)] = std::string(name);
        in.ids.emplace(std::string(name), static_cast<Symbol>(id));
        ++in.count;
        return static_cast<Symbol>(id);
    }

    const std::string& SymbolName(Symbol id) {
        if (id == NoSymbol)
            return kEmpty;
        const size_t chunk = id >> kChunkBits;
        if (chunk >= kMaxChunks)
            return kEmpty;
        const std::string* storage = Names().chunks[chunk].load(std::memory_order_acquire);
        return storage ? storage[id & (kChunkSize - 1)] : kEmpty;
    }

    // ---- Value

    Value Value::Entity(EntityRef ref) {
        Value r;
        r.entity = ref;
        return r;
    }

    Value Value::Array(std::vector<Value> elements) {
        Value r;
        r.object = std::make_shared<Object>();
        r.object->array = true;
        r.object->elements = std::move(elements);
        return r;
    }

    Value Value::Struct() {
        Value r;
        r.object = std::make_shared<Object>();
        return r;
    }

    Value::Type Value::GetType() const {
        if (isString)
            return Type::String;
        if (object)
            return object->array ? Type::Array : Type::Struct;
        if (entity.host || entity.id)
            return Type::Entity;
        return Type::Number;
    }

    bool Value::Truthy() const {
        if (isString)
            return !s.empty();
        if (object)
            return object->array ? !object->elements.empty() : true;
        if (entity.host || entity.id)
            return true;
        return n != 0.0;
    }

    const Value* Value::Member(Symbol name) const {
        if (!object || object->array)
            return nullptr;
        for (const auto& [id, v] : object->members)
            if (id == name)
                return &v;
        return nullptr;
    }

    Value& Value::MemberRef(Symbol name) {
        if (!object || object->array) {
            *this = Struct();
        } else if (object.use_count() > 1) {
            object = std::make_shared<Object>(*object);
        }
        for (auto& [id, v] : object->members)
            if (id == name)
                return v;
        object->members.emplace_back(name, Value{});
        return object->members.back().second;
    }

    // ---- VariableTable

    VariableTable::VariableTable(std::initializer_list<std::pair<std::string_view, Value>> init) {
        reserve(init.size());
        for (const auto& [name, value] : init)
            Ref(Intern(name)) = value;
    }

    void VariableTable::Rehash() {
        if (ids.size() <= kLinear) {
            index.clear();
            return;
        }
        size_t n = 64;
        while (n < ids.size() * 2)
            n <<= 1;
        index.assign(n, 0);
        const size_t mask = n - 1;
        for (size_t i = 0; i < ids.size(); ++i) {
            size_t h = Hash(ids[i]) & mask;
            while (index[h])
                h = (h + 1) & mask;
            index[h] = static_cast<uint32_t>(i + 1);
        }
    }

    void VariableTable::reserve(size_t n) {
        ids.reserve(n);
        values.reserve(n);
    }

    Value& VariableTable::Ref(Symbol id) {
        const int slot = Slot(id);
        if (slot >= 0)
            return values[static_cast<size_t>(slot)];
        ids.push_back(id);
        values.emplace_back();
        if (ids.size() > kLinear) {
            if (index.size() < ids.size() * 2) {
                Rehash();
            } else {
                const size_t mask = index.size() - 1;
                size_t h = Hash(id) & mask;
                while (index[h])
                    h = (h + 1) & mask;
                index[h] = static_cast<uint32_t>(ids.size());
            }
        }
        return values.back();
    }

    void VariableTable::SetNumber(Symbol id, double value) {
        Value& v = Ref(id);
        if (v.IsNumber()) {
            v.n = value;
        } else {
            v = Value::Num(value);
        }
    }

    void VariableTable::AssignNumbers(std::span<const Symbol> names, std::span<const double> numbers) {
        ids.assign(names.begin(), names.end());
        values.resize(names.size());
        for (size_t i = 0; i < names.size(); ++i) {
            if (values[i].IsNumber())
                values[i].n = numbers[i];
            else
                values[i] = Value::Num(numbers[i]);
        }
        Rehash();
    }

    VariableTable::iterator VariableTable::find(std::string_view name) {
        const Symbol id = FindSymbol(name);
        const int slot = id == NoSymbol ? -1 : Slot(id);
        return slot < 0 ? end() : iterator(this, static_cast<size_t>(slot));
    }

    VariableTable::const_iterator VariableTable::find(std::string_view name) const {
        const Symbol id = FindSymbol(name);
        const int slot = id == NoSymbol ? -1 : Slot(id);
        return slot < 0 ? end() : const_iterator(this, static_cast<size_t>(slot));
    }

    const Value& VariableTable::at(std::string_view name) const {
        const auto it = find(name);
        if (it == end())
            throw std::out_of_range("molang variable not found");
        return (*it).second;
    }

    std::pair<VariableTable::iterator, bool> VariableTable::emplace(std::string_view name, Value value) {
        const Symbol id = Intern(name);
        const int slot = Slot(id);
        if (slot >= 0)
            return {iterator(this, static_cast<size_t>(slot)), false};
        Ref(id) = std::move(value);
        return {iterator(this, ids.size() - 1), true};
    }

    bool VariableTable::contains(std::string_view name) const {
        const Symbol id = FindSymbol(name);
        return id != NoSymbol && Slot(id) >= 0;
    }

    size_t VariableTable::erase(std::string_view name) {
        const Symbol id = FindSymbol(name);
        const int slot = id == NoSymbol ? -1 : Slot(id);
        if (slot < 0)
            return 0;
        ids.erase(ids.begin() + slot);
        values.erase(values.begin() + slot);
        Rehash();
        return 1;
    }

    void VariableTable::clear() {
        ids.clear();
        values.clear();
        index.clear();
    }

    // ---- Random

    namespace {
        uint64_t SplitMix(uint64_t& x) {
            uint64_t z = (x += 0x9E3779B97F4A7C15ull);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            return z ^ (z >> 31);
        }
        uint64_t Rotl(uint64_t x, int k) {
            return (x << k) | (x >> (64 - k));
        }
    }

    void Random::Seed(uint64_t seed) {
        for (auto& s : state)
            s = SplitMix(seed);
    }

    uint64_t Random::Next() {
        const uint64_t result = Rotl(state[1] * 5, 7) * 9;
        const uint64_t t = state[1] << 17;
        state[2] ^= state[0];
        state[3] ^= state[1];
        state[1] ^= state[2];
        state[0] ^= state[3];
        state[2] ^= t;
        state[3] = Rotl(state[3], 45);
        return result;
    }

    // ---- QueryCache

    Value& QueryCache::Slot(Symbol id) {
        if (entries.empty())
            used = 0;
        // The callback may have filled this slot during nested evaluation.
        for (size_t j = 0; j < used; ++j)
            if (entries[j].first == id)
                return entries[j].second;
        if (used == entries.size())
            entries.emplace_back();
        if (used <= UINT8_MAX)
            indices[id & 15] = static_cast<uint8_t>(used);
        entries[used].first = id;
        return entries[used++].second;
    }

    void QueryCache::Store(Symbol id, const Value& value) {
        Value copy = value;
        typed |= !copy.IsNumber();
        Slot(id) = std::move(copy);
    }

    void QueryCache::StoreNumber(Symbol id, double value) {
        auto& slot = Slot(id);
        if (typed && !slot.IsNumber())
            slot = Value::Num(value);
        else
            slot.n = value;
    }

    // ---- Scope

    const std::vector<Value>* Scope::FindArray(std::string_view name) const {
        if (sharedArrays) {
            const auto it = sharedArrays->find(name);
            return it == sharedArrays->end() ? nullptr : &it->second;
        }
        const auto it = arrays.find(name);
        return it == arrays.end() ? nullptr : &it->second;
    }

    Value Scope::ReadVariable(std::string_view name) const {
        const Symbol id = FindSymbol(name);
        const Value* v = id == NoSymbol ? nullptr : FindVariable(id);
        return v ? *v : Value::Num(0);
    }

    double Scope::NumberVariable(std::string_view name) const {
        const Symbol id = FindSymbol(name);
        return id == NoSymbol ? 0.0 : NumberVariable(id);
    }

    // ---- Host defaults

    Host::~Host() = default;

    bool Host::Query(const std::string&, const Args&, Value&) {
        return false;
    }

    bool Host::QueryFast(QueryCode, const std::string& name, const Args& args, Value& out) {
        return Query(name, args, out);
    }

    bool Host::QueryById(Symbol query, QueryCode code, const Args& args, Value& out) {
        return QueryFast(code, SymbolName(query), args, out);
    }

    Host::Status Host::QueryNumber(Symbol query, QueryCode code, std::span<const double> args, double& out) {
        // Rotation and position channels commonly pass one axis by index.
        if (args.size() == 1 && !std::signbit(args[0]) && (args[0] == 0 || args[0] == 1 || args[0] == 2)) {
            static const Args axes[] = {{Value::Num(0)}, {Value::Num(1)}, {Value::Num(2)}};
            Value result;
            if (!QueryById(query, code, axes[static_cast<size_t>(args[0])], result))
                return Status::Missing;
            if (!result.IsNumber())
                return Status::Other;
            out = result.n;
            return Status::Number;
        }
        // Lease the vector across the callback so nested evaluations cannot
        // overwrite its arguments. Zero-argument queries skip TLS entirely.
        Args values;
        static thread_local Args spare;
        if (!args.empty()) {
            values.swap(spare);
            values.resize(args.size());
            for (size_t i = 0; i < args.size(); ++i)
                values[i].n = args[i];
        }
        Value result;
        const bool found = QueryById(query, code, values, result);
        if (!args.empty() && args.size() <= 32)
            values.swap(spare);
        if (!found)
            return Status::Missing;
        if (!result.IsNumber())
            return Status::Other;
        out = result.n;
        return Status::Number;
    }

    bool Host::Volatile(const std::string&) const {
        return true;
    }

    bool Host::Context(const std::string&, Value&) {
        return false;
    }
}
