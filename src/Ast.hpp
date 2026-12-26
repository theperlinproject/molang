#pragma once
#include "molang/molang.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace molang::detail {
    enum class NodeKind : uint8_t {
        Number,
        String,
        Variable, // variable.<name>
        Temp,     // temp.<name>
        Context,  // context.<name>
        Query,    // query.<name> with optional arguments
        Math,     // math.<function>(...)
        This,
        Resource, // geometry./material./texture. reference, evaluates to its name
        Unknown,  // unresolved identifier or function, evaluates to 0
        ArrayIndex,
        Member,
        Arrow,
        Unary,
        Binary,
        And,
        Or,
        Ternary,
        Conditional, // a ? b
        Coalesce,
        Assign,
        Block,
        Return,
        Loop,
        ForEach,
        Break,
        Continue,
    };

    enum class BinaryOp : uint8_t { Add, Sub, Mul, Div, Lt, Gt, Le, Ge, Eq, Ne };
    enum class UnaryOp : uint8_t { Neg, Not };

    enum class MathFn : uint8_t {
        Unknown,
        Abs,
        Acos,
        Asin,
        Atan,
        Atan2,
        Ceil,
        Clamp,
        CopySign,
        Cos,
        Cosh,
        DieRoll,
        DieRollInteger,
        Exp,
        Floor,
        HermiteBlend,
        InverseLerp,
        Lerp,
        LerpRotate,
        Ln,
        Max,
        Min,
        MinAngle,
        Mod,
        Pi,
        Pow,
        Random,
        RandomInteger,
        Round,
        Sign,
        Sin,
        Sinh,
        Sqrt,
        Tanh,
        Trunc,
        Ease,
    };

    // Ease function identifiers: curve * 3 + mode (0 in, 1 out, 2 in_out).
    enum class EaseCurve : uint8_t { Quad, Cubic, Quart, Quint, Sine, Expo, Circ, Back, Elastic, Bounce, Count };

    inline bool Builtin(QueryCode code) {
        switch (code) {
        case QueryCode::Any:
        case QueryCode::All:
        case QueryCode::ApproxEq:
        case QueryCode::CountValues:
        case QueryCode::CombineEntities:
        case QueryCode::InRange:
            return true;
        default:
            return false;
        }
    }

    using NodeId = uint32_t;
    inline constexpr NodeId NoNode = 0xffffffffu;

    // Nodes live in one vector; children are index ranges into `kids`.
    struct Node {
        NodeKind kind = NodeKind::Number;
        uint8_t op = 0;     // BinaryOp, UnaryOp, MathFn, or ease id for Math nodes
        uint8_t aux = 0;    // Ease id for MathFn::Ease
        bool braces = false; // Block written with { }
        uint32_t first = 0; // first child index in Ast::kids
        uint32_t count = 0;
        double number = 0;
        Symbol symbol = NoSymbol; // name, member or array name
        QueryCode query = QueryCode::Unknown;
        uint32_t text = 0; // index into Ast::strings for String/Resource nodes
        uint32_t literalArgs = 0; // Query nodes: 1 + index into Ast::literalArgs
    };

    struct Ast {
        std::vector<Node> nodes;
        std::vector<NodeId> kids;
        std::vector<std::string> strings;
        std::vector<Args> literalArgs; // ready arguments of queries that take only literals
        NodeId root = NoNode;
        bool complex = false; // contains statement separators; value comes from `return`

        const Node& operator[](NodeId id) const {
            return nodes[id];
        }
        Node& operator[](NodeId id) {
            return nodes[id];
        }
        NodeId Kid(const Node& n, uint32_t i) const {
            return kids[n.first + i];
        }
        NodeId Add(const Node& n, std::initializer_list<NodeId> children = {}) {
            Node copy = n;
            copy.first = static_cast<uint32_t>(kids.size());
            copy.count = static_cast<uint32_t>(children.size());
            kids.insert(kids.end(), children.begin(), children.end());
            nodes.push_back(copy);
            return static_cast<NodeId>(nodes.size() - 1);
        }
        NodeId AddList(const Node& n, const std::vector<NodeId>& children) {
            Node copy = n;
            copy.first = static_cast<uint32_t>(kids.size());
            copy.count = static_cast<uint32_t>(children.size());
            kids.insert(kids.end(), children.begin(), children.end());
            nodes.push_back(copy);
            return static_cast<NodeId>(nodes.size() - 1);
        }
        NodeId Number(double v) {
            Node n;
            n.kind = NodeKind::Number;
            n.number = v;
            return Add(n);
        }
    };

    struct ParseResult {
        Ast ast;
        bool ok = true;
        std::string error;
        std::string canonical; // normalised token stream used for deduplication
    };

    ParseResult Parse(std::string_view source, const CompileOptions& options);
    MathFn ResolveMath(std::string_view name, uint8_t& ease);
}
