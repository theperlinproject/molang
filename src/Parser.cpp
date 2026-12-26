#include "BedrockMath.hpp"

#include <array>
#include <charconv>
#include <clocale>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <numbers>

namespace molang::detail {
    namespace {
        enum class Tok : uint8_t {
            End,
            Number,
            String,
            Ident,
            LParen,
            RParen,
            LBracket,
            RBracket,
            LBrace,
            RBrace,
            Comma,
            Semicolon,
            Question,
            Colon,
            Coalesce,
            Plus,
            Minus,
            Star,
            Slash,
            Bang,
            Lt,
            Gt,
            Le,
            Ge,
            EqEq,
            NotEq,
            AndAnd,
            OrOr,
            Assign,
            Dot,
            Arrow,
            Error,
        };

        struct Token {
            Tok type = Tok::End;
            std::string_view text;
            double number = 0;
            size_t pos = 0;
        };

        bool IsIdentStart(char c) {
            return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
        }
        bool IsIdentChar(char c) {
            return IsIdentStart(c) || (c >= '0' && c <= '9') || c == '.';
        }
        bool IsDigit(char c) {
            return c >= '0' && c <= '9';
        }

        double ParseNumber(std::string_view text) {
            // Fast locale-independent path on platforms with floating from_chars.
#if !defined(__APPLE__) && !defined(__EMSCRIPTEN__) && (!defined(_LIBCPP_VERSION) || _LIBCPP_VERSION >= 200000)
            double value = 0;
            auto end = text.data() + text.size();
            auto parsed = std::from_chars(text.data(), end, value, std::chars_format::fixed);
            if (parsed.ec == std::errc{} && parsed.ptr == end)
                return value;
#endif
            char buffer[64];
            const size_t n = std::min(text.size(), sizeof(buffer) - 1);
            std::memcpy(buffer, text.data(), n);
            buffer[n] = 0;
            // strtod honours LC_NUMERIC; MoLang always uses '.'.
            const char point = *std::localeconv()->decimal_point;
            if (point != '.')
                for (size_t i = 0; i < n; ++i)
                    if (buffer[i] == '.')
                        buffer[i] = point;
            return std::strtod(buffer, nullptr);
        }

        class Lexer {
        public:
            explicit Lexer(std::string_view src) : src(src) {}

            Token Next() {
                while (pos < src.size() && (src[pos] == ' ' || src[pos] == '\t' || src[pos] == '\n' ||
                                            src[pos] == '\r' || src[pos] == '\f' || src[pos] == '\v'))
                    ++pos;
                Token t;
                t.pos = pos;
                if (pos >= src.size())
                    return t;
                const char c = src[pos];
                if (IsDigit(c) || (c == '.' && pos + 1 < src.size() && IsDigit(src[pos + 1]))) {
                    size_t e = pos;
                    while (e < src.size() && IsDigit(src[e]))
                        ++e;
                    if (e < src.size() && src[e] == '.') {
                        ++e;
                        while (e < src.size() && IsDigit(src[e]))
                            ++e;
                    }
                    t.type = Tok::Number;
                    t.text = src.substr(pos, e - pos);
                    t.number = ParseNumber(t.text);
                    if (e < src.size() && (src[e] == 'f' || src[e] == 'F'))
                        ++e;
                    pos = e;
                    return t;
                }
                if (c == '\'') {
                    const size_t close = src.find('\'', pos + 1);
                    if (close == std::string_view::npos) {
                        t.type = Tok::Error;
                        pos = src.size();
                        return t;
                    }
                    t.type = Tok::String;
                    t.text = src.substr(pos + 1, close - pos - 1);
                    pos = close + 1;
                    return t;
                }
                if (c == '.') {
                    ++pos;
                    t.type = Tok::Dot;
                    t.text = src.substr(pos - 1, 1);
                    return t;
                }
                if (IsIdentStart(c)) {
                    size_t e = pos;
                    while (e < src.size() && IsIdentChar(src[e]))
                        ++e;
                    t.type = Tok::Ident;
                    t.text = src.substr(pos, e - pos);
                    pos = e;
                    return t;
                }
                const auto two = [&](char a, char b) {
                    return c == a && pos + 1 < src.size() && src[pos + 1] == b;
                };
                struct Pair {
                    char a, b;
                    Tok tok;
                };
                static constexpr Pair kTwo[] = {{'<', '=', Tok::Le},     {'>', '=', Tok::Ge},
                                                {'=', '=', Tok::EqEq},   {'!', '=', Tok::NotEq},
                                                {'&', '&', Tok::AndAnd}, {'|', '|', Tok::OrOr},
                                                {'?', '?', Tok::Coalesce}, {'-', '>', Tok::Arrow}};
                for (const Pair& p : kTwo)
                    if (two(p.a, p.b)) {
                        t.type = p.tok;
                        t.text = src.substr(pos, 2);
                        pos += 2;
                        return t;
                    }
                switch (c) {
                case '(':
                    t.type = Tok::LParen;
                    break;
                case ')':
                    t.type = Tok::RParen;
                    break;
                case '[':
                    t.type = Tok::LBracket;
                    break;
                case ']':
                    t.type = Tok::RBracket;
                    break;
                case '{':
                    t.type = Tok::LBrace;
                    break;
                case '}':
                    t.type = Tok::RBrace;
                    break;
                case ',':
                    t.type = Tok::Comma;
                    break;
                case ';':
                    t.type = Tok::Semicolon;
                    break;
                case '?':
                    t.type = Tok::Question;
                    break;
                case ':':
                    t.type = Tok::Colon;
                    break;
                case '+':
                    t.type = Tok::Plus;
                    break;
                case '-':
                    t.type = Tok::Minus;
                    break;
                case '*':
                    t.type = Tok::Star;
                    break;
                case '/':
                    t.type = Tok::Slash;
                    break;
                case '!':
                    t.type = Tok::Bang;
                    break;
                case '<':
                    t.type = Tok::Lt;
                    break;
                case '>':
                    t.type = Tok::Gt;
                    break;
                case '=':
                    t.type = Tok::Assign;
                    break;
                default:
                    t.type = Tok::Error;
                    break;
                }
                t.text = src.substr(pos, 1);
                ++pos;
                return t;
            }

        private:
            std::string_view src;
            size_t pos = 0;
        };

        std::string LowerCopy(std::string_view s) {
            std::string r(s);
            for (char& ch : r)
                if (ch >= 'A' && ch <= 'Z')
                    ch = static_cast<char>(ch - 'A' + 'a');
            return r;
        }

        // Expands namespace aliases: q. v. t. c. become query. variable. temp. context.
        std::string NormaliseIdent(std::string_view raw) {
            std::string id = LowerCopy(raw);
            static constexpr std::pair<std::string_view, std::string_view> kAliases[] = {
                {"q.", "query."}, {"v.", "variable."}, {"t.", "temp."}, {"c.", "context."}};
            for (const auto& [shortForm, longForm] : kAliases)
                if (id.starts_with(shortForm))
                    return std::string(longForm) + id.substr(shortForm.size());
            return id;
        }

        std::vector<std::string_view> Split(std::string_view id) {
            std::vector<std::string_view> parts;
            size_t start = 0;
            while (true) {
                const size_t dot = id.find('.', start);
                parts.push_back(id.substr(start, dot == std::string_view::npos ? std::string_view::npos : dot - start));
                if (dot == std::string_view::npos)
                    break;
                start = dot + 1;
            }
            return parts;
        }

        class Parser {
        public:
            Parser(std::string_view text, const CompileOptions& options, ParseResult& out)
                : lex(text), options(options), out(out), ast(out.ast) {
                Advance();
            }

            void Run() {
                std::vector<NodeId> statements;
                while (tok.type != Tok::End && ok()) {
                    if (Accept(Tok::Semicolon)) {
                        out.ast.complex = true;
                        continue;
                    }
                    statements.push_back(Statement());
                    if (!ok())
                        break;
                    if (Accept(Tok::Semicolon)) {
                        out.ast.complex = true;
                        continue;
                    }
                    if (tok.type != Tok::End)
                        Fail("expected ';' or end of expression");
                }
                Node block;
                block.kind = NodeKind::Block;
                ast.root = ast.AddList(block, statements);
                if (statements.size() == 1 && ast[statements[0]].kind == NodeKind::Return)
                    out.ast.complex = true;
            }

        private:
            bool ok() const {
                return out.ok;
            }

            void Fail(const char* message) {
                if (!out.ok)
                    return;
                out.ok = false;
                out.error = std::string(message) + " at offset " + std::to_string(tok.pos);
            }

            void Advance() {
                tok = lex.Next();
                if (tok.type == Tok::Error) {
                    Fail("unexpected character");
                    tok.type = Tok::End;
                    return;
                }
                if (tok.type == Tok::End)
                    return;
                // Canonical token stream for deduplication.
                if (!out.canonical.empty())
                    out.canonical.push_back(' ');
                if (tok.type == Tok::Ident)
                    out.canonical += NormaliseIdent(tok.text);
                else if (tok.type == Tok::String) {
                    out.canonical.push_back('\'');
                    out.canonical.append(tok.text);
                    out.canonical.push_back('\'');
                } else if (tok.type == Tok::Number) {
                    char buffer[32];
                    std::snprintf(buffer, sizeof(buffer), "%.17g", tok.number);
                    out.canonical += buffer;
                } else
                    out.canonical.append(tok.text);
            }

            bool Accept(Tok t) {
                if (tok.type != t)
                    return false;
                Advance();
                return true;
            }

            void Expect(Tok t, const char* message) {
                if (!Accept(t))
                    Fail(message);
            }

            struct Depth {
                Parser& p;
                explicit Depth(Parser& p) : p(p) {
                    if (++p.depth > p.options.maxDepth)
                        p.Fail("expression nested too deeply");
                }
                ~Depth() {
                    --p.depth;
                }
            };

            bool IsKeyword(std::string_view word) const {
                return tok.type == Tok::Ident && tok.text.size() == word.size() &&
                       LowerCopy(tok.text) == word;
            }

            NodeId Make(NodeKind kind, std::initializer_list<NodeId> kids = {}, uint8_t op = 0) {
                Node n;
                n.kind = kind;
                n.op = op;
                return ast.Add(n, kids);
            }

            NodeId Statement() {
                Depth guard(*this);
                if (!ok())
                    return ast.Number(0);
                if (IsKeyword("return")) {
                    Advance();
                    return Make(NodeKind::Return, {Expression()});
                }
                if (IsKeyword("break")) {
                    Advance();
                    return Make(NodeKind::Break);
                }
                if (IsKeyword("continue")) {
                    Advance();
                    return Make(NodeKind::Continue);
                }
                if (IsKeyword("loop")) {
                    Advance();
                    Expect(Tok::LParen, "expected '(' after loop");
                    const NodeId count = Expression();
                    Expect(Tok::Comma, "expected ',' in loop");
                    const NodeId body = Expression();
                    Expect(Tok::RParen, "expected ')' after loop");
                    return Make(NodeKind::Loop, {count, body});
                }
                if (IsKeyword("for_each")) {
                    Advance();
                    Expect(Tok::LParen, "expected '(' after for_each");
                    const NodeId var = Postfix();
                    if (ok() && ast[var].kind != NodeKind::Temp && ast[var].kind != NodeKind::Variable)
                        Fail("for_each requires a variable");
                    Expect(Tok::Comma, "expected ',' in for_each");
                    const NodeId collection = Expression();
                    Expect(Tok::Comma, "expected ',' in for_each");
                    const NodeId body = Expression();
                    Expect(Tok::RParen, "expected ')' after for_each");
                    return Make(NodeKind::ForEach, {var, collection, body});
                }
                const NodeId left = Expression();
                if (tok.type == Tok::Assign) {
                    Advance();
                    if (!Assignable(left))
                        Fail("left side of '=' is not assignable");
                    return Make(NodeKind::Assign, {left, Expression()});
                }
                return left;
            }

            bool Assignable(NodeId id) const {
                const Node& n = ast[id];
                switch (n.kind) {
                case NodeKind::Variable:
                case NodeKind::Temp:
                    return true;
                case NodeKind::Member:
                    return Assignable(ast.Kid(n, 0));
                case NodeKind::Arrow:
                    return true;
                default:
                    return false;
                }
            }

            NodeId Expression() {
                Depth guard(*this);
                return Ternary();
            }

            NodeId Ternary() {
                Depth guard(*this);
                NodeId cond = Coalesce();
                if (options.minEngineVersion < 11810) {
                    while (ok() && Accept(Tok::Question)) {
                        const NodeId yes = Ternary();
                        if (Accept(Tok::Colon))
                            cond = Make(NodeKind::Ternary, {cond, yes, Coalesce()});
                        else
                            return Make(NodeKind::Conditional, {cond, yes});
                    }
                    return cond;
                }
                if (!Accept(Tok::Question))
                    return cond;
                const NodeId yes = Ternary();
                if (Accept(Tok::Colon))
                    return Make(NodeKind::Ternary, {cond, yes, Ternary()});
                return Make(NodeKind::Conditional, {cond, yes});
            }

            NodeId Coalesce() {
                NodeId l = Or();
                while (ok() && Accept(Tok::Coalesce))
                    l = Make(NodeKind::Coalesce, {l, Or()});
                return l;
            }

            NodeId Or() {
                NodeId l = And();
                while (ok()) {
                    if (Accept(Tok::OrOr))
                        l = Make(NodeKind::Or, {l, And()});
                    else if (options.minEngineVersion < 11820 && Accept(Tok::AndAnd))
                        l = Make(NodeKind::And, {l, And()});
                    else
                        break;
                }
                return l;
            }

            NodeId And() {
                NodeId l = Equality();
                while (ok() && options.minEngineVersion >= 11820 && Accept(Tok::AndAnd))
                    l = Make(NodeKind::And, {l, Equality()});
                return l;
            }

            NodeId Bin(NodeId l, BinaryOp op, NodeId r) {
                return Make(NodeKind::Binary, {l, r}, static_cast<uint8_t>(op));
            }

            NodeId Equality() {
                NodeId l = Relational();
                while (ok()) {
                    if (Accept(Tok::EqEq))
                        l = Bin(l, BinaryOp::Eq, Relational());
                    else if (Accept(Tok::NotEq))
                        l = Bin(l, BinaryOp::Ne, Relational());
                    else
                        break;
                }
                return l;
            }

            NodeId Relational() {
                NodeId l = Additive();
                while (ok()) {
                    if (options.minEngineVersion < 11820 && Accept(Tok::EqEq))
                        l = Bin(l, BinaryOp::Eq, Additive());
                    else if (options.minEngineVersion < 11820 && Accept(Tok::NotEq))
                        l = Bin(l, BinaryOp::Ne, Additive());
                    else if (Accept(Tok::Lt))
                        l = Bin(l, BinaryOp::Lt, Additive());
                    else if (Accept(Tok::Gt))
                        l = Bin(l, BinaryOp::Gt, Additive());
                    else if (Accept(Tok::Le))
                        l = Bin(l, BinaryOp::Le, Additive());
                    else if (Accept(Tok::Ge))
                        l = Bin(l, BinaryOp::Ge, Additive());
                    else
                        break;
                }
                return l;
            }

            NodeId Additive() {
                NodeId l = Multiplicative();
                while (ok()) {
                    if (Accept(Tok::Plus))
                        l = Bin(l, BinaryOp::Add, Multiplicative());
                    else if (Accept(Tok::Minus))
                        l = Bin(l, BinaryOp::Sub, Multiplicative());
                    else
                        break;
                }
                return l;
            }

            NodeId Multiplicative() {
                NodeId l = Unary();
                while (ok()) {
                    if (Accept(Tok::Star))
                        l = Bin(l, BinaryOp::Mul, Unary());
                    else if (Accept(Tok::Slash))
                        l = Bin(l, BinaryOp::Div, Unary());
                    else
                        break;
                }
                return l;
            }

            NodeId Unary() {
                Depth guard(*this);
                if (!ok())
                    return ast.Number(0);
                if (Accept(Tok::Minus))
                    return Make(NodeKind::Unary, {Unary()}, static_cast<uint8_t>(UnaryOp::Neg));
                if (Accept(Tok::Bang))
                    return Make(NodeKind::Unary, {Unary()}, static_cast<uint8_t>(UnaryOp::Not));
                if (Accept(Tok::Plus))
                    return Unary();
                return Postfix();
            }

            NodeId Postfix() {
                NodeId base = Primary();
                while (ok()) {
                    if (Accept(Tok::LBracket)) {
                        const NodeId index = Expression();
                        Expect(Tok::RBracket, "expected ']'");
                        Node n;
                        n.kind = NodeKind::ArrayIndex;
                        if (ast[base].kind == NodeKind::Resource && ast[base].symbol != NoSymbol) {
                            // array.<name>[i]: a named render-controller array
                            n.symbol = ast[base].symbol;
                            base = ast.Add(n, {index});
                        } else {
                            base = ast.Add(n, {base, index});
                        }
                    } else if (Accept(Tok::Dot)) {
                        if (tok.type != Tok::Ident) {
                            Fail("expected member after '.'");
                            break;
                        }
                        const auto path = LowerCopy(tok.text);
                        base = Members(base, Split(path), 0);
                        Advance();
                    } else if (Accept(Tok::Arrow)) {
                        const NodeId target = Primary();
                        if (ok() && ast[target].kind != NodeKind::Variable && ast[target].kind != NodeKind::Query &&
                            ast[target].kind != NodeKind::Member)
                            Fail("'->' must be followed by a variable or query");
                        base = Make(NodeKind::Arrow, {base, target});
                    } else
                        break;
                }
                return base;
            }

            std::vector<NodeId> Arguments() {
                std::vector<NodeId> args;
                if (Accept(Tok::RParen))
                    return args;
                do {
                    args.push_back(Expression());
                } while (ok() && Accept(Tok::Comma));
                Expect(Tok::RParen, "expected ')' after arguments");
                return args;
            }

            NodeId Members(NodeId base, const std::vector<std::string_view>& parts, size_t from) {
                for (size_t i = from; i < parts.size(); ++i) {
                    if (parts[i].empty()) {
                        Fail("empty member name");
                        return base;
                    }
                    Node m;
                    m.kind = NodeKind::Member;
                    m.symbol = Intern(parts[i]);
                    base = ast.Add(m, {base});
                }
                return base;
            }

            NodeId Identifier() {
                const std::string id = NormaliseIdent(tok.text);
                Advance();
                const auto parts = Split(id);
                const std::string_view ns = parts[0];
                const bool call = tok.type == Tok::LParen;
                std::vector<NodeId> args;
                if (call) {
                    Advance();
                    args = Arguments();
                }
                Node n;
                if (parts.size() == 1) {
                    if (ns == "this" && !call) {
                        n.kind = NodeKind::This;
                        return ast.Add(n);
                    }
                    if ((ns == "true" || ns == "false") && !call)
                        return ast.Number(ns == "true" ? 1.0 : 0.0);
                    n.kind = NodeKind::Unknown;
                    n.symbol = Intern(id);
                    return ast.Add(n);
                }
                const std::string_view name = parts[1];
                if (name.empty()) {
                    Fail("empty identifier segment");
                    return ast.Number(0);
                }
                if (ns == "variable" || ns == "temp" || ns == "context") {
                    if (call) {
                        Fail("variables cannot be called");
                        return ast.Number(0);
                    }
                    n.kind = ns == "variable" ? NodeKind::Variable : ns == "temp" ? NodeKind::Temp : NodeKind::Context;
                    n.symbol = Intern(name);
                    return Members(ast.Add(n), parts, 2);
                }
                if (ns == "query") {
                    if (call && parts.size() > 2)
                        Fail("cannot call a query member");
                    n.kind = NodeKind::Query;
                    n.symbol = Intern(name);
                    n.query = ResolveQuery(name);
                    return Members(ast.AddList(n, args), parts, 2);
                }
                if (ns == "math") {
                    if (parts.size() == 2 && name == "pi" && !call)
                        return ast.Number(std::numbers::pi);
                    uint8_t ease = 0;
                    const MathFn fn = parts.size() == 2 ? ResolveMath(name, ease) : MathFn::Unknown;
                    if (fn == MathFn::Unknown || !call) {
                        n.kind = NodeKind::Unknown;
                        n.symbol = Intern(id);
                        return ast.Add(n);
                    }
                    if (args.size() != bedrock::Describe(fn).arity) {
                        Fail("incorrect argument count for math function");
                        return ast.Number(0);
                    }
                    if (fn == MathFn::Pi)
                        return ast.Number(std::numbers::pi);
                    n.kind = NodeKind::Math;
                    n.op = static_cast<uint8_t>(fn);
                    n.aux = ease;
                    return ast.AddList(n, args);
                }
                if (ns == "geometry" || ns == "material" || ns == "texture" || ns == "array") {
                    n.kind = NodeKind::Resource;
                    n.text = static_cast<uint32_t>(ast.strings.size());
                    ast.strings.push_back(id);
                    if (ns == "array")
                        n.symbol = Intern(id);
                    return ast.Add(n);
                }
                n.kind = NodeKind::Unknown;
                n.symbol = Intern(id);
                return ast.Add(n);
            }

            NodeId Primary() {
                Depth guard(*this);
                if (!ok())
                    return ast.Number(0);
                switch (tok.type) {
                case Tok::Number: {
                    const double v = tok.number;
                    Advance();
                    return ast.Number(v);
                }
                case Tok::String: {
                    Node n;
                    n.kind = NodeKind::String;
                    n.text = static_cast<uint32_t>(ast.strings.size());
                    ast.strings.emplace_back(tok.text);
                    Advance();
                    return ast.Add(n);
                }
                case Tok::Ident:
                    if (IsKeyword("return") || IsKeyword("loop") || IsKeyword("for_each") || IsKeyword("break") ||
                        IsKeyword("continue")) {
                        // Statements may appear where a value is expected only inside braces.
                        Fail("statement keyword used as a value");
                        return ast.Number(0);
                    }
                    return Identifier();
                case Tok::LParen: {
                    Advance();
                    const NodeId e = Expression();
                    Expect(Tok::RParen, "expected ')'");
                    return e;
                }
                case Tok::LBrace: {
                    Advance();
                    std::vector<NodeId> statements;
                    while (ok() && tok.type != Tok::RBrace && tok.type != Tok::End) {
                        if (Accept(Tok::Semicolon))
                            continue;
                        statements.push_back(Statement());
                        if (!ok())
                            break;
                        if (!Accept(Tok::Semicolon) && tok.type != Tok::RBrace)
                            Fail("expected ';' in block");
                    }
                    Expect(Tok::RBrace, "expected '}'");
                    Node n;
                    n.kind = NodeKind::Block;
                    n.braces = true;
                    return ast.AddList(n, statements);
                }
                default:
                    Fail("unexpected token");
                    return ast.Number(0);
                }
            }

            Lexer lex;
            const CompileOptions& options;
            ParseResult& out;
            Ast& ast;
            Token tok;
            int depth = 0;
        };
    }

    MathFn ResolveMath(std::string_view name, uint8_t& ease) {
        static constexpr std::pair<std::string_view, MathFn> kFunctions[] = {
            {"abs", MathFn::Abs},
            {"acos", MathFn::Acos},
            {"asin", MathFn::Asin},
            {"atan", MathFn::Atan},
            {"atan2", MathFn::Atan2},
            {"ceil", MathFn::Ceil},
            {"clamp", MathFn::Clamp},
            {"copy_sign", MathFn::CopySign},
            {"cos", MathFn::Cos},
            {"cosh", MathFn::Cosh},
            {"die_roll", MathFn::DieRoll},
            {"die_roll_integer", MathFn::DieRollInteger},
            {"exp", MathFn::Exp},
            {"floor", MathFn::Floor},
            {"hermite_blend", MathFn::HermiteBlend},
            {"inverse_lerp", MathFn::InverseLerp},
            {"lerp", MathFn::Lerp},
            {"lerprotate", MathFn::LerpRotate},
            {"ln", MathFn::Ln},
            {"max", MathFn::Max},
            {"min", MathFn::Min},
            {"min_angle", MathFn::MinAngle},
            {"mod", MathFn::Mod},
            {"pi", MathFn::Pi},
            {"pow", MathFn::Pow},
            {"random", MathFn::Random},
            {"random_integer", MathFn::RandomInteger},
            {"round", MathFn::Round},
            {"sign", MathFn::Sign},
            {"sin", MathFn::Sin},
            {"sinh", MathFn::Sinh},
            {"sqrt", MathFn::Sqrt},
            {"tanh", MathFn::Tanh},
            {"trunc", MathFn::Trunc},
        };
        for (const auto& [n, fn] : kFunctions)
            if (n == name)
                return fn;
        if (!name.starts_with("ease_"))
            return MathFn::Unknown;
        std::string_view rest = name.substr(5);
        uint8_t mode;
        if (rest.starts_with("in_out_")) {
            mode = 2;
            rest = rest.substr(7);
        } else if (rest.starts_with("in_")) {
            mode = 0;
            rest = rest.substr(3);
        } else if (rest.starts_with("out_")) {
            mode = 1;
            rest = rest.substr(4);
        } else
            return MathFn::Unknown;
        static constexpr std::string_view kCurves[] = {"quad", "cubic", "quart", "quint",   "sine",
                                                       "expo", "circ",  "back",  "elastic", "bounce"};
        for (size_t i = 0; i < std::size(kCurves); ++i)
            if (kCurves[i] == rest) {
                ease = static_cast<uint8_t>(i * 3 + mode);
                return MathFn::Ease;
            }
        return MathFn::Unknown;
    }

    ParseResult Parse(std::string_view source, const CompileOptions& options) {
        ParseResult result;
        if (source.size() > options.maxSourceLength) {
            result.ok = false;
            result.error = "expression exceeds maximum length";
        } else {
            Parser parser(source, options, result);
            parser.Run();
        }
        // Left-associative chains ("1+a+a+...") are parsed in loops, so the
        // tree can still be deeper than the parser's recursion limit; later
        // passes recurse over it, so bound the depth to protect the stack.
        if (result.ok) {
            const Ast& ast = result.ast;
            std::vector<std::pair<NodeId, int>> stack{{ast.root, 1}};
            const int limit = options.maxDepth * 2;
            while (!stack.empty()) {
                const auto [id, depth] = stack.back();
                stack.pop_back();
                if (depth > limit) {
                    result.ok = false;
                    result.error = "expression nested too deeply";
                    break;
                }
                const Node& n = ast[id];
                for (uint32_t i = 0; i < n.count; ++i)
                    stack.emplace_back(ast.Kid(n, i), depth + 1);
            }
        }
        if (!result.ok) {
            result.ast = {};
            Node block;
            block.kind = NodeKind::Block;
            result.ast.root = result.ast.Add(block);
        }
        return result;
    }
}
