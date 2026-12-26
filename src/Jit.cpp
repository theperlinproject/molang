#include "Bytecode.hpp"

#include <bit>
#include <limits>
#include <cstring>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#define MOLANG_JIT_X64 1
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#if defined(WINAPI_FAMILY) && WINAPI_FAMILY == WINAPI_FAMILY_APP
#undef MOLANG_JIT_X64 // UWP/Xbox forbid generating executable code
#endif
#elif defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#else
#undef MOLANG_JIT_X64
#endif
#endif

namespace molang::detail {
    double KernelScalar(Op op, uint8_t aux, double a, double b, double c);

    struct JitArgs {
        const void* inputs;
        const void* outputs;
        void* result;
        const void* constants;
        uint64_t bytes; // full 32-byte vectors only
    };

    struct JitCode {
        void* memory = nullptr;
        size_t size = 0;
        void (*entry)(const JitArgs*) = nullptr;
        std::vector<double> constants; // builtins, kernel constants, immediates
        std::vector<float> floats;
        ~JitCode();
    };

#ifdef MOLANG_JIT_X64
    namespace {
        double JitCall(double a, double b, double c, double packed) {
            const auto bits = static_cast<uint32_t>(packed);
            return KernelScalar(static_cast<Op>(bits >> 8), static_cast<uint8_t>(bits & 0xff), a, b, c);
        }

        enum Gpr : int { RAX = 0, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8, R9, R10, R11, R12, R13, R14, R15 };

        struct Mem {
            int base;
            int index = -1;
            int32_t disp = 0;
        };

        // Minimal x86-64 encoder for the instructions the kernels need.
        class Asm {
        public:
            std::vector<uint8_t> b;

            void Byte(uint8_t v) {
                b.push_back(v);
            }
            void Dword(uint32_t v) {
                for (int i = 0; i < 4; ++i)
                    b.push_back(static_cast<uint8_t>(v >> (8 * i)));
            }
            void Qword(uint64_t v) {
                for (int i = 0; i < 8; ++i)
                    b.push_back(static_cast<uint8_t>(v >> (8 * i)));
            }

            // ModRM (+SIB) for [base + index + disp32]; always uses a 32-bit displacement.
            void ModMem(int reg, const Mem& m) {
                const bool sib = m.index >= 0 || (m.base & 7) == 4;
                Byte(static_cast<uint8_t>(0x80 | ((reg & 7) << 3) | (sib ? 4 : (m.base & 7))));
                if (sib)
                    Byte(static_cast<uint8_t>(((m.index >= 0 ? (m.index & 7) : 4) << 3) | (m.base & 7)));
                Dword(static_cast<uint32_t>(m.disp));
            }

            // 3-byte VEX prefix.
            void Vex(int map, int pp, bool l256, bool w, int reg, int vvvv, int x, int bReg) {
                Byte(0xC4);
                Byte(static_cast<uint8_t>(((~reg >> 3) & 1) << 7 | ((~x >> 3) & 1) << 6 | ((~bReg >> 3) & 1) << 5 | map));
                Byte(static_cast<uint8_t>((w ? 0x80 : 0) | ((~vvvv & 15) << 3) | (l256 ? 4 : 0) | pp));
            }

            // op ymm_d, ymm_s1, ymm_s2 (map 0F, pp 66)
            void VOp(uint8_t opcode, int d, int s1, int s2, int map = 1, int pp = 1) {
                Vex(map, pp, true, false, d, s1, 0, s2);
                Byte(opcode);
                Byte(static_cast<uint8_t>(0xC0 | ((d & 7) << 3) | (s2 & 7)));
            }
            void VOpMem(uint8_t opcode, int d, int s1, const Mem& m, int map = 1, int pp = 1, bool l256 = true) {
                Vex(map, pp, l256, false, d, s1, m.index >= 0 ? m.index : 0, m.base);
                Byte(opcode);
                ModMem(d, m);
            }

            void Load(int ymm, const Mem& m) {
                VOpMem(0x10, ymm, 0, m);
            }
            void Store(const Mem& m, int ymm) {
                VOpMem(0x11, ymm, 0, m);
            }
            void LoadSd(int xmm, const Mem& m) {
                VOpMem(0x10, xmm, 0, m, 1, 3, false);
            }
            void StoreSd(const Mem& m, int xmm) {
                VOpMem(0x11, xmm, 0, m, 1, 3, false);
            }
            void Broadcast(int ymm, const Mem& m) {
                VOpMem(0x19, ymm, 0, m, 2, 1, true);
            }
            void Cmp(int d, int s1, int s2, uint8_t pred) {
                VOp(0xC2, d, s1, s2);
                Byte(pred);
            }
            // d = mask ? s2 : s1
            void Blend(int d, int s1, int s2, int mask) {
                VOp(0x4B, d, s1, s2, 3, 1);
                Byte(static_cast<uint8_t>(mask << 4));
            }
            void Round(int d, int s, uint8_t mode) {
                VOp(0x09, d, 0, s, 3, 1);
                Byte(mode);
            }
            void Sqrt(int d, int s) {
                VOp(0x51, d, 0, s);
            }
            void Vzeroupper() {
                Byte(0xC5);
                Byte(0xF8);
                Byte(0x77);
            }

            void Rex(bool w, int reg, int index, int base) {
                const uint8_t r = static_cast<uint8_t>(0x40 | (w ? 8 : 0) | ((reg >> 3) & 1) << 2 |
                                                       ((index >> 3) & 1) << 1 | ((base >> 3) & 1));
                if (r != 0x40)
                    Byte(r);
            }
            void Push(int r) {
                Rex(false, 0, 0, r);
                Byte(static_cast<uint8_t>(0x50 | (r & 7)));
            }
            void Pop(int r) {
                Rex(false, 0, 0, r);
                Byte(static_cast<uint8_t>(0x58 | (r & 7)));
            }
            void MovLoad(int r, const Mem& m) {
                Rex(true, r, m.index >= 0 ? m.index : 0, m.base);
                Byte(0x8B);
                ModMem(r, m);
            }
            void MovReg(int dst, int src) {
                Rex(true, src, 0, dst);
                Byte(0x89);
                Byte(static_cast<uint8_t>(0xC0 | ((src & 7) << 3) | (dst & 7)));
            }
            void MovImm(int r, uint64_t v) {
                Rex(true, 0, 0, r);
                Byte(static_cast<uint8_t>(0xB8 | (r & 7)));
                Qword(v);
            }
            void AluImm(int ext, int r, int32_t v) { // add=0, sub=5
                Rex(true, 0, 0, r);
                Byte(0x81);
                Byte(static_cast<uint8_t>(0xC0 | (ext << 3) | (r & 7)));
                Dword(static_cast<uint32_t>(v));
            }
            void CmpReg(int a, int bReg) { // cmp a, b
                Rex(true, bReg, 0, a);
                Byte(0x39);
                Byte(static_cast<uint8_t>(0xC0 | ((bReg & 7) << 3) | (a & 7)));
            }
            void Lea(int r, const Mem& m) {
                Rex(true, r, m.index >= 0 ? m.index : 0, m.base);
                Byte(0x8D);
                ModMem(r, m);
            }
            void XorReg32(int r) {
                Rex(false, r, 0, r);
                Byte(0x31);
                Byte(static_cast<uint8_t>(0xC0 | ((r & 7) << 3) | (r & 7)));
            }
            size_t Jae() {
                Byte(0x0F);
                Byte(0x83);
                Dword(0);
                return b.size();
            }
            void Jmp(size_t target) {
                Byte(0xE9);
                Dword(static_cast<uint32_t>(static_cast<int64_t>(target) - static_cast<int64_t>(b.size() + 4)));
            }
            void Patch(size_t after, size_t target) {
                const auto rel = static_cast<uint32_t>(static_cast<int64_t>(target) - static_cast<int64_t>(after));
                std::memcpy(&b[after - 4], &rel, 4);
            }
            void CallRax() {
                Byte(0xFF);
                Byte(0xD0);
            }
            void Ret() {
                Byte(0xC3);
            }
        };

        // VEX opcodes, map 0F, prefix 66
        constexpr uint8_t kAdd = 0x58, kMul = 0x59, kSub = 0x5C, kMin = 0x5D, kDiv = 0x5E, kMax = 0x5F;
        constexpr uint8_t kAnd = 0x54, kAndn = 0x55, kOr = 0x56, kXor = 0x57;
        constexpr uint8_t kLtOq = 0x11, kLeOq = 0x12, kEqOq = 0x00, kNeqUq = 0x04;

        // Builtin constants at the start of the constant area.
        enum Builtin { kOne, kZero, kSign, kHalf, kThree, kTwo, kBuiltins };

        // Leaf kernel. The three temporary registers are disjoint from all
        // live slots, including a destination sharing its last source's slot.
        // Stay within the volatile register set on both ABIs.
        bool FloatBody(const KernelProgram& k, JitCode& code, std::vector<uint8_t>& bytes) {
#ifdef _WIN32
            constexpr int arg = RCX, limit = 6;
#else
            constexpr int arg = RDI, limit = 16;
#endif
            if (k.scratch > limit - 5 || k.code.empty() || k.code.size() > 256)
                return false;
            Asm a;
            auto& pool = code.floats;
            pool = {-0.f, std::numeric_limits<float>::infinity()};
            for (double x : k.constants) pool.push_back(static_cast<float>(x));
            for (double x : k.immediates) pool.push_back(static_cast<float>(x));
            a.MovLoad(R8, {arg, -1, 0});
            a.MovLoad(R9, {arg, -1, 8});
            a.MovLoad(R10, {arg, -1, 24});
            a.MovLoad(R11, {arg, -1, 32});
            a.XorReg32(RDX);
            auto broadcast = [&](int dst, size_t index) {
                a.VOpMem(0x18, dst, 0, {R10, -1, static_cast<int32_t>(index * 4)}, 2, 1);
            };
            broadcast(3, 0);
            broadcast(4, 1);
            // Clear the sign only in the comparison. Preserve negative zero.
            auto finite = [&](int reg) {
                a.VOp(0x55, 2, 3, reg, 1, 0); // vandnps
                a.VOp(0xc2, 2, 2, 4, 1, 0);
                a.Byte(0x11); // ordered less than +infinity
                a.VOp(0x54, reg, reg, 2, 1, 0);
            };
            const int first = k.inputs + static_cast<int>(k.constants.size());
            auto source = [&](int slot, int temp) {
                if (slot >= first)
                    return 5 + slot - first;
                if (slot >= k.inputs) {
                    broadcast(temp, 2 + slot - k.inputs);
                } else {
                    a.MovLoad(RAX, {R8, -1, slot * 8});
                    a.VOpMem(0x10, temp, 0, {RAX, RDX}, 1, 0);
                    finite(temp);
                }
                return temp;
            };
            const size_t top = a.b.size();
            a.CmpReg(RDX, R11);
            const auto done = a.Jae();
            for (const auto& i : k.code) {
                uint8_t op;
                switch (i.op) {
                case Op::Add: case Op::AddK: op = 0x58; break;
                case Op::Sub: case Op::KSub: op = 0x5c; break;
                case Op::Mul: case Op::MulK: op = 0x59; break;
                default: return false;
                }
                int x = source(i.a, 0), y = 1;
                if (i.op == Op::AddK || i.op == Op::MulK || i.op == Op::KSub)
                    broadcast(y, 2 + k.constants.size() + i.b);
                else
                    y = source(i.b, 1);
                if (i.op == Op::KSub) std::swap(x, y);
                const int dst = 5 + i.d - first;
                a.VOp(op, dst, x, y, 1, 0);
                finite(dst);
            }
            for (size_t j = 0; j < k.outputs.size(); ++j) {
                const int reg = source(k.outputs[j], 0);
                a.MovLoad(RAX, {R9, -1, static_cast<int32_t>(j * 8)});
                a.VOpMem(0x11, reg, 0, {RAX, RDX}, 1, 0);
            }
            a.AluImm(0, RDX, 32);
            a.Jmp(top);
            a.Patch(done, a.b.size());
            a.Vzeroupper();
            a.Ret();
            bytes = std::move(a.b);
            return true;
        }

        class Compiler {
        public:
            explicit Compiler(const KernelProgram& k) : k(k) {
                // Scratch values live in ymm4..ymm13 unless library calls,
                // which clobber every vector register, are present.
                if (!k.calls)
                    registers = std::min<size_t>(k.scratch, 10);
            }

            bool Build(std::vector<uint8_t>& code, std::vector<double>& constants) {
                constants = {1.0, 0.0, -0.0, 0.49999999999999994, 3.0, 2.0};
                constants.insert(constants.end(), k.constants.begin(), k.constants.end());
                constants.insert(constants.end(), k.immediates.begin(), k.immediates.end());
                const size_t frameSlots = constants.size() + k.scratch;
                if (frameSlots > 4096)
                    return false;
#ifdef _WIN32
                const int args = RCX;
                const int saved[] = {RBX, RBP, RSI, RDI, R12, R13, R14, R15};
                // xmm6-xmm15 are callee-saved on Windows.
                const size_t xmmSave = registers ? 10 * 16 : 0;
#else
                const int args = RDI;
                const int saved[] = {RBX, RBP, R12, R13, R14, R15};
                const size_t xmmSave = 0;
#endif
                for (int r : saved)
                    a.Push(r);
                frameBytes = static_cast<int32_t>(((32 + xmmSave + frameSlots * 32 + 15) & ~size_t{15}) + 8);
                a.AluImm(5, RSP, frameBytes);
                a.Lea(RBX, {RSP, -1, static_cast<int32_t>(32 + xmmSave)});
                for (size_t x = 0; x < xmmSave / 16; ++x)
                    a.VOpMem(0x11, static_cast<int>(6 + x), 0, {RSP, -1, static_cast<int32_t>(32 + x * 16)}, 1, 0, false);
                a.MovReg(R15, args);
                a.MovLoad(R13, {R15, -1, 0});
                a.MovLoad(R14, {R15, -1, 8});
                a.MovLoad(RBP, {R15, -1, 32});
                a.XorReg32(R12);
                a.MovLoad(RAX, {R15, -1, 24});
                for (size_t c = 0; c < constants.size(); ++c) {
                    a.Broadcast(0, {RAX, -1, static_cast<int32_t>(c * 8)});
                    a.Store(ConstMem(c), 0);
                }
                const size_t top = a.b.size();
                a.CmpReg(R12, RBP);
                const size_t exit = a.Jae();
                for (const Insn& i : k.code)
                    if (!Emit(i))
                        return false;
                const int result = Src(k.result, 0);
                a.MovLoad(RAX, {R15, -1, 16});
                a.Store({RAX, R12, 0}, result);
                for (size_t o = 0; o < k.outputs.size(); ++o) {
                    const int v = Src(k.outputs[o], 0);
                    a.MovLoad(RAX, {R14, -1, static_cast<int32_t>(o * 8)});
                    a.Store({RAX, R12, 0}, v);
                }
                a.AluImm(0, R12, 32);
                a.Jmp(top);
                a.Patch(exit, a.b.size());
                a.Vzeroupper();
                for (size_t x = 0; x < xmmSave / 16; ++x)
                    a.VOpMem(0x10, static_cast<int>(6 + x), 0, {RSP, -1, static_cast<int32_t>(32 + x * 16)}, 1, 0, false);
                a.AluImm(0, RSP, frameBytes);
                for (int idx = static_cast<int>(std::size(saved)) - 1; idx >= 0; --idx)
                    a.Pop(saved[idx]);
                a.Ret();
                code = std::move(a.b);
                return true;
            }

        private:
            static constexpr int kResult = 3, kT1 = 14, kT2 = 15;

            Mem ConstMem(size_t c) const {
                return {RBX, -1, static_cast<int32_t>(c * 32)};
            }
            Mem BuiltinMem(Builtin b) const {
                return ConstMem(static_cast<size_t>(b));
            }
            Mem ImmMem(size_t i) const {
                return ConstMem(kBuiltins + k.constants.size() + i);
            }
            size_t ScratchIndex(uint16_t slot) const {
                return slot - k.inputs - k.constants.size();
            }
            bool IsScratch(uint16_t slot) const {
                return slot >= k.inputs + k.constants.size();
            }
            // Register holding a scratch slot, or -1 when it lives in memory.
            int RegisterOf(uint16_t slot) const {
                if (!IsScratch(slot))
                    return -1;
                const size_t s = ScratchIndex(slot);
                return s < registers ? static_cast<int>(4 + s) : -1;
            }
            Mem SlotMem(uint16_t slot, int lane = 0) const {
                size_t index;
                if (!IsScratch(slot))
                    index = kBuiltins + (slot - k.inputs);
                else
                    index = kBuiltins + k.constants.size() + k.immediates.size() + ScratchIndex(slot);
                return {RBX, -1, static_cast<int32_t>(index * 32 + lane * 8)};
            }
            // Returns a register holding the slot's value, loading into `temp` if needed.
            int Src(uint16_t slot, int temp) {
                if (const int r = RegisterOf(slot); r >= 0)
                    return r;
                if (slot < k.inputs) {
                    a.MovLoad(RAX, {R13, -1, static_cast<int32_t>(slot * 8)});
                    a.Load(temp, {RAX, R12, 0});
                } else {
                    a.Load(temp, SlotMem(slot));
                }
                return temp;
            }
            void LoadLane(int xmm, uint16_t slot, int lane) {
                if (slot < k.inputs) {
                    a.MovLoad(RAX, {R13, -1, static_cast<int32_t>(slot * 8)});
                    a.LoadSd(xmm, {RAX, R12, lane * 8});
                } else {
                    a.LoadSd(xmm, SlotMem(slot, lane));
                }
            }

            bool Emit(const Insn& i) {
                const int n = OperandCount(i.op);
                if (IsCallOp(i.op)) {
                    // Library math once per lane so results match every backend exactly.
                    a.Vzeroupper();
                    for (int lane = 0; lane < 4; ++lane) {
                        LoadLane(0, i.a, lane);
                        if (n >= 2)
                            LoadLane(1, i.b, lane);
                        if (n >= 3)
                            LoadLane(2, i.c, lane);
                        const double packed = static_cast<double>((static_cast<uint32_t>(i.op) << 8) | i.aux);
                        a.MovImm(RAX, std::bit_cast<uint64_t>(packed));
                        a.Byte(0xC4); // vmovq xmm3, rax
                        a.Byte(0xE1);
                        a.Byte(0xF9);
                        a.Byte(0x6E);
                        a.Byte(0xD8);
                        a.MovImm(RAX, reinterpret_cast<uint64_t>(&JitCall));
                        a.CallRax();
                        a.StoreSd(SlotMem(i.d, lane), 0);
                    }
                    return true;
                }
                const int x = n >= 1 ? Src(i.a, 0) : 0;
                const int y = n >= 2 ? Src(i.b, 1) : 0;
                const int z = n >= 3 ? Src(i.c, 2) : 0;
                const int dr = RegisterOf(i.d);
                // Every sequence writes d only in its last instruction, so d
                // may share a register with an operand.
                const int d = dr >= 0 ? dr : kResult;
                const int R = kResult;
                switch (i.op) {
                case Op::Neg:
                    a.VOpMem(kXor, d, x, BuiltinMem(kSign));
                    break;
                case Op::Not:
                    a.Load(kT1, BuiltinMem(kZero));
                    a.Cmp(R, x, kT1, kEqOq);
                    a.VOpMem(kAnd, d, R, BuiltinMem(kOne));
                    break;
                case Op::Bool:
                    a.Load(kT1, BuiltinMem(kZero));
                    a.Cmp(R, x, kT1, kNeqUq);
                    a.VOpMem(kAnd, d, R, BuiltinMem(kOne));
                    break;
                case Op::Add:
                    a.VOp(kAdd, d, x, y);
                    break;
                case Op::Sub:
                    a.VOp(kSub, d, x, y);
                    break;
                case Op::Mul:
                    a.VOp(kMul, d, x, y);
                    break;
                case Op::Div:
                    a.Load(kT2, BuiltinMem(kZero));
                    a.Cmp(kT1, y, kT2, kEqOq);
                    a.Load(kT2, BuiltinMem(kOne));
                    a.Blend(kT2, y, kT2, kT1);
                    a.VOp(kDiv, R, x, kT2);
                    a.VOp(kAndn, d, kT1, R);
                    break;
                case Op::AddK:
                    a.VOpMem(kAdd, d, x, ImmMem(i.b));
                    break;
                case Op::MulK:
                    a.VOpMem(kMul, d, x, ImmMem(i.b));
                    break;
                case Op::KSub:
                    a.Load(R, ImmMem(i.b));
                    a.VOp(kSub, d, R, x);
                    break;
                case Op::DivK:
                    a.VOpMem(kDiv, d, x, ImmMem(i.b));
                    break;
                case Op::MulAdd:
                    a.VOp(kMul, R, x, y);
                    a.VOp(kAdd, d, R, z);
                    break;
                case Op::Lt:
                case Op::Gt:
                case Op::Le:
                case Op::Ge:
                case Op::Eq:
                case Op::Ne: {
                    const bool swap = i.op == Op::Gt || i.op == Op::Ge;
                    const uint8_t pred = i.op == Op::Lt || i.op == Op::Gt   ? kLtOq
                                         : i.op == Op::Le || i.op == Op::Ge ? kLeOq
                                         : i.op == Op::Eq                   ? kEqOq
                                                                            : kNeqUq;
                    a.Cmp(R, swap ? y : x, swap ? x : y, pred);
                    a.VOpMem(kAnd, d, R, BuiltinMem(kOne));
                    break;
                }
                case Op::And:
                case Op::Or:
                    a.Load(kT2, BuiltinMem(kZero));
                    a.Cmp(kT1, x, kT2, kNeqUq);
                    a.Cmp(kT2, y, kT2, kNeqUq);
                    a.VOp(i.op == Op::And ? kAnd : kOr, R, kT1, kT2);
                    a.VOpMem(kAnd, d, R, BuiltinMem(kOne));
                    break;
                case Op::Select:
                    a.Load(kT2, BuiltinMem(kZero));
                    a.Cmp(kT1, x, kT2, kNeqUq);
                    a.Blend(d, z, y, kT1);
                    break;
                case Op::Abs:
                    a.Load(R, BuiltinMem(kSign));
                    a.VOp(kAndn, d, R, x);
                    break;
                case Op::Sqrt:
                    a.VOpMem(kMax, R, x, BuiltinMem(kZero));
                    a.Sqrt(d, R);
                    break;
                case Op::Sign:
                    a.Load(kT2, BuiltinMem(kZero));
                    a.Cmp(kT1, kT2, x, kLtOq);
                    a.VOpMem(kAnd, kT1, kT1, BuiltinMem(kOne));
                    a.Cmp(R, x, kT2, kLtOq);
                    a.VOpMem(kAnd, R, R, BuiltinMem(kOne));
                    a.VOp(kSub, d, kT1, R);
                    break;
                case Op::CopySign:
                    a.Load(kT2, BuiltinMem(kSign));
                    a.VOp(kAndn, kT1, kT2, x);
                    a.VOp(kAnd, R, kT2, y);
                    a.VOp(kOr, d, kT1, R);
                    break;
                case Op::Min:
                    a.VOp(kMin, d, y, x);
                    break;
                case Op::Max:
                    a.VOp(kMax, d, y, x);
                    break;
                case Op::Clamp:
                    a.VOp(kMax, R, y, x);
                    a.VOp(kMin, d, z, R);
                    break;
                case Op::Lerp:
                    a.VOp(kSub, R, y, x);
                    a.VOp(kMul, R, R, z);
                    a.VOp(kAdd, d, x, R);
                    break;
                case Op::InverseLerp:
                    a.Cmp(kT1, y, x, kEqOq);
                    a.VOp(kSub, kT2, z, x);
                    a.VOp(kSub, R, y, x);
                    a.VOp(kDiv, R, kT2, R);
                    a.VOp(kAndn, d, kT1, R);
                    break;
                case Op::Hermite:
                    a.VOpMem(kMul, kT1, x, BuiltinMem(kThree));
                    a.VOp(kMul, kT1, kT1, x);
                    a.VOpMem(kMul, kT2, x, BuiltinMem(kTwo));
                    a.VOp(kMul, kT2, kT2, x);
                    a.VOp(kMul, kT2, kT2, x);
                    a.VOp(kSub, d, kT1, kT2);
                    break;
                case Op::Floor:
                    a.Round(d, x, 0x09);
                    break;
                case Op::Ceil:
                    a.Round(d, x, 0x0A);
                    break;
                case Op::Trunc:
                    a.Round(d, x, 0x0B);
                    break;
                case Op::Round:
                    a.VOpMem(kAnd, R, x, BuiltinMem(kSign));
                    a.VOpMem(kOr, R, R, BuiltinMem(kHalf));
                    a.VOp(kAdd, R, x, R);
                    a.Round(d, R, 0x0B);
                    break;
                default:
                    return false;
                }
                if (dr < 0)
                    a.Store(SlotMem(i.d), d);
                return true;
            }

            const KernelProgram& k;
            Asm a;
            size_t registers = 0;
            int32_t frameBytes = 0;
        };

        void* Allocate(size_t size) {
#ifdef _WIN32
            return VirtualAlloc(nullptr, size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
            void* p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            return p == MAP_FAILED ? nullptr : p;
#endif
        }

        // Write, then make executable and never writable again (W^X).
        bool Seal(void* p, size_t size) {
#ifdef _WIN32
            DWORD old;
            if (!VirtualProtect(p, size, PAGE_EXECUTE_READ, &old))
                return false;
            FlushInstructionCache(GetCurrentProcess(), p, size);
            return true;
#else
            return mprotect(p, size, PROT_READ | PROT_EXEC) == 0;
#endif
        }

        void Release(void* p, size_t size) {
#ifdef _WIN32
            (void)size;
            VirtualFree(p, 0, MEM_RELEASE);
#else
            munmap(p, size);
#endif
        }
    }

    JitCode::~JitCode() {
        if (memory)
            Release(memory, size);
    }

    bool JitAvailable() {
        return HostCpu().avx;
    }

    std::shared_ptr<JitCode> CompileJit(const KernelProgram& k) {
        if (!JitAvailable())
            return nullptr;
        std::vector<uint8_t> bytes;
        auto code = std::make_shared<JitCode>();
        if (k.narrow ? !FloatBody(k, *code, bytes) : !Compiler(k).Build(bytes, code->constants))
            return nullptr;
        // Entry is placed after a padding prefix: some sanitizers read the
        // bytes just before an indirect call target.
        constexpr size_t kPrefix = 64;
        const size_t page = 4096;
        const size_t size = (kPrefix + bytes.size() + page - 1) & ~(page - 1);
        void* p = Allocate(size);
        if (!p)
            return nullptr;
        std::memset(p, 0xCC, kPrefix);
        std::memcpy(static_cast<uint8_t*>(p) + kPrefix, bytes.data(), bytes.size());
        if (!Seal(p, size)) {
            Release(p, size);
            return nullptr;
        }
        code->memory = p;
        code->size = size;
        code->entry = reinterpret_cast<void (*)(const JitArgs*)>(static_cast<uint8_t*>(p) + kPrefix);
        return code;
    }

    // Generated code carries no function-type signature for UBSan to verify.
#if defined(__clang__)
    __attribute__((no_sanitize("function")))
#endif
    void RunFloatJit(const JitCode& code, const float* const* inputs, float* const* outputs, size_t count) {
        JitArgs args{inputs, outputs, nullptr, code.floats.data(), count * sizeof(float)};
        code.entry(&args);
    }

    // Generated code carries no function-type signature for UBSan to verify.
#if defined(__clang__)
    __attribute__((no_sanitize("function")))
#endif
    bool RunJit(const JitCode& code, const KernelProgram& k, const BatchColumns& columns, std::span<double> result) {
        const size_t whole = columns.count & ~size_t{3};
        if (whole) {
            JitArgs args{columns.inputs.data(), columns.outputs.data(), result.data(), code.constants.data(),
                         whole * 8};
            code.entry(&args);
        }
        if (whole < columns.count)
            RunKernelScalar(k, columns, result, whole, columns.count);
        return true;
    }
#else
    void RunFloatJit(const JitCode&, const float* const*, float* const*, size_t) {}
    JitCode::~JitCode() = default;
    bool JitAvailable() {
        return false;
    }
    std::shared_ptr<JitCode> CompileJit(const KernelProgram&) {
        return nullptr;
    }
    bool RunJit(const JitCode&, const KernelProgram&, const BatchColumns&, std::span<double>) {
        return false;
    }
#endif
}
