#pragma once
// Opcodes and the instruction record, with no functions. The SIMD kernels are
// compiled with wider instruction sets and include only this header, so they
// instantiate nothing that could be shared with (and replace) baseline code.
#include <cstdint>

namespace molang::detail {
    enum class Op : uint8_t {
        Const,    // d = K[a]
        Input,    // d = input column a (batch programs)
        Move,     // d = a
        Var,      // d = variable table[a]; bails out if not a number (scalar)
        VarExists,
        Context, // d = context table[a]; bails out if not a number (scalar)
        ContextExists,
        Query,  // d = query site a, arguments in registers b .. b+aux-1 (scalar)
        This,
        StateTime,
        KeyFrameLerpTime,
        Neg,
        Not,
        Bool,
        Add,
        Sub,
        Mul,
        Div,
        AddK,  // d = a + K[b]
        MulK,  // d = a * K[b]
        KSub,  // d = K[b] - a
        DivK,  // d = a / K[b], K[b] != 0
        MulAdd, // d = a * b + c, rounded twice
        Lt,
        Gt,
        Le,
        Ge,
        Eq,
        Ne,
        And,
        Or,
        Select, // d = a != 0 ? b : c
        Abs,
        Floor,
        Ceil,
        Round,
        Trunc,
        Sqrt,
        Sign,
        CopySign,
        Min,
        Max,
        Clamp,
        Lerp,
        InverseLerp,
        Hermite,
        // Operations evaluated through scalar library calls on every backend.
        Sin,
        Cos,
        Asin,
        Acos,
        Atan,
        Atan2,
        Exp,
        Ln,
        Pow,
        Mod,
        LerpRotate,
        MinAngle,
        Sinh,
        Cosh,
        Tanh,
        Ease, // aux = ease id
        Random,
        RandomInteger,
        DieRoll,
        DieRollInteger,
        LoopCount, // d = clamp(trunc(a), 0, maxLoop)
        Tick,      // consume one iteration of the evaluation budget
        Jmp,       // goto a
        Jz,        // if b == 0 goto a
        Jnz,       // if b != 0 goto a
        Ret,       // return a
        Count
    };

    struct Insn {
        Op op;
        uint8_t aux = 0;
        uint16_t d = 0, a = 0, b = 0, c = 0;
    };
}
