//! Typed block-parameter SSA IR and AST-to-IR builder for `.spcl`.
//!
//! Shared middle-end representation sitting between `typeck` and all target backends
//! (`x86_64`, `rdna35`, `rdna4`, and future targets). Zero external dependencies.

use crate::ast::*;
use crate::typeck::{select_asm_target, CheckedProgram, ParamLayout, SharedLayout};
use crate::LangError;
use spasm_isa::Arch;
use std::collections::{HashMap, HashSet};
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ValueId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct InstId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IrType {
    Scalar(ScalarType),
    Ptr(ScalarType),
    Vec(ScalarType),
    Mask,
    /// 4-wide vector tuple returned by `vload4` / `vload4_masked` / `vgather4_masked`.
    Quad(ScalarType),
    /// Multi-output tuple returned by `@asm` inouts (element types stored on `IrOp::InlineAsm`).
    Tuple,
    Void,
}

impl IrType {
    pub fn from_ast(ty: Type) -> Self {
        match ty {
            Type::Scalar(s) => Self::Scalar(s),
            Type::Ptr(s) => Self::Ptr(s),
            Type::Vec(s) => Self::Vec(s),
            Type::Mask => Self::Mask,
            Type::Shared(_) => Self::Void,
        }
    }

    pub fn is_vec(self) -> bool {
        matches!(self, Self::Vec(_))
    }

    pub fn is_ptr(self) -> bool {
        matches!(self, Self::Ptr(_))
    }

    pub fn is_scalar_or_ptr(self) -> bool {
        matches!(self, Self::Scalar(_) | Self::Ptr(_))
    }
}

impl fmt::Display for IrType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Scalar(s) => write!(f, "{s}"),
            Self::Ptr(s) => write!(f, "ptr<{s}>"),
            Self::Vec(s) => write!(f, "vec<{s}>"),
            Self::Mask => f.write_str("mask"),
            Self::Quad(s) => write!(f, "quad<{s}>"),
            Self::Tuple => f.write_str("tuple"),
            Self::Void => f.write_str("void"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MathOp {
    Sqrt,
    Rsqrt,
    Rcp,
    Abs,
    Exp2,
    Exp,
    Log2,
    Tanh,
    Sin,
    Cos,
    Floor,
    Ceil,
    Trunc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReduceOp {
    Sum,
    Max,
    Min,
}

#[derive(Debug, Clone, PartialEq)]
pub enum IrOp {
    /// Undefined value (for `DeclUninit` variables before first write).
    Undef,
    /// Value copy (eliminated by copy propagation).
    Copy(ValueId),
    ConstInt(i64),
    ConstFloat(u32), // f32 bit pattern for exact Eq/Hash
    ConstBool(bool),
    /// Kernel parameter index into `IrModule::params`.
    Param(u32),
    /// Workgroup id component (0=x, 1=y, 2=z).
    Gid(u8),
    /// Grid dimension component (0=x, 1=y).
    Gdim(u8),
    LaneId,
    WaveId,

    Unary {
        op: UnOp,
        src: ValueId,
    },
    Binary {
        op: BinOp,
        lhs: ValueId,
        rhs: ValueId,
    },
    Cast {
        src: ValueId,
        to: IrType,
    },
    /// Element-indexed pointer addition: `base + idx * elem_bytes`.
    PtrAdd {
        base: ValueId,
        idx: ValueId,
        elem_bytes: u32,
    },
    /// Byte-indexed pointer addition: `base + off`.
    ByteOffset {
        base: ValueId,
        off: ValueId,
    },
    Splat(ValueId),
    Select {
        cond: ValueId,
        t: ValueId,
        f: ValueId,
    },
    Fma {
        a: ValueId,
        b: ValueId,
        c: ValueId,
    },
    /// Lane-wise 4-way `u8 * i8` dot-accumulate into `vec<i32>`.
    Dot4U8I8 {
        a: ValueId,
        b: ValueId,
        acc: ValueId,
    },
    /// Lane-wise 4-way `i8 * i8` dot-accumulate into `vec<i32>`.
    Dot4I8I8 {
        a: ValueId,
        b: ValueId,
        acc: ValueId,
    },
    /// Pack two `vec<f32>` values into one `vec<u32>` holding `(f16(hi) << 16) | f16(lo)`.
    PackF16x2 {
        lo: ValueId,
        hi: ValueId,
    },
    /// Pack one `vec<f32>` into both halves of a packed `f16x2` (`vec<u32>`).
    SplatF16x2(ValueId),
    /// Unpack low 16-bit `f16` half of a `vec<u32>` to `vec<f32>`.
    UnpackF16x2Lo(ValueId),
    /// Unpack high 16-bit `f16` half of a `vec<u32>` to `vec<f32>`.
    UnpackF16x2Hi(ValueId),
    /// Packed `f16x2` fused multiply-add `a * b + c` (`swizzle`: 0=none, 1=a.lo, 2=a.hi).
    HFma2 {
        a: ValueId,
        b: ValueId,
        c: ValueId,
        swizzle: u8,
    },
    /// Packed `f16x2` multiply `a * b`.
    HMul2 {
        a: ValueId,
        b: ValueId,
    },
    /// Packed `f16x2` add `a + b`.
    HAdd2 {
        a: ValueId,
        b: ValueId,
    },
    /// Per-byte 16-entry LUT lookup on 4 packed bytes per lane (`vpshufb` on x86-64).
    /// `lut` holds the 16-byte table across lanes `4k..4k+3` (4 `u32` words repeated every 4 lanes);
    /// each byte of `idx` must be in `0..15`.
    Lut16B8 {
        lut: ValueId,
        idx: ValueId,
    },
    /// Cross-lane 32-bit element permutation: `dst[i] = src[idx[i] & (W - 1)]`
    /// (`vpermd` on x86-64 AVX2/AVX-512, `ds_bpermute_b32` on RDNA).
    VPerm {
        src: ValueId,
        idx: ValueId,
    },
    Min {
        a: ValueId,
        b: ValueId,
    },
    Max {
        a: ValueId,
        b: ValueId,
    },
    MulWide {
        a: ValueId,
        b: ValueId,
    },
    MulHi {
        a: ValueId,
        b: ValueId,
    },
    IsNull(ValueId),
    BitcastU32(ValueId),
    BitcastF32(ValueId),
    UnaryMath {
        op: MathOp,
        src: ValueId,
    },
    Reduce {
        op: ReduceOp,
        src: ValueId,
    },
    WaveShuffleXor {
        src: ValueId,
        mask: u32,
    },
    MaskAny(ValueId),
    MaskCount(ValueId),
    MaskPrefixCount(ValueId),

    // Global memory
    Load {
        ptr: ValueId,
        elem: ScalarType,
    },
    Store {
        ptr: ValueId,
        val: ValueId,
        elem: ScalarType,
    },
    VLoad {
        ptr: ValueId,
        elem: ScalarType,
    },
    VLoadMasked {
        ptr: ValueId,
        mask: ValueId,
        fb: ValueId,
        elem: ScalarType,
    },
    VStore {
        ptr: ValueId,
        val: ValueId,
        elem: ScalarType,
    },
    VStoreMasked {
        ptr: ValueId,
        val: ValueId,
        mask: ValueId,
        elem: ScalarType,
    },
    VGatherMasked {
        ptr: ValueId,
        off: ValueId,
        mask: ValueId,
        fb: ValueId,
        elem: ScalarType,
    },
    VScatterMasked {
        ptr: ValueId,
        off: ValueId,
        val: ValueId,
        mask: ValueId,
        elem: ScalarType,
    },
    VGatherMaskedWide {
        ptr: ValueId,
        off_lo: ValueId,
        off_hi: ValueId,
        mask: ValueId,
        fb: ValueId,
        elem: ScalarType,
    },
    VScatterMaskedWide {
        ptr: ValueId,
        off_lo: ValueId,
        off_hi: ValueId,
        val: ValueId,
        mask: ValueId,
        elem: ScalarType,
    },
    VLoad4 {
        ptr: ValueId,
        elem: ScalarType,
    },
    VLoad4Masked {
        ptr: ValueId,
        mask: ValueId,
        fb: ValueId,
        elem: ScalarType,
    },
    VGather4Masked {
        ptr: ValueId,
        off: ValueId,
        mask: ValueId,
        fb: ValueId,
        elem: ScalarType,
    },
    VStore4 {
        ptr: ValueId,
        vals: [ValueId; 4],
        elem: ScalarType,
    },
    VStore4Masked {
        ptr: ValueId,
        vals: [ValueId; 4],
        mask: ValueId,
        elem: ScalarType,
    },
    VScatter4Masked {
        ptr: ValueId,
        off: ValueId,
        vals: [ValueId; 4],
        mask: ValueId,
        elem: ScalarType,
    },
    /// Extract element `idx` from a `Quad` or `InlineAsm` tuple.
    Extract {
        src: ValueId,
        idx: u8,
    },

    // Shared memory (LDS on GPU / stack buffer on CPU)
    SLoad {
        buf: u32,
        idx: ValueId,
    },
    SStore {
        buf: u32,
        idx: ValueId,
        val: ValueId,
    },
    SVLoad {
        buf: u32,
        idx: ValueId,
    },
    SVStore {
        buf: u32,
        idx: ValueId,
        val: ValueId,
    },
    SVLoadAt {
        buf: u32,
        idx: ValueId,
    },
    SVStoreAt {
        buf: u32,
        idx: ValueId,
        val: ValueId,
    },
    SVLoad4At {
        buf: u32,
        idx: ValueId,
    },
    SVStore4At {
        buf: u32,
        idx: ValueId,
        vals: [ValueId; 4],
    },
    SVAtomicAdd {
        buf: u32,
        idx: ValueId,
        val: ValueId,
        mask: ValueId,
    },
    Barrier,

    /// Target-specific inline `@asm` handover.
    InlineAsm {
        input_names: Vec<String>,
        inputs: Vec<ValueId>,
        inout_names: Vec<String>,
        inouts: Vec<ValueId>,
        scratch_s: u32,
        scratch_v: u32,
        body: String,
    },
}

impl IrOp {
    /// True if this op has no memory/control side effects and does not read mutable memory.
    pub fn is_pure(&self) -> bool {
        matches!(
            self,
            Self::Undef
                | Self::Copy(_)
                | Self::ConstInt(_)
                | Self::ConstFloat(_)
                | Self::ConstBool(_)
                | Self::Param(_)
                | Self::Gid(_)
                | Self::Gdim(_)
                | Self::LaneId
                | Self::WaveId
                | Self::Unary { .. }
                | Self::Binary { .. }
                | Self::Cast { .. }
                | Self::PtrAdd { .. }
                | Self::ByteOffset { .. }
                | Self::Splat(_)
                | Self::Select { .. }
                | Self::Fma { .. }
                | Self::Dot4U8I8 { .. }
                | Self::Dot4I8I8 { .. }
                | Self::PackF16x2 { .. }
                | Self::SplatF16x2(_)
                | Self::UnpackF16x2Lo(_)
                | Self::UnpackF16x2Hi(_)
                | Self::HFma2 { .. }
                | Self::HMul2 { .. }
                | Self::HAdd2 { .. }
                | Self::Lut16B8 { .. }
                | Self::VPerm { .. }
                | Self::Min { .. }
                | Self::Max { .. }
                | Self::MulWide { .. }
                | Self::MulHi { .. }
                | Self::IsNull(_)
                | Self::BitcastU32(_)
                | Self::BitcastF32(_)
                | Self::UnaryMath { .. }
                | Self::Reduce { .. }
                | Self::WaveShuffleXor { .. }
                | Self::MaskAny(_)
                | Self::MaskCount(_)
                | Self::MaskPrefixCount(_)
                | Self::Extract { .. }
        )
    }

    pub fn is_side_effecting(&self) -> bool {
        matches!(
            self,
            Self::Store { .. }
                | Self::VStore { .. }
                | Self::VStoreMasked { .. }
                | Self::VScatterMasked { .. }
                | Self::VScatterMaskedWide { .. }
                | Self::VStore4 { .. }
                | Self::VStore4Masked { .. }
                | Self::VScatter4Masked { .. }
                | Self::SStore { .. }
                | Self::SVStore { .. }
                | Self::SVStoreAt { .. }
                | Self::SVStore4At { .. }
                | Self::SVAtomicAdd { .. }
                | Self::Barrier
                | Self::InlineAsm { .. }
        )
    }

    pub fn is_mem_load(&self) -> bool {
        matches!(
            self,
            Self::Load { .. }
                | Self::VLoad { .. }
                | Self::VLoadMasked { .. }
                | Self::VGatherMasked { .. }
                | Self::VGatherMaskedWide { .. }
                | Self::VLoad4 { .. }
                | Self::VLoad4Masked { .. }
                | Self::VGather4Masked { .. }
                | Self::SLoad { .. }
                | Self::SVLoad { .. }
                | Self::SVLoadAt { .. }
                | Self::SVLoad4At { .. }
        )
    }

    pub fn for_each_operand(&self, mut f: impl FnMut(ValueId)) {
        match *self {
            Self::Undef
            | Self::ConstInt(_)
            | Self::ConstFloat(_)
            | Self::ConstBool(_)
            | Self::Param(_)
            | Self::Gid(_)
            | Self::Gdim(_)
            | Self::LaneId
            | Self::WaveId
            | Self::Barrier => {}
            Self::Copy(a)
            | Self::Unary { src: a, .. }
            | Self::Cast { src: a, .. }
            | Self::Splat(a)
            | Self::SplatF16x2(a)
            | Self::UnpackF16x2Lo(a)
            | Self::UnpackF16x2Hi(a)
            | Self::IsNull(a)
            | Self::BitcastU32(a)
            | Self::BitcastF32(a)
            | Self::UnaryMath { src: a, .. }
            | Self::Reduce { src: a, .. }
            | Self::WaveShuffleXor { src: a, .. }
            | Self::MaskAny(a)
            | Self::MaskCount(a)
            | Self::MaskPrefixCount(a)
            | Self::Load { ptr: a, .. }
            | Self::VLoad { ptr: a, .. }
            | Self::VLoad4 { ptr: a, .. }
            | Self::Extract { src: a, .. }
            | Self::SLoad { idx: a, .. }
            | Self::SVLoad { idx: a, .. }
            | Self::SVLoadAt { idx: a, .. }
            | Self::SVLoad4At { idx: a, .. } => f(a),
            Self::Binary { lhs: a, rhs: b, .. }
            | Self::PtrAdd { base: a, idx: b, .. }
            | Self::ByteOffset { base: a, off: b }
            | Self::Min { a, b }
            | Self::Max { a, b }
            | Self::MulWide { a, b }
            | Self::MulHi { a, b }
            | Self::PackF16x2 { lo: a, hi: b }
            | Self::HMul2 { a, b }
            | Self::HAdd2 { a, b }
            | Self::Lut16B8 { lut: a, idx: b }
            | Self::VPerm { src: a, idx: b }
            | Self::Store { ptr: a, val: b, .. }
            | Self::VStore { ptr: a, val: b, .. }
            | Self::SStore { idx: a, val: b, .. }
            | Self::SVStore { idx: a, val: b, .. }
            | Self::SVStoreAt { idx: a, val: b, .. } => {
                f(a);
                f(b);
            }
            Self::Select { cond: a, t: b, f: c }
            | Self::Fma { a, b, c }
            | Self::Dot4U8I8 { a, b, acc: c }
            | Self::Dot4I8I8 { a, b, acc: c }
            | Self::HFma2 { a, b, c, .. }
            | Self::VLoadMasked { ptr: a, mask: b, fb: c, .. }
            | Self::VStoreMasked { ptr: a, val: b, mask: c, .. }
            | Self::VLoad4Masked { ptr: a, mask: b, fb: c, .. }
            | Self::SVAtomicAdd { idx: a, val: b, mask: c, .. } => {
                f(a);
                f(b);
                f(c);
            }
            Self::VGatherMasked { ptr: a, off: b, mask: c, fb: d, .. }
            | Self::VScatterMasked { ptr: a, off: b, val: c, mask: d, .. }
            | Self::VGather4Masked { ptr: a, off: b, mask: c, fb: d, .. } => {
                f(a);
                f(b);
                f(c);
                f(d);
            }
            Self::VGatherMaskedWide { ptr: a, off_lo: b, off_hi: c, mask: d, fb: e, .. }
            | Self::VScatterMaskedWide { ptr: a, off_lo: b, off_hi: c, val: d, mask: e, .. } => {
                f(a);
                f(b);
                f(c);
                f(d);
                f(e);
            }
            Self::VStore4 { ptr, vals, .. } => {
                f(ptr);
                for v in vals {
                    f(v);
                }
            }
            Self::SVStore4At { idx, vals, .. } => {
                f(idx);
                for v in vals {
                    f(v);
                }
            }
            Self::VStore4Masked { ptr, vals, mask, .. } => {
                f(ptr);
                for v in vals {
                    f(v);
                }
                f(mask);
            }
            Self::VScatter4Masked { ptr, off, vals, mask, .. } => {
                f(ptr);
                f(off);
                for v in vals {
                    f(v);
                }
                f(mask);
            }
            Self::InlineAsm { ref inputs, ref inouts, .. } => {
                for &v in inputs {
                    f(v);
                }
                for &v in inouts {
                    f(v);
                }
            }
        }
    }

    pub fn map_operands(&mut self, mut f: impl FnMut(ValueId) -> ValueId) {
        match self {
            Self::Undef
            | Self::ConstInt(_)
            | Self::ConstFloat(_)
            | Self::ConstBool(_)
            | Self::Param(_)
            | Self::Gid(_)
            | Self::Gdim(_)
            | Self::LaneId
            | Self::WaveId
            | Self::Barrier => {}
            Self::Copy(a)
            | Self::Unary { src: a, .. }
            | Self::Cast { src: a, .. }
            | Self::Splat(a)
            | Self::SplatF16x2(a)
            | Self::UnpackF16x2Lo(a)
            | Self::UnpackF16x2Hi(a)
            | Self::IsNull(a)
            | Self::BitcastU32(a)
            | Self::BitcastF32(a)
            | Self::UnaryMath { src: a, .. }
            | Self::Reduce { src: a, .. }
            | Self::WaveShuffleXor { src: a, .. }
            | Self::MaskAny(a)
            | Self::MaskCount(a)
            | Self::MaskPrefixCount(a)
            | Self::Load { ptr: a, .. }
            | Self::VLoad { ptr: a, .. }
            | Self::VLoad4 { ptr: a, .. }
            | Self::Extract { src: a, .. }
            | Self::SLoad { idx: a, .. }
            | Self::SVLoad { idx: a, .. }
            | Self::SVLoadAt { idx: a, .. }
            | Self::SVLoad4At { idx: a, .. } => *a = f(*a),
            Self::Binary { lhs: a, rhs: b, .. }
            | Self::PtrAdd { base: a, idx: b, .. }
            | Self::ByteOffset { base: a, off: b }
            | Self::Min { a, b }
            | Self::Max { a, b }
            | Self::MulWide { a, b }
            | Self::MulHi { a, b }
            | Self::PackF16x2 { lo: a, hi: b }
            | Self::HMul2 { a, b }
            | Self::HAdd2 { a, b }
            | Self::Lut16B8 { lut: a, idx: b }
            | Self::VPerm { src: a, idx: b }
            | Self::Store { ptr: a, val: b, .. }
            | Self::VStore { ptr: a, val: b, .. }
            | Self::SStore { idx: a, val: b, .. }
            | Self::SVStore { idx: a, val: b, .. }
            | Self::SVStoreAt { idx: a, val: b, .. } => {
                *a = f(*a);
                *b = f(*b);
            }
            Self::Select { cond: a, t: b, f: c }
            | Self::Fma { a, b, c }
            | Self::Dot4U8I8 { a, b, acc: c }
            | Self::Dot4I8I8 { a, b, acc: c }
            | Self::HFma2 { a, b, c, .. }
            | Self::VLoadMasked { ptr: a, mask: b, fb: c, .. }
            | Self::VStoreMasked { ptr: a, val: b, mask: c, .. }
            | Self::VLoad4Masked { ptr: a, mask: b, fb: c, .. }
            | Self::SVAtomicAdd { idx: a, val: b, mask: c, .. } => {
                *a = f(*a);
                *b = f(*b);
                *c = f(*c);
            }
            Self::VGatherMasked { ptr: a, off: b, mask: c, fb: d, .. }
            | Self::VScatterMasked { ptr: a, off: b, val: c, mask: d, .. }
            | Self::VGather4Masked { ptr: a, off: b, mask: c, fb: d, .. } => {
                *a = f(*a);
                *b = f(*b);
                *c = f(*c);
                *d = f(*d);
            }
            Self::VGatherMaskedWide { ptr: a, off_lo: b, off_hi: c, mask: d, fb: e, .. }
            | Self::VScatterMaskedWide { ptr: a, off_lo: b, off_hi: c, val: d, mask: e, .. } => {
                *a = f(*a);
                *b = f(*b);
                *c = f(*c);
                *d = f(*d);
                *e = f(*e);
            }
            Self::VStore4 { ptr, vals, .. } => {
                *ptr = f(*ptr);
                for v in vals.iter_mut() {
                    *v = f(*v);
                }
            }
            Self::SVStore4At { idx, vals, .. } => {
                *idx = f(*idx);
                for v in vals.iter_mut() {
                    *v = f(*v);
                }
            }
            Self::VStore4Masked { ptr, vals, mask, .. } => {
                *ptr = f(*ptr);
                for v in vals.iter_mut() {
                    *v = f(*v);
                }
                *mask = f(*mask);
            }
            Self::VScatter4Masked { ptr, off, vals, mask, .. } => {
                *ptr = f(*ptr);
                *off = f(*off);
                for v in vals.iter_mut() {
                    *v = f(*v);
                }
                *mask = f(*mask);
            }
            Self::InlineAsm { inputs, inouts, .. } => {
                for v in inputs.iter_mut() {
                    *v = f(*v);
                }
                for v in inouts.iter_mut() {
                    *v = f(*v);
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct Inst {
    pub result: Option<ValueId>,
    pub op: IrOp,
    pub span: Span,
}

#[derive(Debug, Clone)]
pub enum Terminator {
    Jump {
        target: BlockId,
        args: Vec<ValueId>,
    },
    Branch {
        cond: ValueId,
        then_bb: BlockId,
        then_args: Vec<ValueId>,
        else_bb: BlockId,
        else_args: Vec<ValueId>,
    },
    Return,
}

impl Terminator {
    pub fn successors(&self) -> Vec<BlockId> {
        match *self {
            Self::Jump { target, .. } => vec![target],
            Self::Branch { then_bb, else_bb, .. } => {
                if then_bb == else_bb {
                    vec![then_bb]
                } else {
                    vec![then_bb, else_bb]
                }
            }
            Self::Return => Vec::new(),
        }
    }

    pub fn for_each_operand(&self, mut f: impl FnMut(ValueId)) {
        match self {
            Self::Jump { args, .. } => {
                for &a in args {
                    f(a);
                }
            }
            Self::Branch {
                cond,
                then_args,
                else_args,
                ..
            } => {
                f(*cond);
                for &a in then_args {
                    f(a);
                }
                for &a in else_args {
                    f(a);
                }
            }
            Self::Return => {}
        }
    }

    pub fn map_operands(&mut self, mut f: impl FnMut(ValueId) -> ValueId) {
        match self {
            Self::Jump { args, .. } => {
                for a in args.iter_mut() {
                    *a = f(*a);
                }
            }
            Self::Branch {
                cond,
                then_args,
                else_args,
                ..
            } => {
                *cond = f(*cond);
                for a in then_args.iter_mut() {
                    *a = f(*a);
                }
                for a in else_args.iter_mut() {
                    *a = f(*a);
                }
            }
            Self::Return => {}
        }
    }
}

#[derive(Debug, Clone)]
pub struct BasicBlock {
    pub params: Vec<ValueId>,
    pub insts: Vec<InstId>,
    pub term: Terminator,
}

#[derive(Debug, Clone, Copy)]
pub enum ValueOrigin {
    Inst(InstId),
    BlockParam { bb: BlockId, idx: u32 },
}

#[derive(Debug, Clone)]
pub struct ValueInfo {
    pub ty: IrType,
    pub origin: ValueOrigin,
}

#[derive(Debug, Clone)]
pub struct IrModule {
    pub kernel_name: String,
    pub arch: Arch,
    pub lane_width: u32,
    pub params: Vec<ParamLayout>,
    pub kernarg_size: u32,
    pub wg_dims: u8,
    pub num_waves: u32,
    pub shared_bufs: Vec<SharedLayout>,
    pub lds_bytes: u32,
    pub values: Vec<ValueInfo>,
    pub insts: Vec<Inst>,
    pub blocks: Vec<BasicBlock>,
    pub entry: BlockId,
}

impl IrModule {
    pub fn val_ty(&self, v: ValueId) -> IrType {
        self.values[v.0 as usize].ty
    }

    pub fn inst(&self, id: InstId) -> &Inst {
        &self.insts[id.0 as usize]
    }

    pub fn block(&self, bb: BlockId) -> &BasicBlock {
        &self.blocks[bb.0 as usize]
    }

    pub fn new_block(&mut self) -> BlockId {
        let id = BlockId(self.blocks.len() as u32);
        self.blocks.push(BasicBlock {
            params: Vec::new(),
            insts: Vec::new(),
            term: Terminator::Return,
        });
        id
    }

    pub fn add_block_param(&mut self, bb: BlockId, ty: IrType) -> ValueId {
        let idx = self.blocks[bb.0 as usize].params.len() as u32;
        let v = ValueId(self.values.len() as u32);
        self.values.push(ValueInfo {
            ty,
            origin: ValueOrigin::BlockParam { bb, idx },
        });
        self.blocks[bb.0 as usize].params.push(v);
        v
    }

    pub fn push_inst(&mut self, bb: BlockId, ty: IrType, op: IrOp, span: Span) -> (InstId, Option<ValueId>) {
        let inst_id = InstId(self.insts.len() as u32);
        let result = if ty == IrType::Void {
            None
        } else {
            let v = ValueId(self.values.len() as u32);
            self.values.push(ValueInfo {
                ty,
                origin: ValueOrigin::Inst(inst_id),
            });
            Some(v)
        };
        self.insts.push(Inst { result, op, span });
        self.blocks[bb.0 as usize].insts.push(inst_id);
        (inst_id, result)
    }

    /// Compute reverse post-order (RPO) of reachable blocks from `entry`.
    pub fn rpo_blocks(&self) -> Vec<BlockId> {
        let mut visited = vec![false; self.blocks.len()];
        let mut post = Vec::with_capacity(self.blocks.len());
        fn dfs(m: &IrModule, bb: BlockId, vis: &mut [bool], post: &mut Vec<BlockId>) {
            if vis[bb.0 as usize] {
                return;
            }
            vis[bb.0 as usize] = true;
            for succ in m.blocks[bb.0 as usize].term.successors() {
                dfs(m, succ, vis, post);
            }
            post.push(bb);
        }
        dfs(self, self.entry, &mut visited, &mut post);
        post.reverse();
        post
    }

    /// Compute predecessors for every block (across reachable blocks).
    pub fn predecessors(&self, rpo: &[BlockId]) -> Vec<Vec<BlockId>> {
        let mut preds = vec![Vec::new(); self.blocks.len()];
        for &bb in rpo {
            for succ in self.blocks[bb.0 as usize].term.successors() {
                preds[succ.0 as usize].push(bb);
            }
        }
        preds
    }

    /// Verify basic SSA invariants (block arg arity, types, and valid value IDs).
    pub fn verify(&self) -> Result<(), String> {
        let rpo = self.rpo_blocks();
        let n_vals = self.values.len() as u32;
        for &bb in &rpo {
            let b = &self.blocks[bb.0 as usize];
            for &iid in &b.insts {
                let inst = &self.insts[iid.0 as usize];
                let mut err = None;
                inst.op.for_each_operand(|v| {
                    if v.0 >= n_vals {
                        err = Some(format!("bb{}: invalid value v{}", bb.0, v.0));
                    }
                });
                if let Some(e) = err {
                    return Err(e);
                }
            }
            let check_edge = |target: BlockId, args: &[ValueId]| -> Result<(), String> {
                let params = &self.blocks[target.0 as usize].params;
                if params.len() != args.len() {
                    return Err(format!(
                        "bb{} -> bb{}: expected {} block args, got {}",
                        bb.0,
                        target.0,
                        params.len(),
                        args.len()
                    ));
                }
                for (i, (&p, &a)) in params.iter().zip(args.iter()).enumerate() {
                    let pt = self.val_ty(p);
                    let at = self.val_ty(a);
                    if pt != at {
                        return Err(format!(
                            "bb{} -> bb{} arg {i}: type mismatch {pt} vs {at}",
                            bb.0, target.0
                        ));
                    }
                }
                Ok(())
            };
            match &b.term {
                Terminator::Jump { target, args } => check_edge(*target, args)?,
                Terminator::Branch {
                    then_bb,
                    then_args,
                    else_bb,
                    else_args,
                    ..
                } => {
                    check_edge(*then_bb, then_args)?;
                    check_edge(*else_bb, else_args)?;
                }
                Terminator::Return => {}
            }
        }
        Ok(())
    }
}

impl fmt::Display for IrModule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "kernel {} (W={}, waves={}, lds={}B) {{",
            self.kernel_name, self.lane_width, self.num_waves, self.lds_bytes
        )?;
        for bb in self.rpo_blocks() {
            let b = &self.blocks[bb.0 as usize];
            write!(f, "  bb{}(", bb.0)?;
            for (i, &p) in b.params.iter().enumerate() {
                if i > 0 {
                    write!(f, ", ")?;
                }
                write!(f, "v{}: {}", p.0, self.val_ty(p))?;
            }
            writeln!(f, "):")?;
            for &iid in &b.insts {
                let inst = &self.insts[iid.0 as usize];
                if let Some(res) = inst.result {
                    writeln!(f, "    v{}: {} = {:?}", res.0, self.val_ty(res), inst.op)?;
                } else {
                    writeln!(f, "    {:?}", inst.op)?;
                }
            }
            writeln!(f, "    {:?}", b.term)?;
        }
        writeln!(f, "}}")
    }
}

// =========================================================================
// Structured AST -> SSA IR Builder
// =========================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct VarId(usize);

struct IrBuilder<'a> {
    prog: &'a CheckedProgram,
    module: IrModule,
    cur_bb: BlockId,
    terminated: bool,
    scopes: Vec<HashMap<String, VarId>>,
    var_types: Vec<IrType>,
    cur_vals: Vec<ValueId>,
    shared_index: HashMap<String, u32>,
}

const ZERO_SPAN: Span = Span { line: 0, col: 0 };

pub fn build_ir(prog: &CheckedProgram, arch: Arch) -> Result<IrModule, LangError> {
    let lane_width = match arch {
        Arch::X86_64Avx512 => 16,
        Arch::X86_64Avx2 => 8,
        Arch::X86_64Baseline => 4,
        _ => 32,
    };
    let mut module = IrModule {
        kernel_name: prog.kernel_name.clone(),
        arch,
        lane_width,
        params: prog.params.clone(),
        kernarg_size: prog.kernarg_size,
        wg_dims: prog.wg_dims,
        num_waves: prog.num_waves,
        shared_bufs: prog.shared_bufs.clone(),
        lds_bytes: prog.lds_bytes,
        values: Vec::new(),
        insts: Vec::new(),
        blocks: Vec::new(),
        entry: BlockId(0),
    };
    let entry = module.new_block();
    module.entry = entry;

    let mut shared_index = HashMap::new();
    for (i, sh) in prog.shared_bufs.iter().enumerate() {
        shared_index.insert(sh.name.clone(), i as u32);
    }

    let mut b = IrBuilder {
        prog,
        module,
        cur_bb: entry,
        terminated: false,
        scopes: vec![HashMap::new()],
        var_types: Vec::new(),
        cur_vals: Vec::new(),
        shared_index,
    };

    // Bind only referenced kernarg parameters so polymorphic `if const` variants stay
    // strictly within the caller's kernarg buffer size.
    let used = used_idents_in_stmts(&prog.body);
    for (idx, p) in prog.params.iter().enumerate() {
        if !used.contains(&p.name) {
            continue;
        }
        let ty = IrType::from_ast(p.ty);
        let val = b.emit_val(ty, IrOp::Param(idx as u32), ZERO_SPAN);
        b.bind_var(&p.name, ty, val);
    }

    b.lower_stmts(&prog.body)?;
    if !b.terminated {
        b.set_term(Terminator::Return);
    }

    if let Err(msg) = b.module.verify() {
        return Err(LangError::new(
            0,
            0,
            format!("internal IR verification error: {msg}"),
        ));
    }
    Ok(b.module)
}

impl<'a> IrBuilder<'a> {
    fn emit_val(&mut self, ty: IrType, op: IrOp, span: Span) -> ValueId {
        debug_assert!(!self.terminated);
        let (_, res) = self.module.push_inst(self.cur_bb, ty, op, span);
        res.expect("emit_val requires non-Void type")
    }

    fn emit_void(&mut self, op: IrOp, span: Span) {
        debug_assert!(!self.terminated);
        let _ = self.module.push_inst(self.cur_bb, IrType::Void, op, span);
    }

    fn set_term(&mut self, term: Terminator) {
        self.module.blocks[self.cur_bb.0 as usize].term = term;
        self.terminated = true;
    }

    fn switch_to(&mut self, bb: BlockId) {
        self.cur_bb = bb;
        self.terminated = false;
    }

    fn bind_var(&mut self, name: &str, ty: IrType, val: ValueId) -> VarId {
        let id = VarId(self.var_types.len());
        self.var_types.push(ty);
        self.cur_vals.push(val);
        self.scopes
            .last_mut()
            .unwrap()
            .insert(name.to_owned(), id);
        id
    }

    fn lookup_var(&self, name: &str) -> Option<VarId> {
        for scope in self.scopes.iter().rev() {
            if let Some(&id) = scope.get(name) {
                return Some(id);
            }
        }
        None
    }

    fn active_vars(&self) -> Vec<VarId> {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for scope in self.scopes.iter().rev() {
            for &id in scope.values() {
                if seen.insert(id) {
                    out.push(id);
                }
            }
        }
        out.sort_by_key(|v| v.0);
        out
    }

    fn lower_stmts(&mut self, stmts: &[Stmt]) -> Result<(), LangError> {
        for st in stmts {
            if self.terminated {
                break;
            }
            self.lower_stmt(st)?;
        }
        Ok(())
    }

    fn lower_stmt(&mut self, st: &Stmt) -> Result<(), LangError> {
        match &st.kind {
            StmtKind::Shared(_) => {}
            StmtKind::Block(inner) => {
                self.scopes.push(HashMap::new());
                self.lower_stmts(inner)?;
                self.scopes.pop();
            }
            StmtKind::DeclUninit { name, ty } => {
                let ir_ty = IrType::from_ast(*ty);
                let u = self.emit_val(ir_ty, IrOp::Undef, st.span);
                self.bind_var(name, ir_ty, u);
            }
            StmtKind::Let { name, ty, init, .. } => {
                let hint = ty.map(IrType::from_ast);
                let (val, vty) = self.lower_expr(init, hint)?;
                let final_ty = hint.unwrap_or(vty);
                let val = if final_ty != vty {
                    self.emit_val(final_ty, IrOp::Cast { src: val, to: final_ty }, st.span)
                } else {
                    val
                };
                self.bind_var(name, final_ty, val);
            }
            StmtKind::LetQuad { names, init, .. } => {
                let (quad_val, IrType::Quad(elem)) = self.lower_quad_call(init)? else {
                    unreachable!()
                };
                let lane_ty = IrType::Vec(elem.value_type());
                for (i, nm) in names.iter().enumerate() {
                    let v = self.emit_val(
                        lane_ty,
                        IrOp::Extract {
                            src: quad_val,
                            idx: i as u8,
                        },
                        st.span,
                    );
                    self.bind_var(nm, lane_ty, v);
                }
            }
            StmtKind::Assign { name, value } => {
                let id = self.lookup_var(name).ok_or_else(|| {
                    LangError::new(st.span.line, st.span.col, format!("undefined var '{name}'"))
                })?;
                let dst_ty = self.var_types[id.0];
                let (val, vty) = self.lower_expr(value, Some(dst_ty))?;
                let val = if dst_ty != vty {
                    self.emit_val(dst_ty, IrOp::Cast { src: val, to: dst_ty }, st.span)
                } else {
                    val
                };
                self.cur_vals[id.0] = val;
            }
            StmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                let (cval, _) = self.lower_expr(cond, Some(IrType::Scalar(ScalarType::Bool)))?;
                let pre_vals = self.cur_vals.clone();
                let tracked = self.active_vars();

                let then_bb = self.module.new_block();
                let else_bb = self.module.new_block();
                let merge_bb = self.module.new_block();

                self.set_term(Terminator::Branch {
                    cond: cval,
                    then_bb,
                    then_args: Vec::new(),
                    else_bb,
                    else_args: Vec::new(),
                });

                // Then branch
                self.switch_to(then_bb);
                self.scopes.push(HashMap::new());
                self.lower_stmts(then_body)?;
                self.scopes.pop();
                let then_live = !self.terminated;
                let then_end_bb = self.cur_bb;
                let then_vals = self.cur_vals.clone();

                // Else branch
                for (i, &val) in pre_vals.iter().enumerate() {
                    self.cur_vals[i] = val;
                }
                self.switch_to(else_bb);
                self.scopes.push(HashMap::new());
                self.lower_stmts(else_body)?;
                self.scopes.pop();
                let else_live = !self.terminated;
                let else_end_bb = self.cur_bb;
                let else_vals = self.cur_vals.clone();

                // Restore tracked vars before merging
                for (i, &val) in pre_vals.iter().enumerate() {
                    self.cur_vals[i] = val;
                }

                match (then_live, else_live) {
                    (true, true) => {
                        let mut then_args = Vec::new();
                        let mut else_args = Vec::new();
                        for v in tracked {
                            let tv = then_vals[v.0];
                            let ev = else_vals[v.0];
                            if tv == ev {
                                self.cur_vals[v.0] = tv;
                            } else {
                                let p = self.module.add_block_param(merge_bb, self.var_types[v.0]);
                                then_args.push(tv);
                                else_args.push(ev);
                                self.cur_vals[v.0] = p;
                            }
                        }
                        self.module.blocks[then_end_bb.0 as usize].term = Terminator::Jump {
                            target: merge_bb,
                            args: then_args,
                        };
                        self.module.blocks[else_end_bb.0 as usize].term = Terminator::Jump {
                            target: merge_bb,
                            args: else_args,
                        };
                        self.switch_to(merge_bb);
                    }
                    (true, false) => {
                        for v in tracked {
                            self.cur_vals[v.0] = then_vals[v.0];
                        }
                        self.module.blocks[then_end_bb.0 as usize].term = Terminator::Jump {
                            target: merge_bb,
                            args: Vec::new(),
                        };
                        self.switch_to(merge_bb);
                    }
                    (false, true) => {
                        for v in tracked {
                            self.cur_vals[v.0] = else_vals[v.0];
                        }
                        self.module.blocks[else_end_bb.0 as usize].term = Terminator::Jump {
                            target: merge_bb,
                            args: Vec::new(),
                        };
                        self.switch_to(merge_bb);
                    }
                    (false, false) => {
                        self.terminated = true;
                    }
                }
            }
            StmtKind::For {
                var,
                start,
                end,
                step,
                unroll,
                body,
            } => {
                self.lower_for(var, start, end, step.as_ref(), unroll, body, st.span)?;
            }
            StmtKind::While { cond, body } => {
                self.lower_while(cond, body, st.span)?;
            }
            StmtKind::Expr(e) => {
                let _ = self.lower_expr(e, None)?;
            }
            StmtKind::Asm(ab) => {
                if let Some(raw_asm) = select_asm_target(self.module.arch, &ab.targets) {
                    let mut inputs = Vec::with_capacity(ab.inputs.len());
                    for nm in &ab.inputs {
                        let id = self.lookup_var(nm).ok_or_else(|| {
                            LangError::new(
                                st.span.line,
                                st.span.col,
                                format!("undefined @asm input '{nm}'"),
                            )
                        })?;
                        inputs.push(self.cur_vals[id.0]);
                    }
                    let mut inout_ids = Vec::with_capacity(ab.inouts.len());
                    let mut inouts = Vec::with_capacity(ab.inouts.len());
                    for nm in &ab.inouts {
                        let id = self.lookup_var(nm).ok_or_else(|| {
                            LangError::new(
                                st.span.line,
                                st.span.col,
                                format!("undefined @asm inout '{nm}'"),
                            )
                        })?;
                        inout_ids.push(id);
                        inouts.push(self.cur_vals[id.0]);
                    }
                    let op = IrOp::InlineAsm {
                        input_names: ab.inputs.clone(),
                        inputs,
                        inout_names: ab.inouts.clone(),
                        inouts,
                        scratch_s: ab.scratch_s,
                        scratch_v: ab.scratch_v,
                        body: raw_asm.to_owned(),
                    };
                    if inout_ids.is_empty() {
                        self.emit_void(op, st.span);
                    } else {
                        let tup = self.emit_val(IrType::Tuple, op, st.span);
                        for (i, id) in inout_ids.into_iter().enumerate() {
                            let ty = self.var_types[id.0];
                            let v = self.emit_val(
                                ty,
                                IrOp::Extract {
                                    src: tup,
                                    idx: i as u8,
                                },
                                st.span,
                            );
                            self.cur_vals[id.0] = v;
                        }
                    }
                } else if let Some(fb) = &ab.fallback {
                    self.scopes.push(HashMap::new());
                    self.lower_stmts(fb)?;
                    self.scopes.pop();
                } else {
                    return Err(LangError::new(
                        st.span.line,
                        st.span.col,
                        "no matching @target or @fallback in @asm",
                    ));
                }
            }
            StmtKind::Return(_) => {
                self.set_term(Terminator::Return);
            }
            StmtKind::IfConst { .. } => unreachable!(),
        }
        Ok(())
    }

    fn collect_modified_outer_vars(&self, stmts: &[Stmt]) -> Vec<VarId> {
        let mut names = HashSet::new();
        fn visit(stmts: &[Stmt], out: &mut HashSet<String>) {
            for s in stmts {
                match &s.kind {
                    StmtKind::Assign { name, .. } => {
                        out.insert(name.clone());
                    }
                    StmtKind::If {
                        then_body,
                        else_body,
                        ..
                    } => {
                        visit(then_body, out);
                        visit(else_body, out);
                    }
                    StmtKind::For { body, .. }
                    | StmtKind::While { body, .. }
                    | StmtKind::Block(body) => visit(body, out),
                    StmtKind::Asm(ab) => {
                        for nm in &ab.inouts {
                            out.insert(nm.clone());
                        }
                        if let Some(fb) = &ab.fallback {
                            visit(fb, out);
                        }
                    }
                    _ => {}
                }
            }
        }
        visit(stmts, &mut names);
        let mut vars = Vec::new();
        let mut seen = HashSet::new();
        for nm in names {
            if let Some(id) = self.lookup_var(&nm) {
                if seen.insert(id) {
                    vars.push(id);
                }
            }
        }
        vars.sort_by_key(|v| v.0);
        vars
    }

    fn lower_for(
        &mut self,
        var: &str,
        start: &Expr,
        end: &Expr,
        step: Option<&Expr>,
        unroll: &UnrollHint,
        body: &[Stmt],
        span: Span,
    ) -> Result<(), LangError> {
        let (sval, sty) = self.lower_expr(start, Some(IrType::Scalar(ScalarType::U32)))?;
        let (eval, _) = self.lower_expr(end, Some(sty))?;
        let stval = if let Some(se) = step {
            self.lower_expr(se, Some(sty))?.0
        } else {
            self.emit_val(sty, IrOp::ConstInt(1), span)
        };
        let unroll_n = match unroll {
            UnrollHint::Resolved(n) => (*n).max(1),
            _ => 1,
        };

        let loop_vars = self.collect_modified_outer_vars(body);

        if unroll_n > 1 {
            // Unrolled main loop + scalar tail loop.
            let unroll_c = self.emit_val(sty, IrOp::ConstInt(unroll_n as i64), span);
            let nstep = self.emit_val(
                sty,
                IrOp::Binary {
                    op: BinOp::Mul,
                    lhs: stval,
                    rhs: unroll_c,
                },
                span,
            );

            // Main loop header
            let main_hdr = self.module.new_block();
            let main_check_rem = self.module.new_block();
            let main_body = self.module.new_block();
            let tail_hdr = self.module.new_block();
            let tail_body = self.module.new_block();
            let done_bb = self.module.new_block();

            let mut init_args = Vec::with_capacity(1 + loop_vars.len());
            init_args.push(sval);
            for &v in &loop_vars {
                init_args.push(self.cur_vals[v.0]);
            }
            self.set_term(Terminator::Jump {
                target: main_hdr,
                args: init_args,
            });

            // Main header params: (iv, loop_vars...)
            let main_iv = self.module.add_block_param(main_hdr, sty);
            let mut main_params = Vec::with_capacity(loop_vars.len());
            for &v in &loop_vars {
                main_params.push(self.module.add_block_param(main_hdr, self.var_types[v.0]));
            }

            // Done block params: (loop_vars...)
            let mut done_params = Vec::with_capacity(loop_vars.len());
            for &v in &loop_vars {
                done_params.push(self.module.add_block_param(done_bb, self.var_types[v.0]));
            }

            // Main header: if iv < end -> main_check_rem else done_bb
            self.switch_to(main_hdr);
            let cond_lt = self.emit_val(
                IrType::Scalar(ScalarType::Bool),
                IrOp::Binary {
                    op: BinOp::Lt,
                    lhs: main_iv,
                    rhs: eval,
                },
                span,
            );
            self.set_term(Terminator::Branch {
                cond: cond_lt,
                then_bb: main_check_rem,
                then_args: Vec::new(),
                else_bb: done_bb,
                else_args: main_params.clone(),
            });

            // main_check_rem: if (end - iv) >= nstep -> main_body else tail_hdr
            self.switch_to(main_check_rem);
            let rem = self.emit_val(
                sty,
                IrOp::Binary {
                    op: BinOp::Sub,
                    lhs: eval,
                    rhs: main_iv,
                },
                span,
            );
            let cond_enough = self.emit_val(
                IrType::Scalar(ScalarType::Bool),
                IrOp::Binary {
                    op: BinOp::Ge,
                    lhs: rem,
                    rhs: nstep,
                },
                span,
            );
            let mut tail_enter_args = Vec::with_capacity(1 + loop_vars.len());
            tail_enter_args.push(main_iv);
            tail_enter_args.extend_from_slice(&main_params);
            self.set_term(Terminator::Branch {
                cond: cond_enough,
                then_bb: main_body,
                then_args: Vec::new(),
                else_bb: tail_hdr,
                else_args: tail_enter_args,
            });

            // Main body: unroll_n copies
            self.switch_to(main_body);
            for (i, &v) in loop_vars.iter().enumerate() {
                self.cur_vals[v.0] = main_params[i];
            }
            self.scopes.push(HashMap::new());
            let iv_var = self.bind_var(var, sty, main_iv);
            for _ in 0..unroll_n {
                if self.terminated {
                    break;
                }
                self.scopes.push(HashMap::new());
                self.lower_stmts(body)?;
                self.scopes.pop();
                if !self.terminated {
                    let cur_iv = self.cur_vals[iv_var.0];
                    let nxt = self.emit_val(
                        sty,
                        IrOp::Binary {
                            op: BinOp::Add,
                            lhs: cur_iv,
                            rhs: stval,
                        },
                        span,
                    );
                    self.cur_vals[iv_var.0] = nxt;
                }
            }
            if !self.terminated {
                let mut back_args = Vec::with_capacity(1 + loop_vars.len());
                back_args.push(self.cur_vals[iv_var.0]);
                for &v in &loop_vars {
                    back_args.push(self.cur_vals[v.0]);
                }
                self.set_term(Terminator::Jump {
                    target: main_hdr,
                    args: back_args,
                });
            }
            self.scopes.pop();

            // Tail header params: (iv, loop_vars...)
            let tail_iv = self.module.add_block_param(tail_hdr, sty);
            let mut tail_params = Vec::with_capacity(loop_vars.len());
            for &v in &loop_vars {
                tail_params.push(self.module.add_block_param(tail_hdr, self.var_types[v.0]));
            }
            self.switch_to(tail_hdr);
            let tcond = self.emit_val(
                IrType::Scalar(ScalarType::Bool),
                IrOp::Binary {
                    op: BinOp::Lt,
                    lhs: tail_iv,
                    rhs: eval,
                },
                span,
            );
            self.set_term(Terminator::Branch {
                cond: tcond,
                then_bb: tail_body,
                then_args: Vec::new(),
                else_bb: done_bb,
                else_args: tail_params.clone(),
            });

            self.switch_to(tail_body);
            for (i, &v) in loop_vars.iter().enumerate() {
                self.cur_vals[v.0] = tail_params[i];
            }
            self.scopes.push(HashMap::new());
            let tiv_var = self.bind_var(var, sty, tail_iv);
            self.lower_stmts(body)?;
            if !self.terminated {
                let nxt = self.emit_val(
                    sty,
                    IrOp::Binary {
                        op: BinOp::Add,
                        lhs: self.cur_vals[tiv_var.0],
                        rhs: stval,
                    },
                    span,
                );
                let mut back_args = Vec::with_capacity(1 + loop_vars.len());
                back_args.push(nxt);
                for &v in &loop_vars {
                    back_args.push(self.cur_vals[v.0]);
                }
                self.set_term(Terminator::Jump {
                    target: tail_hdr,
                    args: back_args,
                });
            }
            self.scopes.pop();

            // Done block
            self.switch_to(done_bb);
            for (i, &v) in loop_vars.iter().enumerate() {
                self.cur_vals[v.0] = done_params[i];
            }
            return Ok(());
        }

        // Standard single-body For loop with explicit preheader -> header -> body -> header / done.
        let hdr_bb = self.module.new_block();
        let body_bb = self.module.new_block();
        let done_bb = self.module.new_block();

        let mut init_args = Vec::with_capacity(1 + loop_vars.len());
        init_args.push(sval);
        for &v in &loop_vars {
            init_args.push(self.cur_vals[v.0]);
        }
        self.set_term(Terminator::Jump {
            target: hdr_bb,
            args: init_args,
        });

        let iv_param = self.module.add_block_param(hdr_bb, sty);
        let mut hdr_params = Vec::with_capacity(loop_vars.len());
        for &v in &loop_vars {
            hdr_params.push(self.module.add_block_param(hdr_bb, self.var_types[v.0]));
        }

        self.switch_to(hdr_bb);
        let cond = self.emit_val(
            IrType::Scalar(ScalarType::Bool),
            IrOp::Binary {
                op: BinOp::Lt,
                lhs: iv_param,
                rhs: eval,
            },
            span,
        );
        self.set_term(Terminator::Branch {
            cond,
            then_bb: body_bb,
            then_args: Vec::new(),
            else_bb: done_bb,
            else_args: Vec::new(),
        });

        self.switch_to(body_bb);
        for (i, &v) in loop_vars.iter().enumerate() {
            self.cur_vals[v.0] = hdr_params[i];
        }
        self.scopes.push(HashMap::new());
        let iv_var = self.bind_var(var, sty, iv_param);
        self.lower_stmts(body)?;
        if !self.terminated {
            let nxt = self.emit_val(
                sty,
                IrOp::Binary {
                    op: BinOp::Add,
                    lhs: self.cur_vals[iv_var.0],
                    rhs: stval,
                },
                span,
            );
            let mut back_args = Vec::with_capacity(1 + loop_vars.len());
            back_args.push(nxt);
            for &v in &loop_vars {
                back_args.push(self.cur_vals[v.0]);
            }
            self.set_term(Terminator::Jump {
                target: hdr_bb,
                args: back_args,
            });
        }
        self.scopes.pop();

        // Header dominates done_bb, so loop-carried vars live in hdr_params.
        self.switch_to(done_bb);
        for (i, &v) in loop_vars.iter().enumerate() {
            self.cur_vals[v.0] = hdr_params[i];
        }
        Ok(())
    }

    fn lower_while(&mut self, cond: &Expr, body: &[Stmt], _span: Span) -> Result<(), LangError> {
        let loop_vars = self.collect_modified_outer_vars(body);
        let hdr_bb = self.module.new_block();
        let body_bb = self.module.new_block();
        let done_bb = self.module.new_block();

        let mut init_args = Vec::with_capacity(loop_vars.len());
        for &v in &loop_vars {
            init_args.push(self.cur_vals[v.0]);
        }
        self.set_term(Terminator::Jump {
            target: hdr_bb,
            args: init_args,
        });

        let mut hdr_params = Vec::with_capacity(loop_vars.len());
        for &v in &loop_vars {
            hdr_params.push(self.module.add_block_param(hdr_bb, self.var_types[v.0]));
        }

        self.switch_to(hdr_bb);
        for (i, &v) in loop_vars.iter().enumerate() {
            self.cur_vals[v.0] = hdr_params[i];
        }
        let (cval, _) = self.lower_expr(cond, Some(IrType::Scalar(ScalarType::Bool)))?;
        self.set_term(Terminator::Branch {
            cond: cval,
            then_bb: body_bb,
            then_args: Vec::new(),
            else_bb: done_bb,
            else_args: Vec::new(),
        });

        self.switch_to(body_bb);
        self.scopes.push(HashMap::new());
        self.lower_stmts(body)?;
        self.scopes.pop();
        if !self.terminated {
            let mut back_args = Vec::with_capacity(loop_vars.len());
            for &v in &loop_vars {
                back_args.push(self.cur_vals[v.0]);
            }
            self.set_term(Terminator::Jump {
                target: hdr_bb,
                args: back_args,
            });
        }

        self.switch_to(done_bb);
        for (i, &v) in loop_vars.iter().enumerate() {
            self.cur_vals[v.0] = hdr_params[i];
        }
        Ok(())
    }

    fn lower_quad_call(&mut self, expr: &Expr) -> Result<(ValueId, IrType), LangError> {
        let ExprKind::Call { name, args } = &expr.kind else {
            return Err(LangError::new(
                expr.span.line,
                expr.span.col,
                "expected vload4 / vload4_masked / vgather4_masked / svload4_at",
            ));
        };
        if name == "svload4_at" {
            let (buf, elem) = self.shared_buf_id(&args[0])?;
            let (idx, _) = self.lower_expr(&args[1], Some(IrType::Vec(ScalarType::U32)))?;
            let q_ty = IrType::Quad(elem);
            let v = self.emit_val(q_ty, IrOp::SVLoad4At { buf, idx }, expr.span);
            return Ok((v, q_ty));
        }
        let (ptr, IrType::Ptr(elem)) = self.lower_expr(&args[0], None)? else {
            unreachable!()
        };
        let q_ty = IrType::Quad(elem);
        let op = match name.as_str() {
            "vload4" => IrOp::VLoad4 { ptr, elem },
            "vload4_masked" => {
                let (mask, _) = self.lower_expr(&args[1], Some(IrType::Mask))?;
                let (fb, _) =
                    self.lower_expr(&args[2], Some(IrType::Scalar(elem.value_type())))?;
                IrOp::VLoad4Masked {
                    ptr,
                    mask,
                    fb,
                    elem,
                }
            }
            "vgather4_masked" => {
                let (off, _) = self.lower_expr(&args[1], Some(IrType::Vec(ScalarType::U32)))?;
                let (mask, _) = self.lower_expr(&args[2], Some(IrType::Mask))?;
                let (fb, _) =
                    self.lower_expr(&args[3], Some(IrType::Scalar(elem.value_type())))?;
                IrOp::VGather4Masked {
                    ptr,
                    off,
                    mask,
                    fb,
                    elem,
                }
            }
            _ => unreachable!(),
        };
        let v = self.emit_val(q_ty, op, expr.span);
        Ok((v, q_ty))
    }

    fn lower_expr(
        &mut self,
        expr: &Expr,
        hint: Option<IrType>,
    ) -> Result<(ValueId, IrType), LangError> {
        let sp = expr.span;
        match &expr.kind {
            ExprKind::IntLit(v) => {
                let ty = match hint {
                    Some(IrType::Scalar(st)) if st.is_int() => IrType::Scalar(st),
                    _ => IrType::Scalar(ScalarType::U32),
                };
                let id = self.emit_val(ty, IrOp::ConstInt(*v), sp);
                Ok((id, ty))
            }
            ExprKind::FloatLit(f) => {
                let ty = IrType::Scalar(ScalarType::F32);
                let id = self.emit_val(ty, IrOp::ConstFloat(f.to_bits()), sp);
                Ok((id, ty))
            }
            ExprKind::BoolLit(b) => {
                let ty = IrType::Scalar(ScalarType::Bool);
                let id = self.emit_val(ty, IrOp::ConstBool(*b), sp);
                Ok((id, ty))
            }
            ExprKind::StrLit(_) => unreachable!("string literals are compile-time only"),
            ExprKind::Ident(name) => {
                if let Some(id) = self.lookup_var(name) {
                    return Ok((self.cur_vals[id.0], self.var_types[id.0]));
                }
                if let Some((ConstType::Scalar(st), cval)) = self.prog.consts.get(name) {
                    return match cval {
                        ConstVal::Int(v) => {
                            let ty = match hint {
                                Some(IrType::Scalar(hst)) if hst.is_int() => IrType::Scalar(hst),
                                _ => IrType::Scalar(*st),
                            };
                            Ok((self.emit_val(ty, IrOp::ConstInt(*v), sp), ty))
                        }
                        ConstVal::Float(f) => {
                            let ty = IrType::Scalar(ScalarType::F32);
                            Ok((self.emit_val(ty, IrOp::ConstFloat(f.to_bits()), sp), ty))
                        }
                        ConstVal::Bool(b) => {
                            let ty = IrType::Scalar(ScalarType::Bool);
                            Ok((self.emit_val(ty, IrOp::ConstBool(*b), sp), ty))
                        }
                        ConstVal::Str(_) => unreachable!(),
                    };
                }
                Err(LangError::new(
                    sp.line,
                    sp.col,
                    format!("undefined identifier '{name}'"),
                ))
            }
            ExprKind::Field { base, field } => {
                let ty = IrType::Scalar(ScalarType::U32);
                let op = match (base.as_str(), field.as_str()) {
                    ("gid", "x") => IrOp::Gid(0),
                    ("gid", "y") => IrOp::Gid(1),
                    ("gid", "z") => IrOp::Gid(2),
                    ("gdim", "x") => IrOp::Gdim(0),
                    ("gdim", "y") => IrOp::Gdim(1),
                    _ => {
                        return Err(LangError::new(
                            sp.line,
                            sp.col,
                            format!("unknown field '{base}.{field}'"),
                        ))
                    }
                };
                Ok((self.emit_val(ty, op, sp), ty))
            }
            ExprKind::Unary { op, expr: inner } => {
                let (v, ty) = self.lower_expr(inner, hint)?;
                let id = self.emit_val(ty, IrOp::Unary { op: *op, src: v }, sp);
                Ok((id, ty))
            }
            ExprKind::Cast { expr: inner, ty } => {
                let (v, src_ty) = self.lower_expr(inner, None)?;
                let dst_ty = match (src_ty, *ty) {
                    (IrType::Vec(_), Type::Scalar(st)) => IrType::Vec(st),
                    (_, other) => IrType::from_ast(other),
                };
                if src_ty == dst_ty {
                    return Ok((v, dst_ty));
                }
                let id = self.emit_val(dst_ty, IrOp::Cast { src: v, to: dst_ty }, sp);
                Ok((id, dst_ty))
            }
            ExprKind::Binary { op, lhs, rhs } => self.lower_binary(*op, lhs, rhs, sp),
            ExprKind::Call { name, args } => self.lower_call(name, args, sp),
        }
    }

    fn lower_binary(
        &mut self,
        op: BinOp,
        lhs: &Expr,
        rhs: &Expr,
        sp: Span,
    ) -> Result<(ValueId, IrType), LangError> {
        // Short-circuit scalar boolean `&&` and `||`
        if matches!(op, BinOp::LogAnd | BinOp::LogOr) {
            let (lv, lty) = self.lower_expr(lhs, None)?;
            if lty == IrType::Scalar(ScalarType::Bool) {
                let rhs_bb = self.module.new_block();
                let merge_bb = self.module.new_block();
                let res_param = self
                    .module
                    .add_block_param(merge_bb, IrType::Scalar(ScalarType::Bool));
                if op == BinOp::LogAnd {
                    let c_false = self.emit_val(
                        IrType::Scalar(ScalarType::Bool),
                        IrOp::ConstBool(false),
                        sp,
                    );
                    self.set_term(Terminator::Branch {
                        cond: lv,
                        then_bb: rhs_bb,
                        then_args: Vec::new(),
                        else_bb: merge_bb,
                        else_args: vec![c_false],
                    });
                } else {
                    let c_true = self.emit_val(
                        IrType::Scalar(ScalarType::Bool),
                        IrOp::ConstBool(true),
                        sp,
                    );
                    self.set_term(Terminator::Branch {
                        cond: lv,
                        then_bb: merge_bb,
                        then_args: vec![c_true],
                        else_bb: rhs_bb,
                        else_args: Vec::new(),
                    });
                }
                self.switch_to(rhs_bb);
                let (rv, _) = self.lower_expr(rhs, Some(IrType::Scalar(ScalarType::Bool)))?;
                self.set_term(Terminator::Jump {
                    target: merge_bb,
                    args: vec![rv],
                });
                self.switch_to(merge_bb);
                return Ok((res_param, IrType::Scalar(ScalarType::Bool)));
            }
            // Mask logical ops
            let (rv, _) = self.lower_expr(rhs, Some(lty))?;
            let id = self.emit_val(lty, IrOp::Binary { op, lhs: lv, rhs: rv }, sp);
            return Ok((id, lty));
        }

        let (mut lv, mut lty) = self.lower_expr(lhs, None)?;

        // Pointer + integer element offset
        if let (BinOp::Add, IrType::Ptr(elem)) = (op, lty) {
            let (rv, _) = self.lower_expr(rhs, Some(IrType::Scalar(ScalarType::U32)))?;
            let id = self.emit_val(
                lty,
                IrOp::PtrAdd {
                    base: lv,
                    idx: rv,
                    elem_bytes: elem.size_bytes(),
                },
                sp,
            );
            return Ok((id, lty));
        }

        let rhs_hint = match lty {
            IrType::Vec(st) => Some(IrType::Scalar(st)),
            other => Some(other),
        };
        let (mut rv, mut rty) = self.lower_expr(rhs, rhs_hint)?;

        // Handle mixed Scalar <-> Vec binary ops by inserting an explicit Splat
        if let (IrType::Vec(st), IrType::Scalar(_)) = (lty, rty) {
            rv = self.emit_val(IrType::Vec(st), IrOp::Splat(rv), sp);
            rty = IrType::Vec(st);
        } else if let (IrType::Scalar(_), IrType::Vec(st)) = (lty, rty) {
            lv = self.emit_val(IrType::Vec(st), IrOp::Splat(lv), sp);
            lty = IrType::Vec(st);
        }
        let _ = rty;

        let res_ty = match op {
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                if lty.is_vec() {
                    IrType::Mask
                } else {
                    IrType::Scalar(ScalarType::Bool)
                }
            }
            _ => lty,
        };
        let id = self.emit_val(res_ty, IrOp::Binary { op, lhs: lv, rhs: rv }, sp);
        Ok((id, res_ty))
    }

    fn shared_buf_id(&self, expr: &Expr) -> Result<(u32, ScalarType), LangError> {
        let ExprKind::Ident(ref name) = expr.kind else {
            return Err(LangError::new(
                expr.span.line,
                expr.span.col,
                "expected shared buffer identifier",
            ));
        };
        let &idx = self.shared_index.get(name).ok_or_else(|| {
            LangError::new(
                expr.span.line,
                expr.span.col,
                format!("unknown shared buffer '{name}'"),
            )
        })?;
        Ok((idx, self.prog.shared_bufs[idx as usize].elem_ty))
    }

    fn lower_call(&mut self, name: &str, args: &[Expr], sp: Span) -> Result<(ValueId, IrType), LangError> {
        let dummy_void = |b: &mut Self| -> (ValueId, IrType) {
            let v = b.emit_val(IrType::Scalar(ScalarType::U32), IrOp::ConstInt(0), sp);
            (v, IrType::Void)
        };
        match name {
            "lane_id" => {
                let ty = IrType::Vec(ScalarType::U32);
                Ok((self.emit_val(ty, IrOp::LaneId, sp), ty))
            }
            "wave_id" => {
                let ty = IrType::Scalar(ScalarType::U32);
                Ok((self.emit_val(ty, IrOp::WaveId, sp), ty))
            }
            "barrier" => {
                self.emit_void(IrOp::Barrier, sp);
                Ok(dummy_void(self))
            }
            "sload" => {
                let (buf, elem) = self.shared_buf_id(&args[0])?;
                let (idx, _) = self.lower_expr(&args[1], Some(IrType::Scalar(ScalarType::U32)))?;
                let ty = IrType::Scalar(elem);
                Ok((self.emit_val(ty, IrOp::SLoad { buf, idx }, sp), ty))
            }
            "sstore" => {
                let (buf, elem) = self.shared_buf_id(&args[0])?;
                let (idx, _) = self.lower_expr(&args[1], Some(IrType::Scalar(ScalarType::U32)))?;
                let (val, _) = self.lower_expr(&args[2], Some(IrType::Scalar(elem)))?;
                self.emit_void(IrOp::SStore { buf, idx, val }, sp);
                Ok(dummy_void(self))
            }
            "svload" => {
                let (buf, elem) = self.shared_buf_id(&args[0])?;
                let (idx, _) = self.lower_expr(&args[1], Some(IrType::Scalar(ScalarType::U32)))?;
                let ty = IrType::Vec(elem);
                Ok((self.emit_val(ty, IrOp::SVLoad { buf, idx }, sp), ty))
            }
            "svstore" => {
                let (buf, elem) = self.shared_buf_id(&args[0])?;
                let (idx, _) = self.lower_expr(&args[1], Some(IrType::Scalar(ScalarType::U32)))?;
                let (val, _) = self.lower_expr(&args[2], Some(IrType::Vec(elem)))?;
                self.emit_void(IrOp::SVStore { buf, idx, val }, sp);
                Ok(dummy_void(self))
            }
            "svload_at" => {
                let (buf, elem) = self.shared_buf_id(&args[0])?;
                let (idx, _) = self.lower_expr(&args[1], Some(IrType::Vec(ScalarType::U32)))?;
                let ty = IrType::Vec(elem);
                Ok((self.emit_val(ty, IrOp::SVLoadAt { buf, idx }, sp), ty))
            }
            "svstore_at" => {
                let (buf, elem) = self.shared_buf_id(&args[0])?;
                let (idx, _) = self.lower_expr(&args[1], Some(IrType::Vec(ScalarType::U32)))?;
                let (val, _) = self.lower_expr(&args[2], Some(IrType::Vec(elem)))?;
                self.emit_void(IrOp::SVStoreAt { buf, idx, val }, sp);
                Ok(dummy_void(self))
            }
            "svstore4_at" => {
                let (buf, elem) = self.shared_buf_id(&args[0])?;
                let (idx, _) = self.lower_expr(&args[1], Some(IrType::Vec(ScalarType::U32)))?;
                let (v0, _) = self.lower_expr(&args[2], Some(IrType::Vec(elem)))?;
                let (v1, _) = self.lower_expr(&args[3], Some(IrType::Vec(elem)))?;
                let (v2, _) = self.lower_expr(&args[4], Some(IrType::Vec(elem)))?;
                let (v3, _) = self.lower_expr(&args[5], Some(IrType::Vec(elem)))?;
                self.emit_void(
                    IrOp::SVStore4At {
                        buf,
                        idx,
                        vals: [v0, v1, v2, v3],
                    },
                    sp,
                );
                Ok(dummy_void(self))
            }
            "svatomic_add" => {
                let (buf, elem) = self.shared_buf_id(&args[0])?;
                let (idx, _) = self.lower_expr(&args[1], Some(IrType::Vec(ScalarType::U32)))?;
                let (val, _) = self.lower_expr(&args[2], Some(IrType::Vec(elem)))?;
                let (mask, _) = self.lower_expr(&args[3], Some(IrType::Mask))?;
                let ty = IrType::Vec(elem);
                Ok((
                    self.emit_val(ty, IrOp::SVAtomicAdd { buf, idx, val, mask }, sp),
                    ty,
                ))
            }
            "splat" => {
                let (v, IrType::Scalar(st)) = self.lower_expr(&args[0], None)? else {
                    unreachable!()
                };
                let ty = IrType::Vec(st);
                Ok((self.emit_val(ty, IrOp::Splat(v), sp), ty))
            }
            "mul_wide" => {
                let (a, _) = self.lower_expr(&args[0], Some(IrType::Scalar(ScalarType::U32)))?;
                let (b, _) = self.lower_expr(&args[1], Some(IrType::Scalar(ScalarType::U32)))?;
                let ty = IrType::Scalar(ScalarType::U64);
                Ok((self.emit_val(ty, IrOp::MulWide { a, b }, sp), ty))
            }
            "dot4_u8_i8" => {
                let (a, _) = self.lower_expr(&args[0], Some(IrType::Vec(ScalarType::U32)))?;
                let (b, _) = self.lower_expr(&args[1], Some(IrType::Vec(ScalarType::U32)))?;
                let (acc, _) = self.lower_expr(&args[2], Some(IrType::Vec(ScalarType::I32)))?;
                let ty = IrType::Vec(ScalarType::I32);
                Ok((self.emit_val(ty, IrOp::Dot4U8I8 { a, b, acc }, sp), ty))
            }
            "dot4_i8_i8" => {
                let (a, _) = self.lower_expr(&args[0], Some(IrType::Vec(ScalarType::U32)))?;
                let (b, _) = self.lower_expr(&args[1], Some(IrType::Vec(ScalarType::U32)))?;
                let (acc, _) = self.lower_expr(&args[2], Some(IrType::Vec(ScalarType::I32)))?;
                let ty = IrType::Vec(ScalarType::I32);
                Ok((self.emit_val(ty, IrOp::Dot4I8I8 { a, b, acc }, sp), ty))
            }
            "pack_f16x2" => {
                let (lo, _) = self.lower_expr(&args[0], Some(IrType::Vec(ScalarType::F32)))?;
                let (hi, _) = self.lower_expr(&args[1], Some(IrType::Vec(ScalarType::F32)))?;
                let ty = IrType::Vec(ScalarType::U32);
                Ok((self.emit_val(ty, IrOp::PackF16x2 { lo, hi }, sp), ty))
            }
            "splat_f16x2" => {
                let (x, _) = self.lower_expr(&args[0], Some(IrType::Vec(ScalarType::F32)))?;
                let ty = IrType::Vec(ScalarType::U32);
                Ok((self.emit_val(ty, IrOp::SplatF16x2(x), sp), ty))
            }
            "unpack_f16x2_lo" => {
                let (x, _) = self.lower_expr(&args[0], Some(IrType::Vec(ScalarType::U32)))?;
                let ty = IrType::Vec(ScalarType::F32);
                Ok((self.emit_val(ty, IrOp::UnpackF16x2Lo(x), sp), ty))
            }
            "unpack_f16x2_hi" => {
                let (x, _) = self.lower_expr(&args[0], Some(IrType::Vec(ScalarType::U32)))?;
                let ty = IrType::Vec(ScalarType::F32);
                Ok((self.emit_val(ty, IrOp::UnpackF16x2Hi(x), sp), ty))
            }
            "hfma2" | "hfma2_lo" | "hfma2_hi" => {
                let (a, _) = self.lower_expr(&args[0], Some(IrType::Vec(ScalarType::U32)))?;
                let (b, _) = self.lower_expr(&args[1], Some(IrType::Vec(ScalarType::U32)))?;
                let (c, _) = self.lower_expr(&args[2], Some(IrType::Vec(ScalarType::U32)))?;
                let swizzle = match name {
                    "hfma2_lo" => 1,
                    "hfma2_hi" => 2,
                    _ => 0,
                };
                let ty = IrType::Vec(ScalarType::U32);
                Ok((self.emit_val(ty, IrOp::HFma2 { a, b, c, swizzle }, sp), ty))
            }
            "hmul2" => {
                let (a, _) = self.lower_expr(&args[0], Some(IrType::Vec(ScalarType::U32)))?;
                let (b, _) = self.lower_expr(&args[1], Some(IrType::Vec(ScalarType::U32)))?;
                let ty = IrType::Vec(ScalarType::U32);
                Ok((self.emit_val(ty, IrOp::HMul2 { a, b }, sp), ty))
            }
            "hadd2" => {
                let (a, _) = self.lower_expr(&args[0], Some(IrType::Vec(ScalarType::U32)))?;
                let (b, _) = self.lower_expr(&args[1], Some(IrType::Vec(ScalarType::U32)))?;
                let ty = IrType::Vec(ScalarType::U32);
                Ok((self.emit_val(ty, IrOp::HAdd2 { a, b }, sp), ty))
            }
            "lut16_b8" => {
                let (lut, _) = self.lower_expr(&args[0], Some(IrType::Vec(ScalarType::U32)))?;
                let (idx, _) = self.lower_expr(&args[1], Some(IrType::Vec(ScalarType::U32)))?;
                let ty = IrType::Vec(ScalarType::U32);
                Ok((self.emit_val(ty, IrOp::Lut16B8 { lut, idx }, sp), ty))
            }
            "vperm" => {
                let (src, ty) = self.lower_expr(&args[0], None)?;
                let (idx, _) = self.lower_expr(&args[1], Some(IrType::Vec(ScalarType::U32)))?;
                Ok((self.emit_val(ty, IrOp::VPerm { src, idx }, sp), ty))
            }
            "mul_hi" => {
                let (a, ty) = self.lower_expr(&args[0], None)?;
                let (b, _) = self.lower_expr(&args[1], Some(ty))?;
                Ok((self.emit_val(ty, IrOp::MulHi { a, b }, sp), ty))
            }
            "byte_offset" => {
                let (base, ty) = self.lower_expr(&args[0], None)?;
                let (off, _) = self.lower_expr(&args[1], Some(IrType::Scalar(ScalarType::U32)))?;
                Ok((self.emit_val(ty, IrOp::ByteOffset { base, off }, sp), ty))
            }
            "is_null" => {
                let (p, _) = self.lower_expr(&args[0], None)?;
                let ty = IrType::Scalar(ScalarType::Bool);
                Ok((self.emit_val(ty, IrOp::IsNull(p), sp), ty))
            }
            "mask_any" => {
                let (m, _) = self.lower_expr(&args[0], Some(IrType::Mask))?;
                let ty = IrType::Scalar(ScalarType::Bool);
                Ok((self.emit_val(ty, IrOp::MaskAny(m), sp), ty))
            }
            "mask_count" => {
                let (m, _) = self.lower_expr(&args[0], Some(IrType::Mask))?;
                let ty = IrType::Scalar(ScalarType::U32);
                Ok((self.emit_val(ty, IrOp::MaskCount(m), sp), ty))
            }
            "mask_prefix_count" => {
                let (m, _) = self.lower_expr(&args[0], Some(IrType::Mask))?;
                let ty = IrType::Vec(ScalarType::U32);
                Ok((self.emit_val(ty, IrOp::MaskPrefixCount(m), sp), ty))
            }
            "wave_shuffle_xor" => {
                let (src, ty) = self.lower_expr(&args[0], None)?;
                let ExprKind::IntLit(mask_i) = args[1].kind else {
                    unreachable!()
                };
                Ok((
                    self.emit_val(
                        ty,
                        IrOp::WaveShuffleXor {
                            src,
                            mask: mask_i as u32,
                        },
                        sp,
                    ),
                    ty,
                ))
            }
            "load" => {
                let (ptr, IrType::Ptr(elem)) = self.lower_expr(&args[0], None)? else {
                    unreachable!()
                };
                let ty = IrType::Scalar(elem.value_type());
                Ok((self.emit_val(ty, IrOp::Load { ptr, elem }, sp), ty))
            }
            "store" => {
                let (ptr, IrType::Ptr(elem)) = self.lower_expr(&args[0], None)? else {
                    unreachable!()
                };
                let (val, _) =
                    self.lower_expr(&args[1], Some(IrType::Scalar(elem.value_type())))?;
                self.emit_void(IrOp::Store { ptr, val, elem }, sp);
                Ok(dummy_void(self))
            }
            "vload" => {
                let (ptr, IrType::Ptr(elem)) = self.lower_expr(&args[0], None)? else {
                    unreachable!()
                };
                let ty = IrType::Vec(elem.value_type());
                Ok((self.emit_val(ty, IrOp::VLoad { ptr, elem }, sp), ty))
            }
            "vload_masked" => {
                let (ptr, IrType::Ptr(elem)) = self.lower_expr(&args[0], None)? else {
                    unreachable!()
                };
                let (mask, _) = self.lower_expr(&args[1], Some(IrType::Mask))?;
                let (fb, _) =
                    self.lower_expr(&args[2], Some(IrType::Scalar(elem.value_type())))?;
                let ty = IrType::Vec(elem.value_type());
                Ok((
                    self.emit_val(
                        ty,
                        IrOp::VLoadMasked {
                            ptr,
                            mask,
                            fb,
                            elem,
                        },
                        sp,
                    ),
                    ty,
                ))
            }
            "vstore" => {
                let (ptr, IrType::Ptr(elem)) = self.lower_expr(&args[0], None)? else {
                    unreachable!()
                };
                let (val, _) = self.lower_expr(&args[1], Some(IrType::Vec(elem.value_type())))?;
                self.emit_void(IrOp::VStore { ptr, val, elem }, sp);
                Ok(dummy_void(self))
            }
            "vstore_masked" => {
                let (ptr, IrType::Ptr(elem)) = self.lower_expr(&args[0], None)? else {
                    unreachable!()
                };
                let (val, _) = self.lower_expr(&args[1], Some(IrType::Vec(elem.value_type())))?;
                let (mask, _) = self.lower_expr(&args[2], Some(IrType::Mask))?;
                self.emit_void(IrOp::VStoreMasked { ptr, val, mask, elem }, sp);
                Ok(dummy_void(self))
            }
            "vgather_masked" => {
                let (ptr, IrType::Ptr(elem)) = self.lower_expr(&args[0], None)? else {
                    unreachable!()
                };
                let (off, _) = self.lower_expr(&args[1], Some(IrType::Vec(ScalarType::U32)))?;
                let (mask, _) = self.lower_expr(&args[2], Some(IrType::Mask))?;
                let (fb, _) =
                    self.lower_expr(&args[3], Some(IrType::Scalar(elem.value_type())))?;
                let ty = IrType::Vec(elem.value_type());
                Ok((
                    self.emit_val(
                        ty,
                        IrOp::VGatherMasked {
                            ptr,
                            off,
                            mask,
                            fb,
                            elem,
                        },
                        sp,
                    ),
                    ty,
                ))
            }
            "vscatter_masked" => {
                let (ptr, IrType::Ptr(elem)) = self.lower_expr(&args[0], None)? else {
                    unreachable!()
                };
                let (off, _) = self.lower_expr(&args[1], Some(IrType::Vec(ScalarType::U32)))?;
                let (val, _) = self.lower_expr(&args[2], Some(IrType::Vec(elem.value_type())))?;
                let (mask, _) = self.lower_expr(&args[3], Some(IrType::Mask))?;
                self.emit_void(
                    IrOp::VScatterMasked {
                        ptr,
                        off,
                        val,
                        mask,
                        elem,
                    },
                    sp,
                );
                Ok(dummy_void(self))
            }
            "vgather_masked_wide" => {
                let (ptr, IrType::Ptr(elem)) = self.lower_expr(&args[0], None)? else {
                    unreachable!()
                };
                let (off_lo, _) = self.lower_expr(&args[1], Some(IrType::Vec(ScalarType::U32)))?;
                let (off_hi, _) = self.lower_expr(&args[2], Some(IrType::Vec(ScalarType::U32)))?;
                let (mask, _) = self.lower_expr(&args[3], Some(IrType::Mask))?;
                let (fb, _) =
                    self.lower_expr(&args[4], Some(IrType::Scalar(elem.value_type())))?;
                let ty = IrType::Vec(elem.value_type());
                Ok((
                    self.emit_val(
                        ty,
                        IrOp::VGatherMaskedWide {
                            ptr,
                            off_lo,
                            off_hi,
                            mask,
                            fb,
                            elem,
                        },
                        sp,
                    ),
                    ty,
                ))
            }
            "vscatter_masked_wide" => {
                let (ptr, IrType::Ptr(elem)) = self.lower_expr(&args[0], None)? else {
                    unreachable!()
                };
                let (off_lo, _) = self.lower_expr(&args[1], Some(IrType::Vec(ScalarType::U32)))?;
                let (off_hi, _) = self.lower_expr(&args[2], Some(IrType::Vec(ScalarType::U32)))?;
                let (val, _) = self.lower_expr(&args[3], Some(IrType::Vec(elem.value_type())))?;
                let (mask, _) = self.lower_expr(&args[4], Some(IrType::Mask))?;
                self.emit_void(
                    IrOp::VScatterMaskedWide {
                        ptr,
                        off_lo,
                        off_hi,
                        val,
                        mask,
                        elem,
                    },
                    sp,
                );
                Ok(dummy_void(self))
            }
            "vstore4" => {
                let (ptr, IrType::Ptr(elem)) = self.lower_expr(&args[0], None)? else {
                    unreachable!()
                };
                let vty = IrType::Vec(elem.value_type());
                let v0 = self.lower_expr(&args[1], Some(vty))?.0;
                let v1 = self.lower_expr(&args[2], Some(vty))?.0;
                let v2 = self.lower_expr(&args[3], Some(vty))?.0;
                let v3 = self.lower_expr(&args[4], Some(vty))?.0;
                self.emit_void(
                    IrOp::VStore4 {
                        ptr,
                        vals: [v0, v1, v2, v3],
                        elem,
                    },
                    sp,
                );
                Ok(dummy_void(self))
            }
            "vstore4_masked" => {
                let (ptr, IrType::Ptr(elem)) = self.lower_expr(&args[0], None)? else {
                    unreachable!()
                };
                let vty = IrType::Vec(elem.value_type());
                let v0 = self.lower_expr(&args[1], Some(vty))?.0;
                let v1 = self.lower_expr(&args[2], Some(vty))?.0;
                let v2 = self.lower_expr(&args[3], Some(vty))?.0;
                let v3 = self.lower_expr(&args[4], Some(vty))?.0;
                let mask = self.lower_expr(&args[5], Some(IrType::Mask))?.0;
                self.emit_void(
                    IrOp::VStore4Masked {
                        ptr,
                        vals: [v0, v1, v2, v3],
                        mask,
                        elem,
                    },
                    sp,
                );
                Ok(dummy_void(self))
            }
            "vscatter4_masked" => {
                let (ptr, IrType::Ptr(elem)) = self.lower_expr(&args[0], None)? else {
                    unreachable!()
                };
                let off = self
                    .lower_expr(&args[1], Some(IrType::Vec(ScalarType::U32)))?
                    .0;
                let vty = IrType::Vec(elem.value_type());
                let v0 = self.lower_expr(&args[2], Some(vty))?.0;
                let v1 = self.lower_expr(&args[3], Some(vty))?.0;
                let v2 = self.lower_expr(&args[4], Some(vty))?.0;
                let v3 = self.lower_expr(&args[5], Some(vty))?.0;
                let mask = self.lower_expr(&args[6], Some(IrType::Mask))?.0;
                self.emit_void(
                    IrOp::VScatter4Masked {
                        ptr,
                        off,
                        vals: [v0, v1, v2, v3],
                        mask,
                        elem,
                    },
                    sp,
                );
                Ok(dummy_void(self))
            }
            "fma" => {
                let (mut a, aty) = self.lower_expr(&args[0], None)?;
                let (mut b, bty) = self.lower_expr(&args[1], Some(aty))?;
                let (mut c, cty) = self.lower_expr(&args[2], Some(aty))?;
                let ty = if aty.is_vec() || bty.is_vec() || cty.is_vec() {
                    let st = match (aty, bty, cty) {
                        (IrType::Vec(s), _, _) | (_, IrType::Vec(s), _) | (_, _, IrType::Vec(s)) => s,
                        _ => ScalarType::F32,
                    };
                    let vty = IrType::Vec(st);
                    if !aty.is_vec() { a = self.emit_val(vty, IrOp::Splat(a), sp); }
                    if !bty.is_vec() { b = self.emit_val(vty, IrOp::Splat(b), sp); }
                    if !cty.is_vec() { c = self.emit_val(vty, IrOp::Splat(c), sp); }
                    vty
                } else {
                    aty
                };
                Ok((self.emit_val(ty, IrOp::Fma { a, b, c }, sp), ty))
            }
            "min" => {
                let (mut a, aty) = self.lower_expr(&args[0], None)?;
                let (mut b, bty) = self.lower_expr(&args[1], Some(aty))?;
                let ty = if let (IrType::Vec(st), IrType::Scalar(_)) = (aty, bty) {
                    b = self.emit_val(IrType::Vec(st), IrOp::Splat(b), sp);
                    IrType::Vec(st)
                } else if let (IrType::Scalar(_), IrType::Vec(st)) = (aty, bty) {
                    a = self.emit_val(IrType::Vec(st), IrOp::Splat(a), sp);
                    IrType::Vec(st)
                } else {
                    aty
                };
                Ok((self.emit_val(ty, IrOp::Min { a, b }, sp), ty))
            }
            "max" => {
                let (mut a, aty) = self.lower_expr(&args[0], None)?;
                let (mut b, bty) = self.lower_expr(&args[1], Some(aty))?;
                let ty = if let (IrType::Vec(st), IrType::Scalar(_)) = (aty, bty) {
                    b = self.emit_val(IrType::Vec(st), IrOp::Splat(b), sp);
                    IrType::Vec(st)
                } else if let (IrType::Scalar(_), IrType::Vec(st)) = (aty, bty) {
                    a = self.emit_val(IrType::Vec(st), IrOp::Splat(a), sp);
                    IrType::Vec(st)
                } else {
                    aty
                };
                Ok((self.emit_val(ty, IrOp::Max { a, b }, sp), ty))
            }
            "select" => {
                let (cond, _) = self.lower_expr(&args[0], Some(IrType::Mask))?;
                let (mut t, tty) = self.lower_expr(&args[1], None)?;
                let (mut f, fty) = self.lower_expr(&args[2], Some(tty))?;
                let ty = if let (IrType::Vec(st), IrType::Scalar(_)) = (tty, fty) {
                    f = self.emit_val(IrType::Vec(st), IrOp::Splat(f), sp);
                    IrType::Vec(st)
                } else if let (IrType::Scalar(_), IrType::Vec(st)) = (tty, fty) {
                    t = self.emit_val(IrType::Vec(st), IrOp::Splat(t), sp);
                    IrType::Vec(st)
                } else if let IrType::Scalar(st) = tty {
                    t = self.emit_val(IrType::Vec(st), IrOp::Splat(t), sp);
                    f = self.emit_val(IrType::Vec(st), IrOp::Splat(f), sp);
                    IrType::Vec(st)
                } else {
                    tty
                };
                Ok((self.emit_val(ty, IrOp::Select { cond, t, f }, sp), ty))
            }
            "bitcast_u32" => {
                let (src, sty) = self.lower_expr(&args[0], None)?;
                let ty = if sty.is_vec() {
                    IrType::Vec(ScalarType::U32)
                } else {
                    IrType::Scalar(ScalarType::U32)
                };
                Ok((self.emit_val(ty, IrOp::BitcastU32(src), sp), ty))
            }
            "bitcast_f32" => {
                let (src, sty) = self.lower_expr(&args[0], None)?;
                let ty = if sty.is_vec() {
                    IrType::Vec(ScalarType::F32)
                } else {
                    IrType::Scalar(ScalarType::F32)
                };
                Ok((self.emit_val(ty, IrOp::BitcastF32(src), sp), ty))
            }
            "reduce_sum" | "reduce_max" | "reduce_min" => {
                let (src, IrType::Vec(st)) = self.lower_expr(&args[0], None)? else {
                    unreachable!()
                };
                let op = match name {
                    "reduce_sum" => ReduceOp::Sum,
                    "reduce_max" => ReduceOp::Max,
                    _ => ReduceOp::Min,
                };
                let ty = IrType::Scalar(st);
                Ok((self.emit_val(ty, IrOp::Reduce { op, src }, sp), ty))
            }
            "sqrt" | "rsqrt" | "rcp" | "abs" | "exp2" | "exp" | "log2" | "tanh" | "sin" | "cos"
            | "floor" | "ceil" | "trunc" => {
                let (src, ty) = self.lower_expr(&args[0], None)?;
                let op = match name {
                    "sqrt" => MathOp::Sqrt,
                    "rsqrt" => MathOp::Rsqrt,
                    "rcp" => MathOp::Rcp,
                    "abs" => MathOp::Abs,
                    "exp2" => MathOp::Exp2,
                    "exp" => MathOp::Exp,
                    "log2" => MathOp::Log2,
                    "tanh" => MathOp::Tanh,
                    "sin" => MathOp::Sin,
                    "cos" => MathOp::Cos,
                    "floor" => MathOp::Floor,
                    "ceil" => MathOp::Ceil,
                    _ => MathOp::Trunc,
                };
                Ok((self.emit_val(ty, IrOp::UnaryMath { op, src }, sp), ty))
            }
            _ => Err(LangError::new(
                sp.line,
                sp.col,
                format!("unknown builtin '{name}' in IR builder"),
            )),
        }
    }
}
