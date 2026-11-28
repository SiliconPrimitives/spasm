//! Native RDNA4 (GFX12) register and source operand representations.

use std::fmt;

/// Special scalar register encodings shared across GFX10/11/12.
pub const SGPR_VCC_LO: u8 = 0x6A;
pub const SGPR_VCC_HI: u8 = 0x6B;
pub const SGPR_TTMP0: u8 = 0x6C;
pub const SGPR_TTMP7: u8 = 0x73;
pub const SGPR_TTMP9: u8 = 0x75;
pub const SGPR_NULL: u8 = 0x7C;
pub const SGPR_M0: u8 = 0x7D;
pub const SGPR_EXEC_LO: u8 = 0x7E;
pub const SGPR_EXEC_HI: u8 = 0x7F;

/// Literal constant marker in 8-bit/9-bit source operand fields.
pub const SRC_LITERAL: u16 = 0xFF;

/// RDNA4 (GFX12) memory synchronization scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Scope {
    Cu = 0,
    Se = 1,
    Dev = 2,
    Sys = 3,
}

impl Scope {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Cu),
            1 => Some(Self::Se),
            2 => Some(Self::Dev),
            3 => Some(Self::Sys),
            _ => None,
        }
    }

    pub fn asm_name(self) -> &'static str {
        match self {
            Self::Cu => "SCOPE_CU",
            Self::Se => "SCOPE_SE",
            Self::Dev => "SCOPE_DEV",
            Self::Sys => "SCOPE_SYS",
        }
    }
}

/// 9-bit GFX12 vector/scalar source operand (for VOP1, VOP2, VOPC, VOP3, VOP3P).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Src {
    /// SGPR `0..=105`, or special scalar (`SGPR_VCC_LO`, `SGPR_NULL`, `SGPR_EXEC_LO`, etc.).
    Scalar(u8),
    /// VGPR `0..=255`.
    Vgpr(u8),
    /// Signed integer inline constant `-16..=64` (encoded directly without trailing literal).
    InlineInt(i8),
    /// Arbitrary 32-bit literal constant (uses inline encoding automatically if in `-16..=64`).
    Literal(u32),
}

impl Src {
    pub const VCC_LO: Self = Self::Scalar(SGPR_VCC_LO);
    pub const VCC_HI: Self = Self::Scalar(SGPR_VCC_HI);
    pub const NULL: Self = Self::Scalar(SGPR_NULL);
    pub const M0: Self = Self::Scalar(SGPR_M0);
    pub const EXEC_LO: Self = Self::Scalar(SGPR_EXEC_LO);
    pub const EXEC_HI: Self = Self::Scalar(SGPR_EXEC_HI);

    /// Encode into `(9-bit src code, optional 32-bit trailing literal)`.
    pub fn encode_9bit(self) -> (u16, Option<u32>) {
        match self {
            Self::Scalar(s) => (s as u16, None),
            Self::Vgpr(v) => (256 + v as u16, None),
            Self::InlineInt(n) => {
                if (0..=64).contains(&n) {
                    (0x80 + n as u16, None)
                } else if (-16..=-1).contains(&n) {
                    (0xC0 + (-n) as u16, None)
                } else {
                    (SRC_LITERAL, Some(n as i32 as u32))
                }
            }
            Self::Literal(v) => {
                if let Some(code) = inline_const_u32(v) {
                    (code, None)
                } else {
                    (SRC_LITERAL, Some(v))
                }
            }
        }
    }

    /// Encode into an 8-bit scalar source (`SOP1`/`SOP2`/`SOPC`). Returns `None` if VGPR.
    pub fn encode_8bit_scalar(self) -> Option<(u8, Option<u32>)> {
        let (code, lit) = self.encode_9bit();
        if code <= 0xFF {
            Some((code as u8, lit))
        } else {
            None
        }
    }

    /// Returns the VGPR index if this operand references a VGPR (for resource tracking).
    pub fn vgpr_index(self) -> Option<u8> {
        match self {
            Self::Vgpr(v) => Some(v),
            _ => None,
        }
    }

    /// Decode a 9-bit operand code (with optional trailing literal word) into assembly text.
    pub fn format_code(code: u16, literal: Option<u32>) -> String {
        match code {
            0..=105 => format!("s{code}"),
            0x6A => "vcc_lo".to_string(),
            0x6B => "vcc_hi".to_string(),
            0x6C..=0x7B => format!("ttmp{}", code - 0x6C),
            0x7C => "null".to_string(),
            0x7D => "m0".to_string(),
            0x7E => "exec_lo".to_string(),
            0x7F => "exec_hi".to_string(),
            0x80..=0xC0 => format!("{}", code - 0x80),
            0xC1..=0xD0 => format!("-{}", code - 0xC0),
            0xF0 => "0.5".to_string(),
            0xF1 => "-0.5".to_string(),
            0xF2 => "1.0".to_string(),
            0xF3 => "-1.0".to_string(),
            0xF4 => "2.0".to_string(),
            0xF5 => "-2.0".to_string(),
            0xF6 => "4.0".to_string(),
            0xF7 => "-4.0".to_string(),
            0xFF => match literal {
                Some(v) => format!("0x{v:08x}"),
                None => "literal".to_string(),
            },
            256..=511 => format!("v{}", code - 256),
            _ => format!("src({code:#x})"),
        }
    }
}

/// Format an SGPR register or special scalar destination/source.
pub fn format_scalar_reg(r: u8) -> String {
    Src::format_code(r as u16, None)
}

/// Format an SGPR range `s[lo:hi]` (or `null` for `SGPR_NULL`).
pub fn format_scalar_range(base: u8, count: u8) -> String {
    if base == SGPR_NULL {
        return "null".to_string();
    }
    if count <= 1 {
        format_scalar_reg(base)
    } else {
        format!("s[{}:{}]", base, base + count - 1)
    }
}

/// Format a VGPR range `v[lo:hi]` (or `vN` for count == 1).
pub fn format_vgpr_range(base: u8, count: u8) -> String {
    if count <= 1 {
        format!("v{base}")
    } else {
        format!("v[{}:{}]", base, base + count - 1)
    }
}

/// Check if a 32-bit bit pattern matches a standard AMD inline integer (`-16..=64`)
/// or inline IEEE-754 f32 constant (`±0.5, ±1.0, ±2.0, ±4.0`).
#[inline]
pub fn inline_const_u32(v: u32) -> Option<u16> {
    let signed = v as i32;
    if (0..=64).contains(&signed) {
        return Some(0x80 + signed as u16);
    }
    if (-16..=-1).contains(&signed) {
        return Some(0xC0 + (-signed) as u16);
    }
    match v {
        0x3F00_0000 => Some(0xF0), //  0.5f
        0xBF00_0000 => Some(0xF1), // -0.5f
        0x3F80_0000 => Some(0xF2), //  1.0f
        0xBF80_0000 => Some(0xF3), // -1.0f
        0x4000_0000 => Some(0xF4), //  2.0f
        0xC000_0000 => Some(0xF5), // -2.0f
        0x4080_0000 => Some(0xF6), //  4.0f
        0xC080_0000 => Some(0xF7), // -4.0f
        _ => None,
    }
}

impl fmt::Display for Src {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (code, lit) = self.encode_9bit();
        f.write_str(&Self::format_code(code, lit))
    }
}
