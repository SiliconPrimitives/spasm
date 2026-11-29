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

/// Additional GFX12 special 9-bit source operand codes.
pub const SRC_DPP8: u16 = 0xE9;
pub const SRC_DPP8_FI: u16 = 0xEA;
pub const SRC_SHARED_BASE: u8 = 0xEB;
pub const SRC_SHARED_LIMIT: u8 = 0xEC;
pub const SRC_PRIVATE_BASE: u8 = 0xED;
pub const SRC_PRIVATE_LIMIT: u8 = 0xEE;
pub const SRC_INV_2PI: u16 = 0xF8;
pub const SRC_DPP16: u16 = 0xFA;
pub const SRC_VCCZ: u8 = 0xFB;
pub const SRC_EXECZ: u8 = 0xFC;
pub const SRC_SCC: u8 = 0xFD;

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
            0xEB => "src_shared_base".to_string(),
            0xEC => "src_shared_limit".to_string(),
            0xED => "src_private_base".to_string(),
            0xEE => "src_private_limit".to_string(),
            0xF0 => "0.5".to_string(),
            0xF1 => "-0.5".to_string(),
            0xF2 => "1.0".to_string(),
            0xF3 => "-1.0".to_string(),
            0xF4 => "2.0".to_string(),
            0xF5 => "-2.0".to_string(),
            0xF6 => "4.0".to_string(),
            0xF7 => "-4.0".to_string(),
            0xF8 => "0.15915494".to_string(),
            0xFB => "src_vccz".to_string(),
            0xFC => "src_execz".to_string(),
            0xFD => "src_scc".to_string(),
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
        0x3E22_F983 => Some(0xF8), // 1/(2*pi)
        _ => None,
    }
}

/// Format a True16 VGPR register (bit 7 = `.h`, bits `[6:0]` = `v0..v127`).
pub fn format_t16_vgpr(raw: u8) -> String {
    let reg = raw & 0x7F;
    if (raw & 0x80) != 0 {
        format!("v{reg}.h")
    } else {
        format!("v{reg}.l")
    }
}

/// Format a GFX12 memory temporal hint (`th:0..7`).
pub fn format_th(th: u8, is_store: bool, is_atomic: bool) -> &'static str {
    if is_atomic {
        match th & 7 {
            0 => "TH_ATOMIC_RT",
            1 => "TH_ATOMIC_RETURN",
            2 => "TH_ATOMIC_NT",
            3 => "TH_ATOMIC_NT_RETURN",
            4 => "TH_ATOMIC_CASCADE_RT",
            6 => "TH_ATOMIC_CASCADE_NT",
            _ => "TH_ATOMIC_RT",
        }
    } else if is_store {
        match th & 7 {
            0 => "TH_STORE_RT",
            1 => "TH_STORE_NT",
            2 => "TH_STORE_HT",
            3 => "TH_STORE_LU",
            4 => "TH_STORE_NT_RT",
            5 => "TH_STORE_RT_NT",
            6 => "TH_STORE_NT_HT",
            7 => "TH_STORE_NT_WB",
            _ => "TH_STORE_RT",
        }
    } else {
        match th & 7 {
            0 => "TH_LOAD_RT",
            1 => "TH_LOAD_NT",
            2 => "TH_LOAD_HT",
            3 => "TH_LOAD_LU",
            4 => "TH_LOAD_NT_RT",
            5 => "TH_LOAD_RT_NT",
            6 => "TH_LOAD_NT_HT",
            7 => "TH_LOAD_NT_WB",
            _ => "TH_LOAD_RT",
        }
    }
}

/// Parse a GFX12 temporal hint modifier value (`TH_LOAD_NT`, `TH_ATOMIC_RETURN`, or integer `0..7`).
pub fn parse_th(val: &str) -> Result<u8, String> {
    if let Ok(n) = val.parse::<u8>() {
        if n <= 7 {
            return Ok(n);
        }
    }
    match val.to_ascii_uppercase().as_str() {
        "TH_LOAD_RT" | "TH_STORE_RT" | "TH_ATOMIC_RT" | "TH_DEFAULT" => Ok(0),
        "TH_LOAD_NT" | "TH_STORE_NT" | "TH_ATOMIC_RETURN" | "TH_ATOMIC_RT_RETURN" => Ok(1),
        "TH_LOAD_HT" | "TH_STORE_HT" | "TH_ATOMIC_NT" => Ok(2),
        "TH_LOAD_LU" | "TH_LOAD_BYPASS" | "TH_STORE_LU" | "TH_STORE_BYPASS"
        | "TH_ATOMIC_NT_RETURN" => Ok(3),
        "TH_LOAD_NT_RT" | "TH_STORE_NT_RT" | "TH_ATOMIC_CASCADE_RT" => Ok(4),
        "TH_LOAD_RT_NT" | "TH_STORE_RT_NT" => Ok(5),
        "TH_LOAD_NT_HT" | "TH_STORE_NT_HT" | "TH_ATOMIC_CASCADE_NT" => Ok(6),
        "TH_LOAD_NT_WB" | "TH_STORE_NT_WB" => Ok(7),
        _ => Err(format!("unknown temporal hint '{val}'")),
    }
}

/// Format GFX12 `VIMAGE`/`VSAMPLE` `dim` field (`0..7`).
pub fn format_img_dim(dim: u8) -> &'static str {
    match dim & 7 {
        0 => "SQ_RSRC_IMG_1D",
        1 => "SQ_RSRC_IMG_2D",
        2 => "SQ_RSRC_IMG_3D",
        3 => "SQ_RSRC_IMG_CUBE",
        4 => "SQ_RSRC_IMG_1D_ARRAY",
        5 => "SQ_RSRC_IMG_2D_ARRAY",
        6 => "SQ_RSRC_IMG_2D_MSAA",
        7 => "SQ_RSRC_IMG_2D_MSAA_ARRAY",
        _ => "SQ_RSRC_IMG_1D",
    }
}

/// Parse GFX12 `VIMAGE`/`VSAMPLE` `dim:` modifier (`SQ_RSRC_IMG_2D`, `2D`, or `0..7`).
pub fn parse_img_dim(val: &str) -> Result<u8, String> {
    if let Ok(n) = val.parse::<u8>() {
        if n <= 7 {
            return Ok(n);
        }
    }
    match val.to_ascii_uppercase().as_str() {
        "SQ_RSRC_IMG_1D" | "1D" => Ok(0),
        "SQ_RSRC_IMG_2D" | "2D" => Ok(1),
        "SQ_RSRC_IMG_3D" | "3D" => Ok(2),
        "SQ_RSRC_IMG_CUBE" | "CUBE" => Ok(3),
        "SQ_RSRC_IMG_1D_ARRAY" | "1D_ARRAY" => Ok(4),
        "SQ_RSRC_IMG_2D_ARRAY" | "2D_ARRAY" => Ok(5),
        "SQ_RSRC_IMG_2D_MSAA" | "2D_MSAA" => Ok(6),
        "SQ_RSRC_IMG_2D_MSAA_ARRAY" | "2D_MSAA_ARRAY" => Ok(7),
        _ => Err(format!("unknown image dim '{val}'")),
    }
}

impl fmt::Display for Src {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (code, lit) = self.encode_9bit();
        f.write_str(&Self::format_code(code, lit))
    }
}
