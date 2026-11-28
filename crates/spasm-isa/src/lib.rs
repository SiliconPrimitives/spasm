pub mod rdna4;

use std::fmt;

/// Target GPU architectures supported by `spasm-isa`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Arch {
    Rdna4Gfx1200 = 120000,
    Rdna4Gfx1201 = 120001,
}

impl Arch {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            120000 => Some(Self::Rdna4Gfx1200),
            120001 => Some(Self::Rdna4Gfx1201),
            _ => None,
        }
    }

    pub fn is_rdna4(self) -> bool {
        matches!(self, Self::Rdna4Gfx1200 | Self::Rdna4Gfx1201)
    }
}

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
}

#[derive(Debug, Clone)]
pub enum IsaError {
    UnsupportedArch(u32),
    InvalidBytecode(&'static str),
    InvalidInstruction(&'static str),
}

impl fmt::Display for IsaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedArch(a) => write!(f, "unsupported architecture: {a}"),
            Self::InvalidBytecode(msg) => write!(f, "invalid bytecode: {msg}"),
            Self::InvalidInstruction(msg) => write!(f, "invalid instruction: {msg}"),
        }
    }
}

impl std::error::Error for IsaError {}

/// Flat bytecode instruction representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    Rdna4SNop(u16),
    Rdna4SEndpgm,
    Rdna4SWaitKmcnt(u16),
    Rdna4SWaitStorecnt(u16),
    Rdna4SLoadB64 {
        sdst: u8,
        sbase: u8,
        offset: i32,
        scope: Scope,
    },
    Rdna4VMovB32Imm {
        vdst: u8,
        imm: u32,
    },
    Rdna4GlobalStoreB32 {
        vaddr: u8,
        vsrc: u8,
        saddr: u8,
        offset: i32,
        scope: Scope,
    },
}

const BYTECODE_MAGIC: [u8; 4] = *b"SPMB";
const BYTECODE_VERSION: u16 = 1;

const TAG_RDNA4_S_NOP: u8 = 0x01;
const TAG_RDNA4_S_ENDPGM: u8 = 0x02;
const TAG_RDNA4_S_WAIT_KMCNT: u8 = 0x03;
const TAG_RDNA4_S_WAIT_STORECNT: u8 = 0x04;
const TAG_RDNA4_S_LOAD_B64: u8 = 0x05;
const TAG_RDNA4_V_MOV_B32_IMM: u8 = 0x06;
const TAG_RDNA4_GLOBAL_STORE_B32: u8 = 0x07;

/// Programmatic kernel builder emitting a flat instruction stream into bytecode.
#[derive(Debug, Clone)]
pub struct Builder {
    arch: Arch,
    ops: Vec<Op>,
}

impl Builder {
    pub fn new(arch: Arch) -> Self {
        Self {
            arch,
            ops: Vec::new(),
        }
    }

    pub fn arch(&self) -> Arch {
        self.arch
    }

    fn require_rdna4(&self) -> Result<(), IsaError> {
        if !self.arch.is_rdna4() {
            return Err(IsaError::InvalidInstruction(
                "instruction requires an RDNA4 target",
            ));
        }
        Ok(())
    }

    pub fn emit_rdna4_s_nop(&mut self, simm16: u16) -> Result<(), IsaError> {
        self.require_rdna4()?;
        self.ops.push(Op::Rdna4SNop(simm16));
        Ok(())
    }

    pub fn emit_rdna4_s_endpgm(&mut self) -> Result<(), IsaError> {
        self.require_rdna4()?;
        self.ops.push(Op::Rdna4SEndpgm);
        Ok(())
    }

    pub fn emit_rdna4_s_wait_kmcnt(&mut self, cnt: u16) -> Result<(), IsaError> {
        self.require_rdna4()?;
        self.ops.push(Op::Rdna4SWaitKmcnt(cnt));
        Ok(())
    }

    pub fn emit_rdna4_s_wait_storecnt(&mut self, cnt: u16) -> Result<(), IsaError> {
        self.require_rdna4()?;
        self.ops.push(Op::Rdna4SWaitStorecnt(cnt));
        Ok(())
    }

    /// `s_load_b64 s[sdst:sdst+1], s[sbase:sbase+1], offset` (both SGPR pairs must be even).
    pub fn emit_rdna4_s_load_b64(
        &mut self,
        sdst: u8,
        sbase: u8,
        offset: i32,
        scope: Scope,
    ) -> Result<(), IsaError> {
        self.require_rdna4()?;
        if sdst > 104 || (sdst & 1) != 0 {
            return Err(IsaError::InvalidInstruction("sdst must be an even SGPR <= 104"));
        }
        if sbase > 104 || (sbase & 1) != 0 {
            return Err(IsaError::InvalidInstruction("sbase must be an even SGPR <= 104"));
        }
        if !(-(1 << 23)..(1 << 23)).contains(&offset) {
            return Err(IsaError::InvalidInstruction("offset out of 24-bit signed range"));
        }
        self.ops.push(Op::Rdna4SLoadB64 {
            sdst,
            sbase,
            offset,
            scope,
        });
        Ok(())
    }

    /// `v_mov_b32_e32 vdst, imm` (uses inline constant if representable, else 32-bit literal).
    pub fn emit_rdna4_v_mov_b32_imm(&mut self, vdst: u8, imm: u32) -> Result<(), IsaError> {
        self.require_rdna4()?;
        self.ops.push(Op::Rdna4VMovB32Imm { vdst, imm });
        Ok(())
    }

    /// `global_store_b32 vaddr, vsrc, s[saddr:saddr+1] offset:offset` (`saddr = 0x7C` for `off`).
    pub fn emit_rdna4_global_store_b32(
        &mut self,
        vaddr: u8,
        vsrc: u8,
        saddr: u8,
        offset: i32,
        scope: Scope,
    ) -> Result<(), IsaError> {
        self.require_rdna4()?;
        if saddr != rdna4::SGPR_NULL && (saddr > 104 || (saddr & 1) != 0) {
            return Err(IsaError::InvalidInstruction(
                "saddr must be an even SGPR <= 104 or SGPR_NULL (0x7C)",
            ));
        }
        if !(-(1 << 23)..(1 << 23)).contains(&offset) {
            return Err(IsaError::InvalidInstruction("offset out of 24-bit signed range"));
        }
        self.ops.push(Op::Rdna4GlobalStoreB32 {
            vaddr,
            vsrc,
            saddr,
            offset,
            scope,
        });
        Ok(())
    }

    /// Serialize the instruction stream into flat `spasm` bytecode.
    pub fn finalize(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(16 + self.ops.len() * 8);
        out.extend_from_slice(&BYTECODE_MAGIC);
        out.extend_from_slice(&BYTECODE_VERSION.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(self.arch as u32).to_le_bytes());
        out.extend_from_slice(&(self.ops.len() as u32).to_le_bytes());

        for &op in &self.ops {
            match op {
                Op::Rdna4SNop(imm) => {
                    out.push(TAG_RDNA4_S_NOP);
                    out.extend_from_slice(&imm.to_le_bytes());
                }
                Op::Rdna4SEndpgm => {
                    out.push(TAG_RDNA4_S_ENDPGM);
                }
                Op::Rdna4SWaitKmcnt(cnt) => {
                    out.push(TAG_RDNA4_S_WAIT_KMCNT);
                    out.extend_from_slice(&cnt.to_le_bytes());
                }
                Op::Rdna4SWaitStorecnt(cnt) => {
                    out.push(TAG_RDNA4_S_WAIT_STORECNT);
                    out.extend_from_slice(&cnt.to_le_bytes());
                }
                Op::Rdna4SLoadB64 {
                    sdst,
                    sbase,
                    offset,
                    scope,
                } => {
                    out.push(TAG_RDNA4_S_LOAD_B64);
                    out.push(sdst);
                    out.push(sbase);
                    out.push(scope as u8);
                    out.extend_from_slice(&offset.to_le_bytes());
                }
                Op::Rdna4VMovB32Imm { vdst, imm } => {
                    out.push(TAG_RDNA4_V_MOV_B32_IMM);
                    out.push(vdst);
                    out.extend_from_slice(&imm.to_le_bytes());
                }
                Op::Rdna4GlobalStoreB32 {
                    vaddr,
                    vsrc,
                    saddr,
                    offset,
                    scope,
                } => {
                    out.push(TAG_RDNA4_GLOBAL_STORE_B32);
                    out.push(vaddr);
                    out.push(vsrc);
                    out.push(saddr);
                    out.push(scope as u8);
                    out.extend_from_slice(&offset.to_le_bytes());
                }
            }
        }
        out
    }
}

/// Decoded bytecode header + instruction stream.
#[derive(Debug, Clone)]
pub struct DecodedBytecode {
    pub arch: Arch,
    pub ops: Vec<Op>,
}

fn read_u8(bytes: &[u8], pos: &mut usize) -> Result<u8, IsaError> {
    if *pos + 1 > bytes.len() {
        return Err(IsaError::InvalidBytecode("truncated operand"));
    }
    let v = bytes[*pos];
    *pos += 1;
    Ok(v)
}

fn read_u16(bytes: &[u8], pos: &mut usize) -> Result<u16, IsaError> {
    if *pos + 2 > bytes.len() {
        return Err(IsaError::InvalidBytecode("truncated u16 operand"));
    }
    let v = u16::from_le_bytes([bytes[*pos], bytes[*pos + 1]]);
    *pos += 2;
    Ok(v)
}

fn read_u32(bytes: &[u8], pos: &mut usize) -> Result<u32, IsaError> {
    if *pos + 4 > bytes.len() {
        return Err(IsaError::InvalidBytecode("truncated u32 operand"));
    }
    let v = u32::from_le_bytes([
        bytes[*pos],
        bytes[*pos + 1],
        bytes[*pos + 2],
        bytes[*pos + 3],
    ]);
    *pos += 4;
    Ok(v)
}

pub fn decode_bytecode(bytes: &[u8]) -> Result<DecodedBytecode, IsaError> {
    if bytes.len() < 16 {
        return Err(IsaError::InvalidBytecode("header too short"));
    }
    if bytes[0..4] != BYTECODE_MAGIC {
        return Err(IsaError::InvalidBytecode("bad magic"));
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != BYTECODE_VERSION {
        return Err(IsaError::InvalidBytecode("unsupported bytecode version"));
    }
    let arch_raw = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    let arch = Arch::from_u32(arch_raw).ok_or(IsaError::UnsupportedArch(arch_raw))?;
    let op_count = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;

    let mut pos = 16;
    let mut ops = Vec::with_capacity(op_count);
    for _ in 0..op_count {
        let tag = read_u8(bytes, &mut pos)?;
        match tag {
            TAG_RDNA4_S_NOP => {
                ops.push(Op::Rdna4SNop(read_u16(bytes, &mut pos)?));
            }
            TAG_RDNA4_S_ENDPGM => {
                ops.push(Op::Rdna4SEndpgm);
            }
            TAG_RDNA4_S_WAIT_KMCNT => {
                ops.push(Op::Rdna4SWaitKmcnt(read_u16(bytes, &mut pos)?));
            }
            TAG_RDNA4_S_WAIT_STORECNT => {
                ops.push(Op::Rdna4SWaitStorecnt(read_u16(bytes, &mut pos)?));
            }
            TAG_RDNA4_S_LOAD_B64 => {
                let sdst = read_u8(bytes, &mut pos)?;
                let sbase = read_u8(bytes, &mut pos)?;
                let scope_raw = read_u8(bytes, &mut pos)?;
                let scope = Scope::from_u8(scope_raw)
                    .ok_or(IsaError::InvalidBytecode("invalid scope value"))?;
                let offset = read_u32(bytes, &mut pos)? as i32;
                ops.push(Op::Rdna4SLoadB64 {
                    sdst,
                    sbase,
                    offset,
                    scope,
                });
            }
            TAG_RDNA4_V_MOV_B32_IMM => {
                let vdst = read_u8(bytes, &mut pos)?;
                let imm = read_u32(bytes, &mut pos)?;
                ops.push(Op::Rdna4VMovB32Imm { vdst, imm });
            }
            TAG_RDNA4_GLOBAL_STORE_B32 => {
                let vaddr = read_u8(bytes, &mut pos)?;
                let vsrc = read_u8(bytes, &mut pos)?;
                let saddr = read_u8(bytes, &mut pos)?;
                let scope_raw = read_u8(bytes, &mut pos)?;
                let scope = Scope::from_u8(scope_raw)
                    .ok_or(IsaError::InvalidBytecode("invalid scope value"))?;
                let offset = read_u32(bytes, &mut pos)? as i32;
                ops.push(Op::Rdna4GlobalStoreB32 {
                    vaddr,
                    vsrc,
                    saddr,
                    offset,
                    scope,
                });
            }
            _ => return Err(IsaError::InvalidBytecode("unknown instruction tag")),
        }
    }

    if pos != bytes.len() {
        return Err(IsaError::InvalidBytecode("trailing bytes in bytecode"));
    }

    Ok(DecodedBytecode { arch, ops })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn golden_gfx12_encodings() {
        // Verified bit-for-bit against LLVM AMDGPU GFX12 MC test vectors:
        // s_nop 0x1234 -> [0x34, 0x12, 0x80, 0xbf]
        assert_eq!(rdna4::encode_s_nop(0x1234).to_le_bytes(), [0x34, 0x12, 0x80, 0xbf]);
        // s_code_end -> [0x00, 0x00, 0x9f, 0xbf]
        assert_eq!(rdna4::encode_s_code_end().to_le_bytes(), [0x00, 0x00, 0x9f, 0xbf]);
        // s_endpgm -> [0x00, 0x00, 0xb0, 0xbf]
        assert_eq!(rdna4::encode_s_endpgm().to_le_bytes(), [0x00, 0x00, 0xb0, 0xbf]);
        // s_wait_kmcnt 0x1234 -> [0x34, 0x12, 0xc7, 0xbf]
        assert_eq!(rdna4::encode_s_wait_kmcnt(0x1234).to_le_bytes(), [0x34, 0x12, 0xc7, 0xbf]);
        // s_wait_storecnt 0x1234 -> [0x34, 0x12, 0xc1, 0xbf]
        assert_eq!(rdna4::encode_s_wait_storecnt(0x1234).to_le_bytes(), [0x34, 0x12, 0xc1, 0xbf]);

        // s_load_b64 s[10:11], s[2:3], 0x0 -> [0x81,0x22,0x00,0xf4,0x00,0x00,0x00,0xf8]
        let sload = rdna4::encode_s_load_b64(10, 2, 0, Scope::Cu);
        let sload_bytes: Vec<u8> = sload.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(sload_bytes, [0x81, 0x22, 0x00, 0xf4, 0x00, 0x00, 0x00, 0xf8]);

        // v_mov_b32_e32 v255, 0xaf123456 -> [0xff,0x02,0xfe,0x7f,0x56,0x34,0x12,0xaf]
        let mut vmov = Vec::new();
        rdna4::encode_v_mov_b32_imm(255, 0xaf12_3456, &mut vmov);
        let vmov_bytes: Vec<u8> = vmov.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(vmov_bytes, [0xff, 0x02, 0xfe, 0x7f, 0x56, 0x34, 0x12, 0xaf]);

        // global_store_b32 v3, v1, s[2:3] offset:16 ->
        // [0x02,0x80,0x06,0xee,0x00,0x00,0x80,0x00,0x03,0x10,0x00,0x00]
        let gstore1 = rdna4::encode_global_store_b32(3, 1, 2, 16, Scope::Cu);
        let gstore1_bytes: Vec<u8> = gstore1.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(
            gstore1_bytes,
            [0x02, 0x80, 0x06, 0xee, 0x00, 0x00, 0x80, 0x00, 0x03, 0x10, 0x00, 0x00]
        );

        // global_store_b32 v0, v2, s[0:1] offset:-64 ->
        // [0x00,0x80,0x06,0xee,0x00,0x00,0x00,0x01,0x00,0xc0,0xff,0xff]
        let gstore2 = rdna4::encode_global_store_b32(0, 2, 0, -64, Scope::Cu);
        let gstore2_bytes: Vec<u8> = gstore2.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(
            gstore2_bytes,
            [0x00, 0x80, 0x06, 0xee, 0x00, 0x00, 0x00, 0x01, 0x00, 0xc0, 0xff, 0xff]
        );
    }

    #[test]
    fn roundtrip_memory_write_kernel() {
        let mut b = Builder::new(Arch::Rdna4Gfx1201);
        b.emit_rdna4_s_load_b64(2, 0, 0, Scope::Cu).unwrap();
        b.emit_rdna4_s_wait_kmcnt(0).unwrap();
        b.emit_rdna4_v_mov_b32_imm(2, 0).unwrap();
        b.emit_rdna4_v_mov_b32_imm(1, 0xCAFE_BABE).unwrap();
        b.emit_rdna4_global_store_b32(2, 1, 2, 0, Scope::Sys)
            .unwrap();
        b.emit_rdna4_s_wait_storecnt(0).unwrap();
        b.emit_rdna4_s_endpgm().unwrap();

        let bc = b.finalize();
        let decoded = decode_bytecode(&bc).unwrap();
        assert_eq!(decoded.ops.len(), 7);

        let image = rdna4::lower_to_code_object(&bc).unwrap();
        assert_eq!(image.len() % 4, 0);
        assert!(image.len() > rdna4::CODE_ENTRY_OFFSET + 32);
    }
}
