#!/usr/bin/env python3
"""Generate crates/spasm-isa/src/gcn5/isa_gen.rs from AMD's official GFX9 XML (amdgpu_isa_cdna1.xml),
filtering out CDNA1-only MFMA/AccVGPR/dot/f32-atomic/gfx906+ additions for pure Vega/GFX9 (gfx90c).

Zero build/runtime dependency: run this script only when regenerating the checked-in Rust table.
"""
import os
import sys
import xml.etree.ElementTree as ET

XML_DEFAULT = "/home/noname/.gemini/antigravity-cli/brain/8a2c090e-c752-4a1b-8096-4a7c1a233079/scratch/amdgpu_isa_cdna1.xml"
OUT_DEFAULT = "/home/noname/git/spasm/crates/spasm-isa/src/gcn5/isa_gen.rs"

BASE_ENC_MAP = {
    "ENC_SOPP":         "Sopp",
    "ENC_SOP1":         "Sop1",
    "ENC_SOP2":         "Sop2",
    "ENC_SOPC":         "Sopc",
    "ENC_SOPK":         "Sopk",
    "ENC_SMEM":         "Smem",
    "ENC_VOP1":         "Vop1",
    "ENC_VOP2":         "Vop2",
    "ENC_VOPC":         "Vopc",
    "ENC_VOP3":         "Vop3",
    "VOP3_SDST_ENC":    "Vop3Sdst",
    "ENC_VOP3P":        "Vop3p",
    "ENC_VINTRP":       "Vinterp",
    "ENC_DS":           "Ds",
    "ENC_FLAT":         "Flat",
    "ENC_FLAT_GLBL":    "FlatGlobal",
    "ENC_FLAT_SCRATCH": "FlatScratch",
    "ENC_MUBUF":        "Mubuf",
    "ENC_MTBUF":        "Mtbuf",
    "ENC_MIMG":         "Mimg",
    "ENC_EXP":          "Exp",
}

LIT_BASE_MAP = {
    "SOP1_INST_LITERAL": "Sop1",
    "SOP2_INST_LITERAL": "Sop2",
    "SOPC_INST_LITERAL": "Sopc",
    "SOPK_INST_LITERAL": "Sopk",
    "VOP1_INST_LITERAL": "Vop1",
    "VOP2_INST_LITERAL": "Vop2",
    "VOPC_INST_LITERAL": "Vopc",
}

# Instructions introduced in Vega20 (gfx906) / CDNA1 (gfx908) not present on Vega10/Renoir (gfx900/gfx90c).
CDNA1_ONLY_EXACT = {
    "buffer_atomic_add_f32",
    "ds_add_f32",
    "global_atomic_add_f32",
    "flat_atomic_add_f32",
    "v_fmac_f32",
    "v_pk_fmac_f16",
    "v_xnor_b32",
    "v_accvgpr_read",
    "v_accvgpr_write",
    "v_accvgpr_read_b32",
    "v_accvgpr_write_b32",
}


def is_cdna1_only(nm: str) -> bool:
    if nm in CDNA1_ONLY_EXACT:
        return True
    if nm.startswith(("v_mfma_", "v_dot2", "v_dot4", "v_dot8", "v_accvgpr_")):
        return True
    return False


def map_role(fmt: str, field_name: str, opr_type: str) -> str:
    if field_name is None:
        if opr_type == "OPR_VCC":
            return "Vcc"
        if opr_type == "OPR_EXEC":
            return "Exec"
        return "None"
    if fmt == "Ds":
        return {
            "VDST": "Vdst",
            "ADDR": "DsAddr",
            "DATA0": "DsData0",
            "DATA1": "DsData1",
        }[field_name]
    if fmt == "Exp":
        return {
            "TGT": "Tgt",
            "VSRC0": "Vsrc0",
            "VSRC1": "Vsrc1Exp",
            "VSRC2": "Vsrc2Exp",
            "VSRC3": "Vsrc3Exp",
        }[field_name]
    if fmt in ("Flat", "FlatGlobal", "FlatScratch"):
        return {
            "VDST": "Vdst",
            "ADDR": "Vaddr",
            "DATA": "Vdata",
            "SADDR": "Saddr",
        }[field_name]
    if fmt == "Vinterp":
        return {
            "VDST": "Vdst",
            "VSRC": "Src0",
            "ATTR": "Attr",
            "ATTRCHAN": "Attr",
        }[field_name]
    return {
        "SDST": "Sdst",
        "SSRC0": "Ssrc0",
        "SSRC1": "Ssrc1",
        "SIMM16": "Simm16",
        "SBASE": "Sbase",
        "SDATA": "Sdata",
        "SOFFSET": "Soffset",
        "OFFSET": "Soffset",
        "VDST": "Vdst",
        "SRC0": "Src0",
        "SRC1": "Src1",
        "SRC2": "Src2",
        "VSRC1": "Vsrc1",
        "LITERAL": "Lit",
        "ATTR": "Attr",
        "VADDR": "Vaddr",
        "VDATA": "Vdata",
        "SRSRC": "Srsrc",
        "SSAMP": "Ssamp",
    }[field_name]


def map_kind(opr_type: str) -> str:
    if opr_type in ("OPR_SDST", "OPR_SDST_NULL", "OPR_SREG", "OPR_SREG_NOVCC"):
        return "Sgpr"
    if opr_type in ("OPR_SSRC", "OPR_SSRC_LANESEL", "OPR_SMEM_OFFSET", "OPR_SREG_M0_INL", "OPR_SSRC_NOLIT"):
        return "Ssrc"
    if opr_type in ("OPR_VGPR", "OPR_SRC_VGPR", "OPR_VGPR_OR_LDS"):
        return "Vgpr"
    if opr_type in ("OPR_SRC", "OPR_SRC_VGPR_OR_INLINE", "OPR_SRC_NOLIT"):
        return "Vsrc"
    if opr_type == "OPR_LABEL":
        return "Label"
    if opr_type == "OPR_VCC":
        return "Vcc"
    if opr_type == "OPR_EXEC":
        return "Exec"
    if opr_type == "OPR_ATTR":
        return "Attr"
    if opr_type == "OPR_TGT":
        return "ExpTgt"
    return "Imm"


def main():
    xml_path = sys.argv[1] if len(sys.argv) > 1 else XML_DEFAULT
    out_path = sys.argv[2] if len(sys.argv) > 2 else OUT_DEFAULT

    tree = ET.parse(xml_path)
    isa = tree.getroot().find("ISA")
    insts = isa.find("Instructions")

    records = []
    seen_fmt_op = set()

    for inst in insts:
        nm = inst.findtext("InstructionName").lower()
        if is_cdna1_only(nm):
            continue
        is_branch_inst = (inst.findtext("IsBranch") or "").lower() == "true"

        all_ies = inst.findall("InstructionEncodings/InstructionEncoding")
        enc_names = [ie.findtext("EncodingName") for ie in all_ies]

        # Collect base encodings; skip _INST_LITERAL, _DPP, _SDWA, and VOP3P_MFMA.
        base_ies = [
            ie
            for ie in all_ies
            if "_INST_LITERAL" not in ie.findtext("EncodingName")
            and "_DPP" not in ie.findtext("EncodingName")
            and "_SDWA" not in ie.findtext("EncodingName")
            and ie.findtext("EncodingName") != "VOP3P_MFMA"
        ]
        mandatory_lit = False
        if not base_ies:
            mandatory_lit = True
            seen_en = set()
            for ie in all_ies:
                en = ie.findtext("EncodingName")
                if en in LIT_BASE_MAP and en not in seen_en:
                    seen_en.add(en)
                    base_ies.append(ie)

        for ie in base_ies:
            en = ie.findtext("EncodingName")
            opcode = int(ie.findtext("Opcode"))
            raw_ops = [
                o
                for o in ie.findall("Operands/Operand")
                if o.attrib.get("IsImplicit") != "true"
            ]

            if en in BASE_ENC_MAP:
                fmt = BASE_ENC_MAP[en]
            elif en in LIT_BASE_MAP:
                fmt = LIT_BASE_MAP[en]
            else:
                raise RuntimeError(f"Unhandled encoding {en} for {nm}")

            if (fmt, opcode) in seen_fmt_op:
                continue
            seen_fmt_op.add((fmt, opcode))

            ops = []
            is_label = False
            has_wave_mask_dst = False
            for o in raw_ops:
                fn = o.findtext("FieldName")
                ot = o.findtext("OperandType")
                df = o.findtext("DataFormatName") or ""
                sz = int(o.findtext("OperandSize") or "32")
                is_out = o.attrib.get("Output") == "true"
                # Skip duplicate ATTRCHAN in VINTRP (folded into ATTR operand)
                if fmt == "Vinterp" and fn == "ATTRCHAN":
                    continue
                role = map_role(fmt, fn, ot)
                kind = map_kind(ot)
                if kind == "Label":
                    is_label = True
                if is_out and df == "FMT_NUM_M64":
                    has_wave_mask_dst = True
                ops.append((role, kind, sz, is_out))

            if len(ops) > 5:
                raise RuntimeError(f"{nm} ({fmt}) has {len(ops)} > 5 ops: {ops}")

            dpp_prefix = {
                "Vop1": "VOP1_VOP_DPP",
                "Vop2": "VOP2_VOP_DPP",
            }.get(fmt)
            enc_has_dpp = bool(dpp_prefix and any(e.startswith(dpp_prefix) for e in enc_names))

            lit_prefix = {
                "Sop1": "SOP1_INST_LITERAL",
                "Sop2": "SOP2_INST_LITERAL",
                "Sopc": "SOPC_INST_LITERAL",
                "Sopk": "SOPK_INST_LITERAL",
                "Vop1": "VOP1_INST_LITERAL",
                "Vop2": "VOP2_INST_LITERAL",
                "Vopc": "VOPC_INST_LITERAL",
            }.get(fmt)
            enc_has_lit = bool(lit_prefix and lit_prefix in enc_names)

            flags = []
            if is_branch_inst or is_label:
                flags.append("FLAG_BRANCH")
            if enc_has_lit:
                flags.append("FLAG_HAS_LITERAL")
            if enc_has_dpp:
                flags.append("FLAG_HAS_DPP")
            if mandatory_lit:
                flags.append("FLAG_MANDATORY_LIT")
            if "store" in nm or nm == "exp" or (
                fmt in ("Flat", "FlatGlobal", "FlatScratch", "Mubuf", "Mtbuf", "Mimg")
                and all(not o[3] for o in ops)
            ):
                flags.append("FLAG_IS_STORE")
            if "atomic" in nm:
                flags.append("FLAG_IS_ATOMIC")
            if has_wave_mask_dst:
                flags.append("FLAG_WAVE_MASK_DST")
            if nm.startswith("v_pk_") and fmt == "Vop3p":
                flags.append("FLAG_VOP3P_HI_DEFAULT")

            records.append({
                "mnemonic": nm,
                "fmt": fmt,
                "opcode": opcode,
                "flags": flags,
                "ops": ops,
            })

    fmt_order = [
        "Sopp", "Sop1", "Sop2", "Sopc", "Sopk", "Smem",
        "Vop1", "Vop2", "Vopc", "Vop3", "Vop3Sdst", "Vop3p",
        "Vinterp", "Ds",
        "Flat", "FlatGlobal", "FlatScratch", "Mubuf", "Mtbuf", "Mimg", "Exp",
    ]
    fmt_idx = {f: i for i, f in enumerate(fmt_order)}
    records.sort(key=lambda r: (r["mnemonic"], fmt_idx[r["fmt"]], r["opcode"]))

    fmt_op_index = sorted(
        [(fmt_idx[r["fmt"]], r["opcode"], idx) for idx, r in enumerate(records)],
        key=lambda t: (t[0], t[1]),
    )

    lines = []
    w = lines.append
    w("// @generated by tools/gen_gcn5_isa.py from AMD official GFX9 XML (amdgpu_isa_cdna1.xml, Vega/gfx90c subset).")
    w("// Do not edit by hand.")
    w("#![allow(dead_code)]")
    w("")
    w("#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]")
    w("#[repr(u8)]")
    w("pub enum EncFmt {")
    for i, f in enumerate(fmt_order):
        w(f"    {f} = {i},")
    w("}")
    w("")
    w("#[derive(Debug, Clone, Copy, PartialEq, Eq)]")
    w("#[repr(u8)]")
    w("pub enum OpRole {")
    for role in [
        "None",
        "Sdst", "Ssrc0", "Ssrc1", "Simm16", "Sbase", "Sdata", "Soffset",
        "Vdst", "Src0", "Src1", "Src2", "Vsrc1", "Lit",
        "Vcc", "Exec", "Attr", "Tgt",
        "DsAddr", "DsData0", "DsData1",
        "Vaddr", "Saddr", "Vdata", "Srsrc", "Ssamp",
        "Vsrc0", "Vsrc1Exp", "Vsrc2Exp", "Vsrc3Exp",
    ]:
        w(f"    {role},")
    w("}")
    w("")
    w("#[derive(Debug, Clone, Copy, PartialEq, Eq)]")
    w("#[repr(u8)]")
    w("pub enum OpKind {")
    for k in ["None", "Sgpr", "Ssrc", "Vgpr", "Vsrc", "Imm", "Label", "Vcc", "Exec", "Attr", "ExpTgt"]:
        w(f"    {k},")
    w("}")
    w("")
    w("#[derive(Debug, Clone, Copy, PartialEq, Eq)]")
    w("pub struct OpSpec {")
    w("    pub role: OpRole,")
    w("    pub kind: OpKind,")
    w("    pub bits: u16,")
    w("    pub is_out: bool,")
    w("}")
    w("")
    w("pub const OP_NONE: OpSpec = OpSpec { role: OpRole::None, kind: OpKind::None, bits: 0, is_out: false };")
    w("")
    w("pub const FLAG_BRANCH: u16           = 1 << 0;")
    w("pub const FLAG_TRUE16: u16           = 1 << 1;")
    w("pub const FLAG_HAS_LITERAL: u16      = 1 << 2;")
    w("pub const FLAG_HAS_DPP: u16          = 1 << 3;")
    w("pub const FLAG_MANDATORY_LIT: u16    = 1 << 4;")
    w("pub const FLAG_IS_STORE: u16         = 1 << 5;")
    w("pub const FLAG_IS_ATOMIC: u16        = 1 << 6;")
    w("pub const FLAG_IS_WMMA: u16          = 1 << 7;")
    w("pub const FLAG_WAVE_MASK_DST: u16    = 1 << 8;")
    w("pub const FLAG_VOP3P_HI_DEFAULT: u16 = 1 << 9;")
    w("")
    w("#[derive(Debug, Clone, Copy, PartialEq, Eq)]")
    w("pub struct FullInstDesc {")
    w("    pub mnemonic: &'static str,")
    w("    pub fmt: EncFmt,")
    w("    pub opcode: u16,")
    w("    pub flags: u16,")
    w("    pub n_ops: u8,")
    w("    pub ops: [OpSpec; 5],")
    w("}")
    w("")
    w("const fn op(role: OpRole, kind: OpKind, bits: u16, is_out: bool) -> OpSpec {")
    w("    OpSpec { role, kind, bits, is_out }")
    w("}")
    w("")
    w("pub const FULL_ISA_TABLE: &[FullInstDesc] = &[")
    for r in records:
        fl = " | ".join(r["flags"]) if r["flags"] else "0"
        op_strs = []
        for role, kind, sz, is_out in r["ops"]:
            op_strs.append(f"op(OpRole::{role}, OpKind::{kind}, {sz}, {'true' if is_out else 'false'})")
        while len(op_strs) < 5:
            op_strs.append("OP_NONE")
        w(f"    FullInstDesc {{ mnemonic: \"{r['mnemonic']}\", fmt: EncFmt::{r['fmt']}, opcode: {r['opcode']}, flags: {fl}, n_ops: {len(r['ops'])}, ops: [{', '.join(op_strs)}] }},")
    w("];")
    w("")
    w("/// Sorted `(fmt as u8, opcode, table_index)` for O(log N) decoder lookup.")
    w("pub const FMT_OP_INDEX: &[(u8, u16, u16)] = &[")
    for fi, opc, idx in fmt_op_index:
        w(f"    ({fi}, {opc}, {idx}),")
    w("];")
    w("")
    w("/// Look up an instruction descriptor by `(EncFmt, opcode)` in O(log N).")
    w("pub fn lookup_full_by_fmt_op(fmt: EncFmt, opcode: u16) -> Option<&'static FullInstDesc> {")
    w("    let key = (fmt as u8, opcode);")
    w("    let pos = FMT_OP_INDEX.binary_search_by_key(&key, |&(f, o, _)| (f, o)).ok()?;")
    w("    Some(&FULL_ISA_TABLE[FMT_OP_INDEX[pos].2 as usize])")
    w("}")
    w("")
    w("/// Return the contiguous slice of all `FullInstDesc` encodings sharing `mnemonic` (sorted by `EncFmt`).")
    w("pub fn lookup_full_by_mnemonic(mnemonic: &str) -> &'static [FullInstDesc] {")
    w("    let start = FULL_ISA_TABLE.partition_point(|d| d.mnemonic < mnemonic);")
    w("    if start >= FULL_ISA_TABLE.len() || FULL_ISA_TABLE[start].mnemonic != mnemonic {")
    w("        return &[];")
    w("    }")
    w("    let mut end = start + 1;")
    w("    while end < FULL_ISA_TABLE.len() && FULL_ISA_TABLE[end].mnemonic == mnemonic {")
    w("        end += 1;")
    w("    }")
    w("    &FULL_ISA_TABLE[start..end]")
    w("}")
    w("")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.write("\n".join(lines))
    print(f"Generated {out_path}: {len(records)} encoding rows covering {len(set(r['mnemonic'] for r in records))} distinct GCN 5 (GFX9) instructions.")


if __name__ == "__main__":
    main()
