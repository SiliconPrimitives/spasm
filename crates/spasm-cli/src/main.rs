//! `spasm` command-line assembler, disassembler, and kernel packer (zero external dependencies).

use spasm_isa::{
    assemble_with_options, build_effective_defines, disassemble_bytecode, lower_detailed,
    parse_defines, preprocess_with_options, rdna35, rdna4, Arch, Pack, PackCodec,
};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;

fn usage() -> ! {
    eprintln!(
        "spasm — Silicon Primitives Assembler\n\
         \n\
         Usage:\n\
           spasm asm <input.spasm|input.spcl> -o <output.spmb> [-I <dir>...] [-D KEY=VAL...] [--arch <target>]\n\
           spasm asm -E <input.spasm> [-o <output.spasm>] [-I <dir>...] [-D KEY=VAL...] [--arch <target>]\n\
           spasm emit <input.spcl> --arch <target> [-o <output.spasm>] [-D KEY=VAL...]\n\
           spasm disasm <input.spmb>\n\
           spasm check <input.spasm|input.spcl> [-I <dir>...] [-D KEY=VAL...] [--arch <target>]\n\
           spasm preprocess <input.spasm> [-o <output.spasm>] [-I <dir>...] [-D KEY=VAL...] [--arch <target>]\n\
           spasm pack <kernels_dir> -o <output.sppk> [--raw] [--no-strip]\n"
    );
    process::exit(2);
}

fn make_fs_resolver(
    input: &str,
    include_dirs: &[PathBuf],
    arch: Option<Arch>,
) -> impl FnMut(&str) -> Result<String, String> {
    let base_dir = Path::new(input)
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let dirs: Vec<PathBuf> = std::iter::once(base_dir)
        .chain(include_dirs.iter().cloned())
        .collect();
    let chain: &'static [&'static str] = arch.map_or(&[], Arch::target_chain);
    move |rel: &str| {
        // 1) Try target overlay chain across include dirs (e.g. `arch/ops.inc` -> `amd/rdna/rdna35/arch/ops.inc`)
        if !chain.is_empty() {
            for dir in &dirs {
                for prefix in chain {
                    let candidate = dir.join(prefix).join(rel);
                    if candidate.is_file() {
                        return fs::read_to_string(&candidate)
                            .map_err(|e| format!("failed to read '{}': {e}", candidate.display()));
                    }
                }
            }
        }
        // 2) Literal path lookup in base_dir and include dirs
        for dir in &dirs {
            let candidate = dir.join(rel);
            if candidate.is_file() {
                return fs::read_to_string(&candidate)
                    .map_err(|e| format!("failed to read '{}': {e}", candidate.display()));
            }
        }
        Err(format!(
            "file '{rel}' not found in search paths: {}",
            dirs.iter()
                .map(|d| d.display().to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ))
    }
}

fn parse_arch(s: &str) -> Arch {
    Arch::from_name(s).unwrap_or_else(|| {
        eprintln!(
            "error: unsupported arch '{s}' (expected gfx1150..gfx1153, gfx1200..gfx1201, x86_64, x86_64_avx2, or x86_64_avx512)"
        );
        process::exit(1);
    })
}

fn combine_defines(arch: Option<Arch>, raw_defs: &[String]) -> Vec<(String, String)> {
    let mut defs = build_effective_defines(arch, None).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        process::exit(1);
    });
    for d in raw_defs {
        let parsed = parse_defines(d).unwrap_or_else(|e| {
            eprintln!("error: {e}");
            process::exit(1);
        });
        defs.extend(parsed);
    }
    defs
}

fn run_preprocess(
    input: &str,
    inc_dirs: &[PathBuf],
    arch: Option<Arch>,
    raw_defs: &[String],
    output: Option<&str>,
) {
    let src = fs::read_to_string(input).unwrap_or_else(|e| {
        eprintln!("error: failed to read '{input}': {e}");
        process::exit(1);
    });
    let defs = combine_defines(arch, raw_defs);
    let expanded = preprocess_with_options(&src, &defs, make_fs_resolver(input, inc_dirs, arch))
        .unwrap_or_else(|e| {
            eprintln!("{}", e.format_with_root(input));
            process::exit(1);
        });
    if let Some(out_path) = output {
        fs::write(out_path, &expanded).unwrap_or_else(|e| {
            eprintln!("error: failed to write '{out_path}': {e}");
            process::exit(1);
        });
    } else {
        print!("{expanded}");
    }
}

fn parse_raw_defines(raw_defs: &[String]) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for d in raw_defs {
        let parsed = parse_defines(d).unwrap_or_else(|e| {
            eprintln!("error: {e}");
            process::exit(1);
        });
        out.extend(parsed);
    }
    out
}

fn make_spcl_fs_resolver(
    input: &str,
    inc_dirs: &[PathBuf],
) -> impl FnMut(Option<&str>, &str) -> Result<(String, String), String> {
    let root_dir = Path::new(input)
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let dirs: Vec<PathBuf> = inc_dirs.to_vec();
    move |cur_file, inc_path| {
        let mut candidates = Vec::new();
        if let Some(cf) = cur_file {
            if let Some(parent) = Path::new(cf).parent() {
                candidates.push(parent.join(inc_path));
            }
        }
        candidates.push(root_dir.join(inc_path));
        for d in &dirs {
            candidates.push(d.join(inc_path));
        }
        for c in &candidates {
            if c.is_file() {
                let canon = fs::canonicalize(c)
                    .unwrap_or_else(|_| c.clone())
                    .to_string_lossy()
                    .into_owned();
                let text = fs::read_to_string(c).map_err(|e| e.to_string())?;
                return Ok((canon, text));
            }
        }
        Err(format!(
            "not found (searched {})",
            candidates
                .iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ))
    }
}

fn assemble_input(
    input: &str,
    src: &str,
    arch: Option<Arch>,
    inc_dirs: &[PathBuf],
    raw_defs: &[String],
) -> Vec<u8> {
    if input.ends_with(".spcl") {
        let target = arch.unwrap_or_else(|| {
            eprintln!("error: compiling .spcl requires --arch <target>");
            process::exit(1);
        });
        let defs = parse_raw_defines(raw_defs);
        let root_canon = fs::canonicalize(input)
            .ok()
            .map(|p| p.to_string_lossy().into_owned());
        spasm_lang::compile_to_bytecode_with_includes(
            root_canon.as_deref().or(Some(input)),
            src,
            target,
            &defs,
            make_spcl_fs_resolver(input, inc_dirs),
        )
        .unwrap_or_else(|e| {
            eprintln!("{input}:{e}");
            process::exit(1);
        })
    } else {
        let defs = combine_defines(arch, raw_defs);
        assemble_with_options(src, arch, &defs, make_fs_resolver(input, inc_dirs, arch))
            .unwrap_or_else(|e| {
                eprintln!("{}", e.format_with_root(input));
                process::exit(1);
            })
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        usage();
    }

    match args[1].as_str() {
        "asm" => {
            let mut input: Option<String> = None;
            let mut output: Option<String> = None;
            let mut arch: Option<Arch> = None;
            let mut inc_dirs: Vec<PathBuf> = Vec::new();
            let mut raw_defs: Vec<String> = Vec::new();
            let mut preprocess_only = false;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "-E" | "--preprocess" => {
                        preprocess_only = true;
                    }
                    "-o" | "--output" => {
                        i += 1;
                        output = Some(args.get(i).cloned().unwrap_or_else(|| usage()));
                    }
                    "-I" | "--include" => {
                        i += 1;
                        inc_dirs.push(PathBuf::from(args.get(i).cloned().unwrap_or_else(|| usage())));
                    }
                    "-D" | "--define" => {
                        i += 1;
                        raw_defs.push(args.get(i).cloned().unwrap_or_else(|| usage()));
                    }
                    s if s.starts_with("-D") && s.len() > 2 => {
                        raw_defs.push(s[2..].to_owned());
                    }
                    "--arch" => {
                        i += 1;
                        arch = Some(parse_arch(args.get(i).map(String::as_str).unwrap_or("")));
                    }
                    other if !other.starts_with('-') && input.is_none() => {
                        input = Some(other.to_owned());
                    }
                    other => {
                        eprintln!("error: unexpected argument '{other}'");
                        usage();
                    }
                }
                i += 1;
            }
            let input = input.unwrap_or_else(|| usage());
            if preprocess_only {
                run_preprocess(&input, &inc_dirs, arch, &raw_defs, output.as_deref());
                return;
            }
            let out_path = output.unwrap_or_else(|| {
                eprintln!("error: missing -o <output.spmb>");
                usage();
            });
            let src = fs::read_to_string(&input).unwrap_or_else(|e| {
                eprintln!("error: failed to read '{input}': {e}");
                process::exit(1);
            });
            let bc = assemble_input(&input, &src, arch, &inc_dirs, &raw_defs);
            fs::write(&out_path, &bc).unwrap_or_else(|e| {
                eprintln!("error: failed to write '{out_path}': {e}");
                process::exit(1);
            });
            eprintln!("assembled {input} -> {out_path} ({} bytes bytecode)", bc.len());
        }
        "emit" => {
            let input = &args[2];
            let mut output: Option<String> = None;
            let mut arch: Option<Arch> = None;
            let mut inc_dirs: Vec<PathBuf> = Vec::new();
            let mut raw_defs: Vec<String> = Vec::new();
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "-o" | "--output" => {
                        i += 1;
                        output = Some(args.get(i).cloned().unwrap_or_else(|| usage()));
                    }
                    "-I" | "--include" => {
                        i += 1;
                        inc_dirs.push(PathBuf::from(args.get(i).cloned().unwrap_or_else(|| usage())));
                    }
                    "-D" | "--define" => {
                        i += 1;
                        raw_defs.push(args.get(i).cloned().unwrap_or_else(|| usage()));
                    }
                    s if s.starts_with("-D") && s.len() > 2 => {
                        raw_defs.push(s[2..].to_owned());
                    }
                    "--arch" => {
                        i += 1;
                        arch = Some(parse_arch(args.get(i).map(String::as_str).unwrap_or("")));
                    }
                    other => {
                        eprintln!("error: unexpected argument '{other}'");
                        usage();
                    }
                }
                i += 1;
            }
            let target = arch.unwrap_or_else(|| {
                eprintln!("error: `spasm emit` requires --arch <target>");
                process::exit(1);
            });
            let src = fs::read_to_string(input).unwrap_or_else(|e| {
                eprintln!("error: failed to read '{input}': {e}");
                process::exit(1);
            });
            let defs = parse_raw_defines(&raw_defs);
            let root_canon = fs::canonicalize(input)
                .ok()
                .map(|p| p.to_string_lossy().into_owned());
            let emitted = spasm_lang::compile_to_spasm_with_includes(
                root_canon.as_deref().or(Some(input)),
                &src,
                target,
                &defs,
                make_spcl_fs_resolver(input, &inc_dirs),
            )
            .unwrap_or_else(|e| {
                eprintln!("{input}:{e}");
                process::exit(1);
            });
            if let Some(out_path) = output {
                fs::write(&out_path, &emitted).unwrap_or_else(|e| {
                    eprintln!("error: failed to write '{out_path}': {e}");
                    process::exit(1);
                });
            } else {
                print!("{emitted}");
            }
        }
        "preprocess" => {
            let input = &args[2];
            let mut output: Option<String> = None;
            let mut inc_dirs: Vec<PathBuf> = Vec::new();
            let mut raw_defs: Vec<String> = Vec::new();
            let mut arch: Option<Arch> = None;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "-o" | "--output" => {
                        i += 1;
                        output = Some(args.get(i).cloned().unwrap_or_else(|| usage()));
                    }
                    "-I" | "--include" => {
                        i += 1;
                        inc_dirs.push(PathBuf::from(args.get(i).cloned().unwrap_or_else(|| usage())));
                    }
                    "-D" | "--define" => {
                        i += 1;
                        raw_defs.push(args.get(i).cloned().unwrap_or_else(|| usage()));
                    }
                    s if s.starts_with("-D") && s.len() > 2 => {
                        raw_defs.push(s[2..].to_owned());
                    }
                    "--arch" => {
                        i += 1;
                        arch = Some(parse_arch(args.get(i).map(String::as_str).unwrap_or("")));
                    }
                    other => {
                        eprintln!("error: unexpected argument '{other}'");
                        usage();
                    }
                }
                i += 1;
            }
            run_preprocess(input, &inc_dirs, arch, &raw_defs, output.as_deref());
        }
        "disasm" => {
            let input = &args[2];
            let bc = fs::read(input).unwrap_or_else(|e| {
                eprintln!("error: failed to read '{input}': {e}");
                process::exit(1);
            });
            let text = disassemble_bytecode(&bc).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                process::exit(1);
            });
            print!("{text}");
        }
        "check" => {
            let input = &args[2];
            let mut arch: Option<Arch> = None;
            let mut inc_dirs: Vec<PathBuf> = Vec::new();
            let mut raw_defs: Vec<String> = Vec::new();
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "-I" | "--include" => {
                        i += 1;
                        inc_dirs.push(PathBuf::from(args.get(i).cloned().unwrap_or_else(|| usage())));
                    }
                    "-D" | "--define" => {
                        i += 1;
                        raw_defs.push(args.get(i).cloned().unwrap_or_else(|| usage()));
                    }
                    s if s.starts_with("-D") && s.len() > 2 => {
                        raw_defs.push(s[2..].to_owned());
                    }
                    "--arch" => {
                        i += 1;
                        arch = Some(parse_arch(args.get(i).map(String::as_str).unwrap_or("")));
                    }
                    other => {
                        eprintln!("error: unexpected argument '{other}'");
                        usage();
                    }
                }
                i += 1;
            }
            let src = fs::read_to_string(input).unwrap_or_else(|e| {
                eprintln!("error: failed to read '{input}': {e}");
                process::exit(1);
            });
            let bc = assemble_input(input, &src, arch, &inc_dirs, &raw_defs);
            let l = lower_detailed(&bc).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                process::exit(1);
            });
            let text = if l.arch.is_nvidia() {
                spasm_isa::nv::disassemble_to_string(&l.words)
            } else if l.arch.is_x86_64() {
                spasm_isa::x86_64::disassemble_to_string(&l.code)
            } else if l.arch.is_gcn5() {
                spasm_isa::gcn5::disassemble_to_string(&l.words)
            } else if l.arch.is_rdna35() {
                rdna35::disassemble_to_string(&l.words, false)
            } else {
                rdna4::disassemble_to_string(&l.words, false)
            }
            .unwrap_or_else(|e| {
                eprintln!("error: {e}");
                process::exit(1);
            });
            if l.arch.is_x86_64() {
                println!(
                    "; OK: {} bytes bytecode -> {} bytes machine code ({})",
                    bc.len(),
                    l.code.len(),
                    l.arch.model()
                );
            } else {
                println!(
                    "; OK: {} bytes bytecode -> {} bytes machine code ({} VGPRs, {} bytes LDS)",
                    bc.len(),
                    l.words.len() * 4,
                    l.vgpr_count,
                    l.lds_bytes
                );
            }
            print!("{text}");
        }
        "pack" => {
            let dir = &args[2];
            let mut output: Option<String> = None;
            let mut codec = PackCodec::Lz4;
            let mut strip = true;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "-o" | "--output" => {
                        i += 1;
                        output = Some(args.get(i).cloned().unwrap_or_else(|| usage()));
                    }
                    "--raw" => codec = PackCodec::Raw,
                    "--no-strip" => strip = false,
                    other => {
                        eprintln!("error: unexpected argument '{other}'");
                        usage();
                    }
                }
                i += 1;
            }
            let out_path = output.unwrap_or_else(|| {
                eprintln!("error: missing -o <output.sppk>");
                usage();
            });
            let blob = Pack::pack_dir(Path::new(dir), codec, strip).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                process::exit(1);
            });
            let pack = Pack::from_bytes(blob.clone()).unwrap_or_else(|e| {
                eprintln!("error: internal pack verification failed: {e}");
                process::exit(1);
            });
            let n = pack.list_paths().map(|v| v.len()).unwrap_or(0);
            fs::write(&out_path, &blob).unwrap_or_else(|e| {
                eprintln!("error: failed to write '{out_path}': {e}");
                process::exit(1);
            });
            eprintln!(
                "packed {n} files from {dir} -> {out_path} ({} bytes, codec={codec:?})",
                blob.len()
            );
        }
        _ => usage(),
    }
}
