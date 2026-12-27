//! `spasm` command-line assembler and disassembler (zero external dependencies).

use spasm_isa::{
    assemble_with_includes, disassemble_bytecode, lower_detailed, preprocess_with_includes,
    rdna35, rdna4, Arch,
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
           spasm asm <input.spasm> -o <output.spmb> [-I <dir>...] [--arch gfx1150|gfx1151|gfx1152|gfx1153|gfx1200|gfx1201]\n\
           spasm asm -E <input.spasm> [-o <output.spasm>] [-I <dir>...]\n\
           spasm disasm <input.spmb>\n\
           spasm check <input.spasm> [-I <dir>...] [--arch gfx1150|gfx1151|gfx1152|gfx1153|gfx1200|gfx1201]\n\
           spasm preprocess <input.spasm> [-o <output.spasm>] [-I <dir>...]\n"
    );
    process::exit(2);
}

fn make_fs_resolver(input: &str, include_dirs: &[PathBuf]) -> impl FnMut(&str) -> Result<String, String> {
    let base_dir = Path::new(input)
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let dirs: Vec<PathBuf> = std::iter::once(base_dir)
        .chain(include_dirs.iter().cloned())
        .collect();
    move |rel: &str| {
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
    match s.to_ascii_lowercase().as_str() {
        "rdna35" | "rdna3.5" | "gfx115" | "gfx1150" => Arch::Rdna35Gfx1150,
        "gfx1151" => Arch::Rdna35Gfx1151,
        "gfx1152" => Arch::Rdna35Gfx1152,
        "gfx1153" => Arch::Rdna35Gfx1153,
        "gfx1200" => Arch::Rdna4Gfx1200,
        "rdna4" | "gfx12" | "gfx1201" => Arch::Rdna4Gfx1201,
        _ => {
            eprintln!("error: unsupported arch '{s}' (expected gfx1150..gfx1153 or gfx1200..gfx1201)");
            process::exit(1);
        }
    }
}

fn run_preprocess(input: &str, inc_dirs: &[PathBuf], output: Option<&str>) {
    let src = fs::read_to_string(input).unwrap_or_else(|e| {
        eprintln!("error: failed to read '{input}': {e}");
        process::exit(1);
    });
    let expanded = preprocess_with_includes(&src, make_fs_resolver(input, inc_dirs))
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
                run_preprocess(&input, &inc_dirs, output.as_deref());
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
            let bc = assemble_with_includes(&src, arch, make_fs_resolver(&input, &inc_dirs))
                .unwrap_or_else(|e| {
                    eprintln!("{}", e.format_with_root(&input));
                    process::exit(1);
                });
            fs::write(&out_path, &bc).unwrap_or_else(|e| {
                eprintln!("error: failed to write '{out_path}': {e}");
                process::exit(1);
            });
            eprintln!("assembled {input} -> {out_path} ({} bytes bytecode)", bc.len());
        }
        "preprocess" => {
            let input = &args[2];
            let mut output: Option<String> = None;
            let mut inc_dirs: Vec<PathBuf> = Vec::new();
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
                    other => {
                        eprintln!("error: unexpected argument '{other}'");
                        usage();
                    }
                }
                i += 1;
            }
            run_preprocess(input, &inc_dirs, output.as_deref());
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
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "-I" | "--include" => {
                        i += 1;
                        inc_dirs.push(PathBuf::from(args.get(i).cloned().unwrap_or_else(|| usage())));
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
            let bc = assemble_with_includes(&src, arch, make_fs_resolver(input, &inc_dirs))
                .unwrap_or_else(|e| {
                    eprintln!("{}", e.format_with_root(input));
                    process::exit(1);
                });
            let l = lower_detailed(&bc).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                process::exit(1);
            });
            let text = if l.arch.is_rdna35() {
                rdna35::disassemble_to_string(&l.words, false)
            } else {
                rdna4::disassemble_to_string(&l.words, false)
            }
            .unwrap_or_else(|e| {
                eprintln!("error: {e}");
                process::exit(1);
            });
            println!(
                "; OK: {} bytes bytecode -> {} bytes machine code ({} VGPRs, {} bytes LDS)",
                bc.len(),
                l.words.len() * 4,
                l.vgpr_count,
                l.lds_bytes
            );
            print!("{text}");
        }
        _ => usage(),
    }
}
