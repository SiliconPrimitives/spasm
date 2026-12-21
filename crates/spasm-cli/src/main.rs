//! `spasm` command-line assembler and disassembler (zero external dependencies).

use spasm_isa::{assemble, disassemble_bytecode, lower_detailed, rdna35, rdna4, Arch};
use std::env;
use std::fs;
use std::process;

fn usage() -> ! {
    eprintln!(
        "spasm — Silicon Primitives Assembler\n\
         \n\
         Usage:\n\
           spasm asm <input.spasm> -o <output.spmb> [--arch gfx1150|gfx1151|gfx1152|gfx1153|gfx1200|gfx1201]\n\
           spasm disasm <input.spmb>\n\
           spasm check <input.spasm> [--arch gfx1150|gfx1151|gfx1152|gfx1153|gfx1200|gfx1201]\n"
    );
    process::exit(2);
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

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        usage();
    }

    match args[1].as_str() {
        "asm" => {
            let input = &args[2];
            let mut output: Option<String> = None;
            let mut arch: Option<Arch> = None;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "-o" | "--output" => {
                        i += 1;
                        output = Some(args.get(i).cloned().unwrap_or_else(|| usage()));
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
            let out_path = output.unwrap_or_else(|| {
                eprintln!("error: missing -o <output.spmb>");
                usage();
            });
            let src = fs::read_to_string(input).unwrap_or_else(|e| {
                eprintln!("error: failed to read '{input}': {e}");
                process::exit(1);
            });
            let bc = assemble(&src, arch).unwrap_or_else(|e| {
                eprintln!("{input}:{e}");
                process::exit(1);
            });
            fs::write(&out_path, &bc).unwrap_or_else(|e| {
                eprintln!("error: failed to write '{out_path}': {e}");
                process::exit(1);
            });
            eprintln!("assembled {input} -> {out_path} ({} bytes bytecode)", bc.len());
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
            if args.len() >= 5 && args[3] == "--arch" {
                arch = Some(parse_arch(&args[4]));
            }
            let src = fs::read_to_string(input).unwrap_or_else(|e| {
                eprintln!("error: failed to read '{input}': {e}");
                process::exit(1);
            });
            let bc = assemble(&src, arch).unwrap_or_else(|e| {
                eprintln!("{input}:{e}");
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
