use std::env;

fn main() {
    // Apply SemVer SONAME for cdylib builds on Linux.
    // Note: rustc automatically generates a linker version script for cdylibs
    // that exports only #[no_mangle] extern "C" symbols and hides all internals.
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rustc-cdylib-link-arg=-Wl,-soname,libspasm.so.0");
    }
}
