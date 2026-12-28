use std::env;

fn main() {
    println!("cargo:rerun-if-changed=src/metal_host.m");
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "macos" {
        cc::Build::new()
            .file("src/metal_host.m")
            .flag("-fobjc-arc")
            .flag("-O3")
            .compile("lam_rt_metal_host");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=framework=Metal");
    }
}
