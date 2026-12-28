//! Cargo `build.rs` helper that compiles `.lay` corpora via `lam compile -target rust`
//! and links the generated ISO C99 (+ macOS Metal Objective-C) units into the calling crate.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Default)]
pub struct Build {
    lays: Vec<PathBuf>,
    bundle_name: Option<String>,
    rust_type: Option<String>,
    workspace_root: Option<PathBuf>,
}

impl Build {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn lay<P: AsRef<Path>>(&mut self, path: P) -> &mut Self {
        self.lays.push(path.as_ref().to_path_buf());
        self
    }

    pub fn bundle_name(&mut self, name: &str) -> &mut Self {
        self.bundle_name = Some(name.to_string());
        self
    }

    pub fn rust_type(&mut self, name: &str) -> &mut Self {
        self.rust_type = Some(name.to_string());
        self
    }

    pub fn workspace_root<P: AsRef<Path>>(&mut self, root: P) -> &mut Self {
        self.workspace_root = Some(root.as_ref().to_path_buf());
        self
    }

    /// Compiles the configured `.lay` files into `$OUT_DIR/<bundle>/bindings.rs` and links the C99/Metal static lib.
    pub fn compile(&self, bundle: &str) -> PathBuf {
        assert!(!self.lays.is_empty(), "lam_build::Build requires at least one .lay file");
        let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
        let abs_lays: Vec<PathBuf> = self
            .lays
            .iter()
            .map(|p| {
                let joined = if p.is_absolute() {
                    p.clone()
                } else {
                    manifest_dir.join(p)
                };
                fs::canonicalize(&joined)
                    .unwrap_or_else(|e| panic!("failed to resolve .lay {}: {e}", joined.display()))
            })
            .collect();

        let ws_root = self
            .workspace_root
            .clone()
            .or_else(|| find_laminate_workspace_root(&abs_lays[0]))
            .unwrap_or_else(|| manifest_dir.clone());

        emit_rerun_directives(&ws_root, &abs_lays);

        let lam_bin = find_lam_binary(&ws_root);
        println!("cargo:rerun-if-env-changed=LAM_BIN");
        println!("cargo:rerun-if-changed={}", lam_bin.display());

        let out_root = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
        let bname = self.bundle_name.as_deref().unwrap_or(bundle);
        let gen_dir = out_root.join(bname);

        let mut cmd = Command::new(&lam_bin);
        cmd.current_dir(&ws_root)
            .arg("compile")
            .arg("-target")
            .arg("rust")
            .arg("-bundle")
            .arg(bname)
            .arg("-out")
            .arg(&gen_dir);
        if let Some(rt) = &self.rust_type {
            cmd.arg("-rust-type").arg(rt);
        }
        for lp in &abs_lays {
            cmd.arg(lp);
        }
        let output = cmd
            .output()
            .unwrap_or_else(|e| panic!("failed to execute {}: {e}", lam_bin.display()));
        if !output.status.success() {
            panic!(
                "`lam compile -target rust` failed (status={}):\nstdout:\n{}\nstderr:\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }

        // Compile pure ISO C99 units (`bundle_registry.c` + `c_k*.c`) with strict IEEE contraction off.
        let mut c_files: Vec<PathBuf> = Vec::new();
        c_files.push(gen_dir.join("bundle_registry.c"));
        for entry in fs::read_dir(&gen_dir).expect("read gen_dir") {
            let entry = entry.expect("dir entry");
            let name = entry.file_name();
            let s = name.to_string_lossy();
            if s.starts_with("c_k") && s.ends_with(".c") {
                c_files.push(entry.path());
            }
        }
        c_files.sort();

        let mut c_build = cc::Build::new();
        c_build
            .include(&gen_dir)
            .files(&c_files)
            .flag_if_supported("-std=c99")
            .flag_if_supported("-O3")
            .flag_if_supported("-ffp-contract=off")
            .flag_if_supported("-Wno-unused-parameter")
            .flag_if_supported("-Wno-unused-variable")
            .flag_if_supported("-Wno-unused-function")
            .warnings(false);
        c_build.compile(&format!("lam_c_{bname}"));

        let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
        if target_os == "macos" {
            cc::Build::new()
                .include(&gen_dir)
                .file(gen_dir.join("bundle_metal.m"))
                .flag("-fobjc-arc")
                .flag("-O3")
                .flag_if_supported("-ffp-contract=off")
                .warnings(false)
                .compile(&format!("lam_metal_{bname}"));
            println!("cargo:rustc-link-lib=framework=Foundation");
            println!("cargo:rustc-link-lib=framework=Metal");
        } else {
            println!("cargo:rustc-link-lib=m");
            println!("cargo:rustc-link-lib=pthread");
        }

        gen_dir.join("bindings.rs")
    }
}

fn find_laminate_workspace_root(start_lay: &Path) -> Option<PathBuf> {
    let mut cur = start_lay.parent();
    while let Some(dir) = cur {
        if dir.join("laminate.toml").is_file() {
            return Some(dir.to_path_buf());
        }
        cur = dir.parent();
    }
    None
}

fn emit_rerun_directives(ws_root: &Path, abs_lays: &[PathBuf]) {
    let toml = ws_root.join("laminate.toml");
    if toml.is_file() {
        println!("cargo:rerun-if-changed={}", toml.display());
    }
    for lp in abs_lays {
        println!("cargo:rerun-if-changed={}", lp.display());
        if let Some(parent) = lp.parent()
            && let Ok(rd) = fs::read_dir(parent)
        {
            for e in rd.flatten() {
                let p = e.path();
                if matches!(
                    p.extension().and_then(|x| x.to_str()),
                    Some("lam" | "lay")
                ) {
                    println!("cargo:rerun-if-changed={}", p.display());
                }
            }
        }
    }
    let stdlib = ws_root.join("stdlib");
    if let Ok(rd) = fs::read_dir(&stdlib) {
        for e in rd.flatten() {
            let p = e.path();
            if matches!(
                p.extension().and_then(|x| x.to_str()),
                Some("lam" | "lay")
            ) {
                println!("cargo:rerun-if-changed={}", p.display());
            }
        }
    }
}

fn find_lam_binary(ws_root: &Path) -> PathBuf {
    if let Ok(explicit) = env::var("LAM_BIN")
        && !explicit.trim().is_empty()
    {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return p;
        }
        panic!("LAM_BIN={} does not exist", p.display());
    }

    let mut candidates = vec![
        ws_root.join("lam"),
        ws_root.join("../laminate-rust-slice/lam"),
        ws_root.join("../../laminate-rust-slice/lam"),
        ws_root.join("../../../laminate-rust-slice/lam"),
        ws_root.join("../laminate/lam"),
    ];
    if let Ok(home) = env::var("HOME") {
        candidates.push(PathBuf::from(home).join("go/bin/lam"));
    }
    if let Ok(path_var) = env::var("PATH") {
        for dir in env::split_paths(&path_var) {
            let cand = dir.join("lam");
            if cand != Path::new("/usr/bin/lam") {
                candidates.push(cand);
            }
        }
    }

    for c in candidates {
        if c.is_file() {
            return fs::canonicalize(&c).unwrap_or(c);
        }
    }
    panic!(
        "Could not locate `lam` compiler binary (set LAM_BIN=/path/to/lam or place `./lam` in {})",
        ws_root.display()
    );
}
