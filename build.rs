use std::{
    env,
    path::{Path, PathBuf},
};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux") {
        return;
    }

    ensure_libcap_ng_link_shim();
}

/// `microsandbox` links `-lcap-ng` on Linux. Many Debian/Ubuntu systems ship
/// the runtime `libcap-ng0` (`libcap-ng.so.0`, SONAME `libcap-ng.so.0`) without
/// the `-dev` package's unversioned `libcap-ng.so` symlink. When the unversioned
/// `.so` is absent but `.so.0` is installed, create a build-time symlink in
/// `$OUT_DIR` so the linker resolves `-lcap-ng` and records `DT_NEEDED:
/// libcap-ng.so.0` in the final binary.
fn ensure_libcap_ng_link_shim() {
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let multiarch = match arch.as_str() {
        "x86_64" => "x86_64-linux-gnu",
        "aarch64" => "aarch64-linux-gnu",
        other => other,
    };

    let search_dirs = [
        format!("/usr/lib/{multiarch}"),
        format!("/lib/{multiarch}"),
        "/usr/lib64".to_string(),
        "/usr/lib".to_string(),
        "/lib64".to_string(),
        "/lib".to_string(),
    ];

    for dir in &search_dirs {
        if Path::new(dir).join("libcap-ng.so").exists() {
            return;
        }
    }

    let Some(runtime_so) = search_dirs
        .iter()
        .map(|dir| Path::new(dir).join("libcap-ng.so.0"))
        .find(|path| path.exists())
    else {
        return;
    };

    let Ok(out_dir) = env::var("OUT_DIR") else {
        return;
    };
    let shim = PathBuf::from(&out_dir).join("libcap-ng.so");
    if shim.exists() || shim.symlink_metadata().is_ok() {
        let _ = std::fs::remove_file(&shim);
    }

    #[cfg(unix)]
    if std::os::unix::fs::symlink(&runtime_so, &shim).is_ok() {
        println!("cargo:rustc-link-search=native={out_dir}");
    }
}
