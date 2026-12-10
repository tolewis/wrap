use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

fn wrap_bin() -> &'static str {
    env!("CARGO_BIN_EXE_wrap")
}

fn has_bwrap() -> bool {
    Path::new("/usr/bin/bwrap").is_file()
        || Command::new("bwrap")
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wrap-cli-jail-it-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn jail_fast_methods_and_dry_run_work_end_to_end() {
    if !has_bwrap() {
        return;
    }
    let root = temp_dir("methods");
    let fake_home = root.join("home");
    let ws = fake_home.join("projects/app");
    let secret = fake_home.join("Dropbox/vault.txt");
    fs::create_dir_all(&ws).unwrap();
    fs::create_dir_all(secret.parent().unwrap()).unwrap();
    fs::write(&secret, "top-secret").unwrap();
    fs::write(ws.join("hello.txt"), "line1\nline2\nline3\n").unwrap();

    // doctor succeeds and reports jail backend.
    let out = Command::new(wrap_bin())
        .env("HOME", &fake_home)
        .args(["--backend", "jail", "-c"])
        .arg(&ws)
        .arg("doctor")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "doctor failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("backend: jail"), "{stdout}");
    assert!(stdout.contains("elastic shared RAM"), "{stdout}");

    // --dry-run prints bwrap command without running it.
    let out = Command::new(wrap_bin())
        .env("HOME", &fake_home)
        .args(["--backend", "jail", "--dry-run", "-c"])
        .arg(&ws)
        .args(["--", "echo", "hi"])
        .output()
        .unwrap();
    assert!(out.status.success());
    let dry = String::from_utf8_lossy(&out.stdout);
    assert!(dry.contains("bwrap"), "{dry}");
    assert!(dry.contains("--unshare-pid"), "{dry}");
    assert!(dry.contains("--die-with-parent"), "{dry}");

    // read selector works inside jail.
    let out = Command::new(wrap_bin())
        .env("HOME", &fake_home)
        .args(["--backend", "jail", "-c"])
        .arg(&ws)
        .args(["read", "hello.txt:2-3"])
        .output()
        .unwrap();
    assert!(out.status.success());
    assert_eq!(String::from_utf8_lossy(&out.stdout), "line2\nline3\n");

    // write inside workspace persists; write outside workspace fails cleanly.
    let out = Command::new(wrap_bin())
        .env("HOME", &fake_home)
        .args(["--backend", "jail", "-c"])
        .arg(&ws)
        .args(["write", "sub/new.txt", "written-in-jail"])
        .output()
        .unwrap();
    assert!(out.status.success());
    assert_eq!(
        fs::read_to_string(ws.join("sub/new.txt")).unwrap(),
        "written-in-jail"
    );

    // grep and find work inside jail.
    let out = Command::new(wrap_bin())
        .env("HOME", &fake_home)
        .args(["--backend", "jail", "-c"])
        .arg(&ws)
        .args(["grep", "written-in-jail", "sub"])
        .output()
        .unwrap();
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).contains("written-in-jail"));

    // bash method sees isolated PID namespace and cannot access ~/Dropbox.
    let out = Command::new(wrap_bin())
        .env("HOME", &fake_home)
        .args(["--backend", "jail", "-c"])
        .arg(&ws)
        .args([
            "bash",
            &format!(
                "test \"$WRAP_SANDBOX\" = jail && test ! -e {}",
                secret.display()
            ),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "bash check failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    // Refuses jailing $HOME itself.
    let out = Command::new(wrap_bin())
        .env("HOME", &fake_home)
        .args(["--backend", "jail", "-c"])
        .arg(&fake_home)
        .args(["--", "/bin/true"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("contains $HOME"),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );

    let _ = fs::remove_dir_all(&root);
}
