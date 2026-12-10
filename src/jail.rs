//! Linux bubblewrap (`bwrap`) invisible-barrier sandbox backend.
//!
//! Keeps normal developer and agent workflows seamless (workspace mounted RW at
//! its real host path, automatic linked git-worktree `.git` detection, host
//! toolchains RO, shared build caches RW, fleet IPC sockets accessible, elastic
//! shared host RAM) while enforcing a kernel mount+PID namespace boundary so a
//! runaway command (`rm -rf ~`, sibling repo writes, private key reads, wiping
//! other agents' sessions) cannot touch the host.

use std::{
    collections::BTreeSet,
    ffi::OsString,
    fs,
    io::{self, IsTerminal, Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};

use crate::{config, methods, outer_hostname, shell_quote};

/// Extra per-invocation options forwarded from CLI flags into the jail plan.
#[derive(Debug, Clone, Default)]
pub struct JailOptions {
    pub ro_binds: Vec<String>,
    pub rw_binds: Vec<String>,
    pub memory_max_mib: Option<u32>,
    pub dry_run: bool,
}

/// Optional systemd transient-unit cgroup settings when explicitly requested.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CgroupSpec {
    pub memory_high: Option<String>,
    pub memory_max: Option<String>,
}

/// A resolved jail execution plan (pure data so `doctor`, `--dry-run`, and unit
/// tests can inspect it without spawning `bwrap`).
#[derive(Debug, Clone)]
pub struct JailPlan {
    pub bwrap: PathBuf,
    pub workspace: PathBuf,
    pub git_common_dirs: Vec<PathBuf>,
    pub ro_binds: Vec<PathBuf>,
    pub rw_binds: Vec<PathBuf>,
    pub tmpfs_paths: Vec<PathBuf>,
    pub scratch_dir: Option<PathBuf>,
    pub cgroup: Option<CgroupSpec>,
    pub bwrap_args: Vec<OsString>,
}

impl JailPlan {
    /// Build a complete `bwrap` mount/namespace plan for `workspace`.
    pub fn build(
        cfg: &config::Config,
        workspace: &Path,
        home: &Path,
        opts: &JailOptions,
        interactive: bool,
    ) -> Result<Self> {
        let workspace = workspace
            .canonicalize()
            .with_context(|| format!("realpath {}", workspace.display()))?;
        let home = home.canonicalize().unwrap_or_else(|_| home.to_path_buf());

        validate_workspace(&workspace, &home)?;

        let bwrap = find_bwrap()?;
        let mut args: Vec<OsString> = Vec::new();
        let mut ro_binds = Vec::new();
        let mut rw_binds = Vec::new();
        let mut tmpfs_paths = Vec::new();

        // 1. Base OS rootfs read-only, fresh /dev, /proc, isolated /tmp & /dev/shm.
        push_bind(&mut args, "--ro-bind", Path::new("/"), Path::new("/"));
        args.extend(["--dev".into(), "/dev".into()]);
        args.extend(["--proc".into(), "/proc".into()]);
        push_tmpfs(&mut args, &mut tmpfs_paths, Path::new("/tmp"));
        if Path::new("/dev/shm").is_dir() {
            push_tmpfs(&mut args, &mut tmpfs_paths, Path::new("/dev/shm"));
        }

        // 2. Tools concurrency slot lock directory ($XDG_RUNTIME_DIR/tools).
        if let Some(xdg_runtime) = non_empty_env_path("XDG_RUNTIME_DIR")
            && xdg_runtime.is_dir()
        {
            let tools_runtime = xdg_runtime.join("tools");
            if fs::create_dir_all(&tools_runtime).is_ok() {
                push_rw_bind(&mut args, &mut rw_binds, &tools_runtime);
            }
        }

        // 3. Mask the entire host $HOME behind a clean tmpfs so ~/Dropbox,
        // ~/.openclaw, ~/.ssh private keys, sibling repos, browser profiles,
        // and other agents' sessions do not exist inside the jail.
        push_tmpfs(&mut args, &mut tmpfs_paths, &home);

        // 4. Shell dotfiles, git config, and top-level agent rules (RO).
        let home_ro_files = [
            ".bashrc",
            ".bash_profile",
            ".profile",
            ".zshrc",
            ".zshenv",
            ".inputrc",
            ".tmux.conf",
            ".gitconfig",
            ".config/git",
            "AGENTS.md",
        ];
        for rel in home_ro_files {
            bind_if_exists_ro(&mut args, &mut ro_binds, &home.join(rel));
        }

        // 5. Host toolchains & CLI executables (RO).
        let home_ro_toolchains = [
            "bin",
            ".local/bin",
            ".local/lib",
            ".local/share/claude",
            ".local/share/uv",
            ".local/share/mise",
            ".local/share/fnm",
            ".local/share/pnpm",
            ".rustup",
            ".cargo",
            ".nvm",
            ".npm-global",
            ".bun",
            ".deno",
            ".dotnet",
            ".pyenv",
            ".rbenv",
            ".opencode",
            ".grok",
            "go/bin",
        ];
        for rel in home_ro_toolchains {
            bind_if_exists_ro(&mut args, &mut ro_binds, &home.join(rel));
        }

        // 6. Cargo cache subpaths RW (keeping ~/.cargo/bin and config.toml RO).
        if home.join(".cargo").is_dir() {
            for rel in [
                ".cargo/registry",
                ".cargo/git",
                ".cargo/.global-cache",
                ".cargo/.package-cache",
                ".cargo/.package-cache-mutate",
            ] {
                bind_if_exists_rw(&mut args, &mut rw_binds, &home.join(rel));
            }
        }

        // 7. Shared host build caches & workspace-scoped scratch directory (RW).
        for cache_dir in [
            Path::new("/mnt/raid18/build-cache/cargo"),
            Path::new("/mnt/raid/Data/tmp/agent-builds/uv-cache"),
        ] {
            bind_if_exists_rw(&mut args, &mut rw_binds, cache_dir);
        }

        let scratch_dir = prepare_scratch_dir(&workspace);
        if let Some(ref scratch) = scratch_dir {
            push_rw_bind(&mut args, &mut rw_binds, scratch);
        }

        // 8. SSH agent + known_hosts + config ONLY (NEVER private keys).
        for rel in [".ssh/known_hosts", ".ssh/config", ".ssh/agent.sock"] {
            bind_if_exists_ro(&mut args, &mut ro_binds, &home.join(rel));
        }
        let host_agent_sock = home.join(".ssh/agent.sock");
        let ssh_auth_sock_override = if host_agent_sock.exists() {
            Some(host_agent_sock)
        } else {
            if let Some(sock) = non_empty_env_path("SSH_AUTH_SOCK")
                && sock.starts_with(&home)
                && sock.exists()
            {
                bind_if_exists_ro(&mut args, &mut ro_binds, &sock);
            }
            None
        };

        // 9. Fleet IPC: herdr socket (RO) & tools state (RO parent, RW outbox/slots/usage).
        let herdr_sock = non_empty_env_path("HERDR_SOCKET_PATH")
            .unwrap_or_else(|| home.join(".config/herdr/herdr.sock"));
        if herdr_sock.starts_with(&home) {
            bind_if_exists_ro(&mut args, &mut ro_binds, &herdr_sock);
        }
        bind_if_exists_ro(
            &mut args,
            &mut ro_binds,
            &home.join(".config/herdr/herdr.sock.agent"),
        );

        let tools_state = home.join(".local/state/tools");
        if tools_state.is_dir() {
            // Bind only non-credential state subpaths so mcp-oauth.json stays invisible.
            for rel in ["herdr", "slots", "usage.jsonl"] {
                bind_if_exists_rw(&mut args, &mut rw_binds, &tools_state.join(rel));
            }
        }

        // 10. Host agent harnesses (RO base + workspace-scoped session dir RW).
        if cfg.jail.host_agents {
            mount_host_agents(
                &mut args,
                &mut ro_binds,
                &mut rw_binds,
                &mut tmpfs_paths,
                &home,
                &workspace,
            );
        }

        // 11. Automatic linked git-worktree `.git` common dir detection (RW).
        let git_common_dirs = detect_git_dirs(&workspace);
        for git_dir in &git_common_dirs {
            if !git_dir.starts_with(&workspace) {
                push_rw_bind(&mut args, &mut rw_binds, git_dir);
            }
        }

        // 12. Extra configured & CLI binds.
        let mut seen_ro = BTreeSet::new();
        for raw in cfg.jail.ro_binds.iter().chain(&opts.ro_binds) {
            let expanded = expand_tilde(raw, &home);
            if !seen_ro.insert(expanded.clone()) {
                continue;
            }
            if !expanded.exists() {
                bail!("jail ro_bind does not exist: {}", expanded.display());
            }
            push_ro_bind(&mut args, &mut ro_binds, &expanded);
        }

        let mut seen_rw = BTreeSet::new();
        for raw in cfg.jail.rw_binds.iter().chain(&opts.rw_binds) {
            let expanded = expand_tilde(raw, &home);
            if !seen_rw.insert(expanded.clone()) {
                continue;
            }
            if !expanded.exists() {
                bail!("jail rw_bind does not exist: {}", expanded.display());
            }
            push_rw_bind(&mut args, &mut rw_binds, &expanded);
        }

        // 13. Workspace RW at its real host path — ALWAYS mounted last so it wins.
        push_rw_bind(&mut args, &mut rw_binds, &workspace);
        args.extend(["--chdir".into(), workspace.as_os_str().to_os_string()]);

        // 14. Process & lifecycle isolation.
        args.push("--unshare-pid".into());
        args.push("--die-with-parent".into());
        if !interactive {
            args.push("--new-session".into());
        }
        if cfg.jail.unshare_net {
            args.push("--unshare-net".into());
        }

        // 15. Environment markers & configured env vars.
        push_setenv(&mut args, "WRAP_SANDBOX", "jail");
        push_setenv(&mut args, "WRAP_WORKSPACE", &workspace.to_string_lossy());
        push_setenv(&mut args, "OUTER_HOSTNAME", &outer_hostname());
        if let Some(ref scratch) = scratch_dir {
            push_setenv(&mut args, "WRAP_SCRATCH_DIR", &scratch.to_string_lossy());
        }
        if let Some(ref sock) = ssh_auth_sock_override {
            push_setenv(&mut args, "SSH_AUTH_SOCK", &sock.to_string_lossy());
        }
        for (key, value) in &cfg.env {
            push_setenv(&mut args, key, value);
        }

        // 16. Optional cgroup wrapper when explicitly configured or `--memory` passed.
        let memory_max = opts
            .memory_max_mib
            .map(|mib| format!("{mib}M"))
            .or_else(|| cfg.jail.memory_max.clone());
        let cgroup = if cfg.jail.cgroup || cfg.jail.memory_high.is_some() || memory_max.is_some() {
            Some(CgroupSpec {
                memory_high: cfg.jail.memory_high.clone(),
                memory_max,
            })
        } else {
            None
        };

        Ok(Self {
            bwrap,
            workspace,
            git_common_dirs,
            ro_binds,
            rw_binds,
            tmpfs_paths,
            scratch_dir,
            cgroup,
            bwrap_args: args,
        })
    }

    /// Build the final `Command` (direct `bwrap` or `systemd-run --user ... bwrap`)
    /// ready to execute `argv` inside the jail.
    pub fn build_command(&self, argv: &[String], interactive: bool) -> Command {
        let mut inner_args = self.bwrap_args.clone();
        inner_args.push("--".into());
        inner_args.extend(argv.iter().map(OsString::from));

        if let Some(ref cg) = self.cgroup {
            let mut cmd = Command::new("systemd-run");
            cmd.args(["--user", "--wait", "--collect", "--quiet"]);
            if interactive {
                cmd.arg("--pty");
            } else {
                cmd.arg("--pipe");
            }
            cmd.args(["-p", "OOMPolicy=continue"]);
            if let Some(ref high) = cg.memory_high {
                cmd.args(["-p", &format!("MemoryHigh={high}")]);
            }
            if let Some(ref max) = cg.memory_max {
                cmd.args(["-p", &format!("MemoryMax={max}")]);
            }
            cmd.arg(format!("--working-directory={}", self.workspace.display()));
            // Preserve critical caller environment variables across the user
            // systemd service boundary (PATH, HERDR_*, TERM, etc.).
            for key in [
                "PATH",
                "HOME",
                "USER",
                "SHELL",
                "TERM",
                "LANG",
                "XDG_RUNTIME_DIR",
                "HERDR_PANE_ID",
                "HERDR_TAB_ID",
                "HERDR_WORKSPACE_ID",
                "HERDR_SOCKET_PATH",
                "HERDR_BIN_PATH",
                "HERDR_ENV",
                "TOOLS_HERDR_LEAD",
                "TOOLS_HERDR_ROLE",
                "TOOLS_HERDR_SELF",
                "SSH_AUTH_SOCK",
            ] {
                if let Ok(val) = std::env::var(key) {
                    cmd.args(["-E", &format!("{key}={val}")]);
                }
            }
            cmd.arg("--");
            cmd.arg(&self.bwrap);
            cmd.args(&inner_args);
            return cmd;
        }

        let mut cmd = Command::new(&self.bwrap);
        cmd.args(&inner_args);
        cmd
    }

    /// Render the exact command line for `--dry-run` / diagnostics.
    pub fn format_command(&self, argv: &[String], interactive: bool) -> String {
        let cmd = self.build_command(argv, interactive);
        let mut parts = Vec::new();
        parts.push(shell_quote(&cmd.get_program().to_string_lossy()));
        for arg in cmd.get_args() {
            parts.push(shell_quote(&arg.to_string_lossy()));
        }
        parts.join(" ")
    }
}

/// Execute an interactive shell or command inside the Linux `bwrap` jail.
pub fn run_session(
    cfg: &config::Config,
    workspace: &Path,
    command: &[String],
    opts: &JailOptions,
) -> Result<u8> {
    let home = dirs::home_dir().context("home directory")?;
    let interactive = io::stdin().is_terminal() && io::stdout().is_terminal();
    let plan = JailPlan::build(cfg, workspace, &home, opts, interactive)?;

    let argv: Vec<String> = if command.is_empty() {
        let shell = std::env::var("SHELL")
            .ok()
            .filter(|s| !s.is_empty() && Path::new(s).is_file())
            .unwrap_or_else(|| "/bin/bash".to_string());
        vec![shell]
    } else {
        command.to_vec()
    };

    if opts.dry_run {
        println!("{}", plan.format_command(&argv, interactive));
        return Ok(0);
    }

    if interactive && command.is_empty() {
        eprintln!("[wrap:jail] {}", plan.workspace.display());
    }

    let mut cmd = plan.build_command(&argv, interactive);
    #[cfg(unix)]
    if plan.cgroup.is_none() {
        use std::os::unix::process::CommandExt;
        let err = cmd.exec();
        return Err(err).with_context(|| format!("exec jail ({})", plan.bwrap.display()));
    }
    let status = cmd
        .status()
        .with_context(|| format!("spawn jail ({})", plan.bwrap.display()))?;
    Ok(exit_code_from_status(status))
}

/// Execute a fast method (`ls`, `read`, `write`, `grep`, `find`, `bash`)
/// directly inside the Linux `bwrap` jail with zero VM startup overhead.
pub fn run_method(
    cfg: &config::Config,
    workspace: &Path,
    method: methods::Method,
    opts: &JailOptions,
) -> Result<u8> {
    let home = dirs::home_dir().context("home directory")?;
    let plan = JailPlan::build(cfg, workspace, &home, opts, false)?;
    let root = plan.workspace.to_string_lossy().to_string();

    if let methods::Method::Write { path, content } = method {
        let target = methods::remap_workspace_path(&path, &root);
        let bytes = match content {
            Some(text) => text.into_bytes(),
            None => {
                let mut buf = Vec::new();
                io::stdin()
                    .read_to_end(&mut buf)
                    .context("read stdin for wrap write")?;
                buf
            }
        };
        let script = "set -eu; dir=$(dirname -- \"$1\"); mkdir -p -- \"$dir\"; cat > \"$1\"";
        let argv = vec![
            "/bin/sh".to_string(),
            "-c".to_string(),
            script.to_string(),
            "wrap-write".to_string(),
            target,
        ];
        if opts.dry_run {
            println!("{}", plan.format_command(&argv, false));
            return Ok(0);
        }
        let mut cmd = plan.build_command(&argv, false);
        cmd.stdin(Stdio::piped());
        let mut child = cmd
            .spawn()
            .with_context(|| format!("spawn jail write ({})", plan.bwrap.display()))?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(&bytes).context("write payload into jail")?;
        }
        let status = child.wait().context("wait for jail write")?;
        return Ok(exit_code_from_status(status));
    }

    let script = methods::method_script_for_root(&method, &root);
    let argv = vec!["/bin/sh".to_string(), "-c".to_string(), script];
    if opts.dry_run {
        println!("{}", plan.format_command(&argv, false));
        return Ok(0);
    }
    let mut cmd = plan.build_command(&argv, false);
    let status = cmd
        .status()
        .with_context(|| format!("spawn jail method ({})", plan.bwrap.display()))?;
    Ok(exit_code_from_status(status))
}

/// Print a human-readable readiness report for `wrap doctor`.
pub fn run_doctor(
    cfg: &config::Config,
    effective_backend: config::Backend,
    workspace: &Path,
    opts: &JailOptions,
) -> Result<u8> {
    let home = dirs::home_dir().context("home directory")?;
    let real_ws = workspace
        .canonicalize()
        .unwrap_or_else(|_| workspace.to_path_buf());

    println!("backend: {}", effective_backend.as_str());
    println!("workspace: {}", real_ws.display());

    match find_bwrap() {
        Ok(path) => {
            let ver = Command::new(&path)
                .arg("--version")
                .output()
                .ok()
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "unknown".into());
            println!("bwrap: {} ({ver})", path.display());
        }
        Err(err) => println!("bwrap: missing ({err})"),
    }

    let kvm = if Path::new("/dev/kvm").exists() {
        "available"
    } else {
        "unavailable"
    };
    println!("kvm (/dev/kvm): {kvm}");

    let toolsd = if Path::new("/run/tools/toolsd.sock").exists() {
        "available (/run/tools/toolsd.sock)"
    } else {
        "absent"
    };
    println!("toolsd socket: {toolsd}");

    let herdr_sock = non_empty_env_path("HERDR_SOCKET_PATH")
        .unwrap_or_else(|| home.join(".config/herdr/herdr.sock"));
    println!(
        "herdr socket: {} ({})",
        herdr_sock.display(),
        if herdr_sock.exists() {
            "available"
        } else {
            "absent"
        }
    );

    let ssh_sock = home.join(".ssh/agent.sock");
    println!(
        "ssh agent socket: {} ({})",
        ssh_sock.display(),
        if ssh_sock.exists() {
            "available"
        } else {
            "absent"
        }
    );

    match JailPlan::build(cfg, &real_ws, &home, opts, false) {
        Ok(plan) => {
            if !plan.git_common_dirs.is_empty() {
                println!(
                    "git worktree dirs (rw): {}",
                    plan.git_common_dirs
                        .iter()
                        .map(|p| p.display().to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                );
            }
            if let Some(ref scratch) = plan.scratch_dir {
                println!("scratch dir (rw): {}", scratch.display());
            }
            println!(
                "cgroup: {}",
                match &plan.cgroup {
                    Some(cg) => format!(
                        "enabled (high={}, max={})",
                        cg.memory_high.as_deref().unwrap_or("none"),
                        cg.memory_max.as_deref().unwrap_or("none")
                    ),
                    None => "disabled (elastic shared RAM)".to_string(),
                }
            );
            println!("rw mounts ({}):", plan.rw_binds.len());
            for p in &plan.rw_binds {
                println!("  rw  {}", p.display());
            }
            println!("ro mounts ({}):", plan.ro_binds.len());
            for p in &plan.ro_binds {
                println!("  ro  {}", p.display());
            }
            println!("tmpfs masks ({}):", plan.tmpfs_paths.len());
            for p in &plan.tmpfs_paths {
                println!("  tmp {}", p.display());
            }
        }
        Err(err) => {
            println!("jail plan: blocked ({err:#})");
            return Ok(1);
        }
    }

    Ok(0)
}

/// Refuse mounting `/` or `$HOME` (or any ancestor of `$HOME`) as a writable
/// jail workspace — doing so would undo the `$HOME` tmpfs barrier.
pub fn validate_workspace(workspace: &Path, home: &Path) -> Result<()> {
    if workspace == Path::new("/") {
        bail!("refusing to jail root directory `/`; pass -c <project-dir>");
    }
    if home.starts_with(workspace) {
        bail!(
            "refusing to mount {} as a writable jail workspace because it contains $HOME ({}); pass -c <project-dir>",
            workspace.display(),
            home.display()
        );
    }
    Ok(())
}

/// Locate the `bwrap` binary (`$WRAP_BWRAP`, `PATH`, or `/usr/bin/bwrap`).
pub fn find_bwrap() -> Result<PathBuf> {
    if let Some(explicit) = non_empty_env_path("WRAP_BWRAP") {
        if explicit.is_file() {
            return Ok(explicit);
        }
        bail!(
            "WRAP_BWRAP points to missing binary: {}",
            explicit.display()
        );
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join("bwrap");
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }
    let fallback = PathBuf::from("/usr/bin/bwrap");
    if fallback.is_file() {
        return Ok(fallback);
    }
    bail!(
        "bubblewrap (`bwrap`) not found; install it (e.g. `sudo apt install bubblewrap`) or use `--backend vm`"
    )
}

/// Detect external `.git` directories needed when `workspace` is a linked git
/// worktree (where `<workspace>/.git` is a regular file containing `gitdir: ...`).
pub fn detect_git_dirs(workspace: &Path) -> Vec<PathBuf> {
    let dot_git = workspace.join(".git");
    if !dot_git.is_file() {
        return Vec::new();
    }
    let Ok(content) = fs::read_to_string(&dot_git) else {
        return Vec::new();
    };
    let Some(raw_gitdir) = content
        .lines()
        .find_map(|line| line.trim().strip_prefix("gitdir:"))
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return Vec::new();
    };

    let gitdir_path = Path::new(raw_gitdir);
    let resolved_gitdir = if gitdir_path.is_absolute() {
        gitdir_path.to_path_buf()
    } else {
        workspace.join(gitdir_path)
    };
    let Ok(gitdir) = resolved_gitdir.canonicalize() else {
        return Vec::new();
    };

    let mut dirs = Vec::new();
    let commondir_file = gitdir.join("commondir");
    if commondir_file.is_file()
        && let Ok(raw_common) = fs::read_to_string(&commondir_file)
    {
        let raw_common = raw_common.trim();
        if !raw_common.is_empty() {
            let common_path = Path::new(raw_common);
            let resolved = if common_path.is_absolute() {
                common_path.to_path_buf()
            } else {
                gitdir.join(common_path)
            };
            if let Ok(common) = resolved.canonicalize() {
                dirs.push(common);
            }
        }
    }

    if !dirs.iter().any(|common| gitdir.starts_with(common)) {
        dirs.push(gitdir);
    }
    dirs
}

/// Encode a workspace path the same way Pi names its per-project session dir:
/// `/home/tlewis/projects/foo` -> `--home-tlewis-projects-foo--`.
pub fn pi_session_dir_name(workspace: &Path) -> String {
    let s = workspace.to_string_lossy();
    let trimmed = s.trim_start_matches('/');
    let encoded: String = trimmed
        .chars()
        .map(|c| match c {
            '/' | '\\' | ':' => '-',
            other => other,
        })
        .collect();
    format!("--{encoded}--")
}

/// Encode a workspace path the same way Claude Code names its per-project dir:
/// `/home/tlewis/contractor-ai.com` -> `-home-tlewis-contractor-ai-com`.
pub fn claude_project_dir_name(workspace: &Path) -> String {
    workspace
        .to_string_lossy()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' {
                c
            } else {
                '-'
            }
        })
        .collect()
}

fn mount_host_agents(
    args: &mut Vec<OsString>,
    ro_binds: &mut Vec<PathBuf>,
    rw_binds: &mut Vec<PathBuf>,
    tmpfs_paths: &mut Vec<PathBuf>,
    home: &Path,
    workspace: &Path,
) {
    // Pi (~/.pi/agent): writable tmpfs dir so proper-lockfile (`trust.json.lock`)
    // and ephemeral caches succeed without touching host state, while configs,
    // extensions, auth, and shims stay RO and ONLY this workspace's session dir
    // is mounted RW.
    let pi_agent = home.join(".pi/agent");
    if pi_agent.is_dir() {
        push_tmpfs(args, tmpfs_paths, &pi_agent);
        bind_dir_entries_ro_except(
            args,
            ro_binds,
            &pi_agent,
            &[
                "sessions",
                "antigravity",
                "crashes.json",
                "models-store.json",
                "trust.json",
            ],
        );
        let pi_sessions = pi_agent.join("sessions");
        if pi_sessions.is_dir() {
            push_tmpfs(args, tmpfs_paths, &pi_sessions);
            let scoped = pi_sessions.join(pi_session_dir_name(workspace));
            if fs::create_dir_all(&scoped).is_ok() {
                push_rw_bind(args, rw_binds, &scoped);
            }
        }
        let pi_agy = pi_agent.join("antigravity");
        if pi_agy.is_dir() {
            push_tmpfs(args, tmpfs_paths, &pi_agy);
        }
    }

    // Antigravity CLI (~/.gemini/antigravity-cli): writable tmpfs dir with ONLY
    // binaries, builtins, OAuth token, and settings mounted RO so `agy` and Pi's
    // `antigravity/*` provider authenticate without ever seeing or touching host
    // conversation brains/databases.
    let gemini_dir = home.join(".gemini");
    if gemini_dir.is_dir() {
        bind_if_exists_ro(args, ro_binds, &gemini_dir.join("AGENTS.md"));
        bind_if_exists_ro(args, ro_binds, &gemini_dir.join("GEMINI.md"));
        let agy_cli = gemini_dir.join("antigravity-cli");
        if agy_cli.is_dir() {
            push_tmpfs(args, tmpfs_paths, &agy_cli);
            for rel in [
                "bin",
                "builtin",
                "antigravity-oauth-token",
                "settings.json",
                "installation_id",
                "jetski_state.pbtxt",
            ] {
                bind_if_exists_ro(args, ro_binds, &agy_cli.join(rel));
            }
        }
    }
    bind_if_exists_ro(args, ro_binds, &home.join(".config/antigravity"));

    // Claude (~/.claude): writable tmpfs dir so lockfiles and ephemeral logs work,
    // base configs/credentials RO, and ONLY this workspace's project dir RW.
    let claude_dir = home.join(".claude");
    if claude_dir.is_dir() {
        push_tmpfs(args, tmpfs_paths, &claude_dir);
        bind_if_exists_ro(args, ro_binds, &home.join(".claude.json"));
        bind_dir_entries_ro_except(
            args,
            ro_binds,
            &claude_dir,
            &[
                "projects",
                "debug",
                "file-history",
                "cache",
                "logs",
                "todos",
                "backups",
                "history.jsonl",
                ".advisor-policy.lock",
                ".last-cleanup",
                ".last-update-result.json",
            ],
        );
        let projects = claude_dir.join("projects");
        if projects.is_dir() {
            push_tmpfs(args, tmpfs_paths, &projects);
            let scoped = projects.join(claude_project_dir_name(workspace));
            if fs::create_dir_all(&scoped).is_ok() {
                push_rw_bind(args, rw_binds, &scoped);
            }
        }
    }

    // Cursor (~/.cursor): RO config.
    bind_if_exists_ro(args, ro_binds, &home.join(".cursor"));
}

fn bind_dir_entries_ro_except(
    args: &mut Vec<OsString>,
    ro_binds: &mut Vec<PathBuf>,
    dir: &Path,
    skip: &[&str],
) {
    let Ok(read_dir) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = read_dir.filter_map(|e| e.ok().map(|e| e.path())).collect();
    entries.sort();
    for path in entries {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if skip.contains(&name) || name.ends_with(".lock") {
            continue;
        }
        // Only bind entries whose target exists (skips broken symlinks cleanly).
        if path.exists() {
            push_ro_bind(args, ro_binds, &path);
        }
    }
}

fn prepare_scratch_dir(workspace: &Path) -> Option<PathBuf> {
    let base = Path::new("/mnt/raid/Data/tmp/agent-builds");
    if !base.is_dir() {
        return None;
    }
    let digest = Sha256::digest(workspace.to_string_lossy().as_bytes());
    let slug = format!(
        "wrap-{:02x}{:02x}{:02x}{:02x}",
        digest[0], digest[1], digest[2], digest[3]
    );
    let dir = base.join(slug);
    fs::create_dir_all(&dir).ok()?;
    Some(dir)
}

fn expand_tilde(raw: &str, home: &Path) -> PathBuf {
    if raw == "~" {
        return home.to_path_buf();
    }
    if let Some(rest) = raw.strip_prefix("~/") {
        return home.join(rest);
    }
    PathBuf::from(raw)
}

fn non_empty_env_path(key: &str) -> Option<PathBuf> {
    std::env::var_os(key)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn bind_if_exists_ro(args: &mut Vec<OsString>, list: &mut Vec<PathBuf>, path: &Path) {
    if path.exists() {
        push_ro_bind(args, list, path);
    }
}

fn bind_if_exists_rw(args: &mut Vec<OsString>, list: &mut Vec<PathBuf>, path: &Path) {
    if path.exists() {
        push_rw_bind(args, list, path);
    }
}

fn push_ro_bind(args: &mut Vec<OsString>, list: &mut Vec<PathBuf>, path: &Path) {
    push_bind(args, "--ro-bind", path, path);
    list.push(path.to_path_buf());
}

fn push_rw_bind(args: &mut Vec<OsString>, list: &mut Vec<PathBuf>, path: &Path) {
    push_bind(args, "--bind", path, path);
    list.push(path.to_path_buf());
}

fn push_bind(args: &mut Vec<OsString>, flag: &str, src: &Path, dst: &Path) {
    args.push(flag.into());
    args.push(src.as_os_str().to_os_string());
    args.push(dst.as_os_str().to_os_string());
}

fn push_tmpfs(args: &mut Vec<OsString>, list: &mut Vec<PathBuf>, path: &Path) {
    args.push("--tmpfs".into());
    args.push(path.as_os_str().to_os_string());
    list.push(path.to_path_buf());
}

fn push_setenv(args: &mut Vec<OsString>, key: &str, value: &str) {
    args.push("--setenv".into());
    args.push(key.into());
    args.push(value.into());
}

fn exit_code_from_status(status: std::process::ExitStatus) -> u8 {
    if let Some(code) = status.code() {
        return code as u8;
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(sig) = status.signal() {
            return (128 + sig) as u8;
        }
    }
    1
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("wrap-jail-test-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn encodes_pi_and_claude_project_dirs() {
        assert_eq!(
            pi_session_dir_name(Path::new("/home/tlewis/projects/contractor-ai.com")),
            "--home-tlewis-projects-contractor-ai.com--"
        );
        assert_eq!(
            pi_session_dir_name(Path::new(
                "/home/tlewis/projects/infra-telemetry/.worktrees/feat-a"
            )),
            "--home-tlewis-projects-infra-telemetry-.worktrees-feat-a--"
        );
        assert_eq!(
            claude_project_dir_name(Path::new("/home/tlewis/contractor-ai.com")),
            "-home-tlewis-contractor-ai-com"
        );
        assert_eq!(
            claude_project_dir_name(Path::new("/home/tlewis/.cache/eval-orchestrate")),
            "-home-tlewis--cache-eval-orchestrate"
        );
    }

    #[test]
    fn refuses_home_and_root_as_jail_workspace() {
        let home = Path::new("/home/tlewis");
        assert!(validate_workspace(Path::new("/"), home).is_err());
        assert!(validate_workspace(Path::new("/home"), home).is_err());
        assert!(validate_workspace(home, home).is_err());
        assert!(validate_workspace(Path::new("/home/tlewis/projects/app"), home).is_ok());
    }

    #[test]
    fn detects_linked_git_worktree_commondir() {
        let root = temp_dir("worktree");
        let main_git = root.join("repo/.git");
        let wt_gitdir = main_git.join("worktrees/task-1");
        let wt_dir = root.join("repo/.worktrees/task-1");
        fs::create_dir_all(&wt_gitdir).unwrap();
        fs::create_dir_all(&wt_dir).unwrap();
        fs::write(
            wt_dir.join(".git"),
            format!("gitdir: {}\n", wt_gitdir.display()),
        )
        .unwrap();
        fs::write(wt_gitdir.join("commondir"), "../..\n").unwrap();

        let detected = detect_git_dirs(&wt_dir);
        assert_eq!(detected, vec![main_git.canonicalize().unwrap()]);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn plan_masks_home_and_scopes_pi_sessions() {
        if find_bwrap().is_err() {
            return;
        }
        let root = temp_dir("plan");
        let fake_home = root.join("home");
        let ws = fake_home.join("projects/demo");
        let other_session = fake_home.join(".pi/agent/sessions/--home-other--");
        let secret_dir = fake_home.join("Dropbox");
        let ssh_dir = fake_home.join(".ssh");
        fs::create_dir_all(&ws).unwrap();
        fs::create_dir_all(&other_session).unwrap();
        fs::create_dir_all(&secret_dir).unwrap();
        fs::create_dir_all(&ssh_dir).unwrap();
        fs::write(ssh_dir.join("id_ed25519"), "PRIVATE").unwrap();
        fs::write(ssh_dir.join("known_hosts"), "github.com ssh-ed25519 AAAA\n").unwrap();

        let cfg = config::Config::default();
        let plan = JailPlan::build(&cfg, &ws, &fake_home, &JailOptions::default(), false).unwrap();

        let fake_home_real = fake_home.canonicalize().unwrap();
        let ws_real = ws.canonicalize().unwrap();

        // $HOME and ~/.pi/agent/sessions are masked behind tmpfs.
        assert!(plan.tmpfs_paths.contains(&fake_home_real));
        assert!(
            plan.tmpfs_paths
                .contains(&fake_home_real.join(".pi/agent/sessions"))
        );

        // Dropbox and private SSH key are never bound.
        assert!(!plan.ro_binds.iter().any(|p| p.ends_with("Dropbox")));
        assert!(!plan.rw_binds.iter().any(|p| p.ends_with("Dropbox")));
        assert!(!plan.ro_binds.iter().any(|p| p.ends_with("id_ed25519")));

        // known_hosts is RO; workspace and its own Pi session dir are RW.
        assert!(
            plan.ro_binds
                .contains(&fake_home_real.join(".ssh/known_hosts"))
        );
        assert!(plan.rw_binds.contains(&ws_real));
        let expected_pi_dir = fake_home_real
            .join(".pi/agent/sessions")
            .join(pi_session_dir_name(&ws_real));
        assert!(plan.rw_binds.contains(&expected_pi_dir));
        assert!(
            !plan
                .rw_binds
                .contains(&other_session.canonicalize().unwrap())
        );

        // Default cgroup is disabled (elastic RAM).
        assert!(plan.cgroup.is_none());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn live_bwrap_blocks_host_damage_and_allows_workspace_writes() {
        if find_bwrap().is_err() {
            return;
        }
        let root = temp_dir("live-bwrap");
        let fake_home = root.join("home");
        let ws = fake_home.join("projects/demo");
        let sibling = fake_home.join("projects/other");
        let vault = fake_home.join("Dropbox");
        let other_pi = fake_home.join(".pi/agent/sessions/--other--");
        fs::create_dir_all(&ws).unwrap();
        fs::create_dir_all(&sibling).unwrap();
        fs::create_dir_all(&vault).unwrap();
        fs::create_dir_all(&other_pi).unwrap();
        fs::write(sibling.join("keep.txt"), "safe-sibling").unwrap();
        fs::write(vault.join("secret.txt"), "safe-vault").unwrap();
        fs::write(other_pi.join("session.jsonl"), "safe-session").unwrap();

        let cfg = config::Config::default();
        let plan = JailPlan::build(&cfg, &ws, &fake_home, &JailOptions::default(), false).unwrap();

        let argv = vec![
            "/bin/sh".to_string(),
            "-c".to_string(),
            format!(
                "rm -rf {} {} {} 2>/dev/null || true; \
                 echo ok > created.txt; \
                 test ! -e {}; \
                 test ! -e {}; \
                 test ! -e {}",
                shell_quote(&vault.to_string_lossy()),
                shell_quote(&sibling.to_string_lossy()),
                shell_quote(&fake_home.join(".pi").to_string_lossy()),
                shell_quote(&vault.join("secret.txt").to_string_lossy()),
                shell_quote(&sibling.join("keep.txt").to_string_lossy()),
                shell_quote(&other_pi.join("session.jsonl").to_string_lossy()),
            ),
        ];
        let output = plan.build_command(&argv, false).output().unwrap();
        assert!(
            output.status.success(),
            "jail test script failed: stdout={} stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );

        // Workspace write persisted on host; all protected host files survived untouched!
        assert_eq!(
            fs::read_to_string(ws.join("created.txt")).unwrap().trim(),
            "ok"
        );
        assert_eq!(
            fs::read_to_string(sibling.join("keep.txt")).unwrap(),
            "safe-sibling"
        );
        assert_eq!(
            fs::read_to_string(vault.join("secret.txt")).unwrap(),
            "safe-vault"
        );
        assert_eq!(
            fs::read_to_string(other_pi.join("session.jsonl")).unwrap(),
            "safe-session"
        );

        let _ = fs::remove_dir_all(&root);
    }
}
