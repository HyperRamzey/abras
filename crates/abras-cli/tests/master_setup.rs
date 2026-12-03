//! End-to-end tests for `scripts/master-setup.sh`.
//!
//! The success path builds and installs, so these tests exercise the parts that
//! can run safely: the full dry-run plan, the injected-verifier failure that
//! must stop the setup before any install, and usage/hint behaviour.
//!
//! Sabotage legs:
//!   * make the verifier-failure branch return 0 -> `injected_verifier_failure...` red
//!   * let dry-run create the prefix/log directories -> `dry_run...` red
//!   * drop the `--head-mesh` from the unit ExecStart -> `capture` test red

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn script() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates/")
        .parent()
        .expect("repo root")
        .join("scripts/master-setup.sh")
}

/// A scratch directory removed on drop. Unique per test tag.
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("abras-master-setup-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create scratch dir");
        Self { path }
    }

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }

    fn str_join(&self, name: &str) -> String {
        self.join(name).display().to_string()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn run_script(args: &[&str], envs: &[(&str, String)]) -> Output {
    let mut command = Command::new("bash");
    command.arg(script()).args(args);
    // Host settings that would change the planned commands or the default
    // paths must not leak into the tests.
    for key in [
        "ABRAS_INSTALL_DIR",
        "ABRAS_MASTER_SETUP_SKIP_BUILD",
        "ABRAS_MASTER_SETUP_VERIFY_BIN",
        "ABRAS_MASTER_SETUP_LOG_DIR",
        "CARGO_TARGET_DIR",
    ] {
        command.env_remove(key);
    }
    for (key, value) in envs {
        command.env(key, value.as_str());
    }
    command.output().expect("run master-setup.sh")
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).to_string()
}

fn write_exe(path: &Path, body: &str) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
    std::fs::write(path, body).expect("write fake tool");
    let mut permissions = std::fs::metadata(path).expect("meta").permissions();
    permissions.set_mode(0o755);
    std::fs::set_permissions(path, permissions).expect("chmod");
}

/// The 14 groups `scripts/release.sh` and `scripts/master-setup.sh` require
/// `abras-verify --help` to advertise.
const VERIFY_GROUPS: &str = "contraction asm acoustics cochlea localization blackwell ntt \
                             bem scan mastering coloration ballistic docs cuda";

/// A fake verifier that advertises every release group on `--help` and exits
/// with `require_all_exit` otherwise. The gate calls `--help` first, so a
/// `/bin/true` stub is rejected before `--require-all` can run.
fn fake_verify_script(require_all_exit: i32) -> String {
    format!(
        "#!/bin/sh\nif [ \"$1\" = --help ]; then\n  echo 'groups: {VERIFY_GROUPS}'\n  exit 0\nfi\nexit {require_all_exit}\n"
    )
}

/// Sabotage switches accept only an explicit affirmative (`1` or `true`);
/// `0`, `false`, empty, or an unset variable leaves the leg disarmed.
fn sabotage_flag(name: &str) -> bool {
    matches!(
        std::env::var(name).ok().as_deref(),
        Some("1") | Some("true")
    )
}

fn assert_ordered(haystack: &str, needles: &[&str]) {
    let mut at = 0;
    for needle in needles {
        let found = haystack[at..]
            .find(needle)
            .unwrap_or_else(|| panic!("missing {needle:?} after byte {at} in:\n{haystack}"));
        at += found + needle.len();
    }
}

#[test]
fn dry_run_plans_every_step_and_changes_nothing() {
    let tmp = TempDir::new("dry");
    let args = [
        "--dry-run",
        "--yes",
        "--cuda",
        "off",
        "--prefix",
        &tmp.str_join("prefix"),
    ];
    let envs = [
        ("XDG_CONFIG_HOME", tmp.str_join("config")),
        ("XDG_CACHE_HOME", tmp.str_join("cache")),
        ("ABRAS_MASTER_SETUP_LOG_DIR", tmp.str_join("logs")),
    ];
    let output = run_script(&args, &envs);
    assert!(
        output.status.success(),
        "dry-run failed: {}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    let plan = stdout(&output);
    assert_ordered(
        &plan,
        &[
            "== [1/9] preflight",
            "== [2/9] detect GPU acceleration",
            "== [3/9] optimized build",
            "== [4/9] numerical contract",
            "== [5/9] install into",
            "== [6/9] daemon unit",
            "== [7/9] first-run profile",
            "== [8/9] start daemon",
            "== [9/9] ready",
        ],
    );
    assert!(plan.contains("WOULD cargo build --release --locked"));
    assert!(
        !plan.contains("--features cuda"),
        "CPU dry-run must not enable the CUDA feature:\n{plan}"
    );
    assert!(plan.contains("WOULD install -m 0755"));
    assert!(plan.contains("WOULD write"), "missing unit plan:\n{plan}");
    assert!(plan.contains("--profile-save"));

    // The plan must not have created anything, including the log directory.
    for directory in ["prefix", "config", "cache", "logs"] {
        assert!(!tmp.join(directory).exists(), "dry-run created {directory}");
    }

    // Deterministic: no timestamps or host-dependent values in the plan.
    let again = run_script(&args, &envs);
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&again.stdout)
    );
}

#[test]
fn dry_run_with_capture_plans_the_scan_and_a_head_mesh_unit() {
    let tmp = TempDir::new("capture");
    let capture = tmp.join("capture");
    std::fs::create_dir_all(&capture).expect("capture dir");
    let args = [
        "--dry-run",
        "--yes",
        "--cuda",
        "off",
        "--prefix",
        &tmp.str_join("prefix"),
        "--capture",
        capture.to_str().expect("utf8 path"),
    ];
    let envs = [
        ("XDG_CONFIG_HOME", tmp.str_join("config")),
        ("XDG_CACHE_HOME", tmp.str_join("cache")),
        ("ABRAS_MASTER_SETUP_LOG_DIR", tmp.str_join("logs")),
    ];
    let output = run_script(&args, &envs);
    assert!(
        output.status.success(),
        "dry-run failed: {}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    let plan = stdout(&output);
    assert!(
        plan.contains("WOULD ") && plan.contains("abras-scan --burst"),
        "missing scan step:\n{plan}"
    );
    let exec_line = plan
        .lines()
        .find(|line| line.contains("ExecStart="))
        .expect("unit ExecStart line");
    assert!(
        exec_line.contains("--head-mesh") && exec_line.contains("abras-setup/head.obj"),
        "unit ExecStart must use the scanned mesh: {exec_line}"
    );
    for directory in ["prefix", "config", "cache", "logs"] {
        assert!(!tmp.join(directory).exists(), "dry-run created {directory}");
    }
}

#[test]
fn injected_verifier_failure_stops_before_install() {
    let tmp = TempDir::new("verify-fail");
    let args = [
        "--yes",
        "--cuda",
        "off",
        "--prefix",
        &tmp.str_join("prefix"),
    ];
    // The gate must pass (all 14 groups advertised) so this leg exercises a
    // verifier that fails during --require-all, not a stub rejected by --help.
    let verifier = tmp.join("fake-abras-verify");
    write_exe(&verifier, &fake_verify_script(1));
    let envs = [
        ("ABRAS_MASTER_SETUP_SKIP_BUILD", "1".to_string()),
        (
            "ABRAS_MASTER_SETUP_VERIFY_BIN",
            verifier.display().to_string(),
        ),
        ("ABRAS_MASTER_SETUP_LOG_DIR", tmp.str_join("logs")),
        ("XDG_CONFIG_HOME", tmp.str_join("config")),
        ("XDG_CACHE_HOME", tmp.str_join("cache")),
    ];
    let output = run_script(&args, &envs);
    assert!(
        !output.status.success(),
        "a failing verifier must make master-setup exit non-zero (got {:?})",
        output.status
    );
    let out = stdout(&output);
    assert!(out.contains("== [4/9]"), "verify step did not run:\n{out}");
    assert!(
        !out.contains("== [5/9]"),
        "install ran after a failed verify:\n{out}"
    );
    assert!(
        !out.contains("ready"),
        "reported ready after a failure:\n{out}"
    );
    assert!(!tmp.join("prefix").exists(), "binaries were installed");
    assert!(!tmp.join("config").exists(), "daemon unit was written");
    assert!(!tmp.join("cache").exists(), "profile cache was written");
    let status = std::fs::read_to_string(tmp.join("logs/verify.status")).expect("verify.status");
    assert!(
        status.contains("verify exit=1"),
        "unexpected verify.status: {status}"
    );
}

#[test]
fn mcp_hint_prints_a_client_config_without_running_setup() {
    let output = run_script(&["--mcp-hint", "--prefix", "/opt/abras"], &[]);
    assert!(output.status.success(), "{}", output.status);
    let hint = stdout(&output);
    assert!(
        hint.contains("\"command\": \"/opt/abras/abras-mcp\""),
        "{hint}"
    );
    assert!(hint.contains("\"args\": [\"--repo\""), "{hint}");
    assert!(
        !hint.contains("== [1/9]"),
        "the hint ran the setup:\n{hint}"
    );
}

#[test]
fn unknown_arguments_are_usage_errors() {
    let output = run_script(&["--not-a-flag"], &[]);
    assert_eq!(output.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("unknown argument"),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// `--cuda on` must plan the CUDA feature on a host with a device and must be
/// refused cleanly on a host without one. The GPU branch used to return
/// immediately, leaving the test green on exactly the hosts where CUDA is
/// actually available.
///
/// Sabotage leg: `ABRAS_SABOTAGE_MASTER_SETUP_GPU_PLAN=1` expects the CPU plan
/// on a GPU host, so the real GPU plan (which enables CUDA) turns it red.
#[test]
fn cuda_on_plans_cuda_with_a_device_and_refuses_without_one() {
    let tmp = TempDir::new("cuda-on");
    let prefix = tmp.str_join("prefix");
    let args = ["--dry-run", "--yes", "--cuda", "on", "--prefix", &prefix];
    let envs = [
        ("XDG_CONFIG_HOME", tmp.str_join("config")),
        ("XDG_CACHE_HOME", tmp.str_join("cache")),
        ("ABRAS_MASTER_SETUP_LOG_DIR", tmp.str_join("logs")),
    ];
    let gpu = Command::new("sh")
        .args([
            "-c",
            "command -v nvcc >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1",
        ])
        .status()
        .map(|status| status.success())
        .unwrap_or(false);

    if gpu {
        let output = run_script(&args, &envs);
        assert!(
            output.status.success(),
            "--cuda on must plan on a GPU host: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let plan = stdout(&output);
        if sabotage_flag("ABRAS_SABOTAGE_MASTER_SETUP_GPU_PLAN") {
            assert!(
                !plan.contains("--features cuda"),
                "sabotage leg: the real GPU plan still enables CUDA:\n{plan}"
            );
        } else {
            assert!(
                plan.contains("--features cuda"),
                "the GPU dry-run must enable the CUDA feature:\n{plan}"
            );
        }
        for directory in ["prefix", "config", "cache", "logs"] {
            assert!(!tmp.join(directory).exists(), "dry-run created {directory}");
        }
        return;
    }

    let output = run_script(&args, &envs);
    assert_eq!(output.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("--cuda on"),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(!Path::new(&prefix).exists());
}

/// End-to-end sandbox run: fake `cargo`/`systemctl` and fake binaries in a
/// temporary tree, so the whole pipeline executes without building or touching
/// the live systemd session. The first run must print `ready`; the second must
/// replace the install and keep a backup of everything it replaced.
#[test]
fn full_setup_runs_end_to_end_in_a_sandbox_and_is_idempotent() {
    let tmp = TempDir::new("e2e");
    let prefix = tmp.join("prefix");
    let config = tmp.str_join("config");
    let cache = tmp.str_join("cache");
    let logs = tmp.str_join("logs");
    let target = tmp.join("target").join("release");
    let fake_bin = tmp.join("fake-bin");

    write_exe(&fake_bin.join("cargo"), "#!/bin/sh\nexit 0\n");
    write_exe(
        &fake_bin.join("systemctl"),
        "#!/bin/sh\n[ \"$1\" = --user ] && [ \"$2\" = is-active ] && exit 3\nexit 0\n",
    );
    let verifier = fake_bin.join("abras-verify");
    write_exe(&verifier, &fake_verify_script(0));
    // The installed abras must answer --version and write the profile bundle.
    let abras = concat!(
        "#!/bin/sh\n",
        "for arg in \"$@\"; do [ \"$arg\" = --version ] && { echo 'abras 0.5.0-beta.1 (fake)'; exit 0; }; done\n",
        "prev=\n",
        "for arg in \"$@\"; do\n",
        "  [ \"$prev\" = --profile-save ] && { echo '{}' > \"$arg\"; exit 0; }\n",
        "  prev=$arg\n",
        "done\n",
        "exit 0\n",
    );
    for bin in [
        "abras",
        "abras-scan",
        "abras-gui",
        "abras-pipewire",
        "abras-mcp",
    ] {
        let body = if bin == "abras" {
            abras
        } else {
            "#!/bin/sh\nexit 0\n"
        };
        write_exe(&target.join(bin), body);
    }

    let path = format!(
        "{}:{}",
        fake_bin.display(),
        std::env::var("PATH").unwrap_or_default()
    );
    let args = [
        "--yes",
        "--cuda",
        "off",
        "--prefix",
        &tmp.str_join("prefix"),
    ];
    let envs = [
        ("PATH", path),
        ("CARGO_TARGET_DIR", tmp.join("target").display().to_string()),
        ("XDG_CONFIG_HOME", config.clone()),
        ("XDG_CACHE_HOME", cache),
        ("ABRAS_MASTER_SETUP_LOG_DIR", logs.clone()),
        (
            "ABRAS_MASTER_SETUP_VERIFY_BIN",
            verifier.display().to_string(),
        ),
    ];

    let first = run_script(&args, &envs);
    let out = stdout(&first);
    assert!(
        first.status.success(),
        "setup failed: {}\nstdout:\n{out}\nstderr:\n{}",
        first.status,
        String::from_utf8_lossy(&first.stderr)
    );
    assert!(
        out.contains("ready: ABRAS 0.5.0-beta.1 installed in"),
        "{out}"
    );
    for bin in [
        "abras",
        "abras-scan",
        "abras-gui",
        "abras-pipewire",
        "abras-mcp",
    ] {
        assert!(prefix.join(bin).is_file(), "{bin} was not installed");
    }
    let unit_path = Path::new(&config).join("systemd/user/abras-pipewire.service");
    let unit = std::fs::read_to_string(&unit_path).expect("unit file");
    assert!(
        unit.contains(&format!(
            "ExecStart={}/abras-pipewire --connect --layout stereo",
            prefix.display()
        )),
        "unit ExecStart:\n{unit}"
    );
    assert!(
        Path::new(&config).join("abras/profile.json").is_file(),
        "profile bundle missing"
    );
    let verify_status = std::fs::read_to_string(Path::new(&logs).join("verify.status")).unwrap();
    assert!(verify_status.contains("verify exit=0"), "{verify_status}");
    assert!(Path::new(&logs).join("commands.log").is_file());

    // Idempotent: a rerun replaces the install and keeps a backup of each file.
    let second = run_script(&args, &envs);
    assert!(
        second.status.success(),
        "rerun failed: {}",
        String::from_utf8_lossy(&second.stderr)
    );
    let backups = std::fs::read_dir(&prefix)
        .unwrap()
        .filter_map(Result::ok)
        .filter(|entry| {
            let name = entry.file_name().to_string_lossy().to_string();
            name.contains(".pre-") && name.ends_with(".bak")
        })
        .count();
    assert_eq!(
        backups, 5,
        "every installed binary must be backed up on rerun"
    );
    let unit_backups = std::fs::read_dir(unit_path.parent().expect("unit dir"))
        .unwrap()
        .filter_map(Result::ok)
        .filter(|entry| {
            entry
                .file_name()
                .to_string_lossy()
                .starts_with("abras-pipewire.service.pre-")
        })
        .count();
    assert!(unit_backups >= 1, "the replaced unit must be backed up");
}
