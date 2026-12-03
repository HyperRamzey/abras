//! Child-process plumbing for the ffmpeg stages.
//!
//! Both stages need one thing that is easy to get wrong: **stderr must be
//! drained continuously**, because a child that fills the 64 KiB stderr pipe
//! blocks, and a blocked ffmpeg looks like a hung render. Each [`Proc`]
//! therefore owns a stderr-reader thread and keeps only a bounded tail of it for
//! error messages.

use crate::error::{Error, Result};
use crate::probe::tail;
use std::ffi::OsStr;
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, ExitStatus, Stdio};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

const TAIL_BYTES: usize = 6 * 1024;

/// A running external command with piped data streams plus drained stderr.
pub struct Proc {
    name: &'static str,
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: Option<ChildStdout>,
    err: Arc<Mutex<Vec<u8>>>,
    err_reader: Option<JoinHandle<()>>,
    /// Exit status once the child has been reaped (by `finish` or `kill`).
    status: Option<ExitStatus>,
}

/// Drain a child's stderr on a helper thread into a bounded tail.
///
/// The handle is joined once the child has exited: the thread may still be copying the
/// last bytes, and those are the error message.
pub(crate) fn spawn_stderr_reader(
    name: &'static str,
    child: &mut Child,
    err: &Arc<Mutex<Vec<u8>>>,
) -> Option<JoinHandle<()>> {
    let pipe = child.stderr.take()?;
    let sink = err.clone();
    let what = name;
    std::thread::Builder::new()
        .name(format!("abras-{what}-stderr"))
        .spawn(move || drain_stderr(pipe, &sink))
        .ok()
}

/// Drain `pipe` into `sink` until EOF, keeping only a bounded tail.
///
/// A read interrupted by a signal (`ErrorKind::Interrupted`) is retried: treating it as
/// EOF would stop draining while the child keeps writing, and a full 64 KiB stderr pipe
/// blocks the child — the exact hang this module exists to prevent.
fn drain_stderr(mut pipe: impl Read, sink: &Arc<Mutex<Vec<u8>>>) {
    let retry_interrupted = !stderr_eintr_sabotage();
    let mut buf = [0u8; 4096];
    loop {
        match pipe.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                let mut s = sink.lock().unwrap_or_else(|e| e.into_inner());
                s.extend_from_slice(&buf[..n]);
                // keep a bounded tail
                if s.len() > TAIL_BYTES * 2 {
                    let cut = s.len() - TAIL_BYTES;
                    s.drain(..cut);
                }
            }
            Err(ref e) if retry_interrupted && e.kind() == std::io::ErrorKind::Interrupted => {
                continue;
            }
            Err(_) => break,
        }
    }
}

/// Sabotage leg: `ABRAS_SABOTAGE_CHILD_STDERR_EINTR=1` restores the pre-fix
/// break-on-any-error drain, so an interrupted read stops draining stderr.
#[cfg(test)]
fn stderr_eintr_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_CHILD_STDERR_EINTR").as_deref(),
            Ok("1") | Ok("true")
        )
    })
}

#[cfg(not(test))]
fn stderr_eintr_sabotage() -> bool {
    false
}

/// Sabotage leg: `ABRAS_SABOTAGE_CHILD_FINISH_DONE_OK=1` restores the pre-fix
/// early return that reported `Ok(())` for an already-reaped child, even after a
/// failure or a [`Proc::kill`].
#[cfg(test)]
fn finish_done_ok_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_CHILD_FINISH_DONE_OK").as_deref(),
            Ok("1") | Ok("true")
        )
    })
}

#[cfg(not(test))]
fn finish_done_ok_sabotage() -> bool {
    false
}

/// Keep a terminal's Ctrl-C away from the ffmpeg children. It reaches the whole
/// foreground process group, so the children used to die mid-write and the file failed
/// with a broken pipe, while abras itself is the one that knows how to stop: between
/// blocks, killing its children and removing the partial output.
fn detach_from_console_signals(cmd: &mut Command) {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        cmd.creation_flags(CREATE_NEW_PROCESS_GROUP);
    }
}

impl Proc {
    /// Spawn with stdout piped (a producer we read PCM from).
    ///
    /// Generic over the argument type rather than fixed to `String`, because a path
    /// argument must be able to arrive as raw bytes: [`crate::util::ffmpeg_path_arg`]
    /// hands back an `OsString`, and a `String`-only signature would force the caller
    /// through a lossy conversion, which is the exact thing that function exists to
    /// avoid. `&[String]` still fits, so nothing else has to change.
    pub fn spawn_reader<S: AsRef<OsStr>>(
        name: &'static str,
        bin: &Path,
        args: &[S],
    ) -> Result<Self> {
        let mut cmd = Command::new(bin);
        cmd.args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        Self::start(name, cmd, true, false)
    }

    /// Spawn with stdin piped (a consumer we write PCM to).
    pub fn spawn_writer<S: AsRef<OsStr>>(
        name: &'static str,
        bin: &Path,
        args: &[S],
    ) -> Result<Self> {
        let mut cmd = Command::new(bin);
        cmd.args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        Self::start(name, cmd, false, true)
    }

    fn start(name: &'static str, mut cmd: Command, out: bool, inp: bool) -> Result<Self> {
        // A stray FFREPORT in the environment would make ffmpeg write a report
        // file next to whatever it touches.
        cmd.env_remove("FFREPORT");
        detach_from_console_signals(&mut cmd);
        let mut child = cmd.spawn().map_err(|e| {
            Error::msg(format!(
                "could not start {} ({}) — install ffmpeg or set $ABRAS_FFMPEG: {e}",
                name,
                cmd.get_program().to_string_lossy()
            ))
        })?;
        let err = Arc::new(Mutex::new(Vec::new()));
        let err_reader = spawn_stderr_reader(name, &mut child, &err);
        let stdout = if out { child.stdout.take() } else { None };
        let stdin = if inp { child.stdin.take() } else { None };
        Ok(Self {
            name,
            child,
            stdin,
            stdout,
            err,
            err_reader,
            status: None,
        })
    }

    /// Read up to `buf.len()` bytes of PCM. `Ok(0)` means EOF.
    pub fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self.stdout.as_mut() {
            Some(p) => p.read(buf),
            None => Ok(0),
        }
    }

    pub fn write(&mut self, buf: &[u8]) -> std::io::Result<()> {
        match self.stdin.as_mut() {
            Some(p) => p.write_all(buf),
            None => Ok(()),
        }
    }

    /// Close our end of the pipe so the child sees EOF and finalizes the file.
    pub fn close_input(&mut self) {
        if let Some(mut s) = self.stdin.take() {
            let _ = s.flush();
        }
    }

    /// Finish and check the exit status.
    ///
    /// The stderr tail is copied into [`Error::ChildFailed`], not consumed, so
    /// [`Self::err_tail`] still works after a failure. Calling `finish` again after a
    /// failure or after [`Self::kill`] reports the same non-success; it never turns a
    /// dead child into `Ok`.
    pub fn finish(&mut self) -> Result<()> {
        if let Some(status) = self.status {
            // Sabotage leg: restore the pre-fix "already done means success" return.
            if finish_done_ok_sabotage() {
                return Ok(());
            }
            return self.report(status);
        }
        self.close_input();
        // Drop stdout too, or a producer never sees EOF.
        let _ = self.stdout.take();
        let status = self.child.wait().map_err(Error::Io)?;
        self.status = Some(status);
        self.join_err_reader();
        self.report(status)
    }

    fn report(&self, status: ExitStatus) -> Result<()> {
        if status.success() {
            return Ok(());
        }
        let msg = self.take_err();
        Err(Error::ChildFailed {
            stage: self.name,
            code: status.code().unwrap_or(-1),
            msg: if msg.trim().is_empty() {
                "(no message on stderr)".to_string()
            } else {
                msg
            },
        })
    }

    pub fn take_err(&self) -> String {
        let g = self.err.lock().unwrap_or_else(|e| e.into_inner());
        String::from_utf8_lossy(&g).into_owned()
    }

    pub fn err_tail(&self) -> String {
        let g = self.err.lock().unwrap_or_else(|e| e.into_inner());
        tail(&g, 800)
    }

    /// Kill the child and reap it. A later [`Self::finish`] reports the termination
    /// (non-success), not `Ok`.
    pub fn kill(&mut self) {
        if self.status.is_some() {
            return;
        }
        self.close_input();
        let _ = self.stdout.take();
        let _ = self.child.kill();
        if let Ok(status) = self.child.wait() {
            self.status = Some(status);
        }
        self.join_err_reader();
    }

    /// The child has exited, so its stderr reaches EOF and the reader returns.
    fn join_err_reader(&mut self) {
        if let Some(h) = self.err_reader.take() {
            let _ = h.join();
        }
    }
}

impl Drop for Proc {
    fn drop(&mut self) {
        // Never leave an orphan behind: a child still writing into a pipe we
        // dropped would block on a full pipe forever.
        self.kill();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::probe::Tools;

    /// The repo-wide `ABRAS_REQUIRE_*` rule: ffmpeg is a host tool, so a
    /// missing binary skips loudly by default and fails hard when the switch
    /// is set.
    fn require_ffmpeg_tests() -> bool {
        matches!(
            std::env::var("ABRAS_REQUIRE_FFMPEG_TESTS").as_deref(),
            Ok("1") | Ok("true")
        )
    }

    /// A usable ffmpeg, or `None` after printing why this test is skipping.
    fn ffmpeg_tools() -> Option<Tools> {
        let t = Tools::discover();
        if !t.is_usable() {
            if require_ffmpeg_tests() {
                panic!(
                    "ffmpeg is required but Tools::discover found none ({}); \
                     ABRAS_REQUIRE_FFMPEG_TESTS=1",
                    t.describe()
                );
            }
            eprintln!(
                "skipping: no ffmpeg ({}); set ABRAS_REQUIRE_FFMPEG_TESTS=1 to make this a failure",
                t.describe()
            );
            return None;
        }
        Some(t)
    }

    #[test]
    fn producer_reads_all_bytes() {
        let Some(t) = ffmpeg_tools() else {
            return;
        };
        let args: Vec<String> = [
            "-v",
            "error",
            "-nostdin",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=0.1",
            "-f",
            "f64le",
            "-c:a",
            "pcm_f64le",
            "-",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let mut p = Proc::spawn_reader("test", &t.ffmpeg, &args).unwrap();
        let mut got = Vec::new();
        let mut buf = [0u8; 9999];
        loop {
            let n = p.read(&mut buf).unwrap();
            if n == 0 {
                break;
            }
            got.extend_from_slice(&buf[..n]);
        }
        p.finish().unwrap();
        // 0.1 s @ 48 kHz mono f64
        assert_eq!(got.len(), (0.1 * 48000.0) as usize * 8);
    }

    #[test]
    fn failure_carries_stderr() {
        let Some(t) = ffmpeg_tools() else {
            return;
        };
        let args: Vec<String> = [
            "-v",
            "error",
            "-nostdin",
            "-i",
            "/nonexistent/nope.mka",
            "-f",
            "f64le",
            "-",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let mut p = Proc::spawn_reader("decode", &t.ffmpeg, &args).unwrap();
        let e = p.finish().unwrap_err();
        assert!(matches!(
            e,
            Error::ChildFailed {
                stage: "decode",
                ..
            }
        ));
        assert!(!e.to_string().is_empty());
    }

    /// A reader that is interrupted once, then yields its payload, then EOF.
    struct InterruptedOnce {
        calls: usize,
        data: &'static [u8],
    }

    impl Read for InterruptedOnce {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.calls += 1;
            match self.calls {
                1 => Err(std::io::Error::from(std::io::ErrorKind::Interrupted)),
                2 => {
                    let n = self.data.len().min(buf.len());
                    buf[..n].copy_from_slice(&self.data[..n]);
                    Ok(n)
                }
                _ => Ok(0),
            }
        }
    }

    #[test]
    fn stderr_drain_retries_an_interrupted_read() {
        let sink = Arc::new(Mutex::new(Vec::new()));
        drain_stderr(
            InterruptedOnce {
                calls: 0,
                data: b"late stderr message\n",
            },
            &sink,
        );
        let got = String::from_utf8_lossy(&sink.lock().unwrap()).into_owned();
        assert!(
            got.contains("late stderr message"),
            "the drain stopped at the interrupted read: {got:?}"
        );
    }

    /// A failing child that needs no ffmpeg: `/bin/sh` writes to stderr and exits 3.
    #[cfg(unix)]
    fn failing_child() -> Proc {
        Proc::spawn_reader(
            "test",
            Path::new("/bin/sh"),
            &["-c", "printf boom >&2; exit 3"],
        )
        .expect("spawn /bin/sh")
    }

    #[cfg(unix)]
    #[test]
    fn finish_repeats_the_failure_of_an_already_reaped_child() {
        let mut p = failing_child();
        let mut buf = [0u8; 64];
        while p.read(&mut buf).expect("read") != 0 {}
        let first = p.finish().unwrap_err();
        match &first {
            Error::ChildFailed { stage, code, msg } => {
                assert_eq!(*stage, "test");
                assert_eq!(*code, 3);
                assert!(msg.contains("boom"), "{msg}");
            }
            other => panic!("expected ChildFailed, got {other}"),
        }
        // Pre-fix this returned Ok(()) because the child had already been reaped.
        let second = p.finish().unwrap_err();
        match &second {
            Error::ChildFailed { code, msg, .. } => {
                assert_eq!(*code, 3);
                assert!(msg.contains("boom"), "{msg}");
            }
            other => panic!("expected ChildFailed, got {other}"),
        }
    }

    #[cfg(unix)]
    #[test]
    fn finish_after_kill_reports_the_termination() {
        let mut p = Proc::spawn_reader("test", Path::new("/bin/sh"), &["-c", "exec sleep 30"])
            .expect("spawn /bin/sh");
        p.kill();
        let e = p.finish().unwrap_err();
        assert!(
            matches!(&e, Error::ChildFailed { .. }),
            "kill + finish reported success: {e}"
        );
    }
}
