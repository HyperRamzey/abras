//! Real-daemon end-to-end tests for the GUI audio-host lifecycle (lane C).
//!
//! These tests spawn the shipping `abras-pipewire` through the production
//! `SystemHost`/`DaemonAudition` code, so they are `#[ignore]`d: they need a
//! built daemon (`ABRAS_PIPEWIRE_BIN`), a running PipeWire server, and a
//! preset-room build that takes minutes. Run them manually, with the audio
//! host muted:
//!
//! ```sh
//! ABRAS_PIPEWIRE_BIN=target/debug/abras-pipewire cargo test -p abras-gui \
//!   --test audition -- --ignored --nocapture --test-threads=1
//! ```
//!
//! The `#[path]` includes compile the production modules into this test crate
//! so a test drives the exact shipping code. Most of each module's public
//! surface is exercised by the GUI from `main.rs`, so unreferenced-API
//! warnings are expected here; each include carries the same
//! `#[cfg_attr(unix, allow(dead_code))]` allowance as `tests/playback.rs`, and
//! no production API is removed for a test's convenience.
#[cfg(unix)]
#[cfg_attr(unix, allow(dead_code))]
#[path = "../src/ipc.rs"]
mod ipc;

#[cfg(unix)]
#[cfg_attr(unix, allow(dead_code))]
#[path = "../src/playback.rs"]
mod playback;

#[cfg(unix)]
#[cfg_attr(unix, allow(dead_code))]
#[path = "../src/audition.rs"]
mod audition;

#[cfg(unix)]
mod e2e {
    use super::audition::{
        AuditionPair, AuditionPlayback, AuditionRefusal, DaemonAudition, HostLauncher, HostLease,
        SystemHost,
    };
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    /// Proves the readiness pre-check short-circuits the start: a real serving
    /// host must never reach `launch`.
    struct CountingHost {
        launches: AtomicUsize,
    }

    impl HostLauncher for CountingHost {
        fn launch(
            &self,
            _control: &Path,
            _bundle: Option<&Path>,
        ) -> Result<HostLease, AuditionRefusal> {
            self.launches.fetch_add(1, Ordering::SeqCst);
            Err(AuditionRefusal::HostStartFailed {
                detail: "the e2e must not launch while a host is serving".to_string(),
            })
        }

        fn stop(&self, _control: &Path, _lease: &HostLease) -> Result<(), AuditionRefusal> {
            Ok(())
        }
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("abras-e2e-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create the e2e scratch dir");
        dir
    }

    fn ready(path: &Path) -> bool {
        std::os::unix::net::UnixStream::connect(path).is_ok()
    }

    fn wait_ready(path: &Path, wait: Duration) -> bool {
        let deadline = Instant::now() + wait;
        while Instant::now() < deadline {
            if ready(path) {
                return true;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        false
    }

    /// Wait until `path` accepts a connect, returning the elapsed time since
    /// `since`. A connect against a `SocketReservation` completes into the
    /// listen backlog before the server accepts, which is exactly the
    /// bind-early property under measurement.
    fn wait_connect(path: &Path, wait: Duration, since: Instant) -> Option<u128> {
        let deadline = Instant::now() + wait;
        while Instant::now() < deadline {
            if ready(path) {
                return Some(since.elapsed().as_millis());
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        None
    }

    fn bin() -> PathBuf {
        std::env::var_os("ABRAS_PIPEWIRE_BIN")
            .map(PathBuf::from)
            .expect("ABRAS_PIPEWIRE_BIN must name the built abras-pipewire")
    }

    /// A daemon-valid `abras-profile/2` bundle. It carries no room, so this
    /// lifecycle leg measures only the bare start/bind and stays independent
    /// of the preset-room build measured by the other legs.
    fn write_bundle(dir: &Path) -> PathBuf {
        let path = dir.join("profile.json");
        std::fs::write(
            &path,
            r#"{"schema":"abras-profile/2","engine":{"mode":"plus","plus_cfg":{},"layout":"stereo"}}"#,
        )
        .expect("write the e2e bundle");
        path
    }

    /// The same bundle with a preset room: the daemon synthesizes the room
    /// kernel bank before it starts answering (measured 159,149 ms contended
    /// for musikverein on 2026-12-05, 120.7 s on an earlier run).
    fn write_preset_bundle(dir: &Path) -> PathBuf {
        let path = dir.join("preset.json");
        std::fs::write(
            &path,
            r#"{"schema":"abras-profile/2","engine":{"mode":"plus","plus_cfg":{},"layout":"stereo"},"room":{"preset":"musikverein"}}"#,
        )
        .expect("write the preset-room e2e bundle");
        path
    }

    /// The exact stop line the GUI sends; returns the reply line.
    fn send_shutdown(control: &Path) -> String {
        use std::io::{BufRead, BufReader, Write};
        let mut stream =
            std::os::unix::net::UnixStream::connect(control).expect("connect the control socket");
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .expect("read timeout");
        stream
            .write_all(b"{\"v\":1,\"id\":0,\"cmd\":\"shutdown\"}\n")
            .expect("write the shutdown line");
        let mut line = String::new();
        BufReader::new(stream)
            .read_line(&mut line)
            .expect("read the shutdown reply");
        line
    }

    fn reap(mut child: std::process::Child, control: &Path) {
        let _ = send_shutdown(control);
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            if child
                .try_wait()
                .expect("poll the external daemon")
                .is_some()
            {
                return;
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                return;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// Send one v1 `state` line on `control` and read its reply, returning the
    /// reply (if any) and the elapsed time since `since`. The connection may
    /// sit in the reservation's backlog for the whole room build: that is the
    /// measurement.
    fn request_state(control: &Path, since: Instant) -> (Option<String>, u128) {
        use std::io::{BufRead, BufReader, Write};
        let Ok(mut stream) = std::os::unix::net::UnixStream::connect(control) else {
            return (None, since.elapsed().as_millis());
        };
        let _ = stream.set_read_timeout(Some(Duration::from_secs(300)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
        if stream
            .write_all(b"{\"v\":1,\"id\":1,\"cmd\":\"state\"}\n")
            .is_err()
        {
            return (None, since.elapsed().as_millis());
        }
        let mut line = String::new();
        let replied =
            BufReader::new(stream).read_line(&mut line).is_ok() && !line.trim().is_empty();
        (replied.then_some(line), since.elapsed().as_millis())
    }

    /// Stop any host this window still owns when a test unwinds, so a failing
    /// leg (notably the sabotage leg) cannot leave a daemon building a room.
    struct StopHostOnDrop<'a>(&'a DaemonAudition);

    impl Drop for StopHostOnDrop<'_> {
        fn drop(&mut self) {
            let _ = self.0.stop_host();
        }
    }

    /// Poll `take_error` until the worker reports something or `budget` runs
    /// out: a failed start or a dead stream is discovered asynchronously.
    fn wait_for_error(audition: &DaemonAudition, budget: Duration) -> Option<String> {
        let deadline = Instant::now() + budget;
        while Instant::now() < deadline {
            if let Some(reported) = audition.take_error() {
                return Some(reported);
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        None
    }

    /// Poll until the worker has taken the trial and finished it, returning the
    /// elapsed time when it went idle. The worker is busy for the whole
    /// readiness wait, so idle-after-busy is the completion signal.
    fn wait_for_trial(
        audition: &DaemonAudition,
        since: Instant,
        budget: Duration,
    ) -> Result<u128, String> {
        let deadline = Instant::now() + budget;
        let mut busy_at = None;
        while Instant::now() < deadline {
            if let Some(error) = audition.take_error() {
                return Err(error);
            }
            if audition.is_idle() {
                if busy_at.is_some() {
                    return Ok(since.elapsed().as_millis());
                }
            } else {
                busy_at = Some(Instant::now());
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        Err(format!(
            "the trial did not finish within {} ms",
            budget.as_millis()
        ))
    }

    /// Owned host: the production `SystemHost` spawns the real daemon with the
    /// bundle and the GUI argv. `ensure_host_with_bundle` must return without
    /// waiting for the bind (the wait lives on the worker), the PCM plane must
    /// then serve, and `stop_host` must end the daemon through the `shutdown`
    /// verb well inside the 2 s kill-backstop window.
    #[ignore = "spawns the real abras-pipewire daemon"]
    #[test]
    fn owned_host_stops_through_the_shutdown_verb() {
        let dir = temp_dir("owned");
        let control = dir.join("abras-pipewire.sock");
        let pcm = crate::playback::pcm_socket_path(&control);
        let bundle = write_bundle(&dir);
        let audition = DaemonAudition::with_launcher(Arc::new(SystemHost));
        audition.set_endpoint(Some(control.clone()), false, 48_000);
        let requested = Instant::now();
        audition
            .ensure_host_with_bundle(Some(&bundle))
            .expect("the real bundle host start request is accepted");
        let _guard = StopHostOnDrop(&audition);
        let request_ms = requested.elapsed().as_millis();
        assert!(
            request_ms < 500,
            "the start request must not block the caller on the bind, took {request_ms} ms"
        );
        assert!(
            wait_ready(&pcm, Duration::from_secs(10)),
            "the PCM plane must serve within 10 s of the start request"
        );
        let bind_ms = requested.elapsed().as_millis();
        assert!(audition.owns_host(), "a launched host is owned");

        let stop_started = Instant::now();
        audition.stop_host().expect("the owned real host must stop");
        let stop_ms = stop_started.elapsed().as_millis();
        assert!(
            !audition.owns_host(),
            "a successful stop releases the lease"
        );
        assert!(
            stop_ms < 2_000,
            "the shutdown verb must exit the daemon before the 2 s kill backstop, took {stop_ms} ms"
        );
        assert!(
            !control.exists(),
            "the stopped daemon must unlink its control socket"
        );
        assert!(
            !pcm.exists(),
            "the stopped daemon must unlink its PCM socket"
        );
        assert_eq!(
            audition.stop_host(),
            Err(AuditionRefusal::NotOwned),
            "a second stop has no lease"
        );
        println!(
            "E2E owned: request {request_ms} ms, bind {bind_ms} ms, stop {stop_ms} ms, sockets gone"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Un-owned host: a daemon started outside this window serves the PCM
    /// plane, so `ensure_host_with_bundle` must not launch and `stop_host`
    /// must refuse with `NotOwned` instead of killing it.
    #[ignore = "spawns the real abras-pipewire daemon"]
    #[test]
    fn unowned_real_host_is_refused_with_not_owned() {
        let dir = temp_dir("foreign");
        let control = dir.join("abras-pipewire.sock");
        let pcm = crate::playback::pcm_socket_path(&control);
        let child = std::process::Command::new(bin())
            .arg("--connect")
            .arg("--ipc-socket")
            .arg(&control)
            .arg("--idle-exit-secs")
            .arg("10")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("spawn the external daemon");
        assert!(
            wait_ready(&pcm, Duration::from_secs(8)),
            "the external daemon never bound its PCM plane"
        );

        let host = Arc::new(CountingHost {
            launches: AtomicUsize::new(0),
        });
        let audition = DaemonAudition::with_launcher(host.clone());
        audition.set_endpoint(Some(control.clone()), true, 48_000);
        audition
            .ensure_host_with_bundle(None)
            .expect("a serving host needs no start");
        assert_eq!(
            host.launches.load(Ordering::SeqCst),
            0,
            "the readiness pre-check must not reach launch"
        );
        assert!(!audition.owns_host(), "an external host is not owned");
        assert_eq!(
            audition.stop_host(),
            Err(AuditionRefusal::NotOwned),
            "Stop must refuse a host this window did not start"
        );
        assert!(
            ready(&pcm),
            "the refusal must leave the external host running"
        );

        reap(child, &control);
        println!("E2E foreign: NotOwned, host left running until the harness reaped it");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Preset-room bundle timeline, measured from the start request:
    /// `control`/`pcm` = first successful connect (the reservations are bound
    /// before the room build), `handshake` = a `PcmSender::connect` attempted
    /// while the build still owns the server, `state` = the first v1 reply
    /// (the server starts only after the build, so this is build completion),
    /// `stop` = the kept lease's `stop_host`.
    #[ignore = "spawns the real abras-pipewire daemon and builds a preset room"]
    #[test]
    fn preset_room_bind_timeline() {
        let dir = temp_dir("preset-timeline");
        let control = dir.join("abras-pipewire.sock");
        let pcm = crate::playback::pcm_socket_path(&control);
        let bundle = write_preset_bundle(&dir);
        let audition = DaemonAudition::with_launcher(Arc::new(SystemHost));
        audition.set_endpoint(Some(control.clone()), false, 48_000);
        let t0 = Instant::now();
        audition
            .ensure_host_with_bundle(Some(&bundle))
            .expect("the preset-room start request is accepted");
        let _guard = StopHostOnDrop(&audition);
        let request_ms = t0.elapsed().as_millis();
        let t_control = wait_connect(&control, Duration::from_secs(15), t0);
        let t_pcm = wait_connect(&pcm, Duration::from_secs(15), t0);
        let handshake_ok = crate::playback::PcmSender::connect(&control, 48_000).is_ok();
        let handshake_ms = t0.elapsed().as_millis();
        let (reply, t_state) = request_state(&control, t0);
        let stop_started = Instant::now();
        let stop = audition.stop_host();
        let stop_ms = stop_started.elapsed().as_millis();
        println!(
            "E2E preset timeline: request {request_ms} ms, control {t_control:?} ms, \
             pcm {t_pcm:?} ms, handshake_ok {handshake_ok} at {handshake_ms} ms, \
             state reply {} at {t_state} ms, stop {stop:?} in {stop_ms} ms",
            reply.is_some()
        );
        assert!(
            t_control.is_some(),
            "the control reservation never accepted a connect"
        );
        assert!(
            t_pcm.is_some(),
            "the PCM reservation never accepted a connect"
        );
        let reply = reply.expect("the server must answer `state` once the room build completes");
        assert!(
            reply.trim_start().starts_with('{') && reply.contains("\"state\""),
            "the state reply is a v1 line carrying state: {reply}"
        );
        assert_eq!(stop, Ok(()), "the kept lease stops the daemon");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A 300 s budget covers the measured preset-room build (159,149 ms
    /// contended). The trial must be accepted at once, wait on the worker, and
    /// then play on the very session that completed the handshake: one trial,
    /// one PCM session. `stop_host` must end the daemon through the shutdown
    /// verb once it serves.
    #[ignore = "spawns the real abras-pipewire daemon and builds a preset room"]
    #[test]
    fn preset_room_trial_plays_with_a_full_budget() {
        let dir = temp_dir("preset-budget-ok");
        let control = dir.join("abras-pipewire.sock");
        let bundle = write_preset_bundle(&dir);
        let audition =
            DaemonAudition::with_launcher_and_wait(Arc::new(SystemHost), Duration::from_secs(300));
        audition.set_endpoint(Some(control), false, 48_000);
        let t0 = Instant::now();
        audition
            .ensure_host_with_bundle(Some(&bundle))
            .expect("the preset-room start request is accepted");
        let _guard = StopHostOnDrop(&audition);
        audition
            .present(AuditionPair::CanalPeak { gain_db: 0.0 })
            .expect("the trial is enqueued");
        assert!(
            t0.elapsed() < Duration::from_millis(500),
            "the trial press must not block the caller: {:?}",
            t0.elapsed()
        );
        let played = wait_for_trial(&audition, t0, Duration::from_secs(300));
        let elapsed = t0.elapsed().as_millis();
        let stop = audition.stop_host();
        let played = played.expect("the trial must play once the room build completes");
        assert_eq!(stop, Ok(()), "the shipped stop must end the daemon");
        println!(
            "E2E preset budget: played at {played} ms (checked at {elapsed} ms), stop {stop:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A 5 s budget expires long before the measured preset-room build. The
    /// failure must be the typed start failure reported by the worker (never a
    /// transport refusal), the lease must stay with this window, and Stop must
    /// reach the still-building child through the kill backstop.
    ///
    /// SABOTAGE `ABRAS_SABOTAGE_AUDIBLE_BARE_CONNECT_READY=1` restores
    /// bare-connect readiness, so the worker streams against the unserved
    /// reservation and reports a transport refusal: this leg goes red.
    #[ignore = "spawns the real abras-pipewire daemon and starts a preset room build"]
    #[test]
    fn trial_during_a_build_fails_typed_with_a_short_budget() {
        let dir = temp_dir("preset-budget-short");
        let control = dir.join("abras-pipewire.sock");
        let bundle = write_preset_bundle(&dir);
        let audition =
            DaemonAudition::with_launcher_and_wait(Arc::new(SystemHost), Duration::from_secs(5));
        audition.set_endpoint(Some(control), false, 48_000);
        let t0 = Instant::now();
        audition
            .ensure_host_with_bundle(Some(&bundle))
            .expect("the preset-room start request is accepted");
        let _guard = StopHostOnDrop(&audition);
        audition
            .present(AuditionPair::CanalPeak { gain_db: 0.0 })
            .expect("the trial is enqueued");
        let error = wait_for_error(&audition, Duration::from_secs(15))
            .expect("the worker must report the expired start budget");
        let waited_ms = t0.elapsed().as_millis();
        assert!(
            error.contains("did not answer a PCM handshake"),
            "the failure must be the typed start failure: {error}"
        );
        assert!(
            !error.contains("A/B stream"),
            "a bare connect is not readiness: {error}"
        );
        assert!(
            audition.owns_host(),
            "the still-building child must stay leased"
        );
        let stop = audition.stop_host();
        assert_eq!(stop, Ok(()), "Stop must reach the still-building child");
        println!("E2E preset short budget: failed typed after {waited_ms} ms; stop {stop:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
