//! Portable byte-stream transport behind one trait.
//!
//! Unix (the production Linux path) is a thin wrapper over
//! `std::os::unix::net::UnixStream`. Windows is [`PipeTransport`], the
//! `interprocess` crate's local-socket stream over a named pipe: the same
//! `Read`/`Write` byte stream, with `read` normalizing the Windows
//! broken-pipe errors to `Ok(0)` so every line/frame reader keeps Unix EOF
//! semantics. The same [`PipeTransport`] source is compiled into the Linux
//! test build through a dev-dependency, so the loopback tests exercise the
//! exact code the Windows plugin runs (interprocess local sockets are Unix
//! domain sockets there).
//!
//! A target with neither a Unix socket nor a Windows pipe keeps a stub that
//! refuses with [`std::io::ErrorKind::Unsupported`] instead of pretending to
//! connect: a shell fails loudly rather than passing dry audio as if a daemon
//! were attached.
//!
//! The wire is unchanged by the backend: newline-terminated JSON lines and
//! `ABR1` frames are byte streams, and `interprocess` adds no framing.

use std::io::{self, Read, Write};
// Used by `connect` on every platform; the per-platform `imp` modules import
// their own copy where they need it.
use std::path::{Path, PathBuf};
use std::time::Duration;

/// A connected, byte-oriented transport.
///
/// `dyn Transport` also implements its `Read`/`Write` supertraits, so a shell
/// can own a `Box<dyn Transport>` and hand `&mut *transport` to code written
/// against `Read + Write`.
pub trait Transport: Read + Write + Send {
    /// Close both directions. Repeated calls are permitted to fail.
    fn shutdown(&self) -> io::Result<()>;

    /// Set the timeout a blocking [`Read`] waits for data.
    ///
    /// `None` restores an unbounded wait. A timeout surfaces as
    /// [`std::io::ErrorKind::WouldBlock`] on Unix and
    /// [`std::io::ErrorKind::TimedOut`] on Windows; callers treat both as
    /// "no data yet".
    fn set_read_timeout(&self, timeout: Option<Duration>) -> io::Result<()>;

    /// Set the timeout a blocking [`Write`] waits for buffer space.
    fn set_write_timeout(&self, timeout: Option<Duration>) -> io::Result<()>;

    /// Toggle nonblocking I/O. Nonblocking reads return
    /// [`std::io::ErrorKind::WouldBlock`] when no data is available.
    fn set_nonblocking(&self, nonblocking: bool) -> io::Result<()>;
}

#[cfg(unix)]
mod imp {
    use super::Transport;
    use std::io::{self, Read, Write};
    use std::os::unix::net::UnixStream;
    use std::path::Path;
    use std::time::Duration;

    /// Unix-socket implementation of [`Transport`].
    #[derive(Debug)]
    pub struct LocalTransport {
        stream: UnixStream,
    }

    impl LocalTransport {
        /// Connect to a listening Unix socket.
        pub fn connect(path: &Path) -> io::Result<Self> {
            Ok(Self {
                stream: UnixStream::connect(path)?,
            })
        }

        /// Adopt an already-connected stream; [`Self::pair`] builds on it.
        fn from_stream(stream: UnixStream) -> Self {
            Self { stream }
        }

        /// An in-process connected pair, for transport tests and the mock
        /// plugin client.
        pub fn pair() -> io::Result<(Self, Self)> {
            let (a, b) = UnixStream::pair()?;
            Ok((Self::from_stream(a), Self::from_stream(b)))
        }

        pub fn set_read_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
            self.stream.set_read_timeout(timeout)
        }

        pub fn set_write_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
            self.stream.set_write_timeout(timeout)
        }
    }

    impl Read for LocalTransport {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.stream.read(buf)
        }
    }

    impl Write for LocalTransport {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.stream.write(buf)
        }

        fn flush(&mut self) -> io::Result<()> {
            self.stream.flush()
        }
    }

    impl Transport for LocalTransport {
        fn shutdown(&self) -> io::Result<()> {
            self.stream.shutdown(std::net::Shutdown::Both)
        }

        fn set_read_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
            self.stream.set_read_timeout(timeout)
        }

        fn set_write_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
            self.stream.set_write_timeout(timeout)
        }

        fn set_nonblocking(&self, nonblocking: bool) -> io::Result<()> {
            self.stream.set_nonblocking(nonblocking)
        }
    }
}

/// The `interprocess` local-socket backend: the Windows named-pipe transport,
/// compiled on Unix test builds too so the loopback suite runs this exact code.
#[cfg(any(windows, test))]
mod pipe {
    use super::Transport;
    use interprocess::local_socket::traits::{Listener as _, Stream as _};
    use interprocess::local_socket::{
        ConnectOptions, GenericFilePath, ListenerOptions, Stream, ToFsName,
    };
    use std::io::{self, Read, Write};
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Duration;

    /// Byte-stream [`Transport`] over an `interprocess` local socket: a named
    /// pipe on Windows, a Unix domain socket on Unix.
    ///
    /// `Mutex<Option<…>>` exists because [`Transport::shutdown`] takes
    /// `&self`; closing means taking the stream out and dropping the handle.
    /// The mutex is worker-thread-only, never on the audio thread.
    #[derive(Debug)]
    pub struct PipeTransport {
        stream: Mutex<Option<Stream>>,
    }

    impl PipeTransport {
        /// Connect to a named pipe (Windows) or Unix socket (Unix).
        pub fn connect(path: &Path) -> io::Result<Self> {
            let name = path.to_fs_name::<GenericFilePath>()?;
            let stream = ConnectOptions::new().name(name).connect_sync()?;
            Ok(Self::from_stream(stream))
        }

        fn from_stream(stream: Stream) -> Self {
            Self {
                stream: Mutex::new(Some(stream)),
            }
        }

        /// An in-process loopback pair over a unique local socket name, for
        /// transport tests and the mock plugin client. Never the plugin path.
        pub fn pair() -> io::Result<(Self, Self)> {
            let path = unique_loopback_path();
            let name = path.as_path().to_fs_name::<GenericFilePath>()?;
            let listener = ListenerOptions::new().name(name).create_sync()?;
            let accept = std::thread::spawn(move || listener.accept().map(Self::from_stream));
            let client = Self::connect(&path)?;
            let server = accept
                .join()
                .map_err(|_| io::Error::other("loopback accept thread panicked"))??;
            Ok((client, server))
        }

        fn with_stream<R>(&self, f: impl FnOnce(&mut Stream) -> io::Result<R>) -> io::Result<R> {
            let mut guard = self
                .stream
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let stream = guard.as_mut().ok_or_else(|| {
                io::Error::new(io::ErrorKind::NotConnected, "relay transport is shut down")
            })?;
            f(stream)
        }
    }

    impl Read for PipeTransport {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            normalize_read(self.with_stream(|stream| stream.read(buf)))
        }
    }

    impl Write for PipeTransport {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.with_stream(|stream| stream.write(buf))
        }

        fn flush(&mut self) -> io::Result<()> {
            let mut guard = self
                .stream
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            match guard.as_mut() {
                Some(stream) => stream.flush(),
                None => Ok(()),
            }
        }
    }

    impl Transport for PipeTransport {
        fn shutdown(&self) -> io::Result<()> {
            let mut guard = self
                .stream
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.take();
            Ok(())
        }

        fn set_read_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
            let mut guard = self
                .stream
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            match guard.as_mut() {
                Some(stream) => stream.set_recv_timeout(timeout),
                None => Ok(()),
            }
        }

        fn set_write_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
            let mut guard = self
                .stream
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            match guard.as_mut() {
                Some(stream) => stream.set_send_timeout(timeout),
                None => Ok(()),
            }
        }

        fn set_nonblocking(&self, nonblocking: bool) -> io::Result<()> {
            let mut guard = self
                .stream
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            match guard.as_mut() {
                Some(stream) => stream.set_nonblocking(nonblocking),
                None => Ok(()),
            }
        }
    }

    /// Windows reports a closed pipe as `BrokenPipe`/`ConnectionAborted`,
    /// while every relay reader written against Unix expects `Ok(0)` EOF.
    /// Normalizing here keeps both reader loops byte-identical across targets.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_RELAY_EOF_NORMALIZE=1` restores the raw error,
    /// so `broken_pipe_reads_as_eof` goes red.
    pub(super) fn normalize_read(result: io::Result<usize>) -> io::Result<usize> {
        match result {
            Err(error) if eof_error(&error) && !eof_normalize_sabotage() => Ok(0),
            other => other,
        }
    }

    fn eof_error(error: &io::Error) -> bool {
        matches!(
            error.kind(),
            io::ErrorKind::BrokenPipe
                | io::ErrorKind::ConnectionAborted
                | io::ErrorKind::ConnectionReset
                | io::ErrorKind::UnexpectedEof
        )
    }

    fn eof_normalize_sabotage() -> bool {
        #[cfg(test)]
        {
            static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *FLAG.get_or_init(|| {
                matches!(
                    std::env::var("ABRAS_SABOTAGE_RELAY_EOF_NORMALIZE")
                        .ok()
                        .as_deref(),
                    Some("1") | Some("true")
                )
            })
        }
        #[cfg(not(test))]
        {
            false
        }
    }

    fn unique_loopback_path() -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let tag = format!(
            "abras-relay-test-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        );
        #[cfg(windows)]
        {
            PathBuf::from(format!(r"\\.\pipe\{tag}"))
        }
        #[cfg(unix)]
        {
            std::env::temp_dir().join(format!("{tag}.sock"))
        }
        #[cfg(not(any(unix, windows)))]
        {
            PathBuf::from(tag)
        }
    }
}

/// Non-Unix, non-Windows stand-in: `connect`, `pair`, `read` and `write` fail
/// by name rather than silently pretending a daemon is attached. `flush` and
/// `shutdown` are no-ops because there is nothing to flush or close.
#[cfg(not(any(unix, windows)))]
mod imp {
    use super::Transport;
    use std::io::{self, Read, Write};
    use std::path::Path;
    use std::time::Duration;

    #[derive(Debug)]
    pub struct LocalTransport;

    impl LocalTransport {
        pub fn connect(_path: &Path) -> io::Result<Self> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "this target has no relay transport backend (Unix socket or Windows named pipe)",
            ))
        }

        pub fn pair() -> io::Result<(Self, Self)> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "this target has no relay transport backend",
            ))
        }
    }

    impl Read for LocalTransport {
        fn read(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
            Err(io::Error::new(io::ErrorKind::Unsupported, "no transport"))
        }
    }

    impl Write for LocalTransport {
        fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
            Err(io::Error::new(io::ErrorKind::Unsupported, "no transport"))
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl Transport for LocalTransport {
        fn shutdown(&self) -> io::Result<()> {
            Ok(())
        }

        fn set_read_timeout(&self, _timeout: Option<Duration>) -> io::Result<()> {
            Ok(())
        }

        fn set_write_timeout(&self, _timeout: Option<Duration>) -> io::Result<()> {
            Ok(())
        }

        fn set_nonblocking(&self, _nonblocking: bool) -> io::Result<()> {
            Ok(())
        }
    }
}

#[cfg(unix)]
pub use imp::LocalTransport;
#[cfg(not(any(unix, windows)))]
pub use imp::LocalTransport;
/// On Windows the named pipe *is* the transport.
#[cfg(windows)]
pub use pipe::PipeTransport as LocalTransport;

/// The `interprocess` named-pipe backend. Public on Windows (where it is
/// [`LocalTransport`]) and on Unix test builds, where the loopback tests build
/// it directly over a Unix domain socket.
#[cfg(any(windows, test))]
pub use pipe::PipeTransport;

/// The PCM-plane sibling name of a control endpoint, mirroring the daemon's
/// `pcm_socket_path` textual rule exactly: a `.sock` suffix becomes
/// `.pcm.sock`, anything else gets `.pcm` appended. Used for pipe names, which
/// are not filesystem paths.
#[must_use]
pub fn pcm_peer_name(control: &str) -> String {
    match control.strip_suffix(".sock") {
        Some(stem) => format!("{stem}.pcm.sock"),
        None => format!("{control}.pcm"),
    }
}

/// The path form of [`pcm_peer_name`]. On Unix the bytes are preserved
/// exactly, as the daemon's own `pcm_socket_path` does.
#[must_use]
pub fn pcm_path(control: &Path) -> PathBuf {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::{OsStrExt, OsStringExt};
        let name = control
            .file_name()
            .map(|name| name.as_bytes())
            .unwrap_or(b"abras-pipewire.sock");
        let mut bytes = name.to_vec();
        match bytes.strip_suffix(b".sock".as_slice()) {
            Some(stem) => {
                let mut replaced = stem.to_vec();
                replaced.extend_from_slice(b".pcm.sock");
                bytes = replaced;
            }
            None => bytes.extend_from_slice(b".pcm"),
        }
        control.with_file_name(std::ffi::OsString::from_vec(bytes))
    }
    #[cfg(not(unix))]
    {
        PathBuf::from(pcm_peer_name(&control.to_string_lossy()))
    }
}

/// The default per-user Windows control pipe name:
/// `\\.\pipe\abras-relay-<user>-<instance>`, with the account name lowercased
/// and `\` mapped to `_`. The M4 daemon listener uses this same helper.
#[must_use]
pub fn default_pipe_name(user: &str, instance: &str) -> String {
    let user = user.to_lowercase().replace('\\', "_");
    format!(r"\\.\pipe\abras-relay-{user}-{instance}")
}

/// Connect to a relay control or PCM socket. Kept as a free function so a
/// shell can write `let mut t = transport::connect(path)?;` and stay
/// independent of the backend type. Fails with
/// [`std::io::ErrorKind::Unsupported`] on a platform without a backend.
pub fn connect(path: &Path) -> io::Result<LocalTransport> {
    LocalTransport::connect(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The two planes derive their endpoints with one textual rule; the daemon
    /// applies the same rule in `ipc::pcm_socket_path`. A drift here would
    /// point the PCM socket at a name the daemon never binds.
    #[test]
    fn pcm_sibling_names_mirror_the_daemon_rule() {
        assert_eq!(
            pcm_peer_name("abras-pipewire.sock"),
            "abras-pipewire.pcm.sock"
        );
        assert_eq!(pcm_peer_name("abras-pipewire"), "abras-pipewire.pcm");
        assert_eq!(
            pcm_peer_name(r"\\.\pipe\abras-relay-user-default"),
            r"\\.\pipe\abras-relay-user-default.pcm"
        );
        assert_eq!(
            pcm_path(Path::new("/run/user/1000/abras-pipewire.sock")),
            PathBuf::from("/run/user/1000/abras-pipewire.pcm.sock")
        );
        assert_eq!(
            pcm_path(Path::new("/run/user/1000/abras-pipewire")),
            PathBuf::from("/run/user/1000/abras-pipewire.pcm")
        );
        assert_eq!(
            default_pipe_name("DOMAIN\\User", "default"),
            r"\\.\pipe\abras-relay-domain_user-default"
        );
    }

    /// The same code path the Windows plugin runs: `interprocess`' local
    /// socket, which is a Unix domain socket on this host. One MiB of a known
    /// pattern crosses unchanged.
    #[cfg(any(windows, test))]
    #[test]
    fn pipe_loopback_carries_a_megabyte_byte_identically() {
        use std::io::{Read, Write};

        let (mut client, mut server) = PipeTransport::pair().expect("loopback pipe pair");
        let echo = std::thread::spawn(move || {
            let mut got = vec![0u8; 1 << 20];
            server.read_exact(&mut got).unwrap();
            server.write_all(&got).unwrap();
            server.shutdown().unwrap();
        });

        let payload: Vec<u8> = (0..(1usize << 20)).map(|i| (i % 251) as u8).collect();
        client.write_all(&payload).unwrap();
        let mut echoed = vec![0u8; payload.len()];
        client.read_exact(&mut echoed).unwrap();
        assert_eq!(echoed, payload);
        echo.join().unwrap();
    }

    /// Timeouts surface as "no data" and a closed transport refuses I/O with
    /// `NotConnected`, exactly as the Unix backend does.
    #[cfg(any(windows, test))]
    #[test]
    fn pipe_timeout_and_shutdown_match_the_unix_backend() {
        use std::io::Read;

        let (mut client, _server) = PipeTransport::pair().expect("loopback pipe pair");
        client
            .set_read_timeout(Some(Duration::from_millis(30)))
            .unwrap();
        let started = std::time::Instant::now();
        let error = client.read(&mut [0u8; 4]).expect_err("no data yet");
        assert!(
            matches!(
                error.kind(),
                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
            ),
            "unexpected timeout kind: {error:?}"
        );
        assert!(started.elapsed() >= Duration::from_millis(20));

        client.set_nonblocking(true).unwrap();
        let error = client
            .read(&mut [0u8; 4])
            .expect_err("nonblocking, no data");
        assert_eq!(error.kind(), std::io::ErrorKind::WouldBlock);

        client.shutdown().unwrap();
        let error = client.read(&mut [0u8; 4]).expect_err("closed");
        assert_eq!(error.kind(), std::io::ErrorKind::NotConnected);
        let error = client.write_all(b"x").expect_err("closed");
        assert_eq!(error.kind(), std::io::ErrorKind::NotConnected);
        // Repeated shutdown is permitted to succeed.
        client.shutdown().unwrap();
    }

    /// Windows' `ERROR_BROKEN_PIPE`/`ERROR_PIPE_NOT_CONNECTED` must read as
    /// Unix EOF so every relay reader has one shape on both targets.
    /// Sabotage: `ABRAS_SABOTAGE_RELAY_EOF_NORMALIZE=1` restores the raw error.
    #[cfg(any(windows, test))]
    #[test]
    fn broken_pipe_reads_as_eof() {
        use std::io::{Read, Write};

        for kind in [
            std::io::ErrorKind::BrokenPipe,
            std::io::ErrorKind::ConnectionAborted,
            std::io::ErrorKind::ConnectionReset,
        ] {
            let normalized = pipe::normalize_read(Err(io::Error::new(kind, "peer gone")));
            assert_eq!(normalized.ok(), Some(0), "{kind:?} must normalize to EOF");
        }
        // A timeout is not EOF and must stay an error.
        let timeout = pipe::normalize_read(Err(io::Error::new(
            std::io::ErrorKind::WouldBlock,
            "no data",
        )));
        assert_eq!(
            timeout.expect_err("timeout stays an error").kind(),
            std::io::ErrorKind::WouldBlock
        );

        // The real peer drop also reads as zero bytes on this host.
        let (mut client, server) = PipeTransport::pair().expect("loopback pipe pair");
        drop(server);
        let mut buf = [0u8; 8];
        let read = client.read(&mut buf).expect("EOF is not an error");
        assert_eq!(read, 0, "a dropped peer reads as EOF");
        let error = client.write_all(b"x").expect_err("peer is gone");
        assert!(
            matches!(
                error.kind(),
                std::io::ErrorKind::BrokenPipe
                    | std::io::ErrorKind::ConnectionReset
                    | std::io::ErrorKind::ConnectionAborted
                    | std::io::ErrorKind::NotConnected
            ),
            "unexpected write error: {error:?}"
        );
    }
}
