//! Start and own the Python service, so the app is one thing to launch.
//!
//! There are two ways the service can exist, and the shell has to work with
//! both. An installed copy carries a frozen build of spz-api as a bundled
//! resource: no Python, no `uv`, nothing on PATH. A checkout has neither, and
//! wants `uv run spz-api` against the working tree so that editing the service
//! and restarting the shell is all it takes.
//!
//! Bundled wins when both are present, because an installed copy is the one
//! whose files match this executable.
//!
//! Still not solved here, because it needs a download rather than code: the
//! models are about a gigabyte, so they are fetched on first run.

use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::Mutex;

use tauri::path::BaseDirectory;
use tauri::{AppHandle, Manager};

#[cfg(windows)]
const NO_WINDOW: u32 = 0x0800_0000; // CREATE_NO_WINDOW

/// The service we started, if we started one. A service that was already
/// running belongs to somebody else and must not be killed on our way out.
pub struct Service(pub Mutex<Option<Child>>);

impl Default for Service {
    fn default() -> Self {
        Service(Mutex::new(None))
    }
}

/// How the service will be started.
pub enum Launch {
    /// The frozen service that ships with the installer. Self-contained.
    Bundled(PathBuf),
    /// `uv run spz-api` against a checkout -- the development path.
    Checkout(PathBuf),
}

impl Launch {
    /// What to tell the user when this is the route we took, or failed on.
    pub fn describe(&self) -> String {
        match self {
            Launch::Bundled(exe) => format!("同梱の spz-api ({})", exe.display()),
            Launch::Checkout(root) => format!("uv run spz-api ({})", root.display()),
        }
    }
}

/// Pick a way to start the service, or None if neither is available.
///
/// `CODING_VOICE_API_EXE` comes first so a frozen build can be tested without
/// producing an installer -- otherwise the bundled path is only reachable
/// after a full `tauri build`, which is a slow way to find a typo.
pub fn resolve(app: &AppHandle) -> Option<Launch> {
    if let Ok(exe) = std::env::var("CODING_VOICE_API_EXE") {
        let exe = PathBuf::from(exe);
        if exe.is_file() {
            return Some(Launch::Bundled(exe));
        }
    }
    if let Ok(exe) = app.path().resolve(BUNDLED_EXE, BaseDirectory::Resource) {
        if exe.is_file() {
            return Some(Launch::Bundled(exe));
        }
    }
    project_root().map(Launch::Checkout)
}

/// Where the frozen service sits inside the bundle. Mirrors the `resources`
/// map in tauri.conf.json; the two have to be changed together.
#[cfg(windows)]
const BUNDLED_EXE: &str = "spz-api/spz-api.exe";
#[cfg(not(windows))]
const BUNDLED_EXE: &str = "spz-api/spz-api";

/// Where the Python project lives.
///
/// `CODING_VOICE_HOME` wins, so a packaged build can point anywhere. Otherwise
/// walk up from the executable looking for pyproject.toml, which covers both
/// `target/release/shell.exe` during development and an exe sitting next to the
/// project after a copy.
pub fn project_root() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("CODING_VOICE_HOME") {
        let path = PathBuf::from(dir);
        if path.join("pyproject.toml").is_file() {
            return Some(path);
        }
    }
    let exe = std::env::current_exe().ok()?;
    let mut dir: &Path = exe.parent()?;
    for _ in 0..6 {
        if dir.join("pyproject.toml").is_file() {
            return Some(dir.to_path_buf());
        }
        dir = dir.parent()?;
    }
    None
}

/// Start the service the way `resolve` chose.
pub fn spawn(launch: &Launch) -> std::io::Result<Child> {
    command(launch).spawn()
}

/// The command line for a launch route, with no flags of its own.
///
/// Shared with the setup screen, which runs the same executable with `--paths`
/// to ask where the model belongs. Building that command separately would mean
/// two places that know how to invoke the service.
pub fn command(launch: &Launch) -> Command {
    let mut cmd = match launch {
        Launch::Bundled(exe) => {
            let mut cmd = Command::new(exe);
            // The frozen build loads its own data from beside the executable,
            // so the working directory only decides where a relative path in a
            // future flag would land. Anchoring it there keeps that harmless.
            if let Some(dir) = exe.parent() {
                cmd.current_dir(dir);
            }
            cmd
        }
        Launch::Checkout(root) => {
            let mut cmd = Command::new("uv");
            cmd.args(["run", "spz-api"]).current_dir(root);
            cmd
        }
    };
    // No console window: this is a background service for a tray app.
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(NO_WINDOW);
    }
    cmd
}

/// Stop the service we started. Anything we merely attached to is left alone.
///
/// Killing the child is not enough: `uv run` starts the real interpreter as a
/// *grandchild*, so terminating uv leaves spz-api running and holding the port.
/// Measured: after a plain kill, four python processes were still alive. So the
/// whole tree goes, not just the process we hold a handle to.
///
/// llama-server is in that tree, so quitting releases the 1.2 GB as well. That
/// is deliberate, and the tree walk gets the ownership rule right for free:
/// **we release what we started, and nothing else.** A llama-server that some
/// other tool already had running is never spawned by us -- spz-api attaches to
/// it instead -- and a process we did not spawn can never be our descendant, so
/// this cannot reach it. Someone else's server is safe by construction rather
/// than by a check that could be forgotten.
pub fn stop(service: &Service) {
    if let Ok(mut guard) = service.0.lock() {
        if let Some(mut child) = guard.take() {
            #[cfg(windows)]
            kill_tree(child.id());
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// Terminate a process and everything below it.
///
/// Walks the tree with a toolhelp snapshot rather than using a job object,
/// because the child is already running by the time we could assign one and
/// `uv` may have spawned before that.
#[cfg(windows)]
fn kill_tree(root: u32) {
    use std::collections::VecDeque;
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W,
        TH32CS_SNAPPROCESS,
    };
    use windows_sys::Win32::System::Threading::{
        OpenProcess, TerminateProcess, PROCESS_TERMINATE,
    };

    // (pid, parent) の一覧を一度だけ取る。
    let mut pairs: Vec<(u32, u32)> = Vec::new();
    unsafe {
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if snap.is_null() {
            return;
        }
        let mut entry: PROCESSENTRY32W = std::mem::zeroed();
        entry.dwSize = std::mem::size_of::<PROCESSENTRY32W>() as u32;
        if Process32FirstW(snap, &mut entry) != 0 {
            loop {
                pairs.push((entry.th32ProcessID, entry.th32ParentProcessID));
                if Process32NextW(snap, &mut entry) == 0 {
                    break;
                }
            }
        }
        CloseHandle(snap);
    }

    // 子孫を集めてから、葉のほうから落とす。
    let mut targets = vec![root];
    let mut queue = VecDeque::from([root]);
    while let Some(pid) = queue.pop_front() {
        for (child, parent) in &pairs {
            if *parent == pid && !targets.contains(child) {
                targets.push(*child);
                queue.push_back(*child);
            }
        }
    }
    for pid in targets.into_iter().rev() {
        unsafe {
            let handle = OpenProcess(PROCESS_TERMINATE, 0, pid);
            if !handle.is_null() {
                TerminateProcess(handle, 0);
                CloseHandle(handle);
            }
        }
    }
}
