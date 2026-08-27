//! Start and own the Python service, so the app is one thing to launch.
//!
//! Until now the shell assumed spz-api was already running, which is fine on a
//! development machine and useless as something to hand to someone else. Now
//! the shell starts it if nothing answers, and stops it on exit.
//!
//! Two things are deliberately *not* solved here, because they need packaging
//! rather than code:
//!
//! * `uv` has to be on PATH, and the project has to be on disk. Removing that
//!   means shipping the service as a standalone binary (PyInstaller) and
//!   bundling it as a Tauri sidecar.
//! * The models are about a gigabyte, so they are fetched on first run rather
//!   than bundled.
//!
//! What this does buy is a single executable to double-click, which is the
//! difference between "run these two commands" and "open the app".

use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::Mutex;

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

/// Launch `uv run spz-api` in the project directory.
pub fn spawn(root: &Path) -> std::io::Result<Child> {
    let mut cmd = Command::new("uv");
    cmd.args(["run", "spz-api"]).current_dir(root);
    // No console window: this is a background service for a tray app.
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(NO_WINDOW);
    }
    cmd.spawn()
}

/// Stop the service we started. Anything we merely attached to is left alone.
///
/// Killing the child is not enough: `uv run` starts the real interpreter as a
/// *grandchild*, so terminating uv leaves spz-api running and holding the port.
/// Measured: after a plain kill, four python processes were still alive. So the
/// whole tree goes, not just the process we hold a handle to.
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
