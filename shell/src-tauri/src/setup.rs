//! First run: fetch the parts the installer cannot carry.
//!
//! The installer is 26 MB. The model is 1.0 GB. That gap is not something a
//! bigger installer fixes -- it is the reason there has to be a screen at all.
//! Two things get downloaded:
//!
//! * the llama.cpp Windows build (18 MB, from a GitHub release)
//! * Qwen3-ASR Q8_0 and its audio encoder (1.0 GB, from Hugging Face)
//!
//! Neither needs an account, a token, or a licence click-through, so there is
//! no login to build and nothing to explain.
//!
//! ## Where things go is not decided here
//!
//! `spz-api --paths` is asked. Restating the layout in Rust would put the same
//! convention in two places, and the way that breaks is silent: a gigabyte
//! lands in a directory nothing reads, and the app still says it is not set up.
//!
//! ## Download rules, in order of how much they cost to get wrong
//!
//! * **Verify SHA-256 before the file takes its real name.** A truncated GGUF
//!   under the right name is worse than no file: the next run calls it present
//!   and fails somewhere far from here.
//! * **Resume with Range.** Nobody should re-download 800 MB because a laptop
//!   slept. Progress is kept in a `.part` beside the target.
//! * **Find the executable rather than assume the archive shape.** The
//!   llama.cpp zip is flat today; that is an observation, not a contract.

use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde::Serialize;
use sha2::{Digest, Sha256};
use tauri::{AppHandle, Emitter, Manager, State};

use crate::service;

/// Pinned. A rolling "latest" would mean the app fetches different bytes on
/// different days, and the SHA below could not be written down at all.
const LLAMA_TAG: &str = "b10731";
const LLAMA_ASSET: &str = "llama-b10731-bin-win-cpu-x64.zip";
const LLAMA_BYTES: u64 = 18_367_774;
const LLAMA_SHA256: &str = "0e94493f646554d38b75f1f9a8b0ff666b3ed69432edafed71470b82568e971b";

/// Not `unsloth` -- the repo that carries this quantisation is `unslothai`, and
/// the other name 404s. Not gated, so no token is involved.
const HF_REPO: &str = "unslothai/Qwen3-ASR-0.6B-GGUF";
/// Pinned to a commit for the same reason as the llama.cpp tag.
const HF_REVISION: &str = "a663ee7cae11";

/// One downloaded model file. `key` selects the destination out of the JSON
/// that `spz-api --paths` prints, so this list never spells out a path.
struct ModelFile {
    key: &'static str,
    label: &'static str,
    file: &'static str,
    bytes: u64,
    sha256: &'static str,
}

const MODELS: [ModelFile; 2] = [
    ModelFile {
        key: "model",
        label: "音声認識モデル (Qwen3-ASR Q8_0)",
        file: "Qwen3-ASR-0.6B-Q8_0.gguf",
        bytes: 804_749_248,
        sha256: "bca259818b50ca7c4c05e9bdb35a5dc04fa039653a6d6f3f0f331f96f6aa1971",
    },
    ModelFile {
        key: "mmproj",
        label: "音声エンコーダ (mmproj)",
        file: "mmproj-Qwen3-ASR-0.6B-Q8_0.gguf",
        bytes: 214_392_480,
        sha256: "41a342b5e4c514e968cb756de6cd1b7be39eff43c44c57a2ef5fc6522e36603d",
    },
];

/// Cancel flag, held for the app's lifetime.
#[derive(Default)]
pub struct Setup {
    cancel: AtomicBool,
}

pub const CANCELLED: &str = "セットアップを中止しました";

// ---------------------------------------------------------------- paths

/// What `spz-api --paths` answered, parsed into the handful of entries used
/// here. Asked once: the layout cannot change while the app is running.
#[derive(Clone, Debug)]
struct Paths {
    model_root: PathBuf,
    llama_dir: PathBuf,
    files: Vec<(String, PathBuf)>,
}

fn paths(app: &AppHandle) -> Result<Paths, String> {
    static CACHE: OnceLock<Mutex<Option<Paths>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(None));
    if let Ok(guard) = cache.lock() {
        if let Some(p) = guard.as_ref() {
            return Ok(p.clone());
        }
    }

    let launch = service::resolve(app).ok_or_else(|| {
        "spz-api が見つかりません。インストール版なら入れ直してください".to_string()
    })?;
    let out = service::command(&launch)
        .arg("--paths")
        .output()
        .map_err(|e| format!("spz-api を実行できませんでした: {e}"))?;
    if !out.status.success() {
        // stderr, not stdout: a traceback here means the service itself is
        // broken, and hiding it would leave the screen saying only "failed".
        return Err(format!(
            "spz-api --paths が失敗しました: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let json: serde_json::Value = serde_json::from_slice(&out.stdout)
        .map_err(|e| format!("spz-api --paths の出力を読めませんでした: {e}"))?;
    let get = |k: &str| -> Result<PathBuf, String> {
        json.get(k)
            .and_then(|v| v.as_str())
            .map(PathBuf::from)
            .ok_or_else(|| format!("spz-api --paths に {k} がありません"))
    };
    let resolved = Paths {
        model_root: get("model_root")?,
        llama_dir: get("llama_dir")?,
        files: MODELS
            .iter()
            .map(|m| get(m.key).map(|p| (m.key.to_string(), p)))
            .collect::<Result<_, _>>()?,
    };
    if let Ok(mut guard) = cache.lock() {
        *guard = Some(resolved.clone());
    }
    Ok(resolved)
}

impl Paths {
    /// The zip lands beside the directory it unpacks into, so the download and
    /// the extraction are on the same volume and the rename is not a copy.
    fn llama_archive(&self) -> PathBuf {
        self.llama_dir.with_extension("zip")
    }

    fn file(&self, key: &str) -> PathBuf {
        self.files
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, p)| p.clone())
            .expect("key comes from MODELS, which built this list")
    }
}

// ---------------------------------------------------------------- status

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ItemState {
    label: String,
    bytes: u64,
    /// How much is already on disk, counting an interrupted attempt. Without
    /// this the screen offers to fetch a gigabyte when 700 MB of it is already
    /// sitting in a `.part` and only the rest will actually be transferred.
    have: u64,
    present: bool,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SetupStatus {
    model_root: String,
    free_bytes: u64,
    items: Vec<ItemState>,
    /// What is still missing, so the screen can say "あと 1.0 GB" rather than
    /// making someone add the rows up.
    remaining_bytes: u64,
    ready: bool,
}

/// Is llama-server installed? Looks for the executable rather than for the
/// directory: an interrupted extraction leaves the directory behind.
fn llama_present(dir: &Path) -> bool {
    dir.join("llama-server.exe").is_file()
}

/// Present means "the right size", not "exists". A half-written GGUF is the
/// case worth catching, and comparing the length is free where re-hashing a
/// gigabyte on every status refresh would not be.
fn sized(path: &Path, bytes: u64) -> bool {
    fs::metadata(path).map(|m| m.len() == bytes).unwrap_or(false)
}

/// Where an unfinished download of `dest` is kept. Beside the target rather
/// than in a temp directory, so a resume survives a reboot and so the bytes
/// are already on the volume that has to hold them.
fn part_of(dest: &Path) -> PathBuf {
    dest.with_extension(format!(
        "{}.part",
        dest.extension().and_then(|e| e.to_str()).unwrap_or("")
    ))
}

/// How far a previous attempt got. A `.part` at or past the finished size is
/// left over from a different version of the file, so it counts as nothing and
/// the download starts again rather than trying to reconcile it.
fn part_bytes(dest: &Path, expect: u64) -> u64 {
    let have = fs::metadata(part_of(dest)).map(|m| m.len()).unwrap_or(0);
    if have >= expect {
        0
    } else {
        have
    }
}

#[tauri::command]
pub fn setup_status(app: AppHandle) -> Result<SetupStatus, String> {
    let p = paths(&app)?;
    let llama_ready = llama_present(&p.llama_dir);
    let mut items = vec![ItemState {
        label: "推論エンジン (llama.cpp)".into(),
        bytes: LLAMA_BYTES,
        have: if llama_ready {
            LLAMA_BYTES
        } else {
            part_bytes(&p.llama_archive(), LLAMA_BYTES)
        },
        present: llama_ready,
    }];
    for m in MODELS.iter() {
        let dest = p.file(m.key);
        let present = sized(&dest, m.bytes);
        items.push(ItemState {
            label: m.label.into(),
            bytes: m.bytes,
            have: if present {
                m.bytes
            } else {
                part_bytes(&dest, m.bytes)
            },
            present,
        });
    }
    let remaining = items
        .iter()
        .filter(|i| !i.present)
        .map(|i| i.bytes - i.have)
        .sum();
    Ok(SetupStatus {
        free_bytes: free_space(&p.model_root),
        model_root: p.model_root.display().to_string(),
        ready: items.iter().all(|i| i.present),
        remaining_bytes: remaining,
        items,
    })
}

/// Is everything in place? A failure to even ask counts as "no": the setup
/// window can explain what went wrong, and starting a service that has nothing
/// to load cannot.
pub fn is_ready(app: &AppHandle) -> bool {
    setup_status(app.clone()).map(|s| s.ready).unwrap_or(false)
}

/// Free space on the volume the models go to. Checked against the download
/// size before starting, because running out at 900 MB wastes the whole hour.
#[cfg(windows)]
fn free_space(path: &Path) -> u64 {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;

    // The path may not exist yet; walk up to something that does.
    let mut probe = path;
    loop {
        if probe.exists() {
            break;
        }
        match probe.parent() {
            Some(parent) => probe = parent,
            None => return 0,
        }
    }
    let wide: Vec<u16> = probe
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let mut free: u64 = 0;
    unsafe {
        if GetDiskFreeSpaceExW(wide.as_ptr(), &mut free, std::ptr::null_mut(), std::ptr::null_mut())
            == 0
        {
            return 0;
        }
    }
    free
}

#[cfg(not(windows))]
fn free_space(_path: &Path) -> u64 {
    0
}

// ---------------------------------------------------------------- progress

fn emit(app: &AppHandle, payload: serde_json::Value) {
    let _ = app.emit("setup-progress", payload);
}

fn stage(app: &AppHandle, label: &str) {
    emit(app, serde_json::json!({"type": "stage", "label": label}));
}

// ---------------------------------------------------------------- download

/// Download `url` to `dest`, resuming a previous attempt and verifying the
/// digest before the file takes its final name.
fn download(
    app: &AppHandle,
    setup: &Setup,
    url: &str,
    dest: &Path,
    expect_bytes: u64,
    expect_sha: &str,
    label: &str,
) -> Result<(), String> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("{} を作れません: {e}", parent.display()))?;
    }
    let part = part_of(dest);
    let have = part_bytes(dest, expect_bytes);

    let mut request = ureq::get(url).header("User-Agent", "speazy-setup");
    if have > 0 {
        request = request.header("Range", &format!("bytes={have}-"));
    }
    let response = request
        .call()
        .map_err(|e| describe_network_error(url, &e.to_string()))?;
    // 206 means the server honoured the range; 200 means it ignored it and is
    // sending the whole file, so anything already written has to go.
    let resuming = response.status() == 206;
    let start = if resuming { have } else { 0 };

    let mut file = fs::OpenOptions::new()
        .create(true)
        .write(true)
        .open(&part)
        .map_err(|e| format!("{} を開けません: {e}", part.display()))?;
    file.set_len(start)
        .and_then(|_| file.seek(SeekFrom::Start(start)).map(|_| ()))
        .map_err(|e| format!("{} を準備できません: {e}", part.display()))?;

    let mut body = response.into_body().into_reader();
    let mut buf = vec![0u8; 512 * 1024];
    let mut done = start;
    let mut last = Instant::now();
    emit(
        app,
        serde_json::json!({"type": "progress", "label": label, "downloaded": done, "total": expect_bytes}),
    );
    loop {
        if setup.cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED.into());
        }
        let n = body
            .read(&mut buf)
            .map_err(|e| format!("{label} の受信が途切れました: {e}"))?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])
            .map_err(|e| format!("{} に書けません: {e}", part.display()))?;
        done += n as u64;
        // Every quarter second. Emitting per chunk would send a few thousand
        // events for one file and the window would spend its time redrawing.
        if last.elapsed() >= Duration::from_millis(250) {
            last = Instant::now();
            emit(
                app,
                serde_json::json!({"type": "progress", "label": label, "downloaded": done, "total": expect_bytes}),
            );
        }
    }
    file.flush().map_err(|e| format!("{e}"))?;
    drop(file);

    if done != expect_bytes {
        return Err(format!(
            "{label} の大きさが違います（{done} バイト / 予期 {expect_bytes}）。\
             回線が不安定な可能性があります。もう一度お試しください"
        ));
    }
    emit(app, serde_json::json!({"type": "verify", "label": label}));
    let actual = sha256_file(&part)?;
    if !actual.eq_ignore_ascii_case(expect_sha) {
        // Leaving the .part would make the next run resume onto bad bytes.
        let _ = fs::remove_file(&part);
        return Err(format!(
            "{label} の内容が一致しません。取得先が入れ替わったか、\
             通信の途中で壊れています（期待 {expect_sha}, 実際 {actual}）"
        ));
    }
    fs::rename(&part, dest).map_err(|e| format!("{} に置けません: {e}", dest.display()))?;
    Ok(())
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let mut file = fs::File::open(path).map_err(|e| format!("{} を読めません: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = file.read(&mut buf).map_err(|e| format!("{e}"))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Turn a transport failure into something worth reading. The bare message is
/// usually a TLS or DNS error that says nothing about which of the two likely
/// causes -- no route, or a proxy in the way -- it was.
fn describe_network_error(url: &str, err: &str) -> String {
    let host = url
        .split('/')
        .nth(2)
        .unwrap_or(url);
    format!(
        "{host} に接続できませんでした（{err}）。社内ネットワークの場合、\
         プロキシや通信の検査に阻まれることがあります"
    )
}

/// Unpack the llama.cpp zip and put its contents directly in `dir`.
///
/// The archive is flat today, but that is an observation. Anything nested is
/// flattened by finding llama-server.exe and lifting its directory, the same
/// way the archive would have to be read by hand otherwise.
fn extract_zip(archive: &Path, dir: &Path) -> Result<(), String> {
    let file = fs::File::open(archive).map_err(|e| format!("{e}"))?;
    let mut zip = zip::ZipArchive::new(file).map_err(|e| format!("zip を読めません: {e}"))?;
    let staging = dir.with_extension("unpacking");
    let _ = fs::remove_dir_all(&staging);
    fs::create_dir_all(&staging).map_err(|e| format!("{e}"))?;
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i).map_err(|e| format!("{e}"))?;
        // enclosed_name() rejects absolute paths and `..` -- without it a
        // crafted archive could write anywhere the user can.
        let Some(rel) = entry.enclosed_name() else {
            continue;
        };
        let out = staging.join(rel);
        if entry.is_dir() {
            fs::create_dir_all(&out).map_err(|e| format!("{e}"))?;
            continue;
        }
        if let Some(parent) = out.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("{e}"))?;
        }
        let mut sink = fs::File::create(&out).map_err(|e| format!("{e}"))?;
        std::io::copy(&mut entry, &mut sink).map_err(|e| format!("{e}"))?;
    }

    let root = find_marker(&staging, "llama-server.exe")
        .ok_or("zip に llama-server.exe がありません。取得先が変わった可能性があります")?;
    let _ = fs::remove_dir_all(dir);
    if let Some(parent) = dir.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("{e}"))?;
    }
    fs::rename(&root, dir).map_err(|e| format!("{} へ移せません: {e}", dir.display()))?;
    let _ = fs::remove_dir_all(&staging);
    Ok(())
}

/// The directory holding `marker`, searched a couple of levels down.
fn find_marker(dir: &Path, marker: &str) -> Option<PathBuf> {
    if dir.join(marker).is_file() {
        return Some(dir.to_path_buf());
    }
    for entry in fs::read_dir(dir).ok()?.flatten() {
        if entry.file_type().ok()?.is_dir() {
            if let Some(found) = find_marker(&entry.path(), marker) {
                return Some(found);
            }
        }
    }
    None
}

// ---------------------------------------------------------------- commands

#[tauri::command]
pub fn setup_cancel(setup: State<'_, Setup>) {
    setup.cancel.store(true, Ordering::Relaxed);
}

#[tauri::command]
pub async fn setup_run(app: AppHandle) -> Result<(), String> {
    // Blocking IO on its own thread: this runs for minutes, and holding the
    // async runtime for that would stop the overlay and the hotkey answering.
    let handle = app.clone();
    tauri::async_runtime::spawn_blocking(move || run_blocking(&handle))
        .await
        .map_err(|e| format!("セットアップを開始できませんでした: {e}"))?
}

fn run_blocking(app: &AppHandle) -> Result<(), String> {
    let setup = app.state::<Setup>();
    setup.cancel.store(false, Ordering::Relaxed);
    let p = paths(app)?;

    let status = setup_status(app.clone())?;
    // 20% over, because unpacking the zip needs room for both copies and a
    // volume that fills up mid-download wastes the whole wait.
    if status.remaining_bytes > 0 && status.free_bytes < status.remaining_bytes * 6 / 5 {
        return Err(format!(
            "空き容量が足りません（必要 {} / 空き {}）",
            human(status.remaining_bytes),
            human(status.free_bytes)
        ));
    }

    if !llama_present(&p.llama_dir) {
        stage(app, "推論エンジンを取得しています");
        let url = format!(
            "https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/{LLAMA_ASSET}"
        );
        let archive = p.llama_archive();
        download(
            app,
            &setup,
            &url,
            &archive,
            LLAMA_BYTES,
            LLAMA_SHA256,
            "llama.cpp",
        )?;
        stage(app, "推論エンジンを展開しています");
        extract_zip(&archive, &p.llama_dir)?;
        let _ = fs::remove_file(&archive);
        fs::write(
            p.llama_dir.join("VERSION"),
            format!("{LLAMA_TAG} {LLAMA_ASSET}\n"),
        )
        .map_err(|e| format!("{e}"))?;
    }

    for m in MODELS.iter() {
        let dest = p.file(m.key);
        if sized(&dest, m.bytes) {
            continue;
        }
        stage(app, &format!("{} を取得しています", m.label));
        let url = format!(
            "https://huggingface.co/{HF_REPO}/resolve/{HF_REVISION}/{}",
            m.file
        );
        download(app, &setup, &url, &dest, m.bytes, m.sha256, m.label)?;
    }

    stage(app, "");
    emit(app, serde_json::json!({"type": "done"}));
    Ok(())
}

fn human(bytes: u64) -> String {
    if bytes >= 1_000_000_000 {
        format!("{:.1} GB", bytes as f64 / 1e9)
    } else {
        format!("{} MB", bytes / 1_000_000)
    }
}
