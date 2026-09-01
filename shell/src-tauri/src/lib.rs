//! The native shell: the parts only the OS can do.
//!
//! Everything about audio, transcription and text repair lives in the spz-api
//! service on loopback. This process owns exactly three things, because
//! they are the three that cannot be written once and shared:
//!
//! * a global hotkey that fires when nothing of ours has focus,
//! * a tray icon, so the tool can be resident without a console,
//! * an overlay window that must never take focus -- if it did, the paste
//!   would land in our own window instead of whatever the user was typing in.
//!
//! Hold-to-talk is built from raw key press/release rather than the plugin's
//! "pressed" event alone, so a modifier can be used as the talk key: if another
//! key goes down while it is held, the take is a shortcut and gets cancelled.

mod hotkey;
mod service;
mod setup;

use std::sync::mpsc::channel;

use tauri::{
    menu::{Menu, MenuItem},
    tray::TrayIconBuilder,
    AppHandle, Emitter, Manager, WebviewUrl, WebviewWindowBuilder,
};

use hotkey::{vk, KeyEvent};
use service::Service;
use setup::Setup;

const OVERLAY: &str = "overlay";

/// Where spz-api records the port it took. Fixed ports collide with whatever
/// else a developer runs, so the port is chosen at launch and written here;
/// clients read the file rather than assuming a number.
fn discovery_file() -> Option<std::path::PathBuf> {
    let home = std::env::var("USERPROFILE")
        .or_else(|_| std::env::var("HOME"))
        .ok()?;
    Some(std::path::Path::new(&home).join(".speazy").join("api.json"))
}

/// Read it every time rather than caching: spz-api can be restarted on a
/// different port, and a stale cached URL would leave the shell talking to
/// nothing until it is restarted too.
fn api_url() -> Option<String> {
    let text = std::fs::read_to_string(discovery_file()?).ok()?;
    // Small enough to scan for the field rather than pull in a JSON crate.
    let rest = text.split("\"port\"").nth(1)?;
    let digits: String = rest
        .trim_start_matches([':', ' '])
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    (!digits.is_empty()).then(|| format!("http://127.0.0.1:{digits}"))
}

/// Fire-and-forget POST. The shell never blocks on the service: a slow
/// transcription must not freeze the hotkey or the overlay.
/// Fire-and-forget POST. Returns whether the service was even reachable, so
/// the caller can say something instead of appearing to ignore the key.
fn post(app: &AppHandle, path: &'static str) {
    let app = app.clone();
    std::thread::spawn(move || {
        let ok = api_url().is_some_and(|base| {
            ureq::post(&format!("{base}{path}"))
                .config()
                .timeout_global(Some(std::time::Duration::from_secs(30)))
                .build()
                .send_empty()
                .is_ok()
        });
        if !ok {
            // Silence here is what made this look broken: the key did nothing
            // and nothing said why.
            let _ = app.emit("unreachable", ());
            show_overlay(&app);
        }
    });
}

fn show_overlay(app: &AppHandle) {
    if let Some(win) = app.get_webview_window(OVERLAY) {
        let _ = win.show();
        // Never steal focus: on Windows `show()` maps to a call that activates
        // the window, which would redirect the paste into our own overlay.
        #[cfg(windows)]
        unsafe {
            use windows_sys::Win32::UI::WindowsAndMessaging::{ShowWindow, SW_SHOWNOACTIVATE};
            if let Ok(hwnd) = win.hwnd() {
                ShowWindow(hwnd.0 as _, SW_SHOWNOACTIVATE);
            }
        }
    }
}

/// The front end asks for this instead of hard-coding a port, so the overlay
/// and the settings page follow spz-api wherever it landed.
#[tauri::command]
fn api_base() -> Option<String> {
    api_url()
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .manage(Service::default())
        .manage(Setup::default())
        .invoke_handler(tauri::generate_handler![
            api_base,
            service_start,
            setup::setup_status,
            setup::setup_run,
            setup::setup_cancel,
        ])
        .setup(move |app| {
            let handle = app.handle().clone();

            // Overlay: frameless, always on top, transparent, and out of the
            // taskbar and alt-tab list. Created hidden so that startup does not
            // flash a window in front of whatever the user is doing.
            let overlay = WebviewWindowBuilder::new(
                app,
                OVERLAY,
                WebviewUrl::App("overlay.html".into()),
            )
            .title("Speazy")
            .inner_size(220.0, 56.0)
            .decorations(false)
            .transparent(true)
            .always_on_top(true)
            .skip_taskbar(true)
            .resizable(false)
            .shadow(false)
            .focused(false)
            .visible(false)
            .build()?;
            position_overlay(&overlay)?;

            let quit = MenuItem::with_id(app, "quit", "終了", true, None::<&str>)?;
            let settings = MenuItem::with_id(app, "settings", "設定…", true, None::<&str>)?;
            let setup_item =
                MenuItem::with_id(app, "setup", "セットアップ…", true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&settings, &setup_item, &quit])?;

            TrayIconBuilder::with_id("tray")
                .icon(app.default_window_icon().unwrap().clone())
                .tooltip("Speazy — 右Alt を押しながら話す")
                .menu(&menu)
                .show_menu_on_left_click(true)
                .on_menu_event(move |app, event| match event.id().as_ref() {
                    "quit" => app.exit(0),
                    "settings" => open_settings(app),
                    "setup" => open_setup(app),
                    _ => {}
                })
                .build(app)?;

            // The model is a gigabyte, so it cannot ship in the installer. On a
            // machine where it has not been fetched yet, starting the service
            // would only produce a tray icon that says "未接続" and no way to
            // find out why -- so the setup window opens instead, and the
            // service is started once it has something to load.
            if setup::is_ready(&handle) {
                ensure_service(&handle);
            } else {
                open_setup(&handle);
            }
            spawn_push_to_talk(handle.clone(), talk_key());
            spawn_connection_watch(handle);
            Ok(())
        })
        .on_window_event(|window, event| {
            // Closing the settings window should hide it, not quit the tool.
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                if window.label() == "main" {
                    api.prevent_close();
                    let _ = window.hide();
                }
            }
        })
        .build(tauri::generate_context!())
        .expect("error while running tauri application")
        .run(|app, event| {
            if let tauri::RunEvent::Exit = event {
                service::stop(app.state::<Service>().inner());
            }
        });
}

/// Watch whether the service is reachable, and show it.
///
/// This used to quit the app when spz-api went away. That was wrong twice over:
/// it could not tell "the launcher died" from "spz-api is restarting", and the
/// failure mode was the worst possible one -- the window vanishing out from
/// under someone reading it. A tray icon that says it is disconnected is
/// strictly better than one that disappears, and quitting is what the tray
/// menu is for.
fn spawn_connection_watch(app: AppHandle) {
    // Whoever launched us, so we can notice if they go away. The launcher kills
    // the shell in its cleanup, but a Ctrl+C can take the launcher out before
    // that runs -- and the previous answer to this (quit when the service is
    // unreachable) turned a missing service into a vanished window. Watching
    // the parent separates the two: "my launcher exited" is a reason to go,
    // "spz-api is not answering" is a reason to say so.
    let parent = parent_pid();
    std::thread::spawn(move || {
        let mut last: Option<bool> = None;
        loop {
            if let Some(pid) = parent {
                if !pid_alive(pid) {
                    app.exit(0);
                    return;
                }
            }
            let up = api_url().is_some_and(|base| {
                ureq::get(&format!("{base}/health"))
                    .config()
                    .timeout_global(Some(std::time::Duration::from_secs(2)))
                    .build()
                    .call()
                    .is_ok()
            });
            if last != Some(up) {
                last = Some(up);
                if let Some(tray) = app.tray_by_id("tray") {
                    let _ = tray.set_tooltip(Some(if up {
                        "Speazy — 右Alt を押しながら話す"
                    } else {
                        "Speazy — サービス未接続（spz-api を起動してください）"
                    }));
                }
                let _ = app.emit("connection", up);
            }
            std::thread::sleep(std::time::Duration::from_secs(3));
        }
    });
}

/// Make sure the service is up, starting it if nothing answers.
///
/// Reachable already means somebody else owns it -- another shell, or a
/// developer running `uv run spz-api` in a terminal -- so we attach and leave
/// its lifetime alone. Only a service we started ourselves gets stopped on the
/// way out. Which of the two ways it gets started is `service::resolve`'s
/// problem, not this function's.
fn ensure_service(app: &AppHandle) {
    if api_url().is_some_and(|base| {
        ureq::get(&format!("{base}/health"))
            .config()
            .timeout_global(Some(std::time::Duration::from_secs(2)))
            .build()
            .call()
            .is_ok()
    }) {
        return;
    }
    let Some(launch) = service::resolve(app) else {
        eprintln!(
            "spz-api が見つかりません。インストール版なら入れ直し、チェックアウトなら CODING_VOICE_HOME を設定してください"
        );
        return;
    };
    match service::spawn(&launch) {
        Ok(child) => {
            if let Ok(mut guard) = app.state::<Service>().0.lock() {
                *guard = Some(child);
            }
        }
        // 一番ありがちな失敗は、チェックアウトで動かしていて uv が無いこと。
        // 連絡手段はトレイしかないので、未接続表示にそのまま任せ、どちらの
        // 経路で失敗したのかだけログに残す。
        Err(err) => eprintln!("spz-api を起動できませんでした（{}）: {err}", launch.describe()),
    }
}

/// Start the service now that setup has produced something for it to load.
///
/// The setup window calls this when it finishes, so the first run goes
/// straight from "downloaded" to "ready" without asking anyone to restart.
#[tauri::command]
fn service_start(app: AppHandle) {
    ensure_service(&app);
}

/// Open the setup window, creating it the first time.
///
/// Focused, unlike the overlay: this one is asking for a decision, and on the
/// first run it is the only thing on screen that explains why nothing works
/// yet.
fn open_setup(app: &AppHandle) {
    if let Some(win) = app.get_webview_window("setup") {
        let _ = win.show();
        let _ = win.set_focus();
        return;
    }
    match WebviewWindowBuilder::new(app, "setup", WebviewUrl::App("setup.html".into()))
        .title("Speazy のセットアップ")
        .inner_size(520.0, 560.0)
        .resizable(true)
        .build()
    {
        Ok(win) => {
            let _ = win.set_focus();
        }
        Err(err) => eprintln!("セットアップ画面を開けませんでした: {err}"),
    }
}

/// Open the settings window, creating it the first time.
///
/// Not declared in tauri.conf.json on purpose. A window declared there is
/// created at startup even with `visible: false`, and creating it activates it
/// for an instant -- long enough to pull focus away from whatever the user was
/// doing, which for a tray tool that may never show a window at all is pure
/// cost. Building it on demand means launching the app disturbs nothing.
fn open_settings(app: &AppHandle) {
    if let Some(win) = app.get_webview_window("main") {
        let _ = win.show();
        let _ = win.set_focus();
        return;
    }
    match WebviewWindowBuilder::new(app, "main", WebviewUrl::App("index.html".into()))
        .title("Speazy 設定")
        .inner_size(560.0, 640.0)
        .resizable(true)
        .build()
    {
        Ok(win) => {
            let _ = win.set_focus();
        }
        Err(err) => eprintln!("設定ウィンドウを開けませんでした: {err}"),
    }
}

/// The process that started us, or None when we were launched directly.
///
/// Passed in by the launcher rather than discovered: walking the process tree
/// on Windows needs a snapshot API, and the launcher already knows its own pid.
fn parent_pid() -> Option<u32> {
    std::env::var("CODING_VOICE_PARENT_PID").ok()?.parse().ok()
}

#[cfg(windows)]
fn pid_alive(pid: u32) -> bool {
    use windows_sys::Win32::Foundation::{CloseHandle, STILL_ACTIVE};
    use windows_sys::Win32::System::Threading::{
        GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
    };
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if handle.is_null() {
            return false;
        }
        let mut code: u32 = 0;
        let ok = GetExitCodeProcess(handle, &mut code) != 0;
        CloseHandle(handle);
        ok && code == STILL_ACTIVE as u32
    }
}

#[cfg(not(windows))]
fn pid_alive(_pid: u32) -> bool {
    true
}

/// Which key holds the microphone open. Override with CODING_VOICE_KEY, e.g.
/// `muhenkan`, `alt_r`, or `vk:0x1D`.
fn talk_key() -> u32 {
    std::env::var("CODING_VOICE_KEY")
        .ok()
        .and_then(|name| hotkey::parse_key(&name))
        .unwrap_or(vk::RIGHT_ALT)
}

/// Optional global quit key. Empty disables it.
fn quit_key() -> Option<u32> {
    match std::env::var("CODING_VOICE_QUIT_KEY") {
        Ok(name) if name.trim().is_empty() => None,
        Ok(name) => hotkey::parse_key(&name),
        // F8: away from the talk keys, and not something an editor claims.
        Err(_) => Some(vk::F8),
    }
}

/// Turn raw key transitions into start / stop / cancel.
///
/// The cancel path is what makes a modifier usable as the talk key: if any
/// other key goes down while it is held, this was alt+tab rather than
/// dictation, and the take is thrown away instead of pasted.
fn spawn_push_to_talk(app: AppHandle, key: u32) {
    let (tx, rx) = channel::<KeyEvent>();
    hotkey::spawn(tx);
    let quit = quit_key();

    std::thread::spawn(move || {
        let mut held = false;
        let mut shortcut = false;
        for event in rx {
            // Quitting from the tray is the normal route, but the tray can be
            // hidden in the overflow area and a resident tool with no visible
            // way out is a bad tool.
            if let (Some(q), KeyEvent::Down(vk)) = (quit, event) {
                if vk == q {
                    app.exit(0);
                    return;
                }
            }
            match event {
                KeyEvent::Down(vk) if vk == key => {
                    if !held {
                        held = true;
                        shortcut = false;
                        post(&app, "/record/start");
                        show_overlay(&app);
                    }
                }
                KeyEvent::Down(_) if held => shortcut = true,
                KeyEvent::Up(vk) if vk == key && held => {
                    held = false;
                    post(&app, if shortcut { "/record/cancel" } else { "/record/stop" });
                }
                _ => {}
            }
        }
    });
}

/// Put the overlay near the bottom centre of the primary monitor.
fn position_overlay(win: &tauri::WebviewWindow) -> tauri::Result<()> {
    if let Ok(Some(monitor)) = win.primary_monitor() {
        let screen = monitor.size();
        let scale = monitor.scale_factor();
        let size = win.outer_size()?;
        let x = (screen.width as i32 - size.width as i32) / 2;
        // A little above the taskbar, where a status line is expected.
        let y = screen.height as i32 - size.height as i32 - (110.0 * scale) as i32;
        win.set_position(tauri::PhysicalPosition::new(x, y))?;
    }
    Ok(())
}
