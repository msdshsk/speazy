//! Push-to-talk key watching, per platform.
//!
//! Not built on the global-shortcut plugin, for two reasons that both come from
//! `RegisterHotKey`:
//!
//! * it cannot register a modifier on its own, so right Alt -- the key
//!   dictation tools conventionally use -- is impossible, and
//! * it reports a press, not a press *and* a release, so hold-to-talk cannot be
//!   built from it at all.
//!
//! Its key table also has no 無変換 / 変換, which are the best push-to-talk keys
//! on a Japanese keyboard precisely because nothing else uses them.
//!
//! So we watch keys ourselves. This is the OS-specific slice of the shell: a
//! low-level keyboard hook on Windows, and a CGEventTap on macOS (not yet
//! written). Everything above it is shared.

use std::sync::mpsc::Sender;

/// Raw key transitions. Virtual-key codes rather than a key enum, so a user can
/// bind any physical key including ones no cross-platform table names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyEvent {
    Down(u32),
    Up(u32),
}

/// Virtual-key codes worth naming. The rest can be given numerically.
pub mod vk {
    /// Right Alt. Windows reports the right Alt of a JIS keyboard as this.
    pub const RIGHT_ALT: u32 = 0xA5;
    /// 無変換 -- to the left of the space bar, and unused by almost everything.
    pub const MUHENKAN: u32 = 0x1D;
    /// 変換 -- to the right of the space bar.
    pub const HENKAN: u32 = 0x1C;
    /// F8. Used as the default quit key.
    pub const F8: u32 = 0x77;
}

pub fn parse_key(name: &str) -> Option<u32> {
    match name.to_ascii_lowercase().as_str() {
        "alt_r" | "right_alt" | "altright" => Some(vk::RIGHT_ALT),
        "muhenkan" | "nonconvert" => Some(vk::MUHENKAN),
        "henkan" | "convert" => Some(vk::HENKAN),
        "f8" => Some(vk::F8),
        other => other
            .strip_prefix("vk:")
            .and_then(|n| u32::from_str_radix(n.trim_start_matches("0x"), 16).ok().or_else(|| n.parse().ok())),
    }
}

#[cfg(windows)]
mod imp {
    use super::{KeyEvent, Sender};
    use std::sync::OnceLock;
    use windows_sys::Win32::Foundation::{LPARAM, LRESULT, WPARAM};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        CallNextHookEx, DispatchMessageW, GetMessageW, SetWindowsHookExW, KBDLLHOOKSTRUCT, MSG,
        WH_KEYBOARD_LL, WM_KEYDOWN, WM_KEYUP, WM_SYSKEYDOWN, WM_SYSKEYUP,
    };

    // The hook callback is a bare C function, so the channel has to be reachable
    // without a closure environment.
    static TX: OnceLock<Sender<KeyEvent>> = OnceLock::new();

    unsafe extern "system" fn hook(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        if code >= 0 {
            let info = &*(lparam as *const KBDLLHOOKSTRUCT);
            let event = match wparam as u32 {
                // Alt-modified keys arrive as SYSKEY rather than KEY, and right
                // Alt itself is one of them.
                WM_KEYDOWN | WM_SYSKEYDOWN => Some(KeyEvent::Down(info.vkCode)),
                WM_KEYUP | WM_SYSKEYUP => Some(KeyEvent::Up(info.vkCode)),
                _ => None,
            };
            if let (Some(event), Some(tx)) = (event, TX.get()) {
                let _ = tx.send(event);
            }
        }
        // Always pass the key on. Swallowing right Alt would break AltGr for
        // anyone on a layout that uses it, and swallowing keys we merely watch
        // is a good way to make a machine feel broken.
        CallNextHookEx(std::ptr::null_mut(), code, wparam, lparam)
    }

    /// Install the hook and pump messages. Never returns; call it on its own
    /// thread. A low-level hook only delivers events to a thread that runs a
    /// message loop, which is why this cannot just be a callback registration.
    pub fn listen(tx: Sender<KeyEvent>) {
        let _ = TX.set(tx);
        unsafe {
            if SetWindowsHookExW(WH_KEYBOARD_LL, Some(hook), std::ptr::null_mut(), 0).is_null() {
                eprintln!("キーボードフックを設定できませんでした");
                return;
            }
            let mut msg: MSG = std::mem::zeroed();
            while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
                DispatchMessageW(&msg);
            }
        }
    }
}

#[cfg(not(windows))]
mod imp {
    use super::{KeyEvent, Sender};

    /// macOS needs CGEventTapCreate plus the Accessibility permission, and
    /// Wayland has no equivalent at all. Until that is written the shell runs
    /// without a hotkey rather than refusing to start.
    pub fn listen(_tx: Sender<KeyEvent>) {
        eprintln!("このプラットフォームの押しっぱなしキーは未実装です");
    }
}

/// Start watching keys on a background thread.
pub fn spawn(tx: Sender<KeyEvent>) {
    std::thread::spawn(move || imp::listen(tx));
}
