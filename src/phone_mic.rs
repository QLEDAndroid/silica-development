//! Cable-only Android USB microphone bridge over ADB (`adb reverse` + localhost WebSocket).
//! Zero app install, zero Wi-Fi, zero root: streams raw 16-bit mono PCM over USB directly
//! into Silica Creator's Recording Mode capture ring.

use crate::recorder::LiveMeterSnapshot;
use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Prefix used in the Input Mic dropdown to distinguish USB Android devices from `cpal` mics.
pub const PHONE_USB_PREFIX: &str = "Phone (USB): ";

#[derive(Debug, Clone)]
pub struct UsbAndroidDevice {
    pub serial: String,
    pub model: String,
    pub authorized: bool,
}

impl UsbAndroidDevice {
    pub fn display_name(&self) -> String {
        if self.authorized {
            format!("{}{} [{}]", PHONE_USB_PREFIX, self.model, self.serial)
        } else {
            format!("{}{} [{} - Allow USB Debugging]", PHONE_USB_PREFIX, self.model, self.serial)
        }
    }
}

pub fn is_phone_usb_label(name: &str) -> bool {
    name.starts_with(PHONE_USB_PREFIX)
}

pub fn parse_serial_from_label(name: &str) -> Option<String> {
    let start = name.rfind('[')?;
    let end = name.rfind(']')?;
    if end <= start + 1 {
        return None;
    }
    let inside = &name[start + 1..end];
    let serial = inside.split(" - ").next()?.trim();
    if serial.is_empty() {
        None
    } else {
        Some(serial.to_string())
    }
}

fn new_cmd(program: &str) -> Command {
    #[allow(unused_mut)]
    let mut cmd = Command::new(program);
    #[cfg(windows)]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

/// Locates `adb` on PATH or common platform-tools locations next to the executable / SDK.
pub fn find_adb_binary() -> Option<String> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    let exe_name = if cfg!(windows) { "adb.exe" } else { "adb" };

    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join(exe_name));
            candidates.push(dir.join("platform-tools").join(exe_name));
            candidates.push(dir.join("tools").join(exe_name));
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join(exe_name));
        candidates.push(cwd.join("platform-tools").join(exe_name));
    }
    if cfg!(windows) {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            candidates.push(
                PathBuf::from(local)
                    .join("Android")
                    .join("Sdk")
                    .join("platform-tools")
                    .join("adb.exe"),
            );
        }
    } else if let Ok(home) = std::env::var("HOME") {
        candidates.push(
            PathBuf::from(home)
                .join("Android")
                .join("Sdk")
                .join("platform-tools")
                .join("adb"),
        );
    }

    for p in candidates {
        if p.is_file() {
            return Some(p.to_string_lossy().to_string());
        }
    }

    // Fall back to system PATH
    if new_cmd(exe_name)
        .arg("version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
    {
        return Some(exe_name.to_string());
    }
    None
}

/// Lists Android phones connected over USB via `adb devices -l`.
pub fn list_usb_android_devices() -> Vec<UsbAndroidDevice> {
    let Some(adb) = find_adb_binary() else {
        return Vec::new();
    };
    let Ok(out) = new_cmd(&adb).args(["devices", "-l"]).output() else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut result = Vec::new();
    for line in stdout.lines().skip(1) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Some(serial) = parts.next() else { continue };
        let Some(state) = parts.next() else { continue };
        if state != "device" && state != "unauthorized" {
            continue;
        }
        // Ignore wireless adb entries (host:port) — cable-only bridge
        if serial.contains(':') {
            continue;
        }
        let mut model = "Android".to_string();
        for tok in parts {
            if let Some(m) = tok.strip_prefix("model:") {
                model = m.replace('_', " ");
                break;
            }
        }
        result.push(UsbAndroidDevice {
            serial: serial.to_string(),
            model,
            authorized: state == "device",
        });
    }
    result
}

pub struct PhoneUsbBridge {
    adb_bin: String,
    serial: Option<String>,
    port: u16,
    stop_flag: Arc<AtomicBool>,
    connected: Arc<AtomicBool>,
    sample_rate: Arc<AtomicU32>,
    worker: Option<JoinHandle<()>>,
}

impl PhoneUsbBridge {
    #[allow(clippy::too_many_arguments)]
    pub fn start(
        serial: Option<String>,
        capturing: Arc<AtomicBool>,
        captured_buf: Arc<Mutex<Vec<f32>>>,
        meter_state: Arc<Mutex<LiveMeterSnapshot>>,
        monitor_ring: Arc<Mutex<VecDeque<f32>>>,
        monitor_enabled: Arc<AtomicBool>,
        sample_rate: Arc<AtomicU32>,
        input_gain_bits: Arc<AtomicU32>,
    ) -> Result<Self, String> {
        let adb_bin = find_adb_binary().ok_or_else(|| {
            "ADB not found. Install Android Platform-Tools or place adb.exe next to Silica Creator."
                .to_string()
        })?;

        let devices = list_usb_android_devices();
        let target_serial = match serial {
            Some(s) => {
                if let Some(d) = devices.iter().find(|d| d.serial == s) {
                    if !d.authorized {
                        return Err(
                            "Phone is unauthorized — tap 'Allow USB Debugging' on your phone."
                                .to_string(),
                        );
                    }
                    Some(s)
                } else {
                    return Err(format!("USB Android device '{s}' is no longer connected."));
                }
            }
            None => {
                let Some(d) = devices.first() else {
                    return Err(
                        "No Android phone detected over USB. Connect cable & enable USB Debugging."
                            .to_string(),
                    );
                };
                if !d.authorized {
                    return Err(
                        "Phone is unauthorized — tap 'Allow USB Debugging' on your phone."
                            .to_string(),
                    );
                }
                Some(d.serial.clone())
            }
        };

        // Bind IPv4 loopback first, then also bind IPv6 loopback on the same port
        // so Windows adb reverse works whether adb resolves localhost to 127.0.0.1 or ::1.
        let listener_v4 = TcpListener::bind("127.0.0.1:0")
            .map_err(|e| format!("Failed to bind local USB mic server: {e}"))?;
        let port = listener_v4
            .local_addr()
            .map_err(|e| format!("Failed to read local server port: {e}"))?
            .port();
        listener_v4
            .set_nonblocking(true)
            .map_err(|e| format!("Failed to configure IPv4 listener: {e}"))?;

        let listener_v6 = TcpListener::bind(format!("[::1]:{port}")).ok();
        if let Some(ref l6) = listener_v6 {
            let _ = l6.set_nonblocking(true);
        }

        let stop_flag = Arc::new(AtomicBool::new(false));
        let connected = Arc::new(AtomicBool::new(false));

        let stop_t = stop_flag.clone();
        let conn_t = connected.clone();
        let sr_t = sample_rate.clone();

        // Start accept loop BEFORE launching the browser on the phone so connections
        // are accepted immediately, and handle each TCP socket on its own thread.
        let worker = thread::spawn(move || {
            let mut listeners: Vec<TcpListener> = vec![listener_v4];
            if let Some(l6) = listener_v6 {
                listeners.push(l6);
            }
            while !stop_t.load(Ordering::Relaxed) {
                let mut accepted_any = false;
                for l in &listeners {
                    if let Ok((stream, _)) = l.accept() {
                        accepted_any = true;
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_millis(200)));
                        let _ = stream.set_nodelay(true);
                        let st = stop_t.clone();
                        let cn = conn_t.clone();
                        let cap = capturing.clone();
                        let buf = captured_buf.clone();
                        let met = meter_state.clone();
                        let mon = monitor_ring.clone();
                        let men = monitor_enabled.clone();
                        let sr = sr_t.clone();
                        let gb = input_gain_bits.clone();
                        thread::spawn(move || {
                            handle_client(stream, &st, &cn, &cap, &buf, &met, &mon, &men, &sr, &gb);
                        });
                    }
                }
                if !accepted_any {
                    thread::sleep(Duration::from_millis(15));
                }
            }
        });

        // Set up USB reverse tunnel: phone localhost:<port> -> desktop localhost:<port>
        let mut rev = new_cmd(&adb_bin);
        if let Some(ref s) = target_serial {
            rev.args(["-s", s]);
        }
        let rev_out = rev
            .args(["reverse", &format!("tcp:{port}"), &format!("tcp:{port}")])
            .output()
            .map_err(|e| format!("Failed to run adb reverse: {e}"))?;
        if !rev_out.status.success() {
            let err = String::from_utf8_lossy(&rev_out.stderr);
            return Err(format!("adb reverse failed: {}", err.trim()));
        }

        // Give adbd a brief moment to open the phone-side loopback socket before opening Chrome
        thread::sleep(Duration::from_millis(150));

        // Open the built-in localhost USB mic page in Android's browser (zero app install)
        let url = format!("http://127.0.0.1:{port}/");
        let mut launch = new_cmd(&adb_bin);
        if let Some(ref s) = target_serial {
            launch.args(["-s", s]);
        }
        let _ = launch
            .args([
                "shell",
                "am",
                "start",
                "-a",
                "android.intent.action.VIEW",
                "-d",
                &url,
            ])
            .output();

        Ok(Self {
            adb_bin,
            serial: target_serial,
            port,
            stop_flag,
            connected,
            sample_rate,
            worker: Some(worker),
        })
    }

    pub fn is_connected(&self) -> bool {
        self.connected.load(Ordering::Relaxed)
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate.load(Ordering::Relaxed).max(8000)
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
        let mut cmd = new_cmd(&self.adb_bin);
        if let Some(ref s) = self.serial {
            cmd.args(["-s", s]);
        }
        let _ = cmd
            .args(["reverse", "--remove", &format!("tcp:{}", self.port)])
            .output();
    }
}

impl Drop for PhoneUsbBridge {
    fn drop(&mut self) {
        self.stop();
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_client(
    mut stream: TcpStream,
    stop_flag: &Arc<AtomicBool>,
    connected: &Arc<AtomicBool>,
    capturing: &Arc<AtomicBool>,
    captured_buf: &Arc<Mutex<Vec<f32>>>,
    meter_state: &Arc<Mutex<LiveMeterSnapshot>>,
    monitor_ring: &Arc<Mutex<VecDeque<f32>>>,
    monitor_enabled: &Arc<AtomicBool>,
    sample_rate: &Arc<AtomicU32>,
    input_gain_bits: &Arc<AtomicU32>,
) {
    let mut header_buf = Vec::with_capacity(1024);
    let mut byte = [0_u8; 1];
    let mut attempts = 0;
    while !stop_flag.load(Ordering::Relaxed) && header_buf.len() < 8192 {
        match stream.read(&mut byte) {
            Ok(0) => return,
            Ok(_) => {
                header_buf.push(byte[0]);
                if header_buf.ends_with(b"\r\n\r\n") {
                    break;
                }
            }
            Err(ref e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                attempts += 1;
                if attempts > 15 {
                    return;
                }
            }
            Err(_) => return,
        }
    }

    let req = String::from_utf8_lossy(&header_buf);
    let first_line = req.lines().next().unwrap_or("");

    // Check for WebSocket upgrade on /ws
    if first_line.starts_with("GET /ws") {
        let mut ws_key = None;
        for line in req.lines().skip(1) {
            if let Some((k, v)) = line.split_once(':') {
                if k.trim().eq_ignore_ascii_case("sec-websocket-key") {
                    ws_key = Some(v.trim().to_string());
                    break;
                }
            }
        }
        let Some(key) = ws_key else {
            let _ = stream.write_all(b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n");
            return;
        };

        let accept = ws_accept_key(&key);
        let resp = format!(
            "HTTP/1.1 101 Switching Protocols\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Accept: {accept}\r\n\r\n"
        );
        if stream.write_all(resp.as_bytes()).is_err() {
            return;
        }

        connected.store(true, Ordering::Relaxed);
        serve_websocket_pcm(
            &mut stream,
            stop_flag,
            capturing,
            captured_buf,
            meter_state,
            monitor_ring,
            monitor_enabled,
            sample_rate,
            input_gain_bits,
        );
        connected.store(false, Ordering::Relaxed);
        return;
    }

    // Serve the self-contained USB Mic web page on /
    let html = PHONE_MIC_HTML.as_bytes();
    let resp = format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: text/html; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         Cache-Control: no-store\r\n\
         Connection: close\r\n\r\n",
        html.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.write_all(html);
}

#[allow(clippy::too_many_arguments)]
fn serve_websocket_pcm(
    stream: &mut TcpStream,
    stop_flag: &Arc<AtomicBool>,
    capturing: &Arc<AtomicBool>,
    captured_buf: &Arc<Mutex<Vec<f32>>>,
    meter_state: &Arc<Mutex<LiveMeterSnapshot>>,
    monitor_ring: &Arc<Mutex<VecDeque<f32>>>,
    monitor_enabled: &Arc<AtomicBool>,
    sample_rate: &Arc<AtomicU32>,
    input_gain_bits: &Arc<AtomicU32>,
) {
    let mut mono_buf: Vec<f32> = Vec::with_capacity(2048);

    while !stop_flag.load(Ordering::Relaxed) {
        let mut hdr = [0_u8; 2];
        if !read_exact_interruptible(stream, &mut hdr, stop_flag) {
            break;
        }
        let opcode = hdr[0] & 0x0F;
        let masked = (hdr[1] & 0x80) != 0;
        let len7 = (hdr[1] & 0x7F) as u64;

        let payload_len: usize = if len7 < 126 {
            len7 as usize
        } else if len7 == 126 {
            let mut ext = [0_u8; 2];
            if !read_exact_interruptible(stream, &mut ext, stop_flag) {
                break;
            }
            u16::from_be_bytes(ext) as usize
        } else {
            let mut ext = [0_u8; 8];
            if !read_exact_interruptible(stream, &mut ext, stop_flag) {
                break;
            }
            let n = u64::from_be_bytes(ext);
            if n > 2 * 1024 * 1024 {
                break;
            }
            n as usize
        };

        let mut mask = [0_u8; 4];
        if masked && !read_exact_interruptible(stream, &mut mask, stop_flag) {
            break;
        }

        let mut payload = vec![0_u8; payload_len];
        if payload_len > 0 && !read_exact_interruptible(stream, &mut payload, stop_flag) {
            break;
        }
        if masked {
            for (i, b) in payload.iter_mut().enumerate() {
                *b ^= mask[i & 3];
            }
        }

        match opcode {
            0x8 => break, // Close
            0x9 => {
                // Ping -> Pong
                let _ = stream.write_all(&[0x8A, 0x00]);
            }
            0x1 => {
                // Text frame: e.g. "SR:48000"
                if let Ok(txt) = std::str::from_utf8(&payload) {
                    if let Some(sr_str) = txt.trim().strip_prefix("SR:") {
                        if let Ok(sr) = sr_str.trim().parse::<u32>() {
                            if (8000..=192000).contains(&sr) {
                                sample_rate.store(sr, Ordering::Relaxed);
                            }
                        }
                    }
                }
            }
            0x2 => {
                // Binary frame: little-endian signed 16-bit mono PCM
                let n_samples = payload.len() / 2;
                if n_samples == 0 {
                    continue;
                }
                mono_buf.clear();
                mono_buf.reserve(n_samples);
                let mut peak = 0.0_f32;
                let mut sum_sq = 0.0_f32;
                let gain = f32::from_bits(input_gain_bits.load(Ordering::Relaxed)).clamp(0.25_f32, 16.0_f32);
                for chunk in payload.chunks_exact(2) {
                    let s16 = i16::from_le_bytes([chunk[0], chunk[1]]);
                    let raw = (s16 as f32) / 32768.0_f32 * gain;
                    let s = if raw.abs() > 0.92_f32 {
                        raw.signum() * (0.92_f32 + 0.07_f32 * ((raw.abs() - 0.92_f32) * 4.0_f32).tanh())
                    } else {
                        raw
                    };
                    let a = s.abs();
                    if a > peak {
                        peak = a;
                    }
                    sum_sq += s * s;
                    mono_buf.push(s);
                }

                let rms = (sum_sq / n_samples as f32).sqrt();
                let peak_db = if peak > 1e-9_f32 {
                    20.0_f32 * peak.log10()
                } else {
                    -60.0_f32
                };
                let rms_db = if rms > 1e-9_f32 {
                    20.0_f32 * rms.log10()
                } else {
                    -60.0_f32
                };

                if let Ok(mut m) = meter_state.try_lock() {
                    m.peak_db = peak_db.max(-60.0_f32);
                    m.rms_db = rms_db.max(-60.0_f32);
                    m.clipped = peak_db > -0.3_f32;
                    m.preview_peaks.push(peak.min(1.0_f32));
                    if m.preview_peaks.len() > 240 {
                        let excess = m.preview_peaks.len() - 240;
                        m.preview_peaks.drain(0..excess);
                    }
                }

                if monitor_enabled.load(Ordering::Relaxed) {
                    if let Ok(mut q) = monitor_ring.lock() {
                        for &s in &mono_buf {
                            if q.len() >= 4096 {
                                q.pop_front();
                            }
                            q.push_back(s);
                        }
                    }
                }

                if capturing.load(Ordering::Relaxed) {
                    if let Ok(mut b) = captured_buf.lock() {
                        b.extend_from_slice(&mono_buf);
                    }
                }
            }
            _ => {}
        }
    }
}

fn read_exact_interruptible(
    stream: &mut TcpStream,
    buf: &mut [u8],
    stop_flag: &Arc<AtomicBool>,
) -> bool {
    let mut offset = 0;
    while offset < buf.len() {
        if stop_flag.load(Ordering::Relaxed) {
            return false;
        }
        match stream.read(&mut buf[offset..]) {
            Ok(0) => return false,
            Ok(n) => offset += n,
            Err(ref e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                continue;
            }
            Err(_) => return false,
        }
    }
    true
}

// ---------------------------------------------------------------------------
// Minimal RFC 6455 Sec-WebSocket-Accept (SHA-1 + Base64, zero extra crates)
// ---------------------------------------------------------------------------

fn ws_accept_key(client_key: &str) -> String {
    let mut input = Vec::with_capacity(client_key.len() + 36);
    input.extend_from_slice(client_key.as_bytes());
    input.extend_from_slice(b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11");
    let digest = sha1(&input);
    base64_encode(&digest)
}

fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h0: u32 = 0x6745_2301;
    let mut h1: u32 = 0xEFCD_AB89;
    let mut h2: u32 = 0x98BA_DCFE;
    let mut h3: u32 = 0x1032_5476;
    let mut h4: u32 = 0xC3D2_E1F0;

    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0x00);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0_u32; 80];
    for chunk in msg.chunks_exact(64) {
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }

        let (mut a, mut b, mut c, mut d, mut e) = (h0, h1, h2, h3, h4);
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999_u32),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1_u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC_u32),
                _ => (b ^ c ^ d, 0xCA62_C1D6_u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        h0 = h0.wrapping_add(a);
        h1 = h1.wrapping_add(b);
        h2 = h2.wrapping_add(c);
        h3 = h3.wrapping_add(d);
        h4 = h4.wrapping_add(e);
    }

    let mut out = [0_u8; 20];
    out[0..4].copy_from_slice(&h0.to_be_bytes());
    out[4..8].copy_from_slice(&h1.to_be_bytes());
    out[8..12].copy_from_slice(&h2.to_be_bytes());
    out[12..16].copy_from_slice(&h3.to_be_bytes());
    out[16..20].copy_from_slice(&h4.to_be_bytes());
    out
}

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 63) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 63) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

const PHONE_MIC_HTML: &str = r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,user-scalable=no">
<title>Silica USB Mic</title>
<style>
  :root { color-scheme: dark; }
  body {
    margin: 0; min-height: 100vh; display: flex; align-items: center; justify-content: center;
    background: #191919; color: #ececec; font-family: system-ui, -apple-system, sans-serif;
  }
  .card {
    width: min(92vw, 390px); background: #222222; border: 1px solid #353535;
    border-radius: 14px; padding: 22px; text-align: center; box-sizing: border-box;
  }
  h1 { margin: 0 0 4px; font-size: 20px; font-weight: 600; }
  .sub { color: #9c9c9c; font-size: 13px; margin-bottom: 16px; }
  .row { text-align: left; margin-bottom: 12px; }
  .row label { display: flex; justify-content: space-between; font-size: 12px; color: #b6b6b6; margin-bottom: 5px; }
  select, input[type=range] {
    width: 100%; box-sizing: border-box; background: #181818; color: #ececec;
    border: 1px solid #3c3c3c; border-radius: 8px; padding: 8px 10px; font-size: 13px;
  }
  input[type=range] { padding: 0; accent-color: #90EE91; }
  .btn {
    width: 100%; padding: 14px 18px; border-radius: 10px; border: 0; font-size: 16px;
    font-weight: 600; cursor: pointer; background: #90EE91; color: #141414; margin-top: 4px;
  }
  .btn.active { background: #e05252; color: #fff; }
  .meter-wrap {
    margin: 16px 0 10px; height: 14px; background: #141414; border-radius: 7px; overflow: hidden;
  }
  .meter-fill { height: 100%; width: 0%; background: #90EE91; }
  .status { font-size: 13px; color: #b6b6b6; min-height: 18px; }
  .hint { margin-top: 12px; font-size: 12px; color: #7e7e7e; line-height: 1.4; }
</style>
</head>
<body>
<div class="card">
  <h1>Silica USB Mic</h1>
  <div class="sub">Studio 48 kHz Raw Mono PCM over USB</div>
  <div class="row">
    <label><span>Phone Microphone</span></label>
    <select id="micSel"><option value="">Default Built-in Mic</option></select>
  </div>
  <div class="row">
    <label><span>Mic Boost</span><span id="gainVal">+6.0 dB (2.0x)</span></label>
    <input id="gainSlider" type="range" min="1.0" max="5.0" step="0.1" value="2.0">
  </div>
  <button id="toggle" class="btn">Connect Mic</button>
  <div class="meter-wrap"><div id="fill" class="meter-fill"></div></div>
  <div id="status" class="status">Tap Connect Mic to stream to Silica Creator</div>
  <div class="hint">Disconnect Bluetooth earbuds from your phone (pair them to PC only) so Android uses its full-quality built-in mic instead of low-quality Bluetooth HFP.</div>
</div>
<script>
const btn = document.getElementById('toggle');
const fill = document.getElementById('fill');
const statusEl = document.getElementById('status');
const micSel = document.getElementById('micSel');
const gainSlider = document.getElementById('gainSlider');
const gainVal = document.getElementById('gainVal');

let ws = null, ctx = null, stream = null, proc = null, running = false;
let phoneGain = 2.0;
let lastUiMs = 0;

function updateGainLabel() {
  phoneGain = parseFloat(gainSlider.value) || 2.0;
  const db = 20 * Math.log10(phoneGain);
  gainVal.textContent = `+${db.toFixed(1)} dB (${phoneGain.toFixed(1)}x)`;
}
gainSlider.addEventListener('input', updateGainLabel);
updateGainLabel();

async function refreshMics() {
  try {
    const devs = await navigator.mediaDevices.enumerateDevices();
    const cur = micSel.value;
    micSel.innerHTML = '<option value="">Default Built-in Mic</option>';
    for (const d of devs) {
      if (d.kind === 'audioinput') {
        const opt = document.createElement('option');
        opt.value = d.deviceId;
        opt.textContent = d.label || `Microphone ${micSel.options.length}`;
        micSel.appendChild(opt);
      }
    }
    if (cur) micSel.value = cur;
  } catch (_) {}
}

async function startMic() {
  try {
    statusEl.textContent = 'Requesting raw microphone...';
    const audioConstraints = {
      channelCount: 1,
      sampleRate: { ideal: 48000 },
      sampleSize: 16,
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false
    };
    if (micSel.value) {
      audioConstraints.deviceId = { exact: micSel.value };
    }
    stream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraints });
    refreshMics();

    ctx = new (window.AudioContext || window.webkitAudioContext)();
    if (ctx.state === 'suspended') { await ctx.resume(); }
    const src = ctx.createMediaStreamSource(stream);
    proc = ctx.createScriptProcessor(2048, 1, 1);

    ws = new WebSocket(`ws://${location.host}/ws`);
    ws.binaryType = 'arraybuffer';
    ws.onopen = () => {
      ws.send(`SR:${ctx.sampleRate}`);
      running = true;
      btn.textContent = 'Disconnect Mic';
      btn.classList.add('active');
      const track = stream.getAudioTracks()[0];
      const lbl = track && track.label ? ` • ${track.label}` : '';
      statusEl.textContent = `Connected • ${(ctx.sampleRate/1000).toFixed(1)} kHz Mono${lbl}`;
    };
    ws.onclose = () => stopMic('Disconnected');
    ws.onerror = () => stopMic('USB connection error');

    proc.onaudioprocess = (ev) => {
      if (!running || !ws || ws.readyState !== 1) return;
      const input = ev.inputBuffer.getChannelData(0);
      const out = new Int16Array(input.length);
      let peak = 0;
      const g = phoneGain;
      for (let i = 0; i < input.length; i++) {
        let s = input[i] * g;
        if (s > 0.92) s = 0.92 + 0.07 * Math.tanh((s - 0.92) * 4.0);
        else if (s < -0.92) s = -0.92 - 0.07 * Math.tanh((-s - 0.92) * 4.0);
        if (s > 1) s = 1; else if (s < -1) s = -1;
        const a = Math.abs(s);
        if (a > peak) peak = a;
        out[i] = s < 0 ? (s * 32768) | 0 : (s * 32767) | 0;
      }
      ws.send(out.buffer);
      const now = performance.now();
      if (now - lastUiMs > 65) {
        lastUiMs = now;
        fill.style.width = Math.min(100, peak * 110).toFixed(0) + '%';
      }
    };

    const zero = ctx.createGain();
    zero.gain.value = 0;
    src.connect(proc);
    proc.connect(zero);
    zero.connect(ctx.destination);
    if (navigator.wakeLock) { navigator.wakeLock.request('screen').catch(() => {}); }
  } catch (e) {
    stopMic('Mic error: ' + (e && e.message ? e.message : e));
  }
}

function stopMic(msg) {
  running = false;
  if (proc) { try { proc.disconnect(); } catch(_){} proc = null; }
  if (ctx) { try { ctx.close(); } catch(_){} ctx = null; }
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  if (ws) { try { ws.close(); } catch(_){} ws = null; }
  btn.textContent = 'Connect Mic';
  btn.classList.remove('active');
  fill.style.width = '0%';
  statusEl.textContent = msg || 'Stopped';
}

btn.onclick = () => running ? stopMic('Stopped') : startMic();
</script>
</body>
</html>
"#;
