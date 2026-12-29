use serde::Deserialize;
use std::io::{BufRead, BufReader};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
#[cfg(windows)]
use std::os::windows::process::CommandExt;
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;
use std::sync::mpsc::Sender;

#[derive(Clone, Debug, Deserialize)]
pub struct AddonMode {
    pub id: String,
    pub label: String,
    pub subcommand: String,
    pub input_flag: String,
    pub input_kind: String, // "file" or "dir"
    #[serde(default)]
    pub file_filter_name: String,
    #[serde(default)]
    pub file_filter_exts: Vec<String>,
    #[serde(default)]
    pub extra_args: Vec<String>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct AddonUiButton {
    pub id: String,
    pub label: String,
    #[serde(default = "default_placement")]
    pub placement: String, // "toolbar", "menu", "both", "file_import", "wizard"
    #[serde(default)]
    pub tooltip: String,
    #[serde(default)]
    pub color_hex: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub detached: bool,
    #[serde(default)]
    pub open_mode_id: String, // If non-empty, opens native addon dialog pre-selected to this mode
}

fn default_placement() -> String {
    "toolbar".to_string()
}

#[derive(Clone, Debug, Deserialize)]
pub struct AddonTheme {
    pub id: String,
    pub name: String,
    #[serde(default = "default_true")]
    pub dark: bool,
    #[serde(default)]
    pub panel_bg: String,
    #[serde(default)]
    pub window_bg: String,
    #[serde(default)]
    pub extreme_bg: String,
    #[serde(default)]
    pub accent: String,
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub widget_bg: String,
    #[serde(default)]
    pub widget_hover: String,
    #[serde(default)]
    pub widget_active: String,
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, Deserialize)]
pub struct AddonHook {
    pub event: String, // e.g. "on_build_complete"
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub detached: bool,
}

#[derive(Clone, Debug, Deserialize)]
pub struct AddonManifest {
    pub id: String,
    pub name: String,
    pub version: String,
    pub description: String,
    pub runner: String, // "python" or "exe"
    pub entry: String,  // relative path inside addon folder
    #[serde(default)]
    pub modes: Vec<AddonMode>,
    #[serde(default)]
    pub ui_buttons: Vec<AddonUiButton>,
    #[serde(default)]
    pub themes: Vec<AddonTheme>,
    #[serde(default)]
    pub hooks: Vec<AddonHook>,
    #[serde(default)]
    pub capabilities: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct DiscoveredAddon {
    pub dir: PathBuf,
    pub manifest: AddonManifest,
}

#[derive(Clone, Debug, Default)]
pub struct AddonActionContext {
    pub project_dir: Option<PathBuf>,
    pub last_nofs: Option<PathBuf>,
    pub group: String,
    pub sample_wav: Option<PathBuf>,
}

pub enum AddonEvent {
    Log(String),
    Finished(Result<String, String>),
}

pub fn parse_hex_rgb(hex: &str) -> Option<[u8; 3]> {
    let s = hex.trim().trim_start_matches('#');
    if s.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(&s[0..2], 16).ok()?;
    let g = u8::from_str_radix(&s[2..4], 16).ok()?;
    let b = u8::from_str_radix(&s[4..6], 16).ok()?;
    Some([r, g, b])
}

pub fn discover_addons() -> Vec<DiscoveredAddon> {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            roots.push(parent.join("addons"));
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let p = cwd.join("addons");
        if !roots.contains(&p) {
            roots.push(p);
        }
    }

    let mut found = Vec::new();
    let mut seen_ids = std::collections::HashSet::new();
    for addons_root in roots {
        let Ok(rd) = std::fs::read_dir(&addons_root) else {
            continue;
        };
        for entry in rd.flatten() {
            let dir = entry.path();
            if !dir.is_dir() {
                continue;
            }
            let mf_path = dir.join("addon.json");
            if !mf_path.is_file() {
                continue;
            }
            if let Ok(raw) = std::fs::read_to_string(&mf_path) {
                if let Ok(manifest) = serde_json::from_str::<AddonManifest>(&raw) {
                    if is_safe_addon_entry(&manifest.entry) && seen_ids.insert(manifest.id.clone()) {
                        found.push(DiscoveredAddon { dir, manifest });
                    }
                }
            }
        }
    }
    found.sort_by(|a, b| a.manifest.name.cmp(&b.manifest.name));
    found
}

fn expand_arg_template(raw: &str, addon_dir: &Path, ctx: &AddonActionContext) -> String {
    let proj = ctx
        .project_dir
        .as_ref()
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_default();
    let nofs = ctx
        .last_nofs
        .as_ref()
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_default();
    let wav = ctx
        .sample_wav
        .as_ref()
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_default();
    raw.replace("{project_dir}", &proj)
        .replace("{last_nofs}", &nofs)
        .replace("{group}", &ctx.group)
        .replace("{sample_wav}", &wav)
        .replace("{addon_dir}", &addon_dir.to_string_lossy())
}

fn is_safe_addon_entry(entry: &str) -> bool {
    let trimmed = entry.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return false;
    }
    let p = Path::new(trimmed);
    if p.is_absolute() {
        return false;
    }
    let mut has_normal = false;
    for comp in p.components() {
        match comp {
            Component::Normal(_) => has_normal = true,
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return false,
        }
    }
    has_normal
}

pub fn build_addon_command(addon: &DiscoveredAddon) -> Command {
    let safe_entry = if is_safe_addon_entry(&addon.manifest.entry) {
        addon.manifest.entry.trim()
    } else {
        ""
    };
    let mut entry_path = addon.dir.join(safe_entry);
    if !safe_entry.is_empty() && addon.manifest.runner != "python" && !entry_path.is_file() {
        // Cross-platform binary resolution (.exe on Windows, or sibling next to Silica-Creator.exe)
        let exe_name = if cfg!(target_os = "windows") && !safe_entry.ends_with(".exe") {
            format!("{safe_entry}.exe")
        } else {
            safe_entry.to_string()
        };
        let cand_dir = addon.dir.join(&exe_name);
        if cand_dir.is_file() {
            entry_path = cand_dir;
        } else if Path::new(&exe_name).components().count() == 1 {
            if let Ok(cur) = std::env::current_exe() {
                if let Some(parent) = cur.parent() {
                    let sibling = parent.join(&exe_name);
                    if sibling.is_file() {
                        entry_path = sibling;
                    }
                }
            }
        }
    }
    let mut cmd = if addon.manifest.runner == "python" {
        let py_bin = if cfg!(target_os = "windows") {
            "python"
        } else {
            "python3"
        };
        let mut c = Command::new(py_bin);
        c.arg(&entry_path);
        c
    } else {
        Command::new(&entry_path)
    };
    cmd.current_dir(&addon.dir).env("PYTHONUNBUFFERED", "1");
    #[cfg(windows)]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

/// Launch a declarative UI button or hook action safely in an isolated subprocess.
pub fn run_addon_action(
    addon: DiscoveredAddon,
    label: String,
    arg_templates: Vec<String>,
    detached: bool,
    ctx: AddonActionContext,
    tx: Option<Sender<AddonEvent>>,
) -> Result<(), String> {
    let mut cmd = build_addon_command(&addon);
    for raw in &arg_templates {
        let expanded = expand_arg_template(raw, &addon.dir, &ctx);
        cmd.arg(expanded);
    }

    if detached {
        cmd.stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        cmd.spawn()
            .map_err(|e| format!("[Addon:{}] Failed to launch '{}': {}", addon.manifest.name, label, e))?;
        if let Some(t) = tx {
            let _ = t.send(AddonEvent::Log(format!(
                "[Addon:{}] Launched '{}' in background window.",
                addon.manifest.name, label
            )));
        }
        return Ok(());
    }

    std::thread::spawn(move || {
        if let Some(t) = &tx {
            let _ = t.send(AddonEvent::Log(format!(
                "[Addon:{}] Running '{}' ...",
                addon.manifest.name, label
            )));
        }
        cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
        match cmd.spawn() {
            Ok(mut child) => {
                let err_handle = child.stderr.take().map(|stderr| {
                    let tx_err = tx.clone();
                    let name = addon.manifest.name.clone();
                    std::thread::spawn(move || {
                        let reader = BufReader::new(stderr);
                        for line in reader.lines().flatten() {
                            if let Some(t) = &tx_err {
                                let _ = t.send(AddonEvent::Log(format!("[Addon:{}:err] {}", name, line)));
                            }
                        }
                    })
                });
                if let Some(stdout) = child.stdout.take() {
                    let reader = BufReader::new(stdout);
                    for line in reader.lines().flatten() {
                        if let Some(t) = &tx {
                            let _ = t.send(AddonEvent::Log(format!("[Addon:{}] {}", addon.manifest.name, line)));
                        }
                    }
                }
                if let Some(h) = err_handle {
                    let _ = h.join();
                }
                if let Some(t) = &tx {
                    match child.wait() {
                        Ok(st) if st.success() => {
                            let _ = t.send(AddonEvent::Finished(Ok(format!(
                                "[Addon:{}] '{}' completed.",
                                addon.manifest.name, label
                            ))));
                        }
                        Ok(st) => {
                            let _ = t.send(AddonEvent::Finished(Err(format!(
                                "[Addon:{}] '{}' exited with status {}",
                                addon.manifest.name, label, st
                            ))));
                        }
                        Err(e) => {
                            let _ = t.send(AddonEvent::Finished(Err(format!(
                                "[Addon:{}] Wait error: {}",
                                addon.manifest.name, e
                            ))));
                        }
                    }
                }
            }
            Err(e) => {
                if let Some(t) = &tx {
                    let _ = t.send(AddonEvent::Finished(Err(format!(
                        "[Addon:{}] Failed to launch '{}': {}",
                        addon.manifest.name, label, e
                    ))));
                }
            }
        }
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run_addon_async(
    addon: DiscoveredAddon,
    mode: AddonMode,
    input_path: PathBuf,
    output_nofs: PathBuf,
    voice_name: String,
    vendor: String,
    profile_png: String,
    background_png: String,
    language: String,
    version: String,
    export_sfpk: bool,
    store_llsm: bool,
    tx: Sender<AddonEvent>,
) {
    std::thread::spawn(move || {
        let entry_path = addon.dir.join(&addon.manifest.entry);
        let mut cmd = build_addon_command(&addon);

        cmd.arg(&mode.subcommand)
            .arg(&mode.input_flag)
            .arg(&input_path)
            .arg("--output")
            .arg(&output_nofs);

        if !voice_name.trim().is_empty() {
            cmd.arg("--name").arg(voice_name.trim());
        }
        if !vendor.trim().is_empty() {
            cmd.arg("--vendor").arg(vendor.trim());
        }
        if !profile_png.trim().is_empty() {
            cmd.arg("--profile").arg(profile_png.trim());
        }
        if !background_png.trim().is_empty() {
            cmd.arg("--background").arg(background_png.trim());
        }
        if !language.trim().is_empty() {
            cmd.arg("--language").arg(language.trim());
        }
        let ver = if version.trim().is_empty() { "100" } else { version.trim() };
        cmd.arg("--version").arg(ver);
        for a in &mode.extra_args {
            cmd.arg(a);
        }
        if export_sfpk {
            cmd.arg("--export-sfpk");
        }
        if store_llsm {
            cmd.arg("--store-llsm");
        }

        let _ = tx.send(AddonEvent::Log(format!(
            "[Addon:{}] Starting {} ...",
            addon.manifest.name, mode.label
        )));
        cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

        match cmd.spawn() {
            Ok(mut child) => {
                let err_handle = child.stderr.take().map(|stderr| {
                    let tx_err = tx.clone();
                    std::thread::spawn(move || {
                        let reader = BufReader::new(stderr);
                        for line in reader.lines().flatten() {
                            let _ = tx_err.send(AddonEvent::Log(format!("[Addon:err] {line}")));
                        }
                    })
                });
                if let Some(stdout) = child.stdout.take() {
                    let reader = BufReader::new(stdout);
                    for line in reader.lines().flatten() {
                        let _ = tx.send(AddonEvent::Log(format!("[Addon] {line}")));
                    }
                }
                if let Some(h) = err_handle {
                    let _ = h.join();
                }
                match child.wait() {
                    Ok(st) if st.success() => {
                        let _ = tx.send(AddonEvent::Finished(Ok(format!(
                            "[Addon:{}] Finished cleanly -> {}",
                            addon.manifest.name,
                            output_nofs.display()
                        ))));
                    }
                    Ok(st) => {
                        let _ = tx.send(AddonEvent::Finished(Err(format!(
                            "[Addon:{}] Exited with status {st}",
                            addon.manifest.name
                        ))));
                    }
                    Err(e) => {
                        let _ = tx.send(AddonEvent::Finished(Err(format!(
                            "[Addon:{}] Wait error: {e}",
                            addon.manifest.name
                        ))));
                    }
                }
            }
            Err(e) => {
                let _ = tx.send(AddonEvent::Finished(Err(format!(
                    "[Addon:{}] Failed to launch ({}): {e}. Ensure Python 3 is on PATH for Python addons.",
                    addon.manifest.name,
                    Path::new(&entry_path).display()
                ))));
            }
        }
    });
}

#[derive(Debug, Clone)]
pub struct DetectedVoiceColor {
    pub orig_name: String,
    pub enabled: bool,
    pub display_name: String,
    pub alias: String,
    pub pitches: Vec<String>,
    pub entries: usize,
    pub is_base: bool,
}

#[derive(Debug, Clone, Default)]
pub struct UtauScanResult {
    pub colors: Vec<DetectedVoiceColor>,
    pub name: String,
    pub vendor: String,
    pub profile_png: String,
    pub background_png: String,
}

pub fn scan_utau_colors_via_addon(
    addon: &DiscoveredAddon,
    bank_dir: &Path,
) -> Result<UtauScanResult, String> {
    if !bank_dir.is_dir() {
        return Err("UTAU bank folder not found.".to_string());
    }
    let mut cmd = build_addon_command(addon);
    cmd.arg("utau")
        .arg("--bank")
        .arg(bank_dir)
        .arg("--scan-colors");
    let out = cmd
        .output()
        .map_err(|e| format!("Failed to scan UTAU voice colors: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!("UTAU color scan failed: {}", err.trim()));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let val: serde_json::Value = serde_json::from_str(stdout.trim())
        .map_err(|e| format!("Invalid UTAU color scan JSON: {e}"))?;
    let mut colors = Vec::new();
    if let Some(arr) = val.get("colors").and_then(|v| v.as_array()) {
        for item in arr {
            let orig = item
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            if orig.is_empty() {
                continue;
            }
            let pitches: Vec<String> = item
                .get("pitches")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            let entries = item.get("entries").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let is_base = item.get("is_base").and_then(|v| v.as_bool()).unwrap_or(false);
            let default_alias = if is_base {
                String::new()
            } else {
                orig.clone()
            };
            colors.push(DetectedVoiceColor {
                orig_name: orig.clone(),
                enabled: true,
                display_name: orig,
                alias: default_alias,
                pitches,
                entries,
                is_base,
            });
        }
    }
    let meta = val.get("meta");
    let mstr = |k: &str| {
        meta.and_then(|m| m.get(k))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string()
    };
    Ok(UtauScanResult {
        colors,
        name: mstr("name"),
        vendor: mstr("vendor"),
        profile_png: mstr("profile_png"),
        background_png: mstr("background_png"),
    })
}

pub fn scan_utau_colors_async(
    addon: DiscoveredAddon,
    bank_dir: PathBuf,
    tx: Sender<Result<UtauScanResult, String>>,
) {
    std::thread::spawn(move || {
        let res = scan_utau_colors_via_addon(&addon, &bank_dir);
        let _ = tx.send(res);
    });
}
