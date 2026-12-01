use serde::Deserialize;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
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
pub struct AddonManifest {
    pub id: String,
    pub name: String,
    pub version: String,
    pub description: String,
    pub runner: String, // "python" or "exe"
    pub entry: String,  // relative path inside addon folder
    pub modes: Vec<AddonMode>,
}

#[derive(Clone, Debug)]
pub struct DiscoveredAddon {
    pub dir: PathBuf,
    pub manifest: AddonManifest,
}

pub enum AddonEvent {
    Log(String),
    Finished(Result<String, String>),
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
                    if seen_ids.insert(manifest.id.clone()) {
                        found.push(DiscoveredAddon { dir, manifest });
                    }
                }
            }
        }
    }
    found.sort_by(|a, b| a.manifest.name.cmp(&b.manifest.name));
    found
}

#[allow(clippy::too_many_arguments)]
pub fn run_addon_async(
    addon: DiscoveredAddon,
    mode: AddonMode,
    input_path: PathBuf,
    output_nofs: PathBuf,
    voice_name: String,
    language: String,
    temp_dir: String,
    export_sfpk: bool,
    store_llsm: bool,
    tx: Sender<AddonEvent>,
) {
    std::thread::spawn(move || {
        let entry_path = addon.dir.join(&addon.manifest.entry);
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

        cmd.current_dir(&addon.dir)
            .env("PYTHONUNBUFFERED", "1")
            .arg(&mode.subcommand)
            .arg(&mode.input_flag)
            .arg(&input_path)
            .arg("--output")
            .arg(&output_nofs);

        if !voice_name.trim().is_empty() {
            cmd.arg("--name").arg(voice_name.trim());
        }
        if !language.trim().is_empty() {
            cmd.arg("--language").arg(language.trim());
        }
        if !temp_dir.trim().is_empty() {
            let _ = std::fs::create_dir_all(temp_dir.trim());
            cmd.env("TEMP", temp_dir.trim())
                .env("TMP", temp_dir.trim())
                .env("TMPDIR", temp_dir.trim());
        }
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
