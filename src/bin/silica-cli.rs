use serde_json::{json, Value};
use silica_studio::{addons, dsp, importer, nofs, project};
use std::collections::BTreeMap;
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc;

const CLI_VERSION: &str = "1.0.0";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return;
    }
    if matches!(args[0].as_str(), "-V" | "--version" | "version") {
        println!("silica-cli {}", CLI_VERSION);
        return;
    }

    let cmd = args[0].as_str();
    let rest = &args[1..];

    if cmd == "mcp" {
        if let Err(e) = run_mcp_server() {
            eprintln!("MCP server error: {}", e);
            std::process::exit(1);
        }
        return;
    }

    let json_mode = rest.iter().any(|a| a == "--json");
    let result = match cmd {
        "inspect" => cli_inspect(rest),
        "warnings" => cli_warnings(rest),
        "coverage" => cli_coverage(rest),
        "sanitize-preview" => cli_sanitize_preview(rest),
        "sample-info" => cli_sample_info(rest),
        "edit-sample" => cli_edit_sample(rest),
        "draft-labels" => cli_draft_labels(rest),
        "build" => cli_build(rest, !json_mode),
        "import-nofs" => cli_import_nofs(rest, !json_mode),
        "import-s5l" => cli_import_s5l(rest, !json_mode),
        "inspect-nofs" => cli_inspect_nofs(rest),
        "validate-nofs" => cli_validate_nofs(rest),
        "preview-svp" => cli_preview_svp(rest),
        "analyze-wav" => cli_analyze_wav(rest),
        "addons" => cli_addons(rest, !json_mode),
        other => Err(format!("Unknown command '{}'. Run `silica-cli --help` for usage.", other)),
    };

    match result {
        Ok(val) => {
            if json_mode {
                println!("{}", serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string()));
            } else {
                print_human_value(cmd, &val);
            }
        }
        Err(e) => {
            if json_mode {
                let err_val = json!({ "ok": false, "error": e });
                println!("{}", serde_json::to_string_pretty(&err_val).unwrap_or_else(|_| err_val.to_string()));
            } else {
                eprintln!("Error: {}", e);
            }
            std::process::exit(1);
        }
    }
}

fn print_usage() {
    println!(
        r#"Silica Creator Headless CLI & MCP Server v{v}

USAGE:
  silica-cli <COMMAND> [OPTIONS]

PROJECT & DIAGNOSTIC COMMANDS:
  inspect <project_dir> [--json]
      Inspect project metadata, groups, sample counts, and warning counts.
  warnings <project_dir> [--group <name>] [--limit <n>] [--json]
      List annotation warnings across takes.
  coverage <project_dir> [--group <name>] [--json]
      Check phoneme inventory coverage and missing phonemes per group.
  sanitize-preview <project_dir> [--json]
      Dry-run the build sanitizer (n->N typos, canonicalization, skips).
  sample-info <project_dir> <group> <sample_id> [--json]
      Inspect phonemes, boundaries, health, loudness (RMS/Peak dBFS), and leading/trailing silence.
  edit-sample <project_dir> <group> <sample_id> --phonemes "sil,a,sil" --boundaries "0.0,0.2,0.8,1.0" [--json]
      Update and save a take's phoneme sequence and boundaries.
  draft-labels <project_dir> [--group <name>] [--only-empty] [--json]
      Auto-draft phoneme labels from WAV filenames.

BUILD & IMPORT COMMANDS:
  build <project_dir> --out <output.nofs> [OPTIONS]
      Compile a voicebank headlessly (.nofs + optional .sfpk).
      Options:
        --name <str>            Override voicebank name
        --version <str>         Voicebank version (default: 100)
        --groups <g1,g2>        Comma-separated subset of groups
        --pitch <mode>          swiftf0 | harmonic | yin (default: swiftf0)
        --threads <n>           Analysis thread count (0 = auto)
        --target-dbfs <f64>     Target loudness dBFS (default: -16.0)
        --no-sanitize           Disable auto-sanitization
        --no-sfpk               Skip .sfpk packaging
        --no-clbr               Disable fallback cl/br synthesis
        --hq                    High-detail acoustic mode (store_llsm)
        --json                  Emit structured JSON summary on stdout
  import-nofs <input.nofs> --out <project_dir> [--json]
      Decode a .nofs voicebank into an editable project folder.
  import-s5l <input.s5l> --out <project_dir> [--json]
      Unpack a .s5l archive into an editable project folder.
  inspect-nofs <input.nofs> [--json]
      Inspect a .nofs binary archive (version, size, entries, groups, table counts).

EXTERNAL ADDONS:
  addons list [--json]
      List installed external addons (e.g. VOCALOID / UTAU importers).
  addons run <addon_id> <mode_id> --input <path> --out <output.nofs> --name <str> [--language japanese] [--no-sfpk] [--hq] [--json]
      Run an installed external addon headlessly.

AI AGENT MCP SERVER:
  mcp
      Start a Model Context Protocol (MCP) JSON-RPC 2.0 server over stdio."#,
        v = CLI_VERSION
    );
}

fn flag_val(args: &[String], flag: &str) -> Option<String> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].clone())
}

fn flag_vals(args: &[String], flag: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i + 1 < args.len() {
        if args[i] == flag {
            out.push(args[i + 1].clone());
            i += 2;
        } else {
            i += 1;
        }
    }
    out
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn positional_args(args: &[String], value_flags: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if value_flags.contains(&a.as_str()) {
            i += 2;
            continue;
        }
        if a.starts_with("--") {
            i += 1;
            continue;
        }
        out.push(a.clone());
        i += 1;
    }
    out
}

fn print_human_value(cmd: &str, val: &Value) {
    match cmd {
        "build" => {
            if let Some(msg) = val.get("summary").and_then(|v| v.as_str()) {
                println!("{}", msg);
            } else {
                println!("{}", serde_json::to_string_pretty(val).unwrap_or_default());
            }
        }
        _ => {
            println!("{}", serde_json::to_string_pretty(val).unwrap_or_default());
        }
    }
}

// ============================================================================
// Core Tool Implementations (shared by CLI and MCP)
// ============================================================================

fn op_inspect_project(project_dir: &Path) -> Result<Value, String> {
    let proj = project::load_project(project_dir)?;
    let mut groups_json = Vec::new();
    let mut total_samples = 0usize;
    let mut total_warnings = 0usize;

    for g in &proj.groups_order {
        let smps = proj.samples_by_group.get(g).map(|v| v.as_slice()).unwrap_or(&[]);
        let warn_cnt = smps
            .iter()
            .filter(|s| matches!(s.health, project::HealthStatus::Warning(_)))
            .count();
        let unlabeled = smps.iter().filter(|s| s.phonemes.is_empty()).count();
        total_samples += smps.len();
        total_warnings += warn_cnt;
        groups_json.push(json!({
            "name": g,
            "is_vocal_mode": proj.vocal_mode_groups.contains(g),
            "samples": smps.len(),
            "warnings": warn_cnt,
            "unlabeled": unlabeled
        }));
    }

    Ok(json!({
        "ok": true,
        "root_dir": proj.root_dir.to_string_lossy(),
        "name": proj.name,
        "version": proj.version,
        "language": proj.language,
        "phoneset": proj.phoneset,
        "group_count": proj.groups_order.len(),
        "total_samples": total_samples,
        "total_warnings": total_warnings,
        "groups": groups_json
    }))
}

fn op_list_warnings(project_dir: &Path, group_filter: Option<&str>, limit: usize) -> Result<Value, String> {
    let proj = project::load_project(project_dir)?;
    let mut warnings = Vec::new();
    let mut total = 0usize;

    for g in &proj.groups_order {
        if let Some(gf) = group_filter {
            if g != gf {
                continue;
            }
        }
        if let Some(smps) = proj.samples_by_group.get(g) {
            for s in smps {
                if let project::HealthStatus::Warning(msg) = &s.health {
                    total += 1;
                    if warnings.len() < limit {
                        warnings.push(json!({
                            "group": g,
                            "sample_id": s.sample_id,
                            "wav_path": s.wav_path.to_string_lossy(),
                            "ann_path": s.ann_path.to_string_lossy(),
                            "warning": msg,
                            "phonemes": s.phonemes
                        }));
                    }
                }
            }
        }
    }

    Ok(json!({
        "ok": true,
        "total_warnings": total,
        "returned": warnings.len(),
        "warnings": warnings
    }))
}

fn op_check_coverage(project_dir: &Path, group_filter: Option<&str>) -> Result<Value, String> {
    let proj = project::load_project(project_dir)?;
    let mut reports = Vec::new();
    for g in &proj.groups_order {
        if let Some(gf) = group_filter {
            if g != gf {
                continue;
            }
        }
        let cov = project::compute_coverage(&proj, g);
        let pct = if cov.total > 0 {
            (cov.covered as f64 / cov.total as f64) * 100.0
        } else {
            0.0
        };
        reports.push(json!({
            "group": g,
            "covered": cov.covered,
            "total": cov.total,
            "coverage_pct": (pct * 10.0).round() / 10.0,
            "missing": cov.missing
        }));
    }
    Ok(json!({
        "ok": true,
        "language": proj.language,
        "groups": reports
    }))
}

fn op_sanitize_preview(project_dir: &Path) -> Result<Value, String> {
    let proj = project::load_project(project_dir)?;
    let (san, rep) = project::sanitize_project_for_build(&proj);
    let kept: usize = san.samples_by_group.values().map(|v| v.len()).sum();
    Ok(json!({
        "ok": true,
        "typos_fixed": rep.typos_fixed,
        "phones_canonicalized": rep.phones_canonicalized,
        "skipped_unaligned": rep.skipped_unaligned,
        "skipped_bad_cons": rep.skipped_bad_cons,
        "skipped_oov": rep.skipped_oov,
        "kept_samples": kept,
        "kept_groups": san.groups_order
    }))
}

fn analyze_wav_diagnostics(wav_path: &Path) -> Value {
    match dsp::load_wav_mono_44k(wav_path) {
        Ok(samples) => {
            if samples.is_empty() {
                return json!({ "error": "Empty WAV" });
            }
            let sr = dsp::SAMPLE_RATE as f64;
            let dur = samples.len() as f64 / sr;
            let mut peak = 0.0_f32;
            let mut sum_sq = 0.0_f64;
            for &x in &samples {
                let ax = x.abs();
                if ax > peak {
                    peak = ax;
                }
                sum_sq += (x as f64) * (x as f64);
            }
            let rms = (sum_sq / samples.len() as f64).sqrt();
            let peak_dbfs = if peak > 1e-9 { 20.0 * (peak as f64).log10() } else { -120.0 };
            let rms_dbfs = if rms > 1e-9 { 20.0 * rms.log10() } else { -120.0 };

            // Leading / trailing silence detection (-50 dBFS threshold)
            let thr = 0.00316_f32; // ~ -50 dBFS
            let first_active = samples.iter().position(|&x| x.abs() > thr).unwrap_or(samples.len());
            let last_active = samples.iter().rposition(|&x| x.abs() > thr).unwrap_or(0);
            let leading_sil = first_active as f64 / sr;
            let trailing_sil = if last_active < samples.len() {
                (samples.len() - 1 - last_active) as f64 / sr
            } else {
                0.0
            };

            json!({
                "duration_sec": (dur * 1000.0).round() / 1000.0,
                "peak_dbfs": (peak_dbfs * 100.0).round() / 100.0,
                "rms_dbfs": (rms_dbfs * 100.0).round() / 100.0,
                "leading_silence_sec": (leading_sil * 1000.0).round() / 1000.0,
                "trailing_silence_sec": (trailing_sil * 1000.0).round() / 1000.0
            })
        }
        Err(e) => json!({ "error": e }),
    }
}

fn op_sample_info(project_dir: &Path, group: &str, sample_id: &str) -> Result<Value, String> {
    let proj = project::load_project(project_dir)?;
    let smps = proj
        .samples_by_group
        .get(group)
        .ok_or_else(|| format!("Group '{}' not found in project.", group))?;
    let smp = smps
        .iter()
        .find(|s| s.sample_id == sample_id)
        .ok_or_else(|| format!("Sample '{}' not found in group '{}'.", sample_id, group))?;

    let health_str = match &smp.health {
        project::HealthStatus::Ok => "ok".to_string(),
        project::HealthStatus::Warning(w) => format!("warning: {}", w),
    };
    let audio_diag = analyze_wav_diagnostics(&smp.wav_path);

    Ok(json!({
        "ok": true,
        "group": smp.group,
        "sample_id": smp.sample_id,
        "wav_path": smp.wav_path.to_string_lossy(),
        "ann_path": smp.ann_path.to_string_lossy(),
        "format": if smp.is_lab { "lab" } else { "json" },
        "health": health_str,
        "phonemes": smp.phonemes,
        "boundaries": smp.boundaries,
        "audio": audio_diag
    }))
}

fn op_edit_sample(
    project_dir: &Path,
    group: &str,
    sample_id: &str,
    phonemes: Vec<String>,
    boundaries: Vec<f64>,
) -> Result<Value, String> {
    if phonemes.is_empty() {
        return Err("phonemes cannot be empty".into());
    }
    if boundaries.len() != phonemes.len() + 1 {
        return Err(format!(
            "boundaries length ({}) must equal phonemes length + 1 ({})",
            boundaries.len(),
            phonemes.len() + 1
        ));
    }
    for w in boundaries.windows(2) {
        if w[1] < w[0] {
            return Err(format!("boundaries must be non-decreasing ({} > {})", w[0], w[1]));
        }
    }

    let mut proj = project::load_project(project_dir)?;
    let smps = proj
        .samples_by_group
        .get_mut(group)
        .ok_or_else(|| format!("Group '{}' not found in project.", group))?;
    let smp = smps
        .iter_mut()
        .find(|s| s.sample_id == sample_id)
        .ok_or_else(|| format!("Sample '{}' not found in group '{}'.", sample_id, group))?;

    smp.phonemes = phonemes;
    smp.boundaries = boundaries;
    smp.health = project::evaluate_sample_health(&smp.phonemes, &smp.boundaries);
    smp.dirty = true;
    project::save_sample_annotation(smp)?;

    let health_str = match &smp.health {
        project::HealthStatus::Ok => "ok".to_string(),
        project::HealthStatus::Warning(w) => format!("warning: {}", w),
    };

    Ok(json!({
        "ok": true,
        "saved": smp.ann_path.to_string_lossy(),
        "health": health_str,
        "phoneme_count": smp.phonemes.len()
    }))
}

fn op_draft_labels(project_dir: &Path, group_filter: Option<&str>, only_empty: bool) -> Result<Value, String> {
    let mut proj = project::load_project(project_dir)?;
    let mut drafted = 0usize;
    let mut skipped = 0usize;

    let groups: Vec<String> = proj.groups_order.clone();
    for g in groups {
        if let Some(gf) = group_filter {
            if g != gf {
                continue;
            }
        }
        if let Some(smps) = proj.samples_by_group.get_mut(&g) {
            for smp in smps.iter_mut() {
                if only_empty && !smp.phonemes.is_empty() {
                    skipped += 1;
                    continue;
                }
                let dur = project::wav_duration_sec(&smp.wav_path);
                project::draft_sample_from_filename(smp, dur);
                project::save_sample_annotation(smp)?;
                drafted += 1;
            }
        }
    }

    Ok(json!({
        "ok": true,
        "drafted": drafted,
        "skipped": skipped
    }))
}

struct BuildParams {
    project_dir: PathBuf,
    output_nofs: PathBuf,
    voice_name: Option<String>,
    voice_version: String,
    voice_vendor: String,
    profile_png: Option<PathBuf>,
    background_png: Option<PathBuf>,
    target_dbfs: f64,
    auto_sanitize: bool,
    export_sfpk: bool,
    selected_groups: Vec<String>,
    voice_colors: Vec<String>,
    synth_missing_cl_br: bool,
    pitch_mode: dsp::PitchEstimatorMode,
    analysis_threads: usize,
    store_llsm: bool,
    neural_align: bool,
    auto_pitch_mode: silica_studio::r2_models::AutoPitchMode,
}

fn parse_pitch_mode(s: &str) -> Result<dsp::PitchEstimatorMode, String> {
    match s.to_ascii_lowercase().as_str() {
        "swiftf0" | "swiftf0_onnx" | "onnx" | "neural" => Ok(dsp::PitchEstimatorMode::SwiftF0Onnx),
        "harmonic" | "harmonic_refined" => Ok(dsp::PitchEstimatorMode::HarmonicRefined),
        "yin" | "yin_fast" => Ok(dsp::PitchEstimatorMode::YinFast),
        other => Err(format!("Unknown pitch mode '{}'. Expected: swiftf0 | harmonic | yin", other)),
    }
}

fn op_build(params: BuildParams, stream_logs: bool) -> Result<Value, String> {
    let proj = project::load_project(&params.project_dir)?;
    let voice_name = params.voice_name.unwrap_or_else(|| proj.name.clone());
    let out_nofs = params.output_nofs.clone();

    let cfg = dsp::BuildConfig {
        output_nofs: out_nofs.clone(),
        voice_name: voice_name.clone(),
        voice_version: params.voice_version,
        voice_vendor: params.voice_vendor,
        profile_png: params.profile_png,
        background_png: params.background_png,
        target_dbfs: params.target_dbfs,
        auto_sanitize: params.auto_sanitize,
        export_sfpk: params.export_sfpk,
        selected_groups: params.selected_groups,
        voice_colors: params.voice_colors,
        synth_missing_cl_br: params.synth_missing_cl_br,
        pitch_mode: params.pitch_mode,
        analysis_threads: params.analysis_threads,
        store_llsm: params.store_llsm,
        neural_align: params.neural_align,
        auto_pitch_mode: params.auto_pitch_mode,
    };

    let (tx, rx) = mpsc::channel();
    let handle = std::thread::spawn(move || {
        dsp::run_native_build(proj, cfg, tx);
    });

    let mut logs = Vec::new();
    let mut final_res: Option<Result<String, String>> = None;

    for ev in rx {
        match ev {
            dsp::BuildEvent::Log(line) => {
                if stream_logs {
                    eprintln!("{}", line);
                }
                logs.push(line);
            }
            dsp::BuildEvent::Progress(_) => {}
            dsp::BuildEvent::Finished(res) => {
                final_res = Some(res);
                break;
            }
        }
    }
    let _ = handle.join();

    match final_res {
        Some(Ok(summary)) => Ok(json!({
            "ok": true,
            "voice_name": voice_name,
            "output_nofs": out_nofs.to_string_lossy(),
            "summary": summary,
            "logs": logs
        })),
        Some(Err(e)) => Err(format!("Build failed: {} (last logs: {:?})", e, logs.iter().rev().take(5).collect::<Vec<_>>())),
        None => Err("Build worker exited unexpectedly without a final result.".into()),
    }
}

fn op_import_nofs(nofs_path: PathBuf, out_dir: PathBuf, stream_logs: bool) -> Result<Value, String> {
    let (tx, rx) = mpsc::channel();
    importer::run_nofs_import_async(nofs_path, out_dir, tx);

    let mut logs = Vec::new();
    let mut final_res: Option<Result<PathBuf, String>> = None;
    for ev in rx {
        match ev {
            importer::ImportEvent::Log(line) => {
                if stream_logs {
                    eprintln!("{}", line);
                }
                logs.push(line);
            }
            importer::ImportEvent::Progress(_) => {}
            importer::ImportEvent::Finished(res) => {
                final_res = Some(res);
                break;
            }
        }
    }
    match final_res {
        Some(Ok(dir)) => Ok(json!({
            "ok": true,
            "project_dir": dir.to_string_lossy(),
            "logs": logs
        })),
        Some(Err(e)) => Err(e),
        None => Err("NOFS import exited unexpectedly.".into()),
    }
}

fn op_import_s5l(s5l_path: PathBuf, out_dir: PathBuf, stream_logs: bool) -> Result<Value, String> {
    let (tx, rx) = mpsc::channel();
    importer::run_s5l_import_async(s5l_path, out_dir, tx);

    let mut logs = Vec::new();
    let mut final_res: Option<Result<PathBuf, String>> = None;
    for ev in rx {
        match ev {
            importer::ImportEvent::Log(line) => {
                if stream_logs {
                    eprintln!("{}", line);
                }
                logs.push(line);
            }
            importer::ImportEvent::Progress(_) => {}
            importer::ImportEvent::Finished(res) => {
                final_res = Some(res);
                break;
            }
        }
    }
    match final_res {
        Some(Ok(dir)) => Ok(json!({
            "ok": true,
            "project_dir": dir.to_string_lossy(),
            "logs": logs
        })),
        Some(Err(e)) => Err(e),
        None => Err("S5L import exited unexpectedly.".into()),
    }
}

fn op_inspect_nofs(nofs_path: &Path) -> Result<Value, String> {
    let raw = std::fs::read(nofs_path).map_err(|e| format!("Failed to read .nofs: {}", e))?;
    if raw.len() < 16 + nofs::NOFS_PAGE_SIZE {
        return Err("File too small to be a valid .nofs archive.".into());
    }
    let magic = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    if magic != nofs::NOFS_MAGIC {
        return Err(format!("Invalid .nofs magic: 0x{:08X}", magic));
    }
    let version = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
    let mut page_off = 16usize;
    let mut plaintext_entries: BTreeMap<String, usize> = BTreeMap::new();
    let mut table_entries: BTreeMap<String, usize> = BTreeMap::new();

    while page_off + nofs::NOFS_PAGE_SIZE <= raw.len() {
        let p = &raw[page_off..page_off + nofs::NOFS_PAGE_SIZE];
        let count = u32::from_le_bytes([p[4], p[5], p[6], p[7]]) as usize;
        let next_page = u64::from_le_bytes([p[8], p[9], p[10], p[11], p[12], p[13], p[14], p[15]]) as usize;

        for i in 0..count.min(339) {
            let rec = 16 + i * 12;
            if rec + 12 > p.len() {
                break;
            }
            let entry_off = u64::from_le_bytes([
                p[rec + 4], p[rec + 5], p[rec + 6], p[rec + 7],
                p[rec + 8], p[rec + 9], p[rec + 10], p[rec + 11],
            ]) as usize;
            if entry_off + 12 > raw.len() {
                continue;
            }
            let etype = u16::from_le_bytes([raw[entry_off], raw[entry_off + 1]]);
            let name_len = u16::from_le_bytes([raw[entry_off + 2], raw[entry_off + 3]]) as usize;
            let body_size = u64::from_le_bytes([
                raw[entry_off + 4], raw[entry_off + 5], raw[entry_off + 6], raw[entry_off + 7],
                raw[entry_off + 8], raw[entry_off + 9], raw[entry_off + 10], raw[entry_off + 11],
            ]) as usize;
            let name_start = entry_off + 12;
            if name_start + name_len > raw.len() {
                continue;
            }
            let name_decoded: String = raw[name_start..name_start + name_len]
                .iter()
                .map(|&b| match b {
                    0x01 => '/',
                    0x91 => ':',
                    c if c.is_ascii_graphic() || c == b' ' => c as char,
                    _ => '?',
                })
                .collect();

            if etype == nofs::NOFS_TYPE_PLAINTEXT {
                plaintext_entries.insert(name_decoded, body_size);
            } else if etype == nofs::NOFS_TYPE_TABLE_HEADER {
                table_entries.insert(name_decoded, body_size);
            }
        }
        if next_page == 0 || next_page <= page_off {
            break;
        }
        page_off = next_page;
    }

    let size_mb = (raw.len() as f64) / (1024.0 * 1024.0);
    Ok(json!({
        "ok": true,
        "path": nofs_path.to_string_lossy(),
        "size_bytes": raw.len(),
        "size_mb": (size_mb * 100.0).round() / 100.0,
        "nofs_version": version,
        "plaintext_count": plaintext_entries.len(),
        "table_count": table_entries.len(),
        "plaintext_entries": plaintext_entries,
        "table_entries": table_entries
    }))
}

fn op_list_addons() -> Value {
    let found = addons::discover_addons();
    let list: Vec<Value> = found
        .iter()
        .map(|a| {
            let modes: Vec<Value> = a
                .manifest
                .modes
                .iter()
                .map(|m| {
                    json!({
                        "id": m.id,
                        "label": m.label,
                        "subcommand": m.subcommand,
                        "input_kind": m.input_kind
                    })
                })
                .collect();
            json!({
                "id": a.manifest.id,
                "name": a.manifest.name,
                "version": a.manifest.version,
                "description": a.manifest.description,
                "runner": a.manifest.runner,
                "dir": a.dir.to_string_lossy(),
                "modes": modes
            })
        })
        .collect();

    json!({
        "ok": true,
        "count": list.len(),
        "addons": list
    })
}

#[allow(clippy::too_many_arguments)]
fn op_run_addon(
    addon_id: &str,
    mode_id: &str,
    input_path: PathBuf,
    output_nofs: PathBuf,
    voice_name: String,
    vendor: String,
    profile_png: String,
    background_png: String,
    language: String,
    version: String,
    vocal_modes: Vec<String>,
    export_sfpk: bool,
    store_llsm: bool,
    stream_logs: bool,
) -> Result<Value, String> {
    let found = addons::discover_addons();
    let addon = found
        .into_iter()
        .find(|a| a.manifest.id == addon_id)
        .ok_or_else(|| format!("Addon '{}' not found. Run `addons list` to see installed addons.", addon_id))?;
    let mut mode = addon
        .manifest
        .modes
        .iter()
        .find(|m| m.id == mode_id)
        .cloned()
        .ok_or_else(|| format!("Mode '{}' not found in addon '{}'.", mode_id, addon_id))?;
    for vm in vocal_modes {
        let t = vm.trim();
        if !t.is_empty() {
            mode.extra_args.push("--vocal-mode".to_string());
            mode.extra_args.push(t.to_string());
        }
    }

    let (tx, rx) = mpsc::channel();
    addons::run_addon_async(
        addon,
        mode,
        input_path,
        output_nofs.clone(),
        voice_name,
        vendor,
        profile_png,
        background_png,
        language,
        version,
        export_sfpk,
        store_llsm,
        tx,
    );

    let mut logs = Vec::new();
    let mut final_res: Option<Result<String, String>> = None;
    for ev in rx {
        match ev {
            addons::AddonEvent::Log(line) => {
                if stream_logs {
                    eprintln!("{}", line);
                }
                logs.push(line);
            }
            addons::AddonEvent::Finished(res) => {
                final_res = Some(res);
                break;
            }
        }
    }
    match final_res {
        Some(Ok(msg)) => Ok(json!({
            "ok": true,
            "output_nofs": output_nofs.to_string_lossy(),
            "message": msg,
            "logs": logs
        })),
        Some(Err(e)) => Err(e),
        None => Err("Addon process exited unexpectedly.".into()),
    }
}

// ============================================================================
// CLI Subcommand Parsers
// ============================================================================

fn cli_inspect(args: &[String]) -> Result<Value, String> {
    let pos = positional_args(args, &[]);
    let dir = pos.first().ok_or("Missing <project_dir>")?;
    op_inspect_project(Path::new(dir))
}

fn cli_warnings(args: &[String]) -> Result<Value, String> {
    let pos = positional_args(args, &["--group", "--limit"]);
    let dir = pos.first().ok_or("Missing <project_dir>")?;
    let group = flag_val(args, "--group");
    let limit = flag_val(args, "--limit")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(100);
    op_list_warnings(Path::new(dir), group.as_deref(), limit)
}

fn cli_coverage(args: &[String]) -> Result<Value, String> {
    let pos = positional_args(args, &["--group"]);
    let dir = pos.first().ok_or("Missing <project_dir>")?;
    let group = flag_val(args, "--group");
    op_check_coverage(Path::new(dir), group.as_deref())
}

fn cli_sanitize_preview(args: &[String]) -> Result<Value, String> {
    let pos = positional_args(args, &[]);
    let dir = pos.first().ok_or("Missing <project_dir>")?;
    op_sanitize_preview(Path::new(dir))
}

fn cli_sample_info(args: &[String]) -> Result<Value, String> {
    let pos = positional_args(args, &[]);
    if pos.len() < 3 {
        return Err("Usage: silica-cli sample-info <project_dir> <group> <sample_id>".into());
    }
    op_sample_info(Path::new(&pos[0]), &pos[1], &pos[2])
}

fn cli_edit_sample(args: &[String]) -> Result<Value, String> {
    let pos = positional_args(args, &["--phonemes", "--boundaries"]);
    if pos.len() < 3 {
        return Err("Usage: silica-cli edit-sample <project_dir> <group> <sample_id> --phonemes ... --boundaries ...".into());
    }
    let ph_raw = flag_val(args, "--phonemes").ok_or("Missing --phonemes")?;
    let bd_raw = flag_val(args, "--boundaries").ok_or("Missing --boundaries")?;
    let phonemes: Vec<String> = ph_raw
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    let mut boundaries = Vec::new();
    for tok in bd_raw.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        let v = t
            .parse::<f64>()
            .map_err(|_| format!("Invalid boundary float '{}'", t))?;
        boundaries.push(v);
    }
    op_edit_sample(Path::new(&pos[0]), &pos[1], &pos[2], phonemes, boundaries)
}

fn cli_draft_labels(args: &[String]) -> Result<Value, String> {
    let pos = positional_args(args, &["--group"]);
    let dir = pos.first().ok_or("Missing <project_dir>")?;
    let group = flag_val(args, "--group");
    let only_empty = has_flag(args, "--only-empty");
    op_draft_labels(Path::new(dir), group.as_deref(), only_empty)
}

fn cli_build(args: &[String], stream_logs: bool) -> Result<Value, String> {
    let pos = positional_args(
        args,
        &["--out", "--name", "--version", "--vendor", "--profile", "--background", "--groups", "--voice-colors", "--pitch", "--threads", "--target-dbfs"],
    );
    let dir = pos.first().ok_or("Missing <project_dir>")?;
    let out = flag_val(args, "--out").ok_or("Missing --out <output.nofs>")?;
    let pitch = match flag_val(args, "--pitch") {
        Some(p) => parse_pitch_mode(&p)?,
        None => dsp::PitchEstimatorMode::HarmonicRefined,
    };
    let threads = flag_val(args, "--threads")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    let target_dbfs = flag_val(args, "--target-dbfs")
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(-17.5);
    let selected_groups: Vec<String> = flag_val(args, "--groups")
        .map(|g| g.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect())
        .unwrap_or_default();
    let voice_colors: Vec<String> = flag_val(args, "--voice-colors")
        .map(|g| g.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect())
        .unwrap_or_default();

    let params = BuildParams {
        project_dir: PathBuf::from(dir),
        output_nofs: PathBuf::from(out),
        voice_name: flag_val(args, "--name"),
        voice_version: flag_val(args, "--version").unwrap_or_else(|| "100".into()),
        voice_vendor: flag_val(args, "--vendor").unwrap_or_else(|| "Silica Creator".into()),
        profile_png: flag_val(args, "--profile").map(PathBuf::from),
        background_png: flag_val(args, "--background").map(PathBuf::from),
        target_dbfs,
        auto_sanitize: !has_flag(args, "--no-sanitize"),
        export_sfpk: !has_flag(args, "--no-sfpk"),
        selected_groups,
        voice_colors,
        synth_missing_cl_br: !has_flag(args, "--no-clbr"),
        pitch_mode: pitch,
        analysis_threads: threads,
        store_llsm: has_flag(args, "--hq"),
        neural_align: !has_flag(args, "--no-neural-align"),
        auto_pitch_mode: if has_flag(args, "--no-autopitch") {
            silica_studio::r2_models::AutoPitchMode::Off
        } else {
            match flag_val(args, "--autopitch").as_deref() {
                Some("off") | Some("none") => silica_studio::r2_models::AutoPitchMode::Off,
                Some("gen3") | Some("g3") => silica_studio::r2_models::AutoPitchMode::Gen3,
                _ => silica_studio::r2_models::AutoPitchMode::Gen1,
            }
        },
    };
    op_build(params, stream_logs)
}

fn cli_import_nofs(args: &[String], stream_logs: bool) -> Result<Value, String> {
    let pos = positional_args(args, &["--out"]);
    let input = pos.first().ok_or("Missing <input.nofs>")?;
    let out = flag_val(args, "--out").ok_or("Missing --out <project_dir>")?;
    op_import_nofs(PathBuf::from(input), PathBuf::from(out), stream_logs)
}

fn cli_import_s5l(args: &[String], stream_logs: bool) -> Result<Value, String> {
    let pos = positional_args(args, &["--out"]);
    let input = pos.first().ok_or("Missing <input.s5l>")?;
    let out = flag_val(args, "--out").ok_or("Missing --out <project_dir>")?;
    op_import_s5l(PathBuf::from(input), PathBuf::from(out), stream_logs)
}

fn cli_inspect_nofs(args: &[String]) -> Result<Value, String> {
    let pos = positional_args(args, &[]);
    let input = pos.first().ok_or("Missing <input.nofs>")?;
    op_inspect_nofs(Path::new(input))
}

fn cli_validate_nofs(args: &[String]) -> Result<Value, String> {
    let pos = positional_args(args, &[]);
    let input = pos.first().ok_or("Missing <input.nofs>")?;
    let bytes = std::fs::read(Path::new(input)).map_err(|e| format!("Failed to read {input}: {e}"))?;
    let rep = nofs::inspect_nofs_bytes(&bytes)?;
    let groups_json: Vec<Value> = rep
        .groups
        .iter()
        .map(|(g, cnt)| json!({ "group": g, "units": cnt }))
        .collect();
    Ok(json!({
        "status": if rep.problems.is_empty() { "valid" } else { "invalid" },
        "name": rep.name,
        "version": rep.version,
        "vendor": rep.vendor,
        "language": rep.language,
        "phoneset": rep.phoneset,
        "variant": rep.variant,
        "sample_rate_hz": rep.sample_rate_hz,
        "file_size_mb": (rep.file_size_bytes as f64) / 1_000_000.0,
        "groups": groups_json,
        "ude_count": rep.ude_count,
        "timbre_count": rep.timbre_count,
        "has_psdres": rep.has_psdres,
        "has_unitsynth": rep.has_unitsynth,
        "has_rules": rep.has_rules,
        "problems": rep.problems,
    }))
}

fn cli_addons(args: &[String], stream_logs: bool) -> Result<Value, String> {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("list");
    let rest = if args.len() > 1 { &args[1..] } else { &[] };
    match sub {
        "list" => Ok(op_list_addons()),
        "run" => {
            let pos = positional_args(rest, &["--input", "--out", "--name", "--version", "--vendor", "--profile", "--background", "--language", "--vocal-mode"]);
            if pos.len() < 2 {
                return Err("Usage: silica-cli addons run <addon_id> <mode_id> --input <path> --out <output.nofs> --name <str>".into());
            }
            let input = flag_val(rest, "--input").ok_or("Missing --input")?;
            let out = flag_val(rest, "--out").ok_or("Missing --out")?;
            let name = flag_val(rest, "--name").ok_or("Missing --name")?;
            let version = flag_val(rest, "--version").unwrap_or_else(|| "100".into());
            let vendor = flag_val(rest, "--vendor").unwrap_or_else(|| "Silica Creator".into());
            let profile = flag_val(rest, "--profile").unwrap_or_default();
            let bg = flag_val(rest, "--background").unwrap_or_default();
            let lang = flag_val(rest, "--language").unwrap_or_else(|| "japanese".into());
            let vocal_modes = flag_vals(rest, "--vocal-mode");
            op_run_addon(
                &pos[0],
                &pos[1],
                PathBuf::from(input),
                PathBuf::from(out),
                name,
                vendor,
                profile,
                bg,
                lang,
                version,
                vocal_modes,
                !has_flag(rest, "--no-sfpk"),
                has_flag(rest, "--hq"),
                stream_logs,
            )
        }
        other => Err(format!("Unknown addons subcommand '{}'. Expected: list | run", other)),
    }
}

// ============================================================================
// MCP JSON-RPC 2.0 Server (stdio — supports both NDJSON and Content-Length)
// ============================================================================

fn read_mcp_message<R: BufRead>(reader: &mut R) -> io::Result<Option<(Value, bool)>> {
    let mut first_line = String::new();
    loop {
        first_line.clear();
        let n = reader.read_line(&mut first_line)?;
        if n == 0 {
            return Ok(None);
        }
        let trimmed = first_line.trim();
        if !trimmed.is_empty() {
            break;
        }
    }

    let trimmed = first_line.trim();
    if trimmed.to_ascii_lowercase().starts_with("content-length:") {
        let mut content_len: usize = trimmed["content-length:".len()..]
            .trim()
            .parse()
            .unwrap_or(0);
        let mut hdr = String::new();
        loop {
            hdr.clear();
            let n = reader.read_line(&mut hdr)?;
            if n == 0 || hdr.trim().is_empty() {
                break;
            }
            if hdr.to_ascii_lowercase().starts_with("content-length:") {
                if let Ok(v) = hdr["content-length:".len()..].trim().parse::<usize>() {
                    content_len = v;
                }
            }
        }
        const MAX_MCP_MESSAGE_BYTES: usize = 16 * 1024 * 1024;
        if content_len == 0 || content_len > MAX_MCP_MESSAGE_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid MCP Content-Length: {content_len}"),
            ));
        }
        let mut buf = vec![0u8; content_len];
        reader.read_exact(&mut buf)?;
        let val: Value = serde_json::from_slice(&buf)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        Ok(Some((val, true)))
    } else {
        let val: Value = serde_json::from_str(trimmed)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        Ok(Some((val, false)))
    }
}

fn write_mcp_message<W: Write>(writer: &mut W, msg: &Value, use_headers: bool) -> io::Result<()> {
    let payload = serde_json::to_string(msg)
        .map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;
    if use_headers {
        write!(writer, "Content-Length: {}\r\n\r\n{}", payload.len(), payload)?;
    } else {
        writeln!(writer, "{}", payload)?;
    }
    writer.flush()
}


fn find_preview_addon_script() -> Result<PathBuf, String> {
    let found = addons::discover_addons();
    if let Some(a) = found.into_iter().find(|x| x.manifest.id == "silica-preview") {
        let p = a.dir.join(&a.manifest.entry);
        if p.is_file() {
            return Ok(p);
        }
    }
    let fallback = PathBuf::from("addons/silica-preview/silica_preview.py");
    if fallback.is_file() {
        return Ok(fallback);
    }
    Err("Addon 'silica-preview' not found in addons/silica-preview/.".into())
}

fn op_preview_svp(
    svp_path: &str,
    out_wav: &str,
    voice_nofs: Option<&str>,
    project_dir: Option<&str>,
    bars: Option<&str>,
    track: usize,
) -> Result<Value, String> {
    let script = find_preview_addon_script()?;
    let py = if cfg!(target_os = "windows") { "python" } else { "python3" };
    let mut cmd = std::process::Command::new(py);
    cmd.arg(&script)
        .arg("render")
        .arg("--svp")
        .arg(svp_path)
        .arg("--out")
        .arg(out_wav)
        .arg("--track")
        .arg(track.to_string());
    if let Some(v) = voice_nofs {
        if !v.is_empty() {
            cmd.arg("--voice").arg(v);
        }
    }
    if let Some(p) = project_dir {
        if !p.is_empty() {
            cmd.arg("--project").arg(p);
        }
    }
    if let Some(b) = bars {
        if !b.is_empty() {
            cmd.arg("--bars").arg(b);
        }
    }
    let out = cmd
        .output()
        .map_err(|e| format!("Failed to run silica_preview.py: {}", e))?;
    if !out.status.success() {
        return Err(format!(
            "silica_preview failed: {}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let stdout_str = String::from_utf8_lossy(&out.stdout);
    serde_json::from_str::<Value>(&stdout_str)
        .map_err(|e| format!("Invalid JSON from silica_preview: {} ({})", e, stdout_str))
}

fn op_analyze_wav(wav_path: &Path) -> Result<Value, String> {
    let diag = analyze_wav_diagnostics(wav_path);
    if diag.get("error").is_some() {
        return Err(diag["error"].as_str().unwrap_or("WAV analysis error").to_string());
    }
    Ok(json!({
        "ok": true,
        "wav_path": wav_path.to_string_lossy(),
        "analysis": diag
    }))
}

fn cli_preview_svp(args: &[String]) -> Result<Value, String> {
    let svp = flag_val(args, "--svp").ok_or("Missing --svp <song.svp>")?;
    let out = flag_val(args, "--out").ok_or("Missing --out <preview.wav>")?;
    let voice = flag_val(args, "--voice");
    let project = flag_val(args, "--project");
    let bars = flag_val(args, "--bars");
    let track = flag_val(args, "--track")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    op_preview_svp(&svp, &out, voice.as_deref(), project.as_deref(), bars.as_deref(), track)
}

fn cli_analyze_wav(args: &[String]) -> Result<Value, String> {
    let pos = positional_args(args, &[]);
    let wav = pos.first().ok_or("Missing <audio.wav>")?;
    op_analyze_wav(Path::new(wav))
}

fn mcp_tools_schema() -> Value {
    json!([
        {
            "name": "inspect_project",
            "description": "Inspect a Silica Creator voicebank project folder (metadata, language, groups, sample counts, warning counts).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": { "type": "string", "description": "Path to the voicebank project folder" }
                },
                "required": ["project_dir"]
            }
        },
        {
            "name": "list_warnings",
            "description": "List annotation warnings (e.g., invalid phoneme sequences, misaligned boundaries, n->N typos) in a project.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": { "type": "string" },
                    "group": { "type": "string", "description": "Optional group name filter" },
                    "limit": { "type": "integer", "description": "Max warnings to return (default 100)" }
                },
                "required": ["project_dir"]
            }
        },
        {
            "name": "check_coverage",
            "description": "Compute phoneme inventory coverage and missing phonemes per group.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": { "type": "string" },
                    "group": { "type": "string", "description": "Optional group name filter" }
                },
                "required": ["project_dir"]
            }
        },
        {
            "name": "sanitize_preview",
            "description": "Dry-run the pre-build annotation sanitizer to see fixed typos and skipped samples.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": { "type": "string" }
                },
                "required": ["project_dir"]
            }
        },
        {
            "name": "inspect_sample",
            "description": "Inspect a single take's phonemes, boundaries, health status, WAV duration, RMS/peak dBFS, and leading/trailing silence.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": { "type": "string" },
                    "group": { "type": "string" },
                    "sample_id": { "type": "string" }
                },
                "required": ["project_dir", "group", "sample_id"]
            }
        },
        {
            "name": "edit_sample_labels",
            "description": "Update and save a take's phoneme sequence and boundary timestamps (.lab or .json).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": { "type": "string" },
                    "group": { "type": "string" },
                    "sample_id": { "type": "string" },
                    "phonemes": { "type": "array", "items": { "type": "string" } },
                    "boundaries": { "type": "array", "items": { "type": "number" } }
                },
                "required": ["project_dir", "group", "sample_id", "phonemes", "boundaries"]
            }
        },
        {
            "name": "draft_labels",
            "description": "Auto-draft phoneme labels from WAV filenames across a project or group.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": { "type": "string" },
                    "group": { "type": "string" },
                    "only_empty": { "type": "boolean", "description": "If true, only draft takes with no existing labels" }
                },
                "required": ["project_dir"]
            }
        },
        {
            "name": "build_voicebank",
            "description": "Compile a Silica Creator project into an R2 Standard .nofs (and optional .sfpk) voicebank.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "project_dir": { "type": "string" },
                    "output_nofs": { "type": "string", "description": "Output .nofs file path" },
                    "voice_name": { "type": "string" },
                    "voice_version": { "type": "string" },
                    "groups": { "type": "array", "items": { "type": "string" } },
                    "pitch_mode": { "type": "string", "enum": ["swiftf0", "harmonic", "yin"] },
                    "threads": { "type": "integer" },
                    "target_dbfs": { "type": "number" },
                    "auto_sanitize": { "type": "boolean" },
                    "export_sfpk": { "type": "boolean" },
                    "synth_missing_cl_br": { "type": "boolean" },
                    "store_llsm": { "type": "boolean" },
                    "train_auto_pitch": { "type": "boolean" },
                    "auto_pitch_mode": { "type": "string", "enum": ["gen1", "gen3", "off"] }
                },
                "required": ["project_dir", "output_nofs"]
            }
        },
        {
            "name": "import_nofs",
            "description": "Decode a .nofs voicebank into an editable Silica Creator project folder.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "nofs_path": { "type": "string" },
                    "out_dir": { "type": "string" }
                },
                "required": ["nofs_path", "out_dir"]
            }
        },
        {
            "name": "import_s5l",
            "description": "Unpack a .s5l archive into an editable Silica Creator project folder.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "s5l_path": { "type": "string" },
                    "out_dir": { "type": "string" }
                },
                "required": ["s5l_path", "out_dir"]
            }
        },
        {
            "name": "inspect_nofs",
            "description": "Inspect a compiled .nofs binary archive (version, size, plaintext entries, table counts).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "nofs_path": { "type": "string" }
                },
                "required": ["nofs_path"]
            }
        },
        {
            "name": "list_addons",
            "description": "List installed Silica Creator external addons (e.g., VOCALOID / UTAU importers) and their modes.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        },
        {
            "name": "run_addon",
            "description": "Run an installed external addon headlessly (e.g., direct VOCALOID or UTAU voicebank import).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "addon_id": { "type": "string" },
                    "mode_id": { "type": "string" },
                    "input_path": { "type": "string" },
                    "output_nofs": { "type": "string" },
                    "voice_name": { "type": "string" },
                    "version": { "type": "string" },
                    "vendor": { "type": "string" },
                    "profile_png": { "type": "string" },
                    "background_png": { "type": "string" },
                    "language": { "type": "string" },
                    "export_sfpk": { "type": "boolean" },
                    "store_llsm": { "type": "boolean" }
                },
                "required": ["addon_id", "mode_id", "input_path", "output_nofs", "voice_name"]
            }
        },
        {
            "name": "render_svp_preview",
            "description": "Render a real .svp project (or bar range) using the Hybrid silica-preview addon and return acoustic QA metrics.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "svp_path": { "type": "string" },
                    "output_wav": { "type": "string" },
                    "voice_nofs": { "type": "string" },
                    "project_dir": { "type": "string" },
                    "bars": { "type": "string", "description": "Optional bar range, e.g. 1-8" },
                    "track": { "type": "integer" }
                },
                "required": ["svp_path", "output_wav"]
            }
        },
        {
            "name": "analyze_render",
            "description": "Analyze a rendered WAV file (duration, RMS/Peak dBFS, leading/trailing silence) for automated voicebank QA.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "wav_path": { "type": "string" }
                },
                "required": ["wav_path"]
            }
        }
    ])
}

fn req_str<'a>(args: &'a Value, key: &str) -> Result<&'a str, String> {
    args.get(key)
        .and_then(|v| v.as_str())
        .ok_or_else(|| format!("Missing required string argument '{}'", key))
}

fn dispatch_mcp_tool(name: &str, args: &Value) -> Result<Value, String> {
    match name {
        "inspect_project" => op_inspect_project(Path::new(req_str(args, "project_dir")?)),
        "list_warnings" => {
            let dir = req_str(args, "project_dir")?;
            let group = args.get("group").and_then(|v| v.as_str());
            let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(100) as usize;
            op_list_warnings(Path::new(dir), group, limit)
        }
        "check_coverage" => {
            let dir = req_str(args, "project_dir")?;
            let group = args.get("group").and_then(|v| v.as_str());
            op_check_coverage(Path::new(dir), group)
        }
        "sanitize_preview" => op_sanitize_preview(Path::new(req_str(args, "project_dir")?)),
        "inspect_sample" => op_sample_info(
            Path::new(req_str(args, "project_dir")?),
            req_str(args, "group")?,
            req_str(args, "sample_id")?,
        ),
        "edit_sample_labels" => {
            let dir = req_str(args, "project_dir")?;
            let group = req_str(args, "group")?;
            let sample_id = req_str(args, "sample_id")?;
            let phonemes: Vec<String> = args
                .get("phonemes")
                .and_then(|v| v.as_array())
                .ok_or("Missing 'phonemes' array")?
                .iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect();
            let boundaries: Vec<f64> = args
                .get("boundaries")
                .and_then(|v| v.as_array())
                .ok_or("Missing 'boundaries' array")?
                .iter()
                .filter_map(|v| v.as_f64())
                .collect();
            op_edit_sample(Path::new(dir), group, sample_id, phonemes, boundaries)
        }
        "draft_labels" => {
            let dir = req_str(args, "project_dir")?;
            let group = args.get("group").and_then(|v| v.as_str());
            let only_empty = args.get("only_empty").and_then(|v| v.as_bool()).unwrap_or(true);
            op_draft_labels(Path::new(dir), group, only_empty)
        }
        "build_voicebank" => {
            let dir = req_str(args, "project_dir")?;
            let out = req_str(args, "output_nofs")?;
            let pitch_mode = match args.get("pitch_mode").and_then(|v| v.as_str()) {
                Some(p) => parse_pitch_mode(p)?,
                None => dsp::PitchEstimatorMode::SwiftF0Onnx,
            };
            let selected_groups: Vec<String> = args
                .get("groups")
                .and_then(|v| v.as_array())
                .map(|arr| arr.iter().filter_map(|v| v.as_str().map(|s| s.to_string())).collect())
                .unwrap_or_default();
            let voice_colors: Vec<String> = args
                .get("voice_colors")
                .and_then(|v| v.as_array())
                .map(|arr| arr.iter().filter_map(|v| v.as_str().map(|s| s.to_string())).collect())
                .unwrap_or_default();

            let params = BuildParams {
                project_dir: PathBuf::from(dir),
                output_nofs: PathBuf::from(out),
                voice_name: args.get("voice_name").and_then(|v| v.as_str()).map(|s| s.to_string()),
                voice_version: args
                    .get("voice_version")
                    .and_then(|v| v.as_str())
                    .unwrap_or("100")
                    .to_string(),
                voice_vendor: args
                    .get("vendor")
                    .and_then(|v| v.as_str())
                    .unwrap_or("Silica Creator")
                    .to_string(),
                profile_png: args.get("profile_png").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).map(PathBuf::from),
                background_png: args.get("background_png").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).map(PathBuf::from),
                target_dbfs: args.get("target_dbfs").and_then(|v| v.as_f64()).unwrap_or(-17.5),
                auto_sanitize: args.get("auto_sanitize").and_then(|v| v.as_bool()).unwrap_or(true),
                export_sfpk: args.get("export_sfpk").and_then(|v| v.as_bool()).unwrap_or(true),
                selected_groups,
                voice_colors,
                synth_missing_cl_br: args
                    .get("synth_missing_cl_br")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true),
                pitch_mode,
                analysis_threads: args.get("threads").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
                store_llsm: args.get("store_llsm").and_then(|v| v.as_bool()).unwrap_or(false),
                neural_align: args.get("neural_align").and_then(|v| v.as_bool()).unwrap_or(true),
                auto_pitch_mode: match args.get("auto_pitch_mode").and_then(|v| v.as_str()) {
                    Some("gen3") | Some("g3") => silica_studio::r2_models::AutoPitchMode::Gen3,
                    Some("off") | Some("none") => silica_studio::r2_models::AutoPitchMode::Off,
                    Some("gen1") | Some("g1") => silica_studio::r2_models::AutoPitchMode::Gen1,
                    _ => if args.get("train_auto_pitch").and_then(|v| v.as_bool()).unwrap_or(true) {
                        silica_studio::r2_models::AutoPitchMode::Gen1
                    } else {
                        silica_studio::r2_models::AutoPitchMode::Off
                    },
                },
            };
            op_build(params, false)
        }
        "import_nofs" => op_import_nofs(
            PathBuf::from(req_str(args, "nofs_path")?),
            PathBuf::from(req_str(args, "out_dir")?),
            false,
        ),
        "import_s5l" => op_import_s5l(
            PathBuf::from(req_str(args, "s5l_path")?),
            PathBuf::from(req_str(args, "out_dir")?),
            false,
        ),
        "inspect_nofs" => op_inspect_nofs(Path::new(req_str(args, "nofs_path")?)),
        "list_addons" => Ok(op_list_addons()),
        "run_addon" => op_run_addon(
            req_str(args, "addon_id")?,
            req_str(args, "mode_id")?,
            PathBuf::from(req_str(args, "input_path")?),
            PathBuf::from(req_str(args, "output_nofs")?),
            req_str(args, "voice_name")?.to_string(),
            args.get("vendor").and_then(|v| v.as_str()).unwrap_or("Silica Creator").to_string(),
            args.get("profile_png").and_then(|v| v.as_str()).unwrap_or("").to_string(),
            args.get("background_png").and_then(|v| v.as_str()).unwrap_or("").to_string(),
            args.get("language")
                .and_then(|v| v.as_str())
                .unwrap_or("japanese")
                .to_string(),
            args.get("version")
                .or_else(|| args.get("voice_version"))
                .and_then(|v| v.as_str())
                .unwrap_or("100")
                .to_string(),
            args.get("vocal_modes")
                .and_then(|v| v.as_array())
                .map(|arr| arr.iter().filter_map(|v| v.as_str().map(|s| s.to_string())).collect())
                .unwrap_or_default(),
            args.get("export_sfpk").and_then(|v| v.as_bool()).unwrap_or(true),
            args.get("store_llsm").and_then(|v| v.as_bool()).unwrap_or(false),
            false,
        ),
        "render_svp_preview" => op_preview_svp(
            req_str(args, "svp_path")?,
            req_str(args, "output_wav")?,
            args.get("voice_nofs").and_then(|v| v.as_str()),
            args.get("project_dir").and_then(|v| v.as_str()),
            args.get("bars").and_then(|v| v.as_str()),
            args.get("track").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
        ),
        "analyze_render" => op_analyze_wav(Path::new(req_str(args, "wav_path")?)),
        other => Err(format!("Unknown MCP tool '{}'", other)),
    }
}

fn run_mcp_server() -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = stdout.lock();

    while let Some((req, use_headers)) = read_mcp_message(&mut reader)? {
        let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");
        let id = req.get("id").cloned();

        // Notifications have no "id" and expect no response
        if id.is_none() {
            continue;
        }
        let id_val = id.unwrap();

        let response = match method {
            "initialize" => {
                let proto = req
                    .get("params")
                    .and_then(|p| p.get("protocolVersion"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("2024-11-05");
                json!({
                    "jsonrpc": "2.0",
                    "id": id_val,
                    "result": {
                        "protocolVersion": proto,
                        "capabilities": {
                            "tools": { "listChanged": false }
                        },
                        "serverInfo": {
                            "name": "silica-cli",
                            "version": CLI_VERSION
                        }
                    }
                })
            }
            "ping" => json!({
                "jsonrpc": "2.0",
                "id": id_val,
                "result": {}
            }),
            "tools/list" => json!({
                "jsonrpc": "2.0",
                "id": id_val,
                "result": {
                    "tools": mcp_tools_schema()
                }
            }),
            "tools/call" => {
                let params = req.get("params").cloned().unwrap_or(json!({}));
                let tool_name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let tool_args = params.get("arguments").cloned().unwrap_or(json!({}));
                match dispatch_mcp_tool(tool_name, &tool_args) {
                    Ok(val) => json!({
                        "jsonrpc": "2.0",
                        "id": id_val,
                        "result": {
                            "content": [{
                                "type": "text",
                                "text": serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string())
                            }],
                            "isError": false
                        }
                    }),
                    Err(err_msg) => json!({
                        "jsonrpc": "2.0",
                        "id": id_val,
                        "result": {
                            "content": [{
                                "type": "text",
                                "text": err_msg
                            }],
                            "isError": true
                        }
                    }),
                }
            }
            other => json!({
                "jsonrpc": "2.0",
                "id": id_val,
                "error": {
                    "code": -32601,
                    "message": format!("Method not found: {}", other)
                }
            }),
        };

        write_mcp_message(&mut writer, &response, use_headers)?;
    }
    Ok(())
}
