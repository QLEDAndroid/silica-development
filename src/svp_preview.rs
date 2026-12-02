use crate::audio::AudioPlayer;
use crate::dsp::{load_wav_mono_44k, SAMPLE_RATE};
use crate::project::VoiceProject;
use eframe::egui::{self, Color32, FontId, Pos2, Rect, RichText, Sense, Stroke, Vec2};
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::mpsc::{self, Receiver};

const BLICKS_PER_QUARTER: f64 = 705_600_000.0;

#[derive(Clone, Debug)]
pub struct SvpNote {
    pub onset_blicks: f64,
    pub duration_blicks: f64,
    pub start_sec: f64,
    pub end_sec: f64,
    pub pitch: i32,
    pub lyric: String,
    pub phonemes: String,
    pub bar: i32,
}

#[derive(Clone, Debug)]
pub struct SvpTrack {
    pub name: String,
    pub color: Color32,
    pub notes: Vec<SvpNote>,
    pub muted: bool,
    pub solo: bool,
}

#[derive(Clone, Debug)]
pub struct SvpDocument {
    pub path: PathBuf,
    pub title: String,
    pub bpm: f64,
    pub beats_per_bar: i32,
    pub total_sec: f64,
    pub tracks: Vec<SvpTrack>,
}

#[derive(Clone, Debug)]
pub struct RenderedPreview {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub start_sec: f64,
    pub duration_sec: f64,
    pub rms_dbfs: f64,
    pub peak_dbfs: f64,
    pub clipped: usize,
    pub backend: String,
    pub wav_path: PathBuf,
}

pub struct SvpPreviewState {
    pub doc: Option<SvpDocument>,
    pub active_track: usize,
    pub voice_nofs: Option<PathBuf>,
    pub zoom_px_per_sec: f32,
    pub scroll_sec: f64,
    pub row_height: f32,
    pub top_midi: i32,
    pub show_arrangement: bool,
    pub show_waveform: bool,
    pub show_pitch: bool,
    pub loudness_db: f32,
    pub tension: f32,
    pub breathiness: f32,
    pub rendered: Option<RenderedPreview>,
    pub render_rx: Option<Receiver<Result<RenderedPreview, String>>>,
    pub is_rendering: bool,
    pub status_msg: String,
    pub addon_dir: Option<PathBuf>,
}

impl Default for SvpPreviewState {
    fn default() -> Self {
        Self {
            doc: None,
            active_track: 0,
            voice_nofs: None,
            zoom_px_per_sec: 140.0,
            scroll_sec: 0.0,
            row_height: 18.0,
            top_midi: 78, // F#5
            show_arrangement: true,
            show_waveform: true,
            show_pitch: true,
            loudness_db: 0.0,
            tension: 0.0,
            breathiness: 0.0,
            rendered: None,
            render_rx: None,
            is_rendering: false,
            status_msg: "Open an .svp project to preview your voicebank.".to_string(),
            addon_dir: None,
        }
    }
}

fn midi_to_hz(midi: i32) -> f64 {
    440.0 * 2.0_f64.powf((midi as f64 - 69.0) / 12.0)
}

fn midi_name(midi: i32) -> String {
    const NAMES: [&str; 12] = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
    let oct = (midi / 12) - 1;
    let idx = ((midi % 12) + 12) % 12;
    format!("{}{}", NAMES[idx as usize], oct)
}

fn lyric_to_vowel(lyric: &str) -> &'static str {
    let low = lyric.to_ascii_lowercase();
    for (ch, v) in [('a', "a"), ('i', "i"), ('u', "u"), ('e', "e"), ('o', "o")] {
        if low.contains(ch) {
            return v;
        }
    }
    for ch in lyric.chars() {
        match ch {
            'あ' | 'か' | 'さ' | 'た' | 'な' | 'は' | 'ま' | 'や' | 'ら' | 'わ' | 'が' | 'ざ' | 'だ' | 'ば' | 'ぱ' => return "a",
            'い' | 'き' | 'し' | 'ち' | 'に' | 'ひ' | 'み' | 'り' | 'ぎ' | 'じ' | 'び' | 'ぴ' => return "i",
            'う' | 'く' | 'す' | 'つ' | 'ぬ' | 'ふ' | 'む' | 'ゆ' | 'る' | 'ぐ' | 'ず' | 'ぶ' | 'ぷ' => return "u",
            'え' | 'け' | 'せ' | 'て' | 'ね' | 'へ' | 'め' | 'れ' | 'げ' | 'ぜ' | 'で' | 'べ' | 'ぺ' => return "e",
            'お' | 'こ' | 'そ' | 'と' | 'の' | 'ほ' | 'も' | 'よ' | 'ろ' | 'を' | 'ご' | 'ぞ' | 'ど' | 'ぼ' | 'ぽ' => return "o",
            _ => {}
        }
    }
    "a"
}

pub fn parse_svp_file(path: &Path) -> Result<SvpDocument, String> {
    let mut raw = std::fs::read(path).map_err(|e| format!("Failed to read .svp: {}", e))?;
    while raw.last() == Some(&0) {
        raw.pop();
    }
    let text = String::from_utf8_lossy(&raw);
    let cleaned = text.trim_start_matches('\u{feff}');
    let root: Value = serde_json::from_str(cleaned)
        .map_err(|e| format!("Invalid .svp JSON: {}", e))?;

    let mut tempos: Vec<(f64, f64)> = Vec::new();
    if let Some(arr) = root.pointer("/time/tempo").and_then(|v| v.as_array()) {
        for t in arr {
            let pos = t.get("position").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let bpm = t.get("bpm").and_then(|v| v.as_f64()).unwrap_or(120.0).max(1.0);
            tempos.push((pos, bpm));
        }
    }
    if tempos.is_empty() {
        tempos.push((0.0, 120.0));
    }
    tempos.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    let beats_per_bar = root
        .pointer("/time/meter/0/numerator")
        .and_then(|v| v.as_i64())
        .unwrap_or(4)
        .max(1) as i32;

    let blick_to_sec = |b: f64| -> f64 {
        let mut sec = 0.0;
        let mut prev_b = 0.0;
        let mut prev_bpm = tempos[0].1;
        for &(tb, bpm) in &tempos {
            if tb >= b {
                break;
            }
            sec += ((tb - prev_b) / BLICKS_PER_QUARTER) * (60.0 / prev_bpm);
            prev_b = tb;
            prev_bpm = bpm;
        }
        sec += ((b - prev_b) / BLICKS_PER_QUARTER) * (60.0 / prev_bpm);
        sec
    };

    let mut lib_groups: HashMap<String, &Value> = HashMap::new();
    if let Some(arr) = root.get("library").and_then(|v| v.as_array()) {
        for g in arr {
            if let Some(uuid) = g.get("uuid").and_then(|v| v.as_str()) {
                lib_groups.insert(uuid.to_string(), g);
            }
        }
    }

    let palette = [
        Color32::from_rgb(138, 198, 64),
        Color32::from_rgb(52, 211, 153),
        Color32::from_rgb(167, 139, 250),
        Color32::from_rgb(96, 165, 250),
        Color32::from_rgb(251, 146, 60),
    ];

    let mut tracks = Vec::new();
    let mut max_sec = 4.0_f64;

    if let Some(tr_arr) = root.get("tracks").and_then(|v| v.as_array()) {
        for (idx, tr) in tr_arr.iter().enumerate() {
            let name = tr
                .get("name")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("vocal{}", idx + 1));
            let mut notes = Vec::new();

            let mut collect_group = |grp: &Value, off_blicks: f64, pitch_off: i32| {
                if let Some(narr) = grp.get("notes").and_then(|v| v.as_array()) {
                    for n in narr {
                        let onset = n.get("onset").and_then(|v| v.as_f64()).unwrap_or(0.0) + off_blicks;
                        let dur = n.get("duration").and_then(|v| v.as_f64()).unwrap_or(0.0);
                        if dur <= 0.0 {
                            continue;
                        }
                        let pitch = n.get("pitch").and_then(|v| v.as_i64()).unwrap_or(60) as i32 + pitch_off;
                        let lyric = n
                            .get("lyrics")
                            .and_then(|v| v.as_str())
                            .unwrap_or("a")
                            .trim()
                            .to_string();
                        let phonemes = n
                            .get("phonemes")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .trim()
                            .to_string();
                        let t0 = blick_to_sec(onset);
                        let t1 = blick_to_sec(onset + dur);
                        let bar = ((onset / BLICKS_PER_QUARTER) / beats_per_bar as f64).floor() as i32 + 1;
                        if t1 > max_sec {
                            max_sec = t1;
                        }
                        notes.push(SvpNote {
                            onset_blicks: onset,
                            duration_blicks: dur,
                            start_sec: t0,
                            end_sec: t1,
                            pitch,
                            lyric,
                            phonemes,
                            bar,
                        });
                    }
                }
            };

            if let Some(mg) = tr.get("mainGroup") {
                collect_group(mg, 0.0, 0);
            }
            if let Some(refs) = tr.get("groups").and_then(|v| v.as_array()) {
                for r in refs {
                    if let Some(gid) = r.get("groupID").and_then(|v| v.as_str()) {
                        if let Some(grp) = lib_groups.get(gid) {
                            let boff = r.get("blickOffset").and_then(|v| v.as_f64()).unwrap_or(0.0);
                            let poff = r.get("pitchOffset").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
                            collect_group(grp, boff, poff);
                        }
                    }
                }
            }

            notes.sort_by(|a, b| a.start_sec.partial_cmp(&b.start_sec).unwrap_or(std::cmp::Ordering::Equal));
            tracks.push(SvpTrack {
                name,
                color: palette[idx % palette.len()],
                notes,
                muted: false,
                solo: false,
            });
        }
    }

    let title = path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "Untitled.svp".to_string());

    Ok(SvpDocument {
        path: path.to_path_buf(),
        title,
        bpm: tempos[0].1,
        beats_per_bar,
        total_sec: max_sec + 1.0,
        tracks,
    })
}

fn read_configured_r2_engine(addon_dir: Option<&Path>) -> Option<PathBuf> {
    let dir = addon_dir?;
    let cfg_path = dir.join("config.json");
    let raw = std::fs::read_to_string(cfg_path).ok()?;
    let val: Value = serde_json::from_str(&raw).ok()?;
    let ep = val.get("r2_engine_path").and_then(|v| v.as_str())?.trim();
    if ep.is_empty() {
        return None;
    }
    let p = PathBuf::from(ep);
    if p.is_file() { Some(p) } else { None }
}

fn write_wav_f32_pcm16(path: &Path, samples: &[f32], sr: u32) -> Result<(), String> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: sr,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec).map_err(|e| format!("WAV write error: {}", e))?;
    let peak = samples.iter().fold(0.0_f32, |m, &x| m.max(x.abs()));
    let gain = if peak > 0.96 { 0.90 / peak } else { 1.0 };
    for &x in samples {
        let v = (x * gain * 32767.0).clamp(-32767.0, 32767.0) as i16;
        writer.write_sample(v).map_err(|e| format!("WAV sample write error: {}", e))?;
    }
    writer.finalize().map_err(|e| format!("WAV finalize error: {}", e))
}

fn compute_render_metrics(samples: &[f32]) -> (f64, f64, usize) {
    if samples.is_empty() {
        return (-120.0, -120.0, 0);
    }
    let mut peak = 0.0_f32;
    let mut sum_sq = 0.0_f64;
    let mut clips = 0usize;
    for &x in samples {
        let ax = x.abs();
        if ax > peak {
            peak = ax;
        }
        if ax >= 0.999 {
            clips += 1;
        }
        sum_sq += (x as f64) * (x as f64);
    }
    let rms = (sum_sq / samples.len() as f64).sqrt();
    let peak_db = if peak > 1e-9 { 20.0 * (peak as f64).log10() } else { -120.0 };
    let rms_db = if rms > 1e-9 { 20.0 * rms.log10() } else { -120.0 };
    (rms_db, peak_db, clips)
}

fn render_hybrid_track(
    notes: Vec<SvpNote>,
    voice_nofs: Option<PathBuf>,
    project: Option<VoiceProject>,
    addon_dir: Option<PathBuf>,
    loudness_db: f32,
    tension: f32,
    breathiness: f32,
) -> Result<RenderedPreview, String> {
    if notes.is_empty() {
        return Err("Selected track has no notes to render.".into());
    }
    let sr = SAMPLE_RATE as u32;
    let out_wav = std::env::temp_dir().join("silica_native_svp_preview.wav");

    // 1) Try configured local R2 engine first (Hybrid mode)
    if let (Some(engine), Some(nofs_path)) = (read_configured_r2_engine(addon_dir.as_deref()), voice_nofs.as_ref()) {
        if nofs_path.is_file() {
            let score_path = std::env::temp_dir().join("silica_native_svp_score.json");
            let score_json = serde_json::json!({
                "notes": notes.iter().map(|n| serde_json::json!({
                    "start_sec": n.start_sec,
                    "dur_sec": (n.end_sec - n.start_sec).max(0.02),
                    "pitch": n.pitch,
                    "lyric": n.lyric,
                    "phonemes": n.phonemes
                })).collect::<Vec<_>>()
            });
            if std::fs::write(&score_path, score_json.to_string()).is_ok() {
                let status = Command::new(&engine)
                    .arg("render-score")
                    .arg("--voice")
                    .arg(nofs_path)
                    .arg("--input")
                    .arg(&score_path)
                    .arg("--wav")
                    .arg(&out_wav)
                    .status();
                if let Ok(st) = status {
                    if st.success() {
                        if let Ok(samples) = load_wav_mono_44k(&out_wav) {
                            let (rms_db, peak_db, clips) = compute_render_metrics(&samples);
                            let dur = samples.len() as f64 / sr as f64;
                            return Ok(RenderedPreview {
                                samples,
                                sample_rate: sr,
                                start_sec: notes[0].start_sec,
                                duration_sec: dur,
                                rms_dbfs: rms_db,
                                peak_dbfs: peak_db,
                                clipped: clips,
                                backend: format!("R2 Engine ({})", engine.file_name().unwrap_or_default().to_string_lossy()),
                                wav_path: out_wav,
                            });
                        }
                    }
                }
            }
        }
    }

    // 2) Fast native Rust fallback: pitch-shifted real project vowel segments or clean formant synthesis
    let mut vowel_bank: HashMap<&'static str, Vec<f32>> = HashMap::new();
    if let Some(proj) = &project {
        'outer: for g in &proj.groups_order {
            if let Some(smps) = proj.samples_by_group.get(g) {
                for s in smps {
                    for (i, ph) in s.phonemes.iter().enumerate() {
                        let key: Option<&'static str> = match ph.as_str() {
                            "a" => Some("a"),
                            "i" => Some("i"),
                            "u" => Some("u"),
                            "e" => Some("e"),
                            "o" => Some("o"),
                            _ => None,
                        };
                        if let Some(vk) = key {
                            if !vowel_bank.contains_key(vk) && i + 1 < s.boundaries.len() {
                                let t0 = s.boundaries[i];
                                let t1 = s.boundaries[i + 1];
                                if t1 - t0 >= 0.08 {
                                    if let Ok(wav) = load_wav_mono_44k(&s.wav_path) {
                                        let i0 = ((t0 * sr as f64) as usize).min(wav.len());
                                        let i1 = ((t1 * sr as f64) as usize).min(wav.len());
                                        if i1 > i0 + 2000 {
                                            vowel_bank.insert(vk, wav[i0..i1].to_vec());
                                        }
                                    }
                                }
                            }
                        }
                        if vowel_bank.len() >= 5 {
                            break 'outer;
                        }
                    }
                }
            }
        }
    }

    let start_sec = (notes[0].start_sec - 0.1).max(0.0);
    let end_sec = notes.iter().fold(start_sec + 1.0, |m, n| m.max(n.end_sec)) + 0.25;
    let total_samples = ((end_sec - start_sec) * sr as f64).ceil() as usize;
    let mut buf = vec![0.0_f32; total_samples.max(sr as usize)];
    let gain_lin = 10.0_f32.powf(loudness_db / 20.0);
    let bright = (1.0 + tension * 0.45).clamp(0.5, 1.8);
    let breath = breathiness.clamp(0.0, 1.0) * 0.06;
    let mut lcg: u32 = 0x1234_5678;

    for n in &notes {
        let i0 = ((n.start_sec - start_sec).max(0.0) * sr as f64) as usize;
        let nlen = (((n.end_sec - n.start_sec).max(0.02)) * sr as f64) as usize;
        let f0 = midi_to_hz(n.pitch);
        let v = lyric_to_vowel(&n.lyric);
        let fade = (sr as usize / 60).min(nlen / 4).max(1);

        if let Some(seg) = vowel_bank.get(v) {
            let ratio = f0 / 261.63;
            let slen = seg.len();
            let mut pos = 0.0_f64;
            for k in 0..nlen {
                let idx = i0 + k;
                if idx >= buf.len() {
                    break;
                }
                let p0 = (pos as usize) % slen;
                let p1 = (p0 + 1) % slen;
                let frac = (pos - pos.floor()) as f32;
                let mut val = seg[p0] * (1.0 - frac) + seg[p1] * frac;
                if breath > 0.001 {
                    lcg = lcg.wrapping_mul(1664525).wrapping_add(1013904223);
                    let noise = ((lcg >> 9) as f32 / 8388608.0) - 1.0;
                    val += noise * breath;
                }
                let env = if k < fade {
                    k as f32 / fade as f32
                } else if k + fade > nlen {
                    (nlen - k) as f32 / fade as f32
                } else {
                    1.0
                };
                buf[idx] += val * env * 0.65 * gain_lin;
                pos += ratio;
            }
        } else {
            let (f1, f2) = match v {
                "i" => (270.0, 2290.0),
                "u" => (300.0, 870.0),
                "e" => (530.0, 1840.0),
                "o" => (570.0, 840.0),
                _ => (730.0, 1090.0),
            };
            for k in 0..nlen {
                let idx = i0 + k;
                if idx >= buf.len() {
                    break;
                }
                let t = k as f64 / sr as f64;
                let mut val = 0.0_f32;
                for h in 1..=9 {
                    let fh = f0 * h as f64;
                    if fh > 4800.0 {
                        break;
                    }
                    let w = (-((fh - f1) / 300.0).powi(2)).exp()
                        + 0.65 * (-((fh - f2) / 420.0).powi(2)).exp()
                        + 0.10 * bright as f64;
                    val += ((w / h as f64) * (std::f64::consts::TAU * fh * t).sin()) as f32;
                }
                let env = if k < fade {
                    k as f32 / fade as f32
                } else if k + fade > nlen {
                    (nlen - k) as f32 / fade as f32
                } else {
                    1.0
                };
                buf[idx] += val * env * 0.24 * gain_lin;
            }
        }
    }

    let _ = write_wav_f32_pcm16(&out_wav, &buf, sr);
    let (rms_db, peak_db, clips) = compute_render_metrics(&buf);
    let dur = buf.len() as f64 / sr as f64;
    let backend = if vowel_bank.is_empty() {
        "Native Rust Formant Preview".to_string()
    } else {
        "Native Rust Project-Sample Preview".to_string()
    };

    Ok(RenderedPreview {
        samples: buf,
        sample_rate: sr,
        start_sec,
        duration_sec: dur,
        rms_dbfs: rms_db,
        peak_dbfs: peak_db,
        clipped: clips,
        backend,
        wav_path: out_wav,
    })
}

impl SvpPreviewState {
    pub fn fit_to_active_track(&mut self) {
        if let Some(doc) = &self.doc {
            if let Some(tr) = doc.tracks.get(self.active_track) {
                if !tr.notes.is_empty() {
                    let t0 = tr.notes[0].start_sec;
                    let max_p = tr.notes.iter().map(|n| n.pitch).max().unwrap_or(72);
                    self.scroll_sec = (t0 - 0.5).max(0.0);
                    self.top_midi = (max_p + 5).clamp(60, 96);
                }
            }
        }
    }

    pub fn poll_render(&mut self) {
        let mut res = None;
        if let Some(rx) = &self.render_rx {
            if let Ok(r) = rx.try_recv() {
                res = Some(r);
            }
        }
        if let Some(r) = res {
            self.is_rendering = false;
            self.render_rx = None;
            match r {
                Ok(prev) => {
                    self.status_msg = format!(
                        "Rendered [{}] | {:.2}s | RMS {:.1} dBFS | Peak {:.1} dBFS | Clips {}",
                        prev.backend, prev.duration_sec, prev.rms_dbfs, prev.peak_dbfs, prev.clipped
                    );
                    self.rendered = Some(prev);
                }
                Err(e) => {
                    self.status_msg = format!("Render failed: {}", e);
                }
            }
        }
    }

    pub fn trigger_render(&mut self, project: Option<VoiceProject>) {
        let Some(doc) = &self.doc else {
            self.status_msg = "Open an .svp project first.".into();
            return;
        };
        let Some(tr) = doc.tracks.get(self.active_track) else {
            return;
        };
        let notes = tr.notes.clone();
        let voice_nofs = self.voice_nofs.clone();
        let addon_dir = self.addon_dir.clone();
        let loud = self.loudness_db;
        let tens = self.tension;
        let breath = self.breathiness;
        let (tx, rx) = mpsc::channel();
        self.render_rx = Some(rx);
        self.is_rendering = true;
        self.status_msg = format!("Rendering '{}' ({} notes)...", tr.name, notes.len());
        std::thread::spawn(move || {
            let res = render_hybrid_track(notes, voice_nofs, project, addon_dir, loud, tens, breath);
            let _ = tx.send(res);
        });
    }

    pub fn show_ui(
        &mut self,
        ctx: &egui::Context,
        project: Option<&VoiceProject>,
        last_built_nofs: Option<&Path>,
        audio_player: &mut AudioPlayer,
    ) {
        self.poll_render();
        if self.voice_nofs.is_none() {
            if let Some(p) = last_built_nofs {
                self.voice_nofs = Some(p.to_path_buf());
            }
        }

        // Right Voice & Parameters Panel (SynthV-style)
        egui::SidePanel::right("svp_voice_inspector")
            .resizable(true)
            .default_width(250.0)
            .min_width(210.0)
            .show(ctx, |ui| {
                ui.add_space(4.0);
                ui.label(RichText::new("Voice").strong().size(14.5));
                ui.separator();

                ui.label(RichText::new("Current database").small().weak());
                let db_label = self
                    .voice_nofs
                    .as_ref()
                    .and_then(|p| p.file_name())
                    .map(|s| s.to_string_lossy().to_string())
                    .or_else(|| project.map(|p| format!("{} (Project)", p.name)))
                    .unwrap_or_else(|| "(No voicebank loaded)".to_string());
                ui.group(|ui| {
                    ui.set_min_width(ui.available_width());
                    ui.label(RichText::new(db_label).strong());
                    if let Some(proj) = project {
                        ui.label(RichText::new(format!("Language: {} | {}", proj.language, proj.phoneset)).small().weak());
                    }
                    ui.horizontal(|ui| {
                        if ui.button("Select .NOFS...").clicked() {
                            if let Some(f) = rfd::FileDialog::new()
                                .add_filter("Voicebank (.nofs)", &["nofs"])
                                .pick_file()
                            {
                                self.voice_nofs = Some(f);
                            }
                        }
                    });
                });

                ui.add_space(8.0);
                ui.label(RichText::new("Parameters").strong().size(13.5));
                ui.separator();
                ui.add(egui::Slider::new(&mut self.loudness_db, -12.0..=12.0).text("Loudness (dB)"));
                ui.add(egui::Slider::new(&mut self.tension, -1.0..=1.0).text("Tension"));
                ui.add(egui::Slider::new(&mut self.breathiness, 0.0..=1.0).text("Breathiness"));

                ui.add_space(10.0);
                ui.label(RichText::new("Display").strong().size(13.5));
                ui.separator();
                ui.checkbox(&mut self.show_arrangement, "Arrangement Strip");
                ui.checkbox(&mut self.show_waveform, "Rendered Waveform");
                ui.checkbox(&mut self.show_pitch, "Pitch Curve");

                ui.add_space(10.0);
                ui.label(RichText::new("Preview QA").strong().size(13.5));
                ui.separator();
                if let Some(r) = &self.rendered {
                    ui.label(RichText::new(format!("Backend: {}", r.backend)).small());
                    ui.label(RichText::new(format!("Duration: {:.2}s", r.duration_sec)).small());
                    ui.label(RichText::new(format!("RMS: {:.1} dBFS  |  Peak: {:.1} dBFS", r.rms_dbfs, r.peak_dbfs)).small());
                    ui.label(RichText::new(format!("Clipped samples: {}", r.clipped)).small());
                } else {
                    ui.label(RichText::new("Click Render to measure loudness & waveform.").small().weak());
                }
            });

        // Main Center Area: Transport Strip + Arrangement + Piano Roll
        egui::CentralPanel::default().show(ctx, |ui| {
            // Transport & SVP controls strip
            ui.horizontal(|ui| {
                if ui.button("Open .SVP...").clicked() {
                    if let Some(f) = rfd::FileDialog::new()
                        .add_filter("SynthV Project (.svp)", &["svp"])
                        .pick_file()
                    {
                        match parse_svp_file(&f) {
                            Ok(doc) => {
                                let n_tracks = doc.tracks.len();
                                let n_notes: usize = doc.tracks.iter().map(|t| t.notes.len()).sum();
                                self.status_msg = format!(
                                    "Loaded {} ({} tracks, {} notes, {:.1} BPM)",
                                    doc.title, n_tracks, n_notes, doc.bpm
                                );
                                self.doc = Some(doc);
                                self.active_track = 0;
                                self.rendered = None;
                                self.fit_to_active_track();
                            }
                            Err(e) => self.status_msg = e,
                        }
                    }
                }

                let render_btn = egui::Button::new(
                    RichText::new(if self.is_rendering { "Rendering..." } else { "Render Track" })
                        .strong()
                        .color(Color32::WHITE),
                )
                .fill(Color32::from_rgb(66, 148, 76));
                if ui.add_enabled(self.doc.is_some() && !self.is_rendering, render_btn).clicked() {
                    self.trigger_render(project.cloned());
                }

                let play_lbl = if audio_player.is_playing() { "Stop" } else { "Play" };
                if ui.add_enabled(self.rendered.is_some(), egui::Button::new(play_lbl)).clicked() {
                    if audio_player.is_playing() {
                        audio_player.stop();
                    } else if let Some(r) = &self.rendered {
                        audio_player.play_slice(&r.samples, r.sample_rate, 0.0, r.duration_sec);
                    }
                }

                if ui.add_enabled(self.doc.is_some(), egui::Button::new("Fit Notes")).clicked() {
                    self.fit_to_active_track();
                }

                ui.separator();
                if let Some(doc) = &self.doc {
                    ui.label(RichText::new(format!("{}  |  {:.1} BPM", doc.title, doc.bpm)).strong());
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(RichText::new(&self.status_msg).small().color(Color32::from_rgb(142, 214, 148)));
                });
            });

            ui.separator();

            // Arrangement Panel (SynthV-style track strip)
            if self.show_arrangement {
                if let Some(doc) = &mut self.doc {
                    egui::Frame::none()
                        .fill(Color32::from_rgb(24, 26, 30))
                        .inner_margin(egui::Margin::same(4.0))
                        .show(ui, |ui| {
                            ui.label(RichText::new("Arrangement").small().strong().weak());
                            egui::ScrollArea::vertical()
                                .id_salt("svp_arr_scroll")
                                .max_height(96.0)
                                .show(ui, |ui| {
                                    for (idx, tr) in doc.tracks.iter_mut().enumerate() {
                                        let selected = idx == self.active_track;
                                        let bg = if selected {
                                            Color32::from_rgb(42, 47, 56)
                                        } else {
                                            Color32::from_rgb(30, 33, 39)
                                        };
                                        egui::Frame::none().fill(bg).inner_margin(egui::Margin::symmetric(6.0, 3.0)).show(ui, |ui| {
                                            ui.horizontal(|ui| {
                                                let (bar_rect, _) = ui.allocate_exact_size(Vec2::new(6.0, 20.0), Sense::hover());
                                                ui.painter().rect_filled(bar_rect, 1.0, tr.color);
                                                if ui.selectable_label(selected, RichText::new(&tr.name).strong()).clicked() {
                                                    self.active_track = idx;
                                                }
                                                ui.label(RichText::new(format!("({} notes)", tr.notes.len())).small().weak());
                                                ui.checkbox(&mut tr.muted, "M");
                                                ui.checkbox(&mut tr.solo, "S");
                                            });
                                        });
                                    }
                                });
                        });
                    ui.separator();
                }
            }

            // Piano Roll Canvas (SynthV-style lime-green notes + piano keys + waveform + pitch curve)
            let avail = ui.available_size();
            let (rect, resp) = ui.allocate_exact_size(avail.max(Vec2::new(300.0, 220.0)), Sense::click_and_drag());
            let painter = ui.painter_at(rect);
            painter.rect_filled(rect, 0.0, Color32::from_rgb(26, 28, 32));

            // Zoom & pan interactions
            if resp.hovered() {
                let (scroll_y, scroll_x, ctrl) = ui.input(|i| {
                    (i.smooth_scroll_delta.y, i.smooth_scroll_delta.x, i.modifiers.ctrl)
                });
                if ctrl && scroll_y.abs() > 0.1 {
                    let factor = if scroll_y > 0.0 { 1.12 } else { 1.0 / 1.12 };
                    self.zoom_px_per_sec = (self.zoom_px_per_sec * factor).clamp(24.0, 600.0);
                } else if scroll_y.abs() > 0.1 {
                    if scroll_y > 0.0 {
                        self.top_midi = (self.top_midi + 1).min(108);
                    } else {
                        self.top_midi = (self.top_midi - 1).max(36);
                    }
                }
                if scroll_x.abs() > 0.1 {
                    self.scroll_sec = (self.scroll_sec - (scroll_x as f64 / self.zoom_px_per_sec as f64)).max(0.0);
                }
            }
            if resp.dragged() {
                let d = resp.drag_delta();
                self.scroll_sec = (self.scroll_sec - (d.x as f64 / self.zoom_px_per_sec as f64)).max(0.0);
            }

            let key_w = 54.0_f32;
            let ruler_h = 22.0_f32;
            let grid_rect = Rect::from_min_max(
                Pos2::new(rect.left() + key_w, rect.top() + ruler_h),
                rect.max,
            );

            // Ruler background
            painter.rect_filled(
                Rect::from_min_max(rect.min, Pos2::new(rect.right(), rect.top() + ruler_h)),
                0.0,
                Color32::from_rgb(33, 36, 42),
            );

            let bpm = self.doc.as_ref().map(|d| d.bpm).unwrap_or(120.0);
            let beats_per_bar = self.doc.as_ref().map(|d| d.beats_per_bar).unwrap_or(4);
            let beat_sec = 60.0 / bpm.max(1.0);
            let bar_sec = beat_sec * beats_per_bar as f64;

            // Piano rows + horizontal lanes
            let visible_rows = ((grid_rect.height() / self.row_height).ceil() as i32).max(1);
            for r in 0..visible_rows {
                let midi = self.top_midi - r;
                if midi < 0 {
                    break;
                }
                let y0 = grid_rect.top() + r as f32 * self.row_height;
                let y1 = y0 + self.row_height;
                let is_black = matches!(((midi % 12) + 12) % 12, 1 | 3 | 6 | 8 | 10);
                let lane_bg = if is_black {
                    Color32::from_rgb(24, 26, 30)
                } else {
                    Color32::from_rgb(32, 35, 40)
                };
                painter.rect_filled(
                    Rect::from_min_max(Pos2::new(grid_rect.left(), y0), Pos2::new(grid_rect.right(), y1)),
                    0.0,
                    lane_bg,
                );
                painter.line_segment(
                    [Pos2::new(grid_rect.left(), y1), Pos2::new(grid_rect.right(), y1)],
                    Stroke::new(1.0, Color32::from_rgb(42, 46, 54)),
                );

                // Piano key on left
                let key_bg = if is_black {
                    Color32::from_rgb(34, 36, 42)
                } else {
                    Color32::from_rgb(212, 215, 222)
                };
                painter.rect_filled(
                    Rect::from_min_max(Pos2::new(rect.left(), y0), Pos2::new(rect.left() + key_w, y1)),
                    0.0,
                    key_bg,
                );
                painter.line_segment(
                    [Pos2::new(rect.left(), y1), Pos2::new(rect.left() + key_w, y1)],
                    Stroke::new(1.0, Color32::from_rgb(70, 74, 82)),
                );
                if ((midi % 12) + 12) % 12 == 0 {
                    painter.text(
                        Pos2::new(rect.left() + key_w - 6.0, (y0 + y1) * 0.5),
                        egui::Align2::RIGHT_CENTER,
                        midi_name(midi),
                        FontId::proportional(10.5),
                        Color32::from_rgb(30, 32, 38),
                    );
                }
            }

            // Vertical bar & beat grid lines
            let first_beat = (self.scroll_sec / beat_sec).floor() as i32;
            let vis_sec = grid_rect.width() as f64 / self.zoom_px_per_sec as f64;
            let last_beat = ((self.scroll_sec + vis_sec) / beat_sec).ceil() as i32;
            for b in first_beat.max(0)..=last_beat {
                let t = b as f64 * beat_sec;
                let x = grid_rect.left() + ((t - self.scroll_sec) * self.zoom_px_per_sec as f64) as f32;
                if x < grid_rect.left() || x > grid_rect.right() {
                    continue;
                }
                let is_bar = b % beats_per_bar == 0;
                painter.line_segment(
                    [Pos2::new(x, grid_rect.top()), Pos2::new(x, grid_rect.bottom())],
                    Stroke::new(
                        if is_bar { 1.2 } else { 0.8 },
                        if is_bar { Color32::from_rgb(68, 74, 86) } else { Color32::from_rgb(40, 44, 52) },
                    ),
                );
                if is_bar {
                    let bar_num = (t / bar_sec).round() as i32 + 1;
                    painter.text(
                        Pos2::new(x + 4.0, rect.top() + ruler_h * 0.5),
                        egui::Align2::LEFT_CENTER,
                        format!("{}", bar_num),
                        FontId::proportional(11.0),
                        Color32::from_rgb(180, 188, 200),
                    );
                }
            }

            // Rendered waveform overlay (SynthV translucent gray wave)
            if self.show_waveform {
                if let Some(r) = &self.rendered {
                    let mid_y = grid_rect.top() + grid_rect.height() * 0.52;
                    let amp_h = grid_rect.height() * 0.14;
                    let n_cols = grid_rect.width().max(1.0) as usize;
                    for col in 0..n_cols {
                        let t = self.scroll_sec + (col as f64 / self.zoom_px_per_sec as f64);
                        if t < r.start_sec || t >= r.start_sec + r.duration_sec {
                            continue;
                        }
                        let s_idx = ((t - r.start_sec) * r.sample_rate as f64) as usize;
                        let step = (r.sample_rate as f64 / self.zoom_px_per_sec as f64).max(1.0) as usize;
                        let s_end = (s_idx + step).min(r.samples.len());
                        if s_idx < s_end {
                            let mut pk = 0.0_f32;
                            for &v in &r.samples[s_idx..s_end] {
                                pk = pk.max(v.abs());
                            }
                            if pk > 0.005 {
                                let x = grid_rect.left() + col as f32;
                                let dh = pk.min(1.0) * amp_h;
                                painter.line_segment(
                                    [Pos2::new(x, mid_y - dh), Pos2::new(x, mid_y + dh)],
                                    Stroke::new(1.0, Color32::from_rgba_unmultiplied(195, 205, 215, 72)),
                                );
                            }
                        }
                    }
                }
            }

            // Draw SynthV-style lime-green notes + pitch curve
            if let Some(doc) = &self.doc {
                if let Some(tr) = doc.tracks.get(self.active_track) {
                    let mut pitch_pts: Vec<Pos2> = Vec::new();
                    for n in &tr.notes {
                        let x0 = grid_rect.left() + ((n.start_sec - self.scroll_sec) * self.zoom_px_per_sec as f64) as f32;
                        let x1 = grid_rect.left() + ((n.end_sec - self.scroll_sec) * self.zoom_px_per_sec as f64) as f32;
                        if x1 < grid_rect.left() || x0 > grid_rect.right() {
                            continue;
                        }
                        let y0 = grid_rect.top() + (self.top_midi - n.pitch) as f32 * self.row_height + 1.0;
                        let y1 = y0 + self.row_height - 2.0;
                        let nrect = Rect::from_min_max(Pos2::new(x0.max(grid_rect.left()), y0), Pos2::new(x1.min(grid_rect.right()).max(x0 + 4.0), y1));
                        painter.rect_filled(nrect, 2.5, Color32::from_rgb(138, 198, 64));
                        painter.rect_stroke(nrect, 2.5, Stroke::new(1.0, Color32::from_rgb(186, 232, 118)));

                        // Lyric inside note
                        painter.text(
                            Pos2::new(nrect.left() + 4.0, nrect.center().y),
                            egui::Align2::LEFT_CENTER,
                            &n.lyric,
                            FontId::proportional(11.0),
                            Color32::from_rgb(20, 26, 16),
                        );
                        // Phoneme label above note (just like SynthV!)
                        if !n.phonemes.is_empty() {
                            painter.text(
                                Pos2::new(nrect.left() + 2.0, y0 - 2.0),
                                egui::Align2::LEFT_BOTTOM,
                                &n.phonemes,
                                FontId::proportional(9.5),
                                Color32::from_rgb(190, 200, 212),
                            );
                        }
                        if self.show_pitch {
                            pitch_pts.push(Pos2::new(nrect.left() + 2.0, nrect.center().y));
                            pitch_pts.push(Pos2::new(nrect.right() - 2.0, nrect.center().y));
                        }
                    }
                    if self.show_pitch && pitch_pts.len() >= 2 {
                        painter.add(egui::Shape::line(
                            pitch_pts,
                            Stroke::new(1.4, Color32::from_rgba_unmultiplied(230, 236, 244, 175)),
                        ));
                    }
                }
            } else {
                painter.text(
                    grid_rect.center(),
                    egui::Align2::CENTER_CENTER,
                    "Click 'Open .SVP...' to load a Synthesizer V project and preview your voicebank",
                    FontId::proportional(14.0),
                    Color32::from_rgb(150, 158, 170),
                );
            }
        });
    }
}
