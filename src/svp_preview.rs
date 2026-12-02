use crate::audio::AudioPlayer;
use crate::dsp::{load_wav_mono_44k, CoderTables, F_NYQ, HOP_SAMPLES, SAMPLE_RATE};
use crate::importer::{load_nofs_studio_voice, StudioNofsFrame, StudioNofsVoice};
use crate::project::VoiceProject;
use eframe::egui::{self, Color32, FontId, Pos2, Rect, RichText, Sense, Stroke, Vec2};
use rustfft::{num_complex::Complex, FftPlanner};
use serde_json::Value;
use std::collections::HashMap;
use std::f32::consts::TAU;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;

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
    pub vbr_depth: f64,
    pub vbr_freq: f64,
    pub vbr_start: f64,
}

#[derive(Clone, Debug, Default)]
pub struct SvpParameters {
    pub pitch_delta: Vec<(f64, f64)>, // (sec, cents)
    pub vibrato_env: Vec<(f64, f64)>,
    pub loudness: Vec<(f64, f64)>,
    pub tension: Vec<(f64, f64)>,
    pub breathiness: Vec<(f64, f64)>,
    pub voicing: Vec<(f64, f64)>,
    pub gender: Vec<(f64, f64)>,
    pub tone_shift: Vec<(f64, f64)>,
}

impl SvpParameters {
    pub fn sample_curve(pts: &[(f64, f64)], t: f64, default_val: f64) -> f64 {
        if pts.is_empty() {
            return default_val;
        }
        if t <= pts[0].0 {
            return pts[0].1;
        }
        let last = pts.len() - 1;
        if t >= pts[last].0 {
            return pts[last].1;
        }
        match pts.binary_search_by(|p| p.0.partial_cmp(&t).unwrap_or(std::cmp::Ordering::Equal)) {
            Ok(i) => pts[i].1,
            Err(i) => {
                let (t0, v0) = pts[i - 1];
                let (t1, v1) = pts[i];
                let dt = (t1 - t0).max(1e-9);
                let frac = ((t - t0) / dt).clamp(0.0, 1.0);
                v0 + (v1 - v0) * frac
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct SvpTrack {
    pub name: String,
    pub color: Color32,
    pub notes: Vec<SvpNote>,
    pub params: SvpParameters,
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

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ParamLane {
    PitchDelta,
    Loudness,
    Tension,
    Breathiness,
    Voicing,
    Gender,
}

pub struct SvpPreviewState {
    pub doc: Option<SvpDocument>,
    pub active_track: usize,
    pub voice_nofs: Option<PathBuf>,
    pub loaded_voice: Option<Arc<StudioNofsVoice>>,
    pub voice_load_rx: Option<Receiver<Result<StudioNofsVoice, String>>>,
    pub is_loading_voice: bool,
    pub zoom_px_per_sec: f32,
    pub scroll_sec: f64,
    pub playhead_sec: f64,
    pub row_height: f32,
    pub top_midi: i32,
    pub show_arrangement: bool,
    pub show_waveform: bool,
    pub show_pitch: bool,
    pub show_param_lane: bool,
    pub active_param_lane: ParamLane,
    pub loudness_db: f32,
    pub tension: f32,
    pub breathiness: f32,
    pub gender: f32,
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
            loaded_voice: None,
            voice_load_rx: None,
            is_loading_voice: false,
            zoom_px_per_sec: 140.0,
            scroll_sec: 0.0,
            playhead_sec: 0.0,
            row_height: 18.0,
            top_midi: 78,
            show_arrangement: true,
            show_waveform: true,
            show_pitch: true,
            show_param_lane: true,
            active_param_lane: ParamLane::PitchDelta,
            loudness_db: 0.0,
            tension: 0.0,
            breathiness: 0.0,
            gender: 0.0,
            rendered: None,
            render_rx: None,
            is_rendering: false,
            status_msg: "Open an .svp project and select a .nofs voicebank to preview.".to_string(),
            addon_dir: None,
        }
    }
}

fn midi_to_hz(midi: f64) -> f64 {
    440.0 * 2.0_f64.powf((midi - 69.0) / 12.0)
}

fn midi_name(midi: i32) -> String {
    const NAMES: [&str; 12] = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
    let oct = (midi / 12) - 1;
    let idx = ((midi % 12) + 12) % 12;
    format!("{}{}", NAMES[idx as usize], oct)
}

fn parse_param_points(grp: &Value, key: &str, blick_to_sec: &dyn Fn(f64) -> f64) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    if let Some(arr) = grp.pointer(&format!("/parameters/{}/points", key)).and_then(|v| v.as_array()) {
        let mut i = 0usize;
        while i + 1 < arr.len() {
            if let (Some(b), Some(val)) = (arr[i].as_f64(), arr[i + 1].as_f64()) {
                out.push((blick_to_sec(b), val));
            }
            i += 2;
        }
    }
    out.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    out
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
            let mut params = SvpParameters::default();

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
                        let vbr_depth = n
                            .pointer("/attributes/dF0Vbr")
                            .or_else(|| n.pointer("/systemAttributes/dF0Vbr"))
                            .and_then(|v| v.as_f64())
                            .unwrap_or(0.0);
                        let vbr_freq = n
                            .pointer("/attributes/fF0Vbr")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(5.5);
                        let vbr_start = n
                            .pointer("/attributes/tF0VbrStart")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(0.25);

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
                            vbr_depth,
                            vbr_freq,
                            vbr_start,
                        });
                    }
                }
            };

            if let Some(mg) = tr.get("mainGroup") {
                collect_group(mg, 0.0, 0);
                params.pitch_delta = parse_param_points(mg, "pitchDelta", &blick_to_sec);
                params.vibrato_env = parse_param_points(mg, "vibratoEnv", &blick_to_sec);
                params.loudness = parse_param_points(mg, "loudness", &blick_to_sec);
                params.tension = parse_param_points(mg, "tension", &blick_to_sec);
                params.breathiness = parse_param_points(mg, "breathiness", &blick_to_sec);
                params.voicing = parse_param_points(mg, "voicing", &blick_to_sec);
                params.gender = parse_param_points(mg, "gender", &blick_to_sec);
                params.tone_shift = parse_param_points(mg, "toneShift", &blick_to_sec);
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
                params,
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

/// Lightweight multilingual G2P for .svp notes when explicit phonemes are empty
fn note_to_phonemes(note: &SvpNote, language: &str) -> Vec<String> {
    if !note.phonemes.trim().is_empty() {
        let toks: Vec<String> = note
            .phonemes
            .split_whitespace()
            .map(|s| s.to_string())
            .collect();
        if !toks.is_empty() {
            return toks;
        }
    }
    let lyr = note.lyric.trim();
    if lyr == "br" || lyr == ".br" {
        return vec!["br".into()];
    }
    let low = lyr.to_ascii_lowercase();
    let is_en = language.to_ascii_lowercase().contains("eng");

    if is_en {
        // Common English singing words + rule-based fallback to ARPABET
        let dict = match low.as_str() {
            "santa" => Some(&["s", "ae", "n", "t", "ax"][..]),
            "tell" => Some(&["t", "eh", "l"][..]),
            "me" => Some(&["m", "iy"][..]),
            "if" => Some(&["ih", "f"][..]),
            "you" | "you're" | "your" => Some(&["y", "uw", "r"][..]),
            "really" => Some(&["r", "iy", "l", "iy"][..]),
            "there" => Some(&["dh", "eh", "r"][..]),
            "don't" => Some(&["d", "ow", "n", "t"][..]),
            "make" => Some(&["m", "ey", "k"][..]),
            "fall" => Some(&["f", "ao", "l"][..]),
            "in" => Some(&["ih", "n"][..]),
            "love" => Some(&["l", "ah", "v"][..]),
            "again" => Some(&["ax", "g", "eh", "n"][..]),
            "he" => Some(&["hh", "iy"][..]),
            "won't" => Some(&["w", "ow", "n", "t"][..]),
            "be" => Some(&["b", "iy"][..]),
            "here" => Some(&["hh", "iy", "r"][..]),
            "next" => Some(&["n", "eh", "k", "s", "t"][..]),
            "year" => Some(&["y", "iy", "r"][..]),
            "all" => Some(&["ao", "l"][..]),
            "i" => Some(&["ay"][..]),
            "want" => Some(&["w", "aa", "n", "t"][..]),
            "for" => Some(&["f", "ao", "r"][..]),
            "christmas" => Some(&["k", "r", "ih", "s", "m", "ax", "s"][..]),
            "is" => Some(&["ih", "z"][..]),
            "the" => Some(&["dh", "ax"][..]),
            "my" => Some(&["m", "ay"][..]),
            "and" => Some(&["ae", "n", "d"][..]),
            "to" => Some(&["t", "uw"][..]),
            "a" => Some(&["ax"][..]),
            "+" | "-" => Some(&["aa"][..]),
            _ => None,
        };
        if let Some(d) = dict {
            return d.iter().map(|s| s.to_string()).collect();
        }
        // Simple English letter-to-ARPABET fallback
        let mut out = Vec::new();
        for ch in low.chars() {
            let p = match ch {
                'a' => "aa", 'e' => "eh", 'i' => "iy", 'o' => "ow", 'u' => "uw",
                'b' => "b", 'c' | 'k' => "k", 'd' => "d", 'f' => "f", 'g' => "g",
                'h' => "hh", 'j' => "jh", 'l' => "l", 'm' => "m", 'n' => "n",
                'p' => "p", 'r' => "r", 's' => "s", 't' => "t", 'v' => "v",
                'w' => "w", 'y' => "y", 'z' => "z",
                _ => continue,
            };
            if out.last().map(|x: &String| x.as_str()) != Some(p) {
                out.push(p.to_string());
            }
        }
        if out.is_empty() {
            out.push("aa".into());
        }
        return out;
    }

    // Japanese / generic romaji & kana fallback
    let mut out = Vec::new();
    for ch in lyr.chars() {
        let m: Option<&[&str]> = match ch {
            'あ' => Some(&["a"]), 'い' => Some(&["i"]), 'う' => Some(&["u"]), 'え' => Some(&["e"]), 'お' => Some(&["o"]),
            'か' => Some(&["k", "a"]), 'き' => Some(&["k", "i"]), 'く' => Some(&["k", "u"]), 'け' => Some(&["k", "e"]), 'こ' => Some(&["k", "o"]),
            'さ' => Some(&["s", "a"]), 'し' => Some(&["sh", "i"]), 'す' => Some(&["s", "u"]), 'せ' => Some(&["s", "e"]), 'そ' => Some(&["s", "o"]),
            'た' => Some(&["t", "a"]), 'ち' => Some(&["ch", "i"]), 'つ' => Some(&["ts", "u"]), 'て' => Some(&["t", "e"]), 'と' => Some(&["t", "o"]),
            'な' => Some(&["n", "a"]), 'に' => Some(&["n", "i"]), 'ぬ' => Some(&["n", "u"]), 'ね' => Some(&["n", "e"]), 'の' => Some(&["n", "o"]),
            'は' => Some(&["h", "a"]), 'ひ' => Some(&["h", "i"]), 'ふ' => Some(&["f", "u"]), 'へ' => Some(&["h", "e"]), 'ほ' => Some(&["h", "o"]),
            'ま' => Some(&["m", "a"]), 'み' => Some(&["m", "i"]), 'む' => Some(&["m", "u"]), 'め' => Some(&["m", "e"]), 'も' => Some(&["m", "o"]),
            'や' => Some(&["y", "a"]), 'ゆ' => Some(&["y", "u"]), 'よ' => Some(&["y", "o"]),
            'ら' => Some(&["r", "a"]), 'り' => Some(&["r", "i"]), 'る' => Some(&["r", "u"]), 'れ' => Some(&["r", "e"]), 'ろ' => Some(&["r", "o"]),
            'わ' => Some(&["w", "a"]), 'を' => Some(&["o"]), 'ん' => Some(&["N"]),
            _ => None,
        };
        if let Some(ps) = m {
            for p in ps {
                out.push((*p).to_string());
            }
        }
    }
    if out.is_empty() {
        for ch in low.chars() {
            if matches!(ch, 'a' | 'i' | 'u' | 'e' | 'o') {
                out.push(ch.to_string());
            }
        }
    }
    if out.is_empty() {
        out.push("a".into());
    }
    out
}

fn is_vowel_phone(ph: &str) -> bool {
    matches!(
        ph,
        "a" | "i" | "u" | "e" | "o" | "N"
            | "aa" | "ae" | "ah" | "ao" | "aw" | "ax" | "ay"
            | "eh" | "er" | "ey" | "ih" | "iy" | "ow" | "oy" | "uh" | "uw"
    )
}

/// Real native Rust .NOFS singing synthesizer (100-harmonic + bap5 OLA IFFT along .svp pitchDelta & parameters)
fn render_real_nofs_track(
    voice: &StudioNofsVoice,
    notes: &[SvpNote],
    params: &SvpParameters,
    loudness_db: f32,
    tension: f32,
    breathiness: f32,
    gender: f32,
) -> Result<RenderedPreview, String> {
    if notes.is_empty() {
        return Err("Selected track has no notes to render.".into());
    }
    let sr = SAMPLE_RATE as u32;
    let hop_sec = HOP_SAMPLES as f64 / sr as f64;
    let start_sec = (notes[0].start_sec - 0.10).max(0.0);
    let end_sec = notes.iter().fold(start_sec + 1.0, |m, n| m.max(n.end_sec)) + 0.30;
    let n_frames = (((end_sec - start_sec) / hop_sec).ceil() as usize).max(1);
    let total_samples = n_frames * HOP_SAMPLES;
    let mut pcm = vec![0.0_f32; total_samples];

    let tables = CoderTables::new(F_NYQ as f64);

    // Precompute active note & phoneme frame per hop
    #[derive(Clone, Copy)]
    struct HopTarget<'a> {
        frame: &'a StudioNofsFrame,
        f0_hz: f32,
        env_gain: f32,
    }

    let mut hop_targets: Vec<Option<HopTarget<'_>>> = vec![None; n_frames];

    for note in notes {
        let phs = note_to_phonemes(note, &voice.language);
        let f_start = (((note.start_sec - start_sec).max(0.0)) / hop_sec).floor() as usize;
        let f_end = (((note.end_sec - start_sec).max(0.0)) / hop_sec).ceil() as usize;
        let f_end = f_end.min(n_frames);
        if f_end <= f_start {
            continue;
        }
        let dur_frames = f_end - f_start;

        // Pick closest pitch-layer group in .nofs
        let best_grp = voice
            .groups
            .iter()
            .min_by(|a, b| {
                (a.median_midi - note.pitch as f32)
                    .abs()
                    .partial_cmp(&(b.median_midi - note.pitch as f32).abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(&voice.groups[0]);

        // Allocate frame spans across consonants (~70ms each) and vowels (stretch to fill note)
        let n_cons = phs.iter().filter(|p| !is_vowel_phone(p)).count();
        let n_vow = phs.len().saturating_sub(n_cons).max(1);
        let cons_frames = ((0.065 / hop_sec) as usize).min((dur_frames / (phs.len().max(1) + 1)).max(2));
        let total_cons = cons_frames * n_cons;
        let vow_total = dur_frames.saturating_sub(total_cons).max(1);
        let vow_each = (vow_total / n_vow).max(1);

        let mut cursor = f_start;
        for (pi, ph) in phs.iter().enumerate() {
            let span = if pi + 1 == phs.len() {
                f_end.saturating_sub(cursor)
            } else if is_vowel_phone(ph) {
                vow_each.min(f_end.saturating_sub(cursor))
            } else {
                cons_frames.min(f_end.saturating_sub(cursor))
            };
            if span == 0 {
                continue;
            }
            let frames_pool = best_grp
                .phones
                .get(ph.as_str())
                .or_else(|| {
                    voice.groups.iter().find_map(|g| g.phones.get(ph.as_str()))
                })
                .or_else(|| best_grp.phones.get("aa"))
                .or_else(|| best_grp.phones.get("a"))
                .or_else(|| best_grp.phones.values().next());

            if let Some(pool) = frames_pool {
                if !pool.is_empty() {
                    for k in 0..span {
                        let fi = cursor + k;
                        if fi >= n_frames {
                            break;
                        }
                        let t = start_sec + fi as f64 * hop_sec;
                        let p_cents = SvpParameters::sample_curve(&params.pitch_delta, t, 0.0);
                        let v_env = SvpParameters::sample_curve(&params.vibrato_env, t, 1.0);
                        let rel_t = t - note.start_sec;
                        let vbr_cents = if note.vbr_depth > 0.01 && rel_t > note.vbr_start {
                            let ramp = ((rel_t - note.vbr_start) / 0.15).clamp(0.0, 1.0);
                            note.vbr_depth * 100.0 * v_env * ramp * (std::f64::consts::TAU * note.vbr_freq * rel_t).sin()
                        } else {
                            0.0
                        };
                        let midi_f = note.pitch as f64 + (p_cents + vbr_cents) / 100.0;
                        let f0_hz = midi_to_hz(midi_f).clamp(65.0, 1400.0) as f32;

                        // Smooth note attack/release envelope
                        let note_rel = fi - f_start;
                        let note_rem = f_end - 1 - fi;
                        let fade = 3usize;
                        let env = if note_rel < fade {
                            (note_rel + 1) as f32 / (fade + 1) as f32
                        } else if note_rem < fade {
                            (note_rem + 1) as f32 / (fade + 1) as f32
                        } else {
                            1.0
                        };

                        // Loop gently inside vowel steady-state pool
                        let pidx = if pool.len() <= 1 {
                            0
                        } else if is_vowel_phone(ph) {
                            let period = (pool.len() - 1) * 2;
                            let m = k % period;
                            if m < pool.len() { m } else { period - m }
                        } else {
                            (k * (pool.len() - 1) / span.max(1)).min(pool.len() - 1)
                        };

                        hop_targets[fi] = Some(HopTarget {
                            frame: &pool[pidx],
                            f0_hz,
                            env_gain: env,
                        });
                    }
                }
            }
            cursor += span;
        }
    }

    // 100-harmonic additive + 512-pt bap5 OLA IFFT vocoder
    const MAX_H: usize = 100;
    const NOISE_FFT: usize = 512;
    let mut phase = [0.0_f32; MAX_H];
    let mut prev_amps = [0.0_f32; MAX_H];
    let mut rng: u32 = 0x1234_5678;

    let mut planner = FftPlanner::<f32>::new();
    let ifft = planner.plan_fft_inverse(NOISE_FFT);
    let ola_win: Vec<f32> = (0..NOISE_FFT)
        .map(|i| 0.5 - 0.5 * (TAU * i as f32 / NOISE_FFT as f32).cos())
        .collect();
    let mut nbuf = vec![Complex::new(0.0_f32, 0.0_f32); NOISE_FFT];

    let global_gain = 10.0_f32.powf(loudness_db / 20.0);

    for fi in 0..n_frames {
        let Some(ref ht) = hop_targets[fi] else {
            prev_amps = [0.0; MAX_H];
            continue;
        };
        let t = start_sec + fi as f64 * hop_sec;
        let p_loud = SvpParameters::sample_curve(&params.loudness, t, 0.0) as f32;
        let p_tens = (SvpParameters::sample_curve(&params.tension, t, 0.0) as f32 + tension).clamp(-1.0, 1.0);
        let p_breath = (SvpParameters::sample_curve(&params.breathiness, t, 0.0) as f32 + breathiness).clamp(0.0, 1.0);
        let p_gender = (SvpParameters::sample_curve(&params.gender, t, 0.0) as f32 + gender).clamp(-1.0, 1.0);
        let p_voicing = SvpParameters::sample_curve(&params.voicing, t, 1.0).clamp(0.0, 1.0) as f32;

        let gain_frame = global_gain * 10.0_f32.powf(p_loud / 20.0) * ht.env_gain;
        let gender_warp = 2.0_f32.powf(-p_gender * 0.25);

        // Reconstruct 1025-bin magnitude spectrum from spec64
        let mut mag1025 = [0.0_f32; 1025];
        for bin in 0..1025 {
            let mut lv = 0.0_f32;
            for k in 0..64 {
                let w = tables.recon_spec64[k * 1025 + bin];
                if w != 0.0 {
                    lv += ht.frame.spec64[k] * w;
                }
            }
            // Tension applies gentle high-frequency spectral tilt
            let tilt = p_tens * 0.85 * (bin as f32 / 1024.0);
            mag1025[bin] = (lv + tilt).clamp(-14.0, 4.0).exp();
        }

        let s0 = fi * HOP_SAMPLES;
        let s1 = (s0 + HOP_SAMPLES).min(total_samples);
        let f0 = ht.f0_hz;
        let voiced = ht.frame.voiced && p_voicing > 0.05;
        let nh = if voiced {
            ((16000.0 / f0) as usize).clamp(1, MAX_H)
        } else {
            0
        };

        let mut cur_amps = [0.0_f32; MAX_H];
        if voiced {
            let scale = (f0 * 4.0 / sr as f32).sqrt() * gain_frame * p_voicing;
            for h in 0..nh {
                let hz = ((h + 1) as f32 * f0 * gender_warp).min(F_NYQ);
                let bin = ((hz / F_NYQ) * 1024.0).round().clamp(0.0, 1024.0) as usize;
                let band = ((bin * 5) / 1025).min(4);
                let bap = (ht.frame.bap5[band] + p_breath * 0.45).clamp(0.0, 0.98);
                let h_weight = (1.0 - bap).max(0.0).sqrt();
                cur_amps[h] = mag1025[bin] * scale * h_weight;
            }
        }

        let hop_len = (s1 - s0).max(1) as f32;
        for (idx, s) in (s0..s1).enumerate() {
            let alpha = idx as f32 / hop_len;
            let mut v = 0.0_f32;
            for h in 0..nh {
                let amp = prev_amps[h] + (cur_amps[h] - prev_amps[h]) * alpha;
                phase[h] += TAU * ((h + 1) as f32 * f0) / sr as f32;
                if phase[h] > TAU {
                    phase[h] -= TAU;
                }
                v += amp * phase[h].sin();
            }
            pcm[s] += v;
        }
        prev_amps = cur_amps;

        // Spectrally-shaped aperiodic / consonant noise via 512-pt OLA IFFT
        let n_half = NOISE_FFT / 2;
        nbuf[0] = Complex::new(0.0, 0.0);
        nbuf[n_half] = Complex::new(0.0, 0.0);
        let noise_scale = (0.35 / (NOISE_FFT as f32).sqrt()) * gain_frame;
        for b in 1..n_half {
            let bin1025 = (b * 1024 / n_half).min(1024);
            let band = ((bin1025 * 5) / 1025).min(4);
            let bap = (ht.frame.bap5[band] + p_breath * 0.55).clamp(0.0, 1.0);
            let a_weight = if voiced { bap.sqrt() } else { 1.0 };
            let mag = mag1025[bin1025] * a_weight * noise_scale;
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            let ang = ((rng >> 16) as f32 / 65536.0) * TAU;
            let c = Complex::new(mag * ang.cos(), mag * ang.sin());
            nbuf[b] = c;
            nbuf[NOISE_FFT - b] = c.conj();
        }
        ifft.process(&mut nbuf);
        let center = s0 + HOP_SAMPLES / 2;
        for i in 0..NOISE_FFT {
            let pos = center as isize + i as isize - n_half as isize;
            if pos >= 0 && (pos as usize) < total_samples {
                pcm[pos as usize] += nbuf[i].re * ola_win[i];
            }
        }
    }

    // Studio peak normalization (-3.0 dBFS ceiling) so preview is always clear & loud
    let peak = pcm.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
    if peak > 1e-4 {
        let norm = (0.72 / peak).min(6.0);
        for v in &mut pcm {
            *v = (*v * norm).clamp(-0.98, 0.98);
        }
    }

    let out_wav = std::env::temp_dir().join("silica_studio_preview.wav");
    let _ = write_wav_f32_pcm16(&out_wav, &pcm, sr);
    let (rms_db, peak_db, clips) = compute_render_metrics(&pcm);
    let dur = pcm.len() as f64 / sr as f64;

    Ok(RenderedPreview {
        samples: pcm,
        sample_rate: sr,
        start_sec,
        duration_sec: dur,
        rms_dbfs: rms_db,
        peak_dbfs: peak_db,
        clipped: clips,
        backend: format!("Native .NOFS Vocoder ({})", voice.name),
        wav_path: out_wav,
    })
}

fn render_hybrid_track(
    notes: Vec<SvpNote>,
    params: SvpParameters,
    voice_nofs: Option<PathBuf>,
    loaded_voice: Option<Arc<StudioNofsVoice>>,
    addon_dir: Option<PathBuf>,
    loudness_db: f32,
    tension: f32,
    breathiness: f32,
    gender: f32,
) -> Result<RenderedPreview, String> {
    if notes.is_empty() {
        return Err("Selected track has no notes to render.".into());
    }
    let sr = SAMPLE_RATE as u32;
    let out_wav = std::env::temp_dir().join("silica_studio_preview.wav");

    // 1) If user configured an external RynthV / R2 CLI engine in config.json, use it first
    if let (Some(engine), Some(nofs_path)) = (read_configured_r2_engine(addon_dir.as_deref()), voice_nofs.as_ref()) {
        if nofs_path.is_file() {
            let score_path = std::env::temp_dir().join("silica_studio_score.json");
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
                if let Ok(st) = Command::new(&engine)
                    .arg("render-score")
                    .arg("--voice")
                    .arg(nofs_path)
                    .arg("--input")
                    .arg(&score_path)
                    .arg("--wav")
                    .arg(&out_wav)
                    .status()
                {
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
                                backend: format!("RynthV Engine ({})", engine.file_name().unwrap_or_default().to_string_lossy()),
                                wav_path: out_wav,
                            });
                        }
                    }
                }
            }
        }
    }

    // 2) Real Native Rust .NOFS Vocoder (actual voicebank singing, zero external deps!)
    if let Some(v) = loaded_voice {
        return render_real_nofs_track(&v, &notes, &params, loudness_db, tension, breathiness, gender);
    }
    if let Some(nofs_path) = voice_nofs.as_ref() {
        if nofs_path.is_file() {
            let v = load_nofs_studio_voice(nofs_path)?;
            return render_real_nofs_track(&v, &notes, &params, loudness_db, tension, breathiness, gender);
        }
    }

    Err("Select a .nofs voicebank first to render real vocals.".into())
}

impl SvpPreviewState {
    pub fn load_voice_async(&mut self, nofs_path: PathBuf) {
        self.voice_nofs = Some(nofs_path.clone());
        self.loaded_voice = None;
        self.is_loading_voice = true;
        self.status_msg = format!(
            "Loading {}...",
            nofs_path.file_name().unwrap_or_default().to_string_lossy()
        );
        let (tx, rx) = mpsc::channel();
        self.voice_load_rx = Some(rx);
        std::thread::spawn(move || {
            let _ = tx.send(load_nofs_studio_voice(&nofs_path));
        });
    }

    pub fn fit_to_active_track(&mut self) {
        if let Some(doc) = &self.doc {
            if let Some(tr) = doc.tracks.get(self.active_track) {
                if !tr.notes.is_empty() {
                    let t0 = tr.notes[0].start_sec;
                    let max_p = tr.notes.iter().map(|n| n.pitch).max().unwrap_or(72);
                    self.scroll_sec = (t0 - 0.5).max(0.0);
                    self.playhead_sec = t0;
                    self.top_midi = (max_p + 5).clamp(60, 96);
                }
            }
        }
    }

    pub fn poll_background(&mut self) {
        let mut vres = None;
        if let Some(rx) = &self.voice_load_rx {
            if let Ok(r) = rx.try_recv() {
                vres = Some(r);
            }
        }
        if let Some(r) = vres {
            self.is_loading_voice = false;
            self.voice_load_rx = None;
            match r {
                Ok(v) => {
                    let gnames: Vec<&str> = v.groups.iter().map(|g| g.name.as_str()).collect();
                    self.status_msg = format!(
                        "Loaded '{}' ({}, groups: [{}])",
                        v.name,
                        v.language,
                        gnames.join(", ")
                    );
                    self.loaded_voice = Some(Arc::new(v));
                }
                Err(e) => self.status_msg = format!("Voice load error: {}", e),
            }
        }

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
                        "Rendered [{}] | {:.1}s | RMS {:.1} dBFS | Peak {:.1} dBFS | Clips {}",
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

    pub fn trigger_render(&mut self) {
        let Some(doc) = &self.doc else {
            self.status_msg = "Open an .svp project first.".into();
            return;
        };
        let Some(tr) = doc.tracks.get(self.active_track) else {
            return;
        };
        let notes = tr.notes.clone();
        let params = tr.params.clone();
        let voice_nofs = self.voice_nofs.clone();
        let loaded_voice = self.loaded_voice.clone();
        let addon_dir = self.addon_dir.clone();
        let loud = self.loudness_db;
        let tens = self.tension;
        let breath = self.breathiness;
        let gend = self.gender;
        let (tx, rx) = mpsc::channel();
        self.render_rx = Some(rx);
        self.is_rendering = true;
        self.status_msg = format!("Rendering '{}' ({} notes)...", tr.name, notes.len());
        std::thread::spawn(move || {
            let res = render_hybrid_track(notes, params, voice_nofs, loaded_voice, addon_dir, loud, tens, breath, gend);
            let _ = tx.send(res);
        });
    }

    pub fn show_ui(
        &mut self,
        ctx: &egui::Context,
        _project: Option<&VoiceProject>,
        last_built_nofs: Option<&Path>,
        audio_player: &mut AudioPlayer,
    ) {
        self.poll_background();
        if self.voice_nofs.is_none() && !self.is_loading_voice {
            if let Some(p) = last_built_nofs {
                if p.is_file() {
                    self.load_voice_async(p.to_path_buf());
                }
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

                let db_label = self
                    .loaded_voice
                    .as_ref()
                    .map(|v| v.name.clone())
                    .or_else(|| {
                        self.voice_nofs
                            .as_ref()
                            .and_then(|p| p.file_name())
                            .map(|s| s.to_string_lossy().to_string())
                    })
                    .unwrap_or_else(|| "(No voicebank loaded)".to_string());

                ui.group(|ui| {
                    ui.set_min_width(ui.available_width());
                    ui.label(RichText::new(db_label).strong());
                    if let Some(v) = &self.loaded_voice {
                        let grps: Vec<&str> = v.groups.iter().map(|g| g.name.as_str()).collect();
                        ui.label(RichText::new(format!("{} | Groups: {}", v.language, grps.join(", "))).small().weak());
                    } else if self.is_loading_voice {
                        ui.label(RichText::new("Decoding .nofs...").small().color(Color32::from_rgb(245, 200, 90)));
                    }
                    if ui.button("Select Voicebank (.nofs)...").clicked() {
                        if let Some(f) = rfd::FileDialog::new()
                            .add_filter("Voicebank (.nofs)", &["nofs"])
                            .pick_file()
                        {
                            self.load_voice_async(f);
                        }
                    }
                });

                ui.add_space(8.0);
                ui.label(RichText::new("Parameters").strong().size(13.5));
                ui.separator();
                ui.add(egui::Slider::new(&mut self.loudness_db, -12.0..=12.0).text("Loudness"));
                ui.add(egui::Slider::new(&mut self.tension, -1.0..=1.0).text("Tension"));
                ui.add(egui::Slider::new(&mut self.breathiness, 0.0..=1.0).text("Breathiness"));
                ui.add(egui::Slider::new(&mut self.gender, -1.0..=1.0).text("Gender"));

                ui.add_space(10.0);
                ui.label(RichText::new("Display").strong().size(13.5));
                ui.separator();
                ui.checkbox(&mut self.show_arrangement, "Arrangement");
                ui.checkbox(&mut self.show_waveform, "Waveform");
                ui.checkbox(&mut self.show_pitch, "Pitch Curve");
                ui.checkbox(&mut self.show_param_lane, "Parameters Panel");

                ui.add_space(10.0);
                ui.label(RichText::new("Audio QA").strong().size(13.5));
                ui.separator();
                if let Some(r) = &self.rendered {
                    ui.label(RichText::new(format!("Engine: {}", r.backend)).small());
                    ui.label(RichText::new(format!("RMS: {:.1} dBFS | Peak: {:.1} dBFS", r.rms_dbfs, r.peak_dbfs)).small());
                    ui.label(RichText::new(format!("Duration: {:.1}s | Clips: {}", r.duration_sec, r.clipped)).small());
                    if ui.button("Export WAV...").clicked() {
                        if let Some(dst) = rfd::FileDialog::new()
                            .set_file_name("preview.wav")
                            .add_filter("WAV Audio", &["wav"])
                            .save_file()
                        {
                            let _ = std::fs::copy(&r.wav_path, &dst);
                            self.status_msg = format!("Exported {}", dst.display());
                        }
                    }
                } else {
                    ui.label(RichText::new("Click Render Track to hear the voicebank.").small().weak());
                }
            });

        // Main Center Area: Transport Strip + Arrangement + Piano Roll + Parameter Lane
        egui::CentralPanel::default().show(ctx, |ui| {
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

                let can_render = self.doc.is_some() && self.voice_nofs.is_some() && !self.is_rendering && !self.is_loading_voice;
                let render_btn = egui::Button::new(
                    RichText::new(if self.is_rendering { "Rendering..." } else { "Render Track" })
                        .strong()
                        .color(Color32::WHITE),
                )
                .fill(Color32::from_rgb(66, 148, 76));
                if ui.add_enabled(can_render, render_btn).clicked() {
                    self.trigger_render();
                }

                let play_lbl = if audio_player.is_playing() { "Stop" } else { "Play" };
                if ui.add_enabled(self.rendered.is_some(), egui::Button::new(play_lbl)).clicked() {
                    if audio_player.is_playing() {
                        audio_player.stop();
                    } else if let Some(r) = &self.rendered {
                        let off = (self.playhead_sec - r.start_sec).clamp(0.0, (r.duration_sec - 0.1).max(0.0));
                        audio_player.play_slice(&r.samples, r.sample_rate, off, r.duration_sec);
                    }
                }

                if ui.add_enabled(self.doc.is_some(), egui::Button::new("Fit Notes")).clicked() {
                    self.fit_to_active_track();
                }

                ui.separator();
                if let Some(doc) = &self.doc {
                    ui.label(RichText::new(format!("{} | {:.1} BPM", doc.title, doc.bpm)).strong());
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(RichText::new(&self.status_msg).small().color(Color32::from_rgb(142, 214, 148)));
                });
            });

            ui.separator();

            // Arrangement strip
            if self.show_arrangement {
                if let Some(doc) = &mut self.doc {
                    egui::Frame::none()
                        .fill(Color32::from_rgb(24, 26, 30))
                        .inner_margin(egui::Margin::same(4.0))
                        .show(ui, |ui| {
                            egui::ScrollArea::vertical()
                                .id_salt("svp_arr_scroll")
                                .max_height(84.0)
                                .show(ui, |ui| {
                                    for (idx, tr) in doc.tracks.iter_mut().enumerate() {
                                        let selected = idx == self.active_track;
                                        let bg = if selected { Color32::from_rgb(42, 47, 56) } else { Color32::from_rgb(30, 33, 39) };
                                        egui::Frame::none().fill(bg).inner_margin(egui::Margin::symmetric(6.0, 2.0)).show(ui, |ui| {
                                            ui.horizontal(|ui| {
                                                let (bar_rect, _) = ui.allocate_exact_size(Vec2::new(6.0, 18.0), Sense::hover());
                                                ui.painter().rect_filled(bar_rect, 1.0, tr.color);
                                                if ui.selectable_label(selected, RichText::new(&tr.name).strong()).clicked() {
                                                    self.active_track = idx;
                                                }
                                                ui.label(RichText::new(format!("({} notes | {} pitch pts)", tr.notes.len(), tr.params.pitch_delta.len())).small().weak());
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

            let param_h = if self.show_param_lane { 115.0_f32 } else { 0.0_f32 };
            let avail = ui.available_size();
            let roll_h = (avail.y - param_h - if self.show_param_lane { 26.0 } else { 0.0 }).max(180.0);
            let (rect, resp) = ui.allocate_exact_size(Vec2::new(avail.x.max(300.0), roll_h), Sense::click_and_drag());
            let painter = ui.painter_at(rect);
            painter.rect_filled(rect, 0.0, Color32::from_rgb(26, 28, 32));

            let key_w = 54.0_f32;
            let ruler_h = 22.0_f32;
            let grid_rect = Rect::from_min_max(Pos2::new(rect.left() + key_w, rect.top() + ruler_h), rect.max);

            // Click on ruler to move playhead
            if resp.clicked() {
                if let Some(pos) = resp.interact_pointer_pos() {
                    if pos.x >= grid_rect.left() {
                        self.playhead_sec = (self.scroll_sec + ((pos.x - grid_rect.left()) as f64 / self.zoom_px_per_sec as f64)).max(0.0);
                    }
                }
            }

            if resp.hovered() {
                let (scroll_y, scroll_x, ctrl) = ui.input(|i| (i.smooth_scroll_delta.y, i.smooth_scroll_delta.x, i.modifiers.ctrl));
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

            // Ruler
            painter.rect_filled(Rect::from_min_max(rect.min, Pos2::new(rect.right(), rect.top() + ruler_h)), 0.0, Color32::from_rgb(33, 36, 42));

            let bpm = self.doc.as_ref().map(|d| d.bpm).unwrap_or(120.0);
            let beats_per_bar = self.doc.as_ref().map(|d| d.beats_per_bar).unwrap_or(4);
            let beat_sec = 60.0 / bpm.max(1.0);
            let bar_sec = beat_sec * beats_per_bar as f64;

            // Piano lanes + keys
            let visible_rows = ((grid_rect.height() / self.row_height).ceil() as i32).max(1);
            for r in 0..visible_rows {
                let midi = self.top_midi - r;
                if midi < 0 { break; }
                let y0 = grid_rect.top() + r as f32 * self.row_height;
                let y1 = y0 + self.row_height;
                let is_black = matches!(((midi % 12) + 12) % 12, 1 | 3 | 6 | 8 | 10);
                painter.rect_filled(
                    Rect::from_min_max(Pos2::new(grid_rect.left(), y0), Pos2::new(grid_rect.right(), y1)),
                    0.0,
                    if is_black { Color32::from_rgb(24, 26, 30) } else { Color32::from_rgb(32, 35, 40) },
                );
                painter.line_segment([Pos2::new(grid_rect.left(), y1), Pos2::new(grid_rect.right(), y1)], Stroke::new(1.0, Color32::from_rgb(42, 46, 54)));
                painter.rect_filled(
                    Rect::from_min_max(Pos2::new(rect.left(), y0), Pos2::new(rect.left() + key_w, y1)),
                    0.0,
                    if is_black { Color32::from_rgb(34, 36, 42) } else { Color32::from_rgb(212, 215, 222) },
                );
                painter.line_segment([Pos2::new(rect.left(), y1), Pos2::new(rect.left() + key_w, y1)], Stroke::new(1.0, Color32::from_rgb(70, 74, 82)));
                if ((midi % 12) + 12) % 12 == 0 {
                    painter.text(Pos2::new(rect.left() + key_w - 6.0, (y0 + y1) * 0.5), egui::Align2::RIGHT_CENTER, midi_name(midi), FontId::proportional(10.5), Color32::from_rgb(30, 32, 38));
                }
            }

            // Beat / bar lines
            let first_beat = (self.scroll_sec / beat_sec).floor() as i32;
            let vis_sec = grid_rect.width() as f64 / self.zoom_px_per_sec as f64;
            let last_beat = ((self.scroll_sec + vis_sec) / beat_sec).ceil() as i32;
            for b in first_beat.max(0)..=last_beat {
                let t = b as f64 * beat_sec;
                let x = grid_rect.left() + ((t - self.scroll_sec) * self.zoom_px_per_sec as f64) as f32;
                if x < grid_rect.left() || x > grid_rect.right() { continue; }
                let is_bar = b % beats_per_bar == 0;
                painter.line_segment(
                    [Pos2::new(x, grid_rect.top()), Pos2::new(x, grid_rect.bottom())],
                    Stroke::new(if is_bar { 1.2 } else { 0.8 }, if is_bar { Color32::from_rgb(68, 74, 86) } else { Color32::from_rgb(40, 44, 52) }),
                );
                if is_bar {
                    let bar_num = (t / bar_sec).round() as i32 + 1;
                    painter.text(Pos2::new(x + 4.0, rect.top() + ruler_h * 0.5), egui::Align2::LEFT_CENTER, format!("{}", bar_num), FontId::proportional(11.0), Color32::from_rgb(180, 188, 200));
                }
            }

            // Rendered waveform overlay
            if self.show_waveform {
                if let Some(r) = &self.rendered {
                    let mid_y = grid_rect.top() + grid_rect.height() * 0.52;
                    let amp_h = grid_rect.height() * 0.14;
                    let n_cols = grid_rect.width().max(1.0) as usize;
                    for col in 0..n_cols {
                        let t = self.scroll_sec + (col as f64 / self.zoom_px_per_sec as f64);
                        if t < r.start_sec || t >= r.start_sec + r.duration_sec { continue; }
                        let s_idx = ((t - r.start_sec) * r.sample_rate as f64) as usize;
                        let step = (r.sample_rate as f64 / self.zoom_px_per_sec as f64).max(1.0) as usize;
                        let s_end = (s_idx + step).min(r.samples.len());
                        if s_idx < s_end {
                            let mut pk = 0.0_f32;
                            for &v in &r.samples[s_idx..s_end] { pk = pk.max(v.abs()); }
                            if pk > 0.005 {
                                let x = grid_rect.left() + col as f32;
                                let dh = pk.min(1.0) * amp_h;
                                painter.line_segment([Pos2::new(x, mid_y - dh), Pos2::new(x, mid_y + dh)], Stroke::new(1.0, Color32::from_rgba_unmultiplied(195, 205, 215, 78)));
                            }
                        }
                    }
                }
            }

            // Notes + REAL pitchDelta curve!
            if let Some(doc) = &self.doc {
                if let Some(tr) = doc.tracks.get(self.active_track) {
                    for n in &tr.notes {
                        let x0 = grid_rect.left() + ((n.start_sec - self.scroll_sec) * self.zoom_px_per_sec as f64) as f32;
                        let x1 = grid_rect.left() + ((n.end_sec - self.scroll_sec) * self.zoom_px_per_sec as f64) as f32;
                        if x1 < grid_rect.left() || x0 > grid_rect.right() { continue; }
                        let y0 = grid_rect.top() + (self.top_midi - n.pitch) as f32 * self.row_height + 1.0;
                        let y1 = y0 + self.row_height - 2.0;
                        let nrect = Rect::from_min_max(Pos2::new(x0.max(grid_rect.left()), y0), Pos2::new(x1.min(grid_rect.right()).max(x0 + 4.0), y1));
                        painter.rect_filled(nrect, 2.5, Color32::from_rgb(138, 198, 64));
                        painter.rect_stroke(nrect, 2.5, Stroke::new(1.0, Color32::from_rgb(186, 232, 118)));

                        painter.text(Pos2::new(nrect.left() + 4.0, nrect.center().y), egui::Align2::LEFT_CENTER, &n.lyric, FontId::proportional(11.0), Color32::from_rgb(20, 26, 16));
                        if !n.phonemes.is_empty() {
                            painter.text(Pos2::new(nrect.left() + 2.0, y0 - 2.0), egui::Align2::LEFT_BOTTOM, &n.phonemes, FontId::proportional(9.5), Color32::from_rgb(190, 200, 212));
                        }

                        // Real pitchDelta + vibrato curve across each note
                        if self.show_pitch {
                            let steps = ((x1 - x0).max(4.0) / 3.0).ceil() as usize;
                            let mut pts = Vec::with_capacity(steps + 1);
                            for s in 0..=steps {
                                let frac = s as f64 / steps.max(1) as f64;
                                let t = n.start_sec + frac * (n.end_sec - n.start_sec);
                                let px = grid_rect.left() + ((t - self.scroll_sec) * self.zoom_px_per_sec as f64) as f32;
                                if px < grid_rect.left() || px > grid_rect.right() { continue; }
                                let cents = SvpParameters::sample_curve(&tr.params.pitch_delta, t, 0.0);
                                let rel_t = t - n.start_sec;
                                let vbr = if n.vbr_depth > 0.01 && rel_t > n.vbr_start {
                                    n.vbr_depth * 100.0 * (std::f64::consts::TAU * n.vbr_freq * rel_t).sin()
                                } else {
                                    0.0
                                };
                                let midi_eff = n.pitch as f64 + (cents + vbr) / 100.0;
                                let py = grid_rect.top() + (self.top_midi as f64 - midi_eff + 0.5) as f32 * self.row_height;
                                pts.push(Pos2::new(px, py.clamp(grid_rect.top(), grid_rect.bottom())));
                            }
                            if pts.len() >= 2 {
                                painter.add(egui::Shape::line(pts, Stroke::new(1.5, Color32::from_rgba_unmultiplied(238, 242, 248, 210))));
                            }
                        }
                    }
                }
            } else {
                painter.text(grid_rect.center(), egui::Align2::CENTER_CENTER, "Click 'Open .SVP...' and 'Select Voicebank (.nofs)...' to preview your voicebank", FontId::proportional(14.0), Color32::from_rgb(150, 158, 170));
            }

            // Playhead vertical line
            let ph_x = grid_rect.left() + ((self.playhead_sec - self.scroll_sec) * self.zoom_px_per_sec as f64) as f32;
            if ph_x >= grid_rect.left() && ph_x <= grid_rect.right() {
                painter.line_segment([Pos2::new(ph_x, rect.top()), Pos2::new(ph_x, rect.bottom())], Stroke::new(1.5, Color32::WHITE));
            }

            // Bottom Parameters Lane (SynthV-style!)
            if self.show_param_lane {
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut self.active_param_lane, ParamLane::PitchDelta, "Pitch Deviation");
                    ui.selectable_value(&mut self.active_param_lane, ParamLane::Loudness, "Loudness");
                    ui.selectable_value(&mut self.active_param_lane, ParamLane::Tension, "Tension");
                    ui.selectable_value(&mut self.active_param_lane, ParamLane::Breathiness, "Breathiness");
                    ui.selectable_value(&mut self.active_param_lane, ParamLane::Voicing, "Voicing");
                    ui.selectable_value(&mut self.active_param_lane, ParamLane::Gender, "Gender");
                });
                let (prect, _) = ui.allocate_exact_size(Vec2::new(avail.x.max(300.0), param_h), Sense::hover());
                let pp = ui.painter_at(prect);
                pp.rect_filled(prect, 0.0, Color32::from_rgb(20, 22, 26));
                let pgrid = Rect::from_min_max(Pos2::new(prect.left() + key_w, prect.top()), prect.max);
                let mid_y = pgrid.center().y;
                pp.line_segment([Pos2::new(pgrid.left(), mid_y), Pos2::new(pgrid.right(), mid_y)], Stroke::new(1.0, Color32::from_rgb(52, 58, 68)));

                if let Some(doc) = &self.doc {
                    if let Some(tr) = doc.tracks.get(self.active_track) {
                        let (curve, range_max, col) = match self.active_param_lane {
                            ParamLane::PitchDelta => (&tr.params.pitch_delta, 600.0, Color32::from_rgb(138, 198, 64)),
                            ParamLane::Loudness => (&tr.params.loudness, 12.0, Color32::from_rgb(96, 165, 250)),
                            ParamLane::Tension => (&tr.params.tension, 1.0, Color32::from_rgb(251, 146, 60)),
                            ParamLane::Breathiness => (&tr.params.breathiness, 1.0, Color32::from_rgb(52, 211, 153)),
                            ParamLane::Voicing => (&tr.params.voicing, 1.0, Color32::from_rgb(167, 139, 250)),
                            ParamLane::Gender => (&tr.params.gender, 1.0, Color32::from_rgb(244, 114, 182)),
                        };
                        let mut pts = Vec::new();
                        for &(t, v) in curve {
                            let x = pgrid.left() + ((t - self.scroll_sec) * self.zoom_px_per_sec as f64) as f32;
                            if x < pgrid.left() || x > pgrid.right() { continue; }
                            let norm = (v / range_max).clamp(-1.0, 1.0) as f32;
                            let y = mid_y - norm * (pgrid.height() * 0.44);
                            pts.push(Pos2::new(x, y));
                        }
                        if pts.len() >= 2 {
                            pp.add(egui::Shape::line(pts, Stroke::new(1.6, col)));
                        } else {
                            pp.text(pgrid.center(), egui::Align2::CENTER_CENTER, "No automation points on this lane", FontId::proportional(11.0), Color32::from_rgb(100, 108, 120));
                        }
                    }
                }
            }
        });
    }
}
