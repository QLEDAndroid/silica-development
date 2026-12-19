use crate::dsp::{resample_sinc_aa, SAMPLE_RATE};
use hound::{SampleFormat as HoundSampleFormat, WavSpec, WavWriter};
use rodio::cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use rodio::cpal::{SampleFormat, Stream};
use rodio::{buffer::SamplesBuffer, OutputStream, OutputStreamHandle, Sink, Source};
use rustfft::{num_complex::Complex, FftPlanner};
use std::collections::{HashMap, VecDeque};
use std::fs::{self, File};
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

// ============================================================================
// 1. Embedded 9-Language Default Reclist Packs
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuiltinReclist {
    Japanese,
    English,
    Mandarin,
    Cantonese,
    Spanish,
    Korean,
    French,
    German,
    Portuguese,
}

impl BuiltinReclist {
    pub const ALL: [BuiltinReclist; 9] = [
        BuiltinReclist::Japanese,
        BuiltinReclist::English,
        BuiltinReclist::Mandarin,
        BuiltinReclist::Cantonese,
        BuiltinReclist::Spanish,
        BuiltinReclist::Korean,
        BuiltinReclist::French,
        BuiltinReclist::German,
        BuiltinReclist::Portuguese,
    ];

    pub fn label(self) -> &'static str {
        match self {
            BuiltinReclist::Japanese => "Japanese",
            BuiltinReclist::English => "English",
            BuiltinReclist::Mandarin => "Mandarin",
            BuiltinReclist::Cantonese => "Cantonese",
            BuiltinReclist::Spanish => "Spanish",
            BuiltinReclist::Korean => "Korean",
            BuiltinReclist::French => "French",
            BuiltinReclist::German => "German",
            BuiltinReclist::Portuguese => "Portuguese",
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            BuiltinReclist::Japanese => "japanese",
            BuiltinReclist::English => "english",
            BuiltinReclist::Mandarin => "mandarin",
            BuiltinReclist::Cantonese => "cantonese",
            BuiltinReclist::Spanish => "spanish",
            BuiltinReclist::Korean => "korean",
            BuiltinReclist::French => "french",
            BuiltinReclist::German => "german",
            BuiltinReclist::Portuguese => "portuguese",
        }
    }

    pub fn from_language_str(lang: &str) -> Self {
        let l = lang.to_lowercase();
        if l.contains("english") {
            BuiltinReclist::English
        } else if l.contains("mandarin") {
            BuiltinReclist::Mandarin
        } else if l.contains("cantonese") {
            BuiltinReclist::Cantonese
        } else if l.contains("spanish") {
            BuiltinReclist::Spanish
        } else if l.contains("korean") {
            BuiltinReclist::Korean
        } else if l.contains("french") {
            BuiltinReclist::French
        } else if l.contains("german") {
            BuiltinReclist::German
        } else if l.contains("portuguese") {
            BuiltinReclist::Portuguese
        } else {
            BuiltinReclist::Japanese
        }
    }

    pub fn load(self) -> ReclistPack {
        let (rec_txt, com_txt, tsv_txt) = match self {
            BuiltinReclist::Japanese => (
                include_str!("../reclists/japanese/reclist.txt"),
                include_str!("../reclists/japanese/comment.txt"),
                include_str!("../reclists/japanese/phonemes.tsv"),
            ),
            BuiltinReclist::English => (
                include_str!("../reclists/english/reclist.txt"),
                include_str!("../reclists/english/comment.txt"),
                include_str!("../reclists/english/phonemes.tsv"),
            ),
            BuiltinReclist::Mandarin => (
                include_str!("../reclists/mandarin/reclist.txt"),
                include_str!("../reclists/mandarin/comment.txt"),
                include_str!("../reclists/mandarin/phonemes.tsv"),
            ),
            BuiltinReclist::Cantonese => (
                include_str!("../reclists/cantonese/reclist.txt"),
                include_str!("../reclists/cantonese/comment.txt"),
                include_str!("../reclists/cantonese/phonemes.tsv"),
            ),
            BuiltinReclist::Spanish => (
                include_str!("../reclists/spanish/reclist.txt"),
                include_str!("../reclists/spanish/comment.txt"),
                include_str!("../reclists/spanish/phonemes.tsv"),
            ),
            BuiltinReclist::Korean => (
                include_str!("../reclists/korean/reclist.txt"),
                include_str!("../reclists/korean/comment.txt"),
                include_str!("../reclists/korean/phonemes.tsv"),
            ),
            BuiltinReclist::French => (
                include_str!("../reclists/french/reclist.txt"),
                include_str!("../reclists/french/comment.txt"),
                include_str!("../reclists/french/phonemes.tsv"),
            ),
            BuiltinReclist::German => (
                include_str!("../reclists/german/reclist.txt"),
                include_str!("../reclists/german/comment.txt"),
                include_str!("../reclists/german/phonemes.tsv"),
            ),
            BuiltinReclist::Portuguese => (
                include_str!("../reclists/portuguese/reclist.txt"),
                include_str!("../reclists/portuguese/comment.txt"),
                include_str!("../reclists/portuguese/phonemes.tsv"),
            ),
        };
        let mut pack = parse_reclist_strings(self.label(), rec_txt, Some(com_txt), Some(tsv_txt));
        // Auto-detect optional guide_audio folder next to executable or working dir
        for base in candidate_reclist_roots() {
            let ga = base.join(self.slug()).join("guide_audio");
            if ga.is_dir() {
                pack.guide_audio_bpm = read_guide_meta_bpm(&ga);
                pack.guide_audio_dir = Some(ga);
                break;
            }
        }
        pack
    }
}

fn candidate_reclist_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            roots.push(dir.join("reclists"));
            if let Some(parent) = dir.parent() {
                roots.push(parent.join("reclists"));
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd.join("reclists"));
    }
    roots
}

#[derive(Clone, Debug)]
pub struct ReclistEntry {
    pub name: String,
    pub reading: String,
    pub note: String,
    pub phonemes: Vec<String>,
}

impl ReclistEntry {
    pub fn syllable_tokens(&self) -> Vec<String> {
        let toks: Vec<String> = self
            .name
            .split(|c: char| c == '_' || c == '-' || c.is_whitespace())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .collect();
        if !toks.is_empty() {
            toks
        } else if !self.phonemes.is_empty() {
            self.phonemes.clone()
        } else {
            vec![self.name.clone()]
        }
    }

    pub fn syllable_count(&self) -> usize {
        self.syllable_tokens().len().clamp(2, 16)
    }
}

#[derive(Clone, Debug)]
pub struct ReclistPack {
    pub name: String,
    pub entries: Vec<ReclistEntry>,
    pub guide_audio_dir: Option<PathBuf>,
    pub guide_audio_bpm: Option<f32>,
}

impl ReclistPack {
    pub fn find_guide_audio(&self, take_name: &str) -> Option<PathBuf> {
        let dir = self.guide_audio_dir.as_ref()?;
        for ext in ["ogg", "wav", "mp3"] {
            let p = dir.join(format!("{take_name}.{ext}"));
            if p.is_file() {
                return Some(p);
            }
        }
        None
    }
}

fn read_guide_meta_bpm(guide_dir: &Path) -> Option<f32> {
    let raw = fs::read_to_string(guide_dir.join("meta.json")).ok()?;
    let val: serde_json::Value = serde_json::from_str(&raw).ok()?;
    val.get("bpm").and_then(|v| v.as_f64()).map(|b| b as f32)
}

pub fn parse_reclist_strings(
    name: &str,
    reclist_txt: &str,
    comment_txt: Option<&str>,
    phonemes_tsv: Option<&str>,
) -> ReclistPack {
    let mut comments: HashMap<String, (String, String)> = HashMap::new();
    if let Some(ct) = comment_txt {
        for line in ct.lines() {
            let line = line.trim_end_matches('\r');
            if line.trim().is_empty() || line.trim_start().starts_with('#') {
                continue;
            }
            if let Some((k, v)) = line.split_once('\t') {
                let key = k.trim().to_string();
                let val = v.trim();
                let (reading, note) = if let Some((r, n)) = val.split_once('|') {
                    (r.trim().to_string(), n.trim().to_string())
                } else {
                    (val.to_string(), String::new())
                };
                comments.insert(key, (reading, note));
            }
        }
    }

    let mut phones_map: HashMap<String, Vec<String>> = HashMap::new();
    if let Some(tsv) = phonemes_tsv {
        for (idx, line) in tsv.lines().enumerate() {
            let line = line.trim_end_matches('\r');
            if line.trim().is_empty() {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() >= 3 {
                if idx == 0 && cols[0].eq_ignore_ascii_case("filename") {
                    continue;
                }
                let key = cols[0].trim().to_string();
                let phs: Vec<String> = cols[2]
                    .split_whitespace()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                if !phs.is_empty() {
                    phones_map.insert(key, phs);
                }
            }
        }
    }

    let mut entries = Vec::new();
    for line in reclist_txt.lines() {
        let take = line.trim_end_matches('\r').trim();
        if take.is_empty() || take.starts_with('#') {
            continue;
        }
        let (reading, note) = comments
            .get(take)
            .cloned()
            .unwrap_or_else(|| (take.replace('_', " - "), String::new()));
        let phonemes = phones_map.get(take).cloned().unwrap_or_default();
        entries.push(ReclistEntry {
            name: take.to_string(),
            reading,
            note,
            phonemes,
        });
    }

    ReclistPack {
        name: name.to_string(),
        entries,
        guide_audio_dir: None,
        guide_audio_bpm: None,
    }
}

pub fn load_custom_reclist_dir(dir: &Path) -> Result<ReclistPack, String> {
    let rec_path = if dir.join("reclist.txt").is_file() {
        dir.join("reclist.txt")
    } else {
        fs::read_dir(dir)
            .map_err(|e| format!("Failed to read folder: {e}"))?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .find(|p| {
                p.extension()
                    .and_then(|s| s.to_str())
                    .map(|s| s.eq_ignore_ascii_case("txt"))
                    .unwrap_or(false)
                    && !p
                        .file_name()
                        .and_then(|s| s.to_str())
                        .map(|s| s.to_lowercase().contains("comment"))
                        .unwrap_or(false)
            })
            .ok_or_else(|| "No reclist.txt found in selected folder.".to_string())?
    };

    let rec_bytes = fs::read(&rec_path).map_err(|e| format!("Failed to read reclist: {e}"))?;
    let rec_str = String::from_utf8_lossy(&rec_bytes).into_owned();

    let com_str = if dir.join("comment.txt").is_file() {
        fs::read(dir.join("comment.txt"))
            .ok()
            .map(|b| String::from_utf8_lossy(&b).into_owned())
    } else if dir.join("oremo-comment.txt").is_file() {
        fs::read(dir.join("oremo-comment.txt"))
            .ok()
            .map(|b| String::from_utf8_lossy(&b).into_owned())
    } else {
        None
    };

    let tsv_str = if dir.join("phonemes.tsv").is_file() {
        fs::read(dir.join("phonemes.tsv"))
            .ok()
            .map(|b| String::from_utf8_lossy(&b).into_owned())
    } else {
        None
    };

    let label = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("Custom Reclist");
    let mut pack = parse_reclist_strings(label, &rec_str, com_str.as_deref(), tsv_str.as_deref());
    if pack.entries.is_empty() {
        return Err("Reclist file contained no valid takes.".to_string());
    }
    let ga = dir.join("guide_audio");
    if ga.is_dir() {
        pack.guide_audio_bpm = read_guide_meta_bpm(&ga);
        pack.guide_audio_dir = Some(ga);
    }
    Ok(pack)
}

// ============================================================================
// 2. Guide Audio Modes, Cue Sheet Parser & Procedural Synth
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordingStyle {
    AutoBgm,
    Manual,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuideAudioMode {
    NoBgm,
    GuideBgm,
    GuidePronounce,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PronounceTiming {
    LeadIn,
    Overlay,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MonitorVisuals {
    VuOnly,
    WaveformOnly,
    Both,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MonitorAudioMode {
    BgmOnly,
    BgmAndVoice,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenoiserMode {
    Off,
    Light,
    Medium,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TakeQuality {
    Clean,
    Clipped,
    TooQuiet,
    Cutoff,
}

impl TakeQuality {
    pub fn label(self) -> &'static str {
        match self {
            TakeQuality::Clean => "OK",
            TakeQuality::Clipped => "Clip",
            TakeQuality::TooQuiet => "Low",
            TakeQuality::Cutoff => "Cut",
        }
    }
}

#[derive(Clone, Debug)]
pub struct CueEvent {
    pub no: usize,
    pub time_sec: f64,
    pub start_rec: bool,
    pub stop_rec: bool,
    pub save_and_next: bool,
    pub repeat_line: usize,
    pub label: String,
}

#[derive(Clone, Debug)]
pub struct CueSheet {
    pub events: Vec<CueEvent>,
    pub total_sec: f64,
}

pub fn parse_cue_sheet(path: &Path, sample_rate: u32) -> Result<CueSheet, String> {
    let raw = fs::read(path).map_err(|e| format!("Failed to read cue sheet: {e}"))?;
    let text = String::from_utf8_lossy(&raw);
    let mut unit = "sec";
    let mut got_unit = false;
    let mut events = Vec::new();

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if !got_unit {
            let low = trimmed.to_lowercase();
            if low == "sec" || low == "msec" || low == "sample" {
                unit = if low == "msec" {
                    "msec"
                } else if low == "sample" {
                    "sample"
                } else {
                    "sec"
                };
                got_unit = true;
                continue;
            }
            got_unit = true;
        }
        let parts: Vec<&str> = trimmed.splitn(7, ',').collect();
        if parts.len() < 6 {
            continue;
        }
        let no: usize = parts[0].trim().parse().unwrap_or(events.len() + 1);
        let t_raw: f64 = match parts[1].trim().parse() {
            Ok(v) => v,
            Err(_) => continue,
        };
        let time_sec = match unit {
            "msec" => t_raw / 1000.0,
            "sample" => t_raw / sample_rate.max(1) as f64,
            _ => t_raw,
        };
        let start_rec = parts[2].trim() == "1";
        let stop_rec = parts[3].trim() == "1";
        let save_and_next = parts[4].trim() == "1";
        let repeat_line: usize = parts[5].trim().parse().unwrap_or(0);
        let label = parts.get(6).map(|s| s.trim().to_string()).unwrap_or_default();
        events.push(CueEvent {
            no,
            time_sec,
            start_rec,
            stop_rec,
            save_and_next,
            repeat_line,
            label,
        });
    }

    if events.is_empty() {
        return Err("Cue sheet contained no valid timing rows.".to_string());
    }
    events.sort_by(|a, b| a.time_sec.total_cmp(&b.time_sec));
    let total_sec = events.iter().map(|e| e.time_sec).fold(0.0_f64, f64::max);
    Ok(CueSheet { events, total_sec })
}

pub fn note_name_to_hz(note: &str) -> f32 {
    let s = note.trim().to_uppercase();
    if s.len() < 2 {
        return 293.66; // D4 fallback
    }
    let bytes = s.as_bytes();
    let base_semi: i32 = match bytes[0] {
        b'C' => 0,
        b'D' => 2,
        b'E' => 4,
        b'F' => 5,
        b'G' => 7,
        b'A' => 9,
        b'B' => 11,
        _ => return 293.66,
    };
    let mut idx = 1usize;
    let mut acc = 0i32;
    if idx < bytes.len() && (bytes[idx] == b'#' || bytes[idx] == b'S') {
        acc = 1;
        idx += 1;
    } else if idx < bytes.len() && bytes[idx] == b'B' && idx + 1 < bytes.len() {
        acc = -1;
        idx += 1;
    }
    let oct: i32 = s[idx..].parse().unwrap_or(4);
    let midi = (oct + 1) * 12 + base_semi + acc;
    440.0 * 2.0_f32.powf((midi - 69) as f32 / 12.0)
}

pub fn decode_audio_file_mono(path: &Path) -> Result<(Vec<f32>, u32), String> {
    let file = File::open(path).map_err(|e| format!("Failed to open audio file: {e}"))?;
    let dec = rodio::Decoder::new(BufReader::new(file))
        .map_err(|e| format!("Failed to decode audio file: {e}"))?;
    let sr = dec.sample_rate();
    let ch = dec.channels().max(1) as usize;
    let raw: Vec<i16> = dec.collect();
    if raw.is_empty() {
        return Err("Audio file is empty.".to_string());
    }
    let frames = raw.len() / ch;
    let mut mono = Vec::with_capacity(frames);
    for f in 0..frames {
        let mut sum = 0.0_f32;
        for c in 0..ch {
            sum += raw[f * ch + c] as f32 / 32768.0;
        }
        mono.push(sum / ch as f32);
    }
    Ok((mono, sr))
}

/// Mixes a crisp metronome click train into `buf` at `sr` Hz starting at `start_sec`.
pub fn mix_metronome(
    buf: &mut [f32],
    sr: u32,
    bpm: f32,
    beats: usize,
    accent_beat: usize,
    gain: f32,
) {
    let beat_sec = 60.0 / bpm.clamp(40.0, 240.0);
    let click_len = (0.040 * sr as f32) as usize;
    for b in 0..beats {
        let start_idx = ((b as f32 * beat_sec) * sr as f32) as usize;
        let is_downbeat = b == 0 || (accent_beat > 0 && b == accent_beat);
        let freq = if is_downbeat { 1180.0_f32 } else { 800.0_f32 };
        for i in 0..click_len {
            let pos = start_idx + i;
            if pos >= buf.len() {
                break;
            }
            let t = i as f32 / sr as f32;
            let env = (-t * 75.0).exp();
            let s = (2.0 * std::f32::consts::PI * freq * t).sin() * env * gain;
            buf[pos] = (buf[pos] + s).clamp(-0.98, 0.98);
        }
    }
}

/// Synthesizes a clean reference pitch tone (pure sine + gentle 2nd harmonic) with smooth fade.
pub fn synth_pitch_tone(hz: f32, dur_sec: f32, sr: u32, gain: f32) -> Vec<f32> {
    let n = (dur_sec * sr as f32).round() as usize;
    let fade = (0.025 * sr as f32) as usize;
    let mut out = vec![0.0_f32; n];
    for (i, sample) in out.iter_mut().enumerate() {
        let t = i as f32 / sr as f32;
        let env = if i < fade {
            i as f32 / fade.max(1) as f32
        } else if i + fade > n {
            (n - i) as f32 / fade.max(1) as f32
        } else {
            1.0
        };
        let w = 2.0 * std::f32::consts::PI * hz * t;
        *sample = (w.sin() * 0.85 + (2.0 * w).sin() * 0.15) * env * gain;
    }
    out
}

/// Generates a complete built-in Auto-BGM buffer (3-2-1 count-in + syllable-matched singing phrase + 1 sustain beat).
pub fn build_builtin_bgm(
    pitch_hz: f32,
    bpm: f32,
    metronome: bool,
    syllable_beats: usize,
    sr: u32,
    bgm_gain: f32,
) -> (Vec<f32>, f64, f64, f64) {
    let beat_sec = 60.0 / bpm.clamp(60.0, 200.0) as f64;
    let count_in_beats = 3usize; // 3, 2, 1 count-in
    let sing_beats = syllable_beats.clamp(2, 16) + 1; // 1 beat per syllable + 1 full sustain/release beat
    let count_in_sec = beat_sec * count_in_beats as f64;
    let sing_sec = beat_sec * sing_beats as f64;
    let total_sec = count_in_sec + sing_sec + 0.40; // +400ms safe tail
    let total_samples = (total_sec * sr as f64).round() as usize;
    let mut buf = vec![0.0_f32; total_samples];

    // Soft pitch drone starting on count-in "1" through the entire singing phrase
    let tone_start = ((beat_sec * (count_in_beats - 1) as f64) * sr as f64) as usize;
    let tone_dur = (beat_sec * (sing_beats + 1) as f64) as f32;
    let tone = synth_pitch_tone(pitch_hz, tone_dur, sr, bgm_gain * 0.45);
    for (i, &s) in tone.iter().enumerate() {
        if tone_start + i < buf.len() {
            buf[tone_start + i] += s;
        }
    }

    if metronome {
        mix_metronome(&mut buf, sr, bpm, count_in_beats + sing_beats, count_in_beats, bgm_gain * 0.75);
    }

    (buf, count_in_sec, count_in_sec + sing_sec, total_sec)
}

// ============================================================================
// 3. Voicebank-Safe Lightweight Denoiser + Post-Take QC
// ============================================================================

pub fn apply_lightweight_denoiser(samples: &mut [f32], _sr: u32, mode: DenoiserMode) {
    if mode == DenoiserMode::Off || samples.len() < 1024 {
        return;
    }

    let fft_len = 1024usize;
    let hop = fft_len / 4;
    let pad = fft_len;
    let orig_len = samples.len();

    let mut padded = vec![0.0_f32; orig_len + 2 * pad];
    padded[pad..pad + orig_len].copy_from_slice(samples);

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(fft_len);
    let ifft = planner.plan_fft_inverse(fft_len);

    let win: Vec<f32> = (0..fft_len)
        .map(|i| 0.5_f32 - 0.5_f32 * (2.0_f32 * std::f32::consts::PI * i as f32 / fft_len as f32).cos())
        .collect();

    let n_frames = (padded.len().saturating_sub(fft_len)) / hop + 1;
    if n_frames < 4 {
        return;
    }

    let mut frame_specs: Vec<Vec<Complex<f32>>> = Vec::with_capacity(n_frames);
    let mut frame_rms: Vec<(usize, f32)> = Vec::with_capacity(n_frames);

    for fi in 0..n_frames {
        let off = fi * hop;
        let mut sq_sum = 0.0_f32;
        let mut buf: Vec<Complex<f32>> = (0..fft_len)
            .map(|i| {
                let v = padded[off + i];
                sq_sum += v * v;
                Complex::new(v * win[i], 0.0_f32)
            })
            .collect();
        let rms = (sq_sum / fft_len as f32).sqrt();
        fft.process(&mut buf);
        if off >= pad && off + fft_len <= pad + orig_len {
            frame_rms.push((fi, rms));
        }
        frame_specs.push(buf);
    }

    if frame_rms.is_empty() {
        return;
    }

    // Only estimate noise from genuinely quiet frames (RMS < -36 dB) so continuous singing is NEVER subtracted
    frame_rms.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    let quiet_frames: Vec<usize> = frame_rms
        .iter()
        .filter(|(_, r)| *r < 0.010_f32)
        .take((frame_rms.len() / 10).max(2))
        .map(|(fi, _)| *fi)
        .collect();

    if quiet_frames.is_empty() {
        return;
    }

    let mut noise_mag = vec![0.0_f32; fft_len];
    for &fi in &quiet_frames {
        for (k, c) in frame_specs[fi].iter().enumerate() {
            noise_mag[k] += c.norm();
        }
    }
    for m in &mut noise_mag {
        *m /= quiet_frames.len() as f32;
    }

    let (over_sub, min_gain) = match mode {
        DenoiserMode::Off => (0.0_f32, 1.0_f32),
        DenoiserMode::Light => (0.65_f32, 0.50_f32),
        DenoiserMode::Medium => (1.10_f32, 0.28_f32),
    };

    // Power-domain Wiener gains with 3-frame temporal smoothing [0.25, 0.50, 0.25]
    // to eliminate single-frame "musical noise" warble on quiet consonants & breaths.
    let mut raw_gains: Vec<Vec<f32>> = Vec::with_capacity(n_frames);
    for spec in &frame_specs {
        let mut g = Vec::with_capacity(fft_len);
        for (k, c) in spec.iter().enumerate() {
            let pwr = c.norm_sqr().max(1e-18_f32);
            let n_pwr = noise_mag[k] * noise_mag[k];
            let wiener = (1.0_f32 - over_sub * (n_pwr / pwr)).clamp(min_gain, 1.0_f32);
            g.push(wiener);
        }
        raw_gains.push(g);
    }

    let mut out = vec![0.0_f32; padded.len()];
    let mut norm = vec![0.0_f32; padded.len()];

    for (fi, spec) in frame_specs.iter_mut().enumerate() {
        let prev_i = fi.saturating_sub(1);
        let next_i = (fi + 1).min(n_frames - 1);
        for (k, c) in spec.iter_mut().enumerate() {
            let g_sm = 0.25_f32 * raw_gains[prev_i][k]
                + 0.50_f32 * raw_gains[fi][k]
                + 0.25_f32 * raw_gains[next_i][k];
            *c *= g_sm;
        }
        ifft.process(spec);
        let off = fi * hop;
        let inv_n = 1.0_f32 / fft_len as f32;
        for i in 0..fft_len {
            out[off + i] += spec[i].re * inv_n * win[i];
            norm[off + i] += win[i] * win[i];
        }
    }

    for i in 0..orig_len {
        let pi = pad + i;
        if norm[pi] > 1e-6_f32 {
            samples[i] = (out[pi] / norm[pi]).clamp(-0.99_f32, 0.99_f32);
        }
    }
}

pub fn apply_edge_fades(samples: &mut [f32], sr: u32, fade_ms: f32) {
    let n = ((fade_ms / 1000.0) * sr as f32).round() as usize;
    let n = n.min(samples.len() / 2);
    for i in 0..n {
        let g = i as f32 / n.max(1) as f32;
        samples[i] *= g;
        let tail = samples.len() - 1 - i;
        samples[tail] *= g;
    }
}

pub fn evaluate_take_quality(samples: &[f32], sr: u32) -> (TakeQuality, f32) {
    if samples.is_empty() {
        return (TakeQuality::TooQuiet, -120.0);
    }
    let peak = samples.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
    let peak_db = if peak > 1e-9 {
        20.0 * peak.log10()
    } else {
        -120.0
    };
    if peak_db > -0.3 {
        return (TakeQuality::Clipped, peak_db);
    }
    if peak_db < -24.0 {
        return (TakeQuality::TooQuiet, peak_db);
    }
    // Check if the last 30ms is still loud (indicating chopped ending)
    let tail_n = ((0.030 * sr as f32) as usize).min(samples.len());
    let tail_rms = (samples[samples.len() - tail_n..]
        .iter()
        .map(|s| s * s)
        .sum::<f32>()
        / tail_n.max(1) as f32)
        .sqrt();
    if tail_rms > peak * 0.25 && tail_rms > 0.04 {
        return (TakeQuality::Cutoff, peak_db);
    }
    (TakeQuality::Clean, peak_db)
}

pub fn save_wav_44k_mono(path: &Path, samples: &[f32]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("Failed to create output folder: {e}"))?;
    }
    let spec = WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE as u32,
        bits_per_sample: 16,
        sample_format: HoundSampleFormat::Int,
    };
    let mut writer =
        WavWriter::create(path, spec).map_err(|e| format!("Failed to create WAV: {e}"))?;
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        writer
            .write_sample(v)
            .map_err(|e| format!("WAV write error: {e}"))?;
    }
    writer
        .finalize()
        .map_err(|e| format!("WAV finalize error: {e}"))
}

pub fn apply_highpass_70hz(samples: &mut [f32], sr: u32) {
    if samples.len() < 8 || sr < 8000 {
        return;
    }
    // Clean 2nd-order Butterworth 70 Hz HPF: removes sub-bass mic handling rumble & plosive DC thumps
    // without touching singing fundamentals (>= 80 Hz / E2).
    let w0 = 2.0_f64 * std::f64::consts::PI * 70.0_f64 / sr as f64;
    let cos_w0 = w0.cos();
    let alpha = w0.sin() / std::f64::consts::SQRT_2;
    let a0 = 1.0 + alpha;
    let b0 = ((1.0 + cos_w0) * 0.5) / a0;
    let b1 = -(1.0 + cos_w0) / a0;
    let b2 = b0;
    let a1 = (-2.0 * cos_w0) / a0;
    let a2 = (1.0 - alpha) / a0;
    let (mut x1, mut x2, mut y1, mut y2) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for s in samples.iter_mut() {
        let x0 = *s as f64;
        let y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1;
        x1 = x0;
        y2 = y1;
        y1 = y0;
        *s = y0 as f32;
    }
}

pub fn write_starter_lab(wav_path: &Path, phonemes: &[String], dur_sec: f64) -> Result<(), String> {
    if phonemes.is_empty() || dur_sec <= 0.05 {
        return Ok(());
    }
    let lab_path = wav_path.with_extension("lab");
    let n = phonemes.len();

    // Use Silica's built-in acoustic speech detector + 3-pass neural 1D-CNN boundary refiner
    // instead of blind equal spacing so recorded takes align cleanly to real phoneme transitions!
    let refined = crate::boundary_refiner::refine_drafted_wav_boundaries(wav_path, phonemes, dur_sec);
    let bounds = if refined.len() == n + 1 && (1..refined.len()).all(|k| refined[k] >= refined[k - 1]) {
        refined
    } else {
        let mut fallback = Vec::with_capacity(n + 1);
        fallback.push(0.0_f64);
        if n >= 3 && phonemes[0] == "sil" && phonemes[n - 1] == "sil" {
            let pad = (dur_sec * 0.12).min(0.20).min(dur_sec * 0.25);
            let inner = (dur_sec - 2.0 * pad).max(0.001);
            let step = inner / (n - 2) as f64;
            fallback.push(pad);
            for i in 1..(n - 2) {
                fallback.push(pad + step * i as f64);
            }
            fallback.push((dur_sec - pad).max(pad + 0.001));
        } else {
            let step = dur_sec / n as f64;
            for i in 1..n {
                fallback.push(step * i as f64);
            }
        }
        fallback.push(dur_sec);
        fallback
    };

    let mut lines = Vec::with_capacity(n);
    for (i, ph) in phonemes.iter().enumerate() {
        let t0 = (bounds[i] * 1e7).round() as i64;
        let t1 = (bounds[i + 1] * 1e7).round() as i64;
        lines.push(format!("{t0} {t1} {ph}"));
    }
    fs::write(&lab_path, lines.join("\n") + "\n")
        .map_err(|e| format!("Failed to write .lab: {e}"))
}

// ============================================================================
// 4. Low-Latency Live Input Capture + Optional Voice Monitoring
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct LiveMeterSnapshot {
    pub peak_db: f32,
    pub rms_db: f32,
    pub clipped: bool,
    pub preview_peaks: Vec<f32>,
}

struct LiveMonitorSource {
    ring: Arc<Mutex<VecDeque<f32>>>,
    local_buf: VecDeque<f32>,
    sample_rate: Arc<AtomicU32>,
    enabled: Arc<AtomicBool>,
    gain: Arc<Mutex<f32>>,
    cached_gain: f32,
}

impl LiveMonitorSource {
    fn new(
        ring: Arc<Mutex<VecDeque<f32>>>,
        sample_rate: Arc<AtomicU32>,
        enabled: Arc<AtomicBool>,
        gain: Arc<Mutex<f32>>,
    ) -> Self {
        let g = gain.lock().map(|v| *v).unwrap_or(0.8_f32);
        Self {
            ring,
            local_buf: VecDeque::with_capacity(512),
            sample_rate,
            enabled,
            gain,
            cached_gain: g,
        }
    }
}

impl Iterator for LiveMonitorSource {
    type Item = f32;

    fn next(&mut self) -> Option<f32> {
        if !self.enabled.load(Ordering::Relaxed) {
            self.local_buf.clear();
            if let Ok(mut q) = self.ring.try_lock() {
                q.clear();
            }
            return Some(0.0_f32);
        }
        if self.local_buf.is_empty() {
            if let Ok(g) = self.gain.try_lock() {
                self.cached_gain = *g;
            }
            if let Ok(mut q) = self.ring.lock() {
                let take_n = q.len().min(256);
                for _ in 0..take_n {
                    if let Some(s) = q.pop_front() {
                        self.local_buf.push_back(s);
                    }
                }
            }
        }
        let sample = self.local_buf.pop_front().unwrap_or(0.0_f32);
        Some((sample * self.cached_gain).clamp(-0.98_f32, 0.98_f32))
    }
}

impl Source for LiveMonitorSource {
    fn current_frame_len(&self) -> Option<usize> {
        // Re-check dynamic sample rate every 1024 samples so USB phone SR:48000 updates seamlessly
        Some(1024)
    }
    fn channels(&self) -> u16 {
        1
    }
    fn sample_rate(&self) -> u32 {
        self.sample_rate.load(Ordering::Relaxed).max(8000)
    }
    fn total_duration(&self) -> Option<Duration> {
        None
    }
}

pub struct UndoTakeBackup {
    pub take_name: String,
    pub wav_path: PathBuf,
    pub prev_wav_bytes: Option<Vec<u8>>,
    pub prev_lab_bytes: Option<Vec<u8>>,
}

pub struct RecorderEngine {
    input_stream: Option<Stream>,
    phone_bridge: Option<crate::phone_mic::PhoneUsbBridge>,
    phone_sample_rate: Arc<AtomicU32>,
    input_sample_rate: u32,
    pub active_input_device: String,

    // Playback / Guide BGM + Live Voice Monitor output
    _out_stream: Option<OutputStream>,
    out_handle: Option<OutputStreamHandle>,
    pub active_output_device: Option<String>,
    bgm_sink: Option<Sink>,
    monitor_sink: Option<Sink>,

    // Shared real-time audio state
    capturing: Arc<AtomicBool>,
    captured_buf: Arc<Mutex<Vec<f32>>>,
    meter_state: Arc<Mutex<LiveMeterSnapshot>>,
    monitor_ring: Arc<Mutex<VecDeque<f32>>>,
    monitor_enabled: Arc<AtomicBool>,
    monitor_gain: Arc<Mutex<f32>>,
    input_gain_bits: Arc<AtomicU32>,

    // Active recording timing state
    pub is_recording: bool,
    pub is_bgm_running: bool,
    pub bgm_started_at: Option<Instant>,
    pub active_cue_sheet: Option<CueSheet>,
    pub last_triggered_cue: usize,
    pub active_cue_label: String,
    pub active_count_in_num: Option<u8>,
    pub active_syllable_idx: Option<usize>,
    pub builtin_rec_start_sec: f64,
    pub builtin_rec_stop_sec: f64,
    pub builtin_total_sec: f64,
}

impl RecorderEngine {
    pub fn new() -> Self {
        let (out_stream, out_handle) = match OutputStream::try_default() {
            Ok((s, h)) => (Some(s), Some(h)),
            Err(_) => (None, None),
        };
        Self {
            input_stream: None,
            phone_bridge: None,
            phone_sample_rate: Arc::new(AtomicU32::new(44100)),
            input_sample_rate: 44100,
            active_input_device: "System Default".to_string(),
            _out_stream: out_stream,
            out_handle,
            active_output_device: None,
            bgm_sink: None,
            monitor_sink: None,
            capturing: Arc::new(AtomicBool::new(false)),
            captured_buf: Arc::new(Mutex::new(Vec::new())),
            meter_state: Arc::new(Mutex::new(LiveMeterSnapshot {
                peak_db: -60.0,
                rms_db: -60.0,
                clipped: false,
                preview_peaks: Vec::new(),
            })),
            monitor_ring: Arc::new(Mutex::new(VecDeque::with_capacity(4096))),
            monitor_enabled: Arc::new(AtomicBool::new(false)),
            monitor_gain: Arc::new(Mutex::new(0.8_f32)),
            input_gain_bits: Arc::new(AtomicU32::new(1.0_f32.to_bits())),
            is_recording: false,
            is_bgm_running: false,
            bgm_started_at: None,
            active_cue_sheet: None,
            last_triggered_cue: 0,
            active_cue_label: String::new(),
            active_count_in_num: None,
            active_syllable_idx: None,
            builtin_rec_start_sec: 0.0,
            builtin_rec_stop_sec: 0.0,
            builtin_total_sec: 0.0,
        }
    }

    pub fn list_input_devices() -> Vec<String> {
        let host = rodio::cpal::default_host();
        let mut names = Vec::new();
        if let Ok(devs) = host.input_devices() {
            for d in devs {
                if let Ok(n) = d.name() {
                    if !names.contains(&n) {
                        names.push(n);
                    }
                }
            }
        }
        let usb_phones = crate::phone_mic::list_usb_android_devices();
        if usb_phones.is_empty() {
            names.push(format!("{}Auto-Detect Android", crate::phone_mic::PHONE_USB_PREFIX));
        } else {
            for dev in usb_phones {
                names.push(dev.display_name());
            }
        }
        names
    }

    pub fn list_output_devices() -> Vec<String> {
        let host = rodio::cpal::default_host();
        let mut names = Vec::new();
        if let Ok(devs) = host.output_devices() {
            for d in devs {
                if let Ok(n) = d.name() {
                    if !names.contains(&n) {
                        names.push(n);
                    }
                }
            }
        }
        names
    }

    pub fn open_output_device(&mut self, device_name: Option<&str>) -> Result<(), String> {
        self.stop_bgm();
        if let Some(s) = self.monitor_sink.take() {
            s.stop();
        }
        self._out_stream = None;
        self.out_handle = None;

        let res = match device_name {
            None => OutputStream::try_default().map_err(|e| format!("Default output unavailable: {e}")),
            Some(target) => {
                let host = rodio::cpal::default_host();
                let dev = host
                    .output_devices()
                    .map_err(|e| e.to_string())?
                    .find(|d| d.name().ok().as_deref() == Some(target))
                    .ok_or_else(|| format!("Output device not found: {target}"))?;
                OutputStream::try_from_device(&dev)
                    .map_err(|e| format!("Failed to open output '{target}': {e}"))
            }
        };

        let (stream, handle) = res?;
        self._out_stream = Some(stream);
        self.out_handle = Some(handle);
        self.active_output_device = device_name.map(|s| s.to_string());

        if let Ok(mut q) = self.monitor_ring.lock() {
            q.clear();
        }
        if self.monitor_enabled.load(Ordering::Relaxed) {
            let g = self.monitor_gain.lock().map(|v| *v).unwrap_or(0.8_f32);
            self.rebuild_monitor_sink(g);
        }
        Ok(())
    }

    pub fn refresh_output_device(&mut self) -> Result<(), String> {
        let current = self.active_output_device.clone();
        self.open_output_device(current.as_deref())
    }

    fn rebuild_monitor_sink(&mut self, gain: f32) {
        if let Some(s) = self.monitor_sink.take() {
            s.stop();
        }
        if let Ok(mut g) = self.monitor_gain.lock() {
            *g = gain.clamp(0.0_f32, 1.5_f32);
        }
        if self.out_handle.is_none() {
            let current = self.active_output_device.clone();
            let _ = self.open_output_device(current.as_deref());
            if self.monitor_sink.is_some() {
                return;
            }
        }
        if let Some(handle) = &self.out_handle {
            if let Ok(sink) = Sink::try_new(handle) {
                let src = LiveMonitorSource::new(
                    self.monitor_ring.clone(),
                    self.phone_sample_rate.clone(),
                    self.monitor_enabled.clone(),
                    self.monitor_gain.clone(),
                );
                sink.append(src);
                sink.play();
                self.monitor_sink = Some(sink);
            }
        }
    }

    pub fn set_input_gain_db(&self, db: f32) {
        let lin = 10.0_f32.powf(db.clamp(-12.0_f32, 24.0_f32) / 20.0_f32);
        self.input_gain_bits.store(lin.to_bits(), Ordering::Relaxed);
    }

    pub fn set_voice_monitor(&mut self, enabled: bool, gain: f32) {
        let was_enabled = self.monitor_enabled.swap(enabled, Ordering::Relaxed);
        if let Ok(mut g) = self.monitor_gain.lock() {
            *g = gain.clamp(0.0_f32, 1.5_f32);
        }
        if enabled {
            let needs_rebuild = !was_enabled
                || self.monitor_sink.is_none()
                || self.monitor_sink.as_ref().map(|s| s.empty()).unwrap_or(true);
            if needs_rebuild {
                if let Ok(mut q) = self.monitor_ring.lock() {
                    q.clear();
                }
                self.rebuild_monitor_sink(gain);
            } else if let Some(ref sink) = self.monitor_sink {
                sink.play();
            }
        } else if let Some(s) = self.monitor_sink.take() {
            s.stop();
        }
    }

    pub fn open_input_device(&mut self, device_name: Option<&str>) -> Result<(), String> {
        self.close_input();
        if let Some(target) = device_name {
            if crate::phone_mic::is_phone_usb_label(target) {
                let serial = crate::phone_mic::parse_serial_from_label(target);
                self.phone_sample_rate.store(44100, Ordering::Relaxed);
                let bridge = crate::phone_mic::PhoneUsbBridge::start(
                    serial,
                    self.capturing.clone(),
                    self.captured_buf.clone(),
                    self.meter_state.clone(),
                    self.monitor_ring.clone(),
                    self.monitor_enabled.clone(),
                    self.phone_sample_rate.clone(),
                    self.input_gain_bits.clone(),
                )?;
                self.input_sample_rate = bridge.sample_rate();
                self.active_input_device = target.to_string();
                self.phone_bridge = Some(bridge);
                // Re-bind output stream cleanly (recovers Bluetooth TWS A2DP if prior mic triggered HFP)
                let _ = self.refresh_output_device();
                let en = self.monitor_enabled.load(Ordering::Relaxed);
                let g = self.monitor_gain.lock().map(|v| *v).unwrap_or(0.8_f32);
                self.set_voice_monitor(en, g);
                return Ok(());
            }
        }
        let host = rodio::cpal::default_host();
        let device = match device_name {
            None => host
                .default_input_device()
                .ok_or_else(|| "No default microphone found.".to_string())?,
            Some(target) => host
                .input_devices()
                .map_err(|e| e.to_string())?
                .find(|d| d.name().ok().as_deref() == Some(target))
                .ok_or_else(|| format!("Microphone not found: {target}"))?,
        };

        let label = device
            .name()
            .unwrap_or_else(|_| "System Default".to_string());
        let supported = device
            .default_input_config()
            .map_err(|e| format!("Failed to read mic config: {e}"))?;

        let sr = supported.sample_rate().0;
        let ch = supported.channels().max(1) as usize;
        let sample_fmt = supported.sample_format();
        let stream_cfg: rodio::cpal::StreamConfig = supported.into();

        let cap_flag = self.capturing.clone();
        let cap_buf = self.captured_buf.clone();
        let meter = self.meter_state.clone();
        let mon_ring = self.monitor_ring.clone();
        let mon_flag = self.monitor_enabled.clone();
        let gain_bits = self.input_gain_bits.clone();

        let process_mono = move |mono_chunk: &[f32]| {
            if mono_chunk.is_empty() {
                return;
            }
            let g = f32::from_bits(gain_bits.load(Ordering::Relaxed)).clamp(0.25_f32, 8.0_f32);
            let gained: Vec<f32> = mono_chunk
                .iter()
                .map(|&raw| (raw * g).clamp(-1.0_f32, 1.0_f32))
                .collect();
            let mono_chunk = &gained[..];
            let mut peak = 0.0_f32;
            let mut sum_sq = 0.0_f32;
            for &s in mono_chunk {
                let a = s.abs();
                if a > peak {
                    peak = a;
                }
                sum_sq += s * s;
            }
            let rms = (sum_sq / mono_chunk.len() as f32).sqrt();
            let peak_db = if peak > 1e-9 { 20.0 * peak.log10() } else { -60.0 };
            let rms_db = if rms > 1e-9 { 20.0 * rms.log10() } else { -60.0 };

            if let Ok(mut m) = meter.try_lock() {
                m.peak_db = peak_db.max(-60.0);
                m.rms_db = rms_db.max(-60.0);
                m.clipped = peak_db > -0.3;
                m.preview_peaks.push(peak.min(1.0));
                if m.preview_peaks.len() > 240 {
                    let excess = m.preview_peaks.len() - 240;
                    m.preview_peaks.drain(0..excess);
                }
            }

            if mon_flag.load(Ordering::Relaxed) {
                if let Ok(mut q) = mon_ring.lock() {
                    for &s in mono_chunk {
                        if q.len() >= 4096 {
                            q.pop_front();
                        }
                        q.push_back(s);
                    }
                }
            }

            if cap_flag.load(Ordering::Relaxed) {
                if let Ok(mut b) = cap_buf.lock() {
                    b.extend_from_slice(mono_chunk);
                }
            }
        };

        let err_fn = |err| {
            eprintln!("Microphone stream error: {err}");
        };

        let stream = match sample_fmt {
            SampleFormat::F32 => {
                let cb = process_mono;
                device
                    .build_input_stream(
                        &stream_cfg,
                        move |data: &[f32], _| {
                            let frames = data.len() / ch;
                            let mut mono = Vec::with_capacity(frames);
                            for f in 0..frames {
                                let mut s = 0.0_f32;
                                for c in 0..ch {
                                    s += data[f * ch + c];
                                }
                                mono.push(s / ch as f32);
                            }
                            cb(&mono);
                        },
                        err_fn,
                        None,
                    )
                    .map_err(|e| format!("Failed to open mic stream: {e}"))?
            }
            SampleFormat::I16 => {
                let cb = process_mono;
                device
                    .build_input_stream(
                        &stream_cfg,
                        move |data: &[i16], _| {
                            let frames = data.len() / ch;
                            let mut mono = Vec::with_capacity(frames);
                            for f in 0..frames {
                                let mut s = 0.0_f32;
                                for c in 0..ch {
                                    s += data[f * ch + c] as f32 / 32768.0;
                                }
                                mono.push(s / ch as f32);
                            }
                            cb(&mono);
                        },
                        err_fn,
                        None,
                    )
                    .map_err(|e| format!("Failed to open mic stream: {e}"))?
            }
            SampleFormat::U16 => {
                let cb = process_mono;
                device
                    .build_input_stream(
                        &stream_cfg,
                        move |data: &[u16], _| {
                            let frames = data.len() / ch;
                            let mut mono = Vec::with_capacity(frames);
                            for f in 0..frames {
                                let mut s = 0.0_f32;
                                for c in 0..ch {
                                    s += (data[f * ch + c] as f32 / 32768.0) - 1.0;
                                }
                                mono.push(s / ch as f32);
                            }
                            cb(&mono);
                        },
                        err_fn,
                        None,
                    )
                    .map_err(|e| format!("Failed to open mic stream: {e}"))?
            }
            other => return Err(format!("Unsupported mic sample format: {other:?}")),
        };

        stream
            .play()
            .map_err(|e| format!("Failed to start mic stream: {e}"))?;

        self.input_stream = Some(stream);
        self.input_sample_rate = sr;
        self.phone_sample_rate.store(sr, Ordering::Relaxed);
        self.active_input_device = label;
        if self.monitor_enabled.load(Ordering::Relaxed) {
            let g = self.monitor_gain.lock().map(|v| *v).unwrap_or(0.8_f32);
            self.rebuild_monitor_sink(g);
        }
        Ok(())
    }

    pub fn close_input(&mut self) {
        self.stop_all();
        self.input_stream = None;
        self.phone_bridge = None;
    }

    pub fn is_input_open(&self) -> bool {
        self.input_stream.is_some() || self.phone_bridge.is_some()
    }

    pub fn phone_usb_status(&self) -> Option<(bool, u16)> {
        self.phone_bridge
            .as_ref()
            .map(|b| (b.is_connected(), b.port()))
    }

    pub fn meter_snapshot(&self) -> LiveMeterSnapshot {
        self.meter_state
            .lock()
            .map(|m| m.clone())
            .unwrap_or_default()
    }

    pub fn play_buffer(&mut self, samples: Vec<f32>, sr: u32) {
        self.stop_bgm();
        let Some(handle) = &self.out_handle else {
            return;
        };
        if samples.is_empty() {
            return;
        }
        if let Ok(sink) = Sink::try_new(handle) {
            sink.append(SamplesBuffer::new(1, sr, samples));
            self.bgm_sink = Some(sink);
        }
    }

    pub fn stop_bgm(&mut self) {
        if let Some(s) = self.bgm_sink.take() {
            s.stop();
        }
        self.is_bgm_running = false;
        self.bgm_started_at = None;
        self.active_cue_sheet = None;
        self.last_triggered_cue = 0;
        self.active_cue_label.clear();
        self.active_count_in_num = None;
        self.active_syllable_idx = None;
    }

    pub fn begin_capture(&mut self) {
        if let Ok(mut b) = self.captured_buf.lock() {
            b.clear();
        }
        self.capturing.store(true, Ordering::SeqCst);
        self.is_recording = true;
    }

    pub fn finish_capture_and_process(
        &mut self,
        latency_trim_ms: u32,
        denoiser: DenoiserMode,
    ) -> Vec<f32> {
        self.capturing.store(false, Ordering::SeqCst);
        self.is_recording = false;

        let raw = self
            .captured_buf
            .lock()
            .map(|mut b| std::mem::take(&mut *b))
            .unwrap_or_default();

        if raw.is_empty() {
            return raw;
        }

        let active_sr = if let Some(ref pb) = self.phone_bridge {
            pb.sample_rate()
        } else {
            self.input_sample_rate
        };

        // Trim leading round-trip latency compensation
        let trim_samples =
            ((latency_trim_ms as f64 / 1000.0) * active_sr as f64).round() as usize;
        let trimmed = if trim_samples < raw.len() {
            &raw[trim_samples..]
        } else {
            &raw[..]
        };

        // Resample to 44.1 kHz mono
        let mut out = if active_sr != SAMPLE_RATE as u32 {
            resample_sinc_aa(trimmed, active_sr, SAMPLE_RATE as u32)
        } else {
            trimmed.to_vec()
        };

        // Remove DC offset and sub-70 Hz handling/breath rumble before denoising & auto-leveling
        if !out.is_empty() {
            let mean = out.iter().copied().sum::<f32>() / out.len() as f32;
            for s in &mut out {
                *s -= mean;
            }
            apply_highpass_70hz(&mut out, SAMPLE_RATE as u32);
        }
        // Optional lightweight voicebank-safe denoiser
        apply_lightweight_denoiser(&mut out, SAMPLE_RATE as u32, denoiser);
        // Clean linear peak safety trim (prevents hard digital clipping from HPF inter-sample overshoot while
        // preserving Clipped QC > -0.3 dB) + clean linear auto-level to -3.0 dB peak on quiet takes.
        let peak = out.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
        if peak > 0.99_f32 {
            let scale = 0.985_f32 / peak;
            for s in &mut out {
                *s *= scale;
            }
        } else if peak > 0.025_f32 && peak < 0.707_f32 {
            let scale = (0.7079_f32 / peak).min(4.0_f32); // up to +12 dB pure linear boost
            for s in &mut out {
                *s = (*s * scale).clamp(-0.99_f32, 0.99_f32);
            }
        }
        // Safe 10ms edge de-click fade
        apply_edge_fades(&mut out, SAMPLE_RATE as u32, 10.0);
        out
    }

    pub fn stop_all(&mut self) {
        self.capturing.store(false, Ordering::SeqCst);
        self.is_recording = false;
        self.stop_bgm();
    }
}
