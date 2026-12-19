use crate::dsp::SAMPLE_RATE;
use crate::project::VoiceProject;
use crate::recorder::{
    build_builtin_bgm, decode_audio_file_mono, evaluate_take_quality, load_custom_reclist_dir,
    mix_metronome, note_name_to_hz, parse_cue_sheet, save_wav_44k_mono, synth_pitch_tone,
    write_starter_lab, BuiltinReclist, CueSheet, DenoiserMode, GuideAudioMode, MonitorAudioMode,
    MonitorVisuals, PronounceTiming, ReclistPack, RecorderEngine, RecordingStyle, TakeQuality,
    UndoTakeBackup,
};
use eframe::egui::{self, Color32, FontId, Key, Pos2, Rect, RichText, Rounding, Stroke, Vec2};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

const CHROMATIC_NOTES: [&str; 12] = [
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
];

fn midi_to_note_name(midi: i32) -> String {
    let note = CHROMATIC_NOTES[(midi.rem_euclid(12)) as usize];
    let oct = (midi / 12) - 1;
    format!("{note}{oct}")
}

fn normalize_pitch_input(raw: &str) -> Option<String> {
    let t = raw.trim().to_uppercase();
    if t.len() < 2 || t.len() > 4 {
        return None;
    }
    let bytes = t.as_bytes();
    let letter = match bytes[0] {
        b'A'..=b'G' => bytes[0] as char,
        _ => return None,
    };
    let mut idx = 1usize;
    let mut acc = "";
    if idx < bytes.len() && (bytes[idx] == b'#' || bytes[idx] == b'S') {
        acc = "#";
        idx += 1;
    } else if idx < bytes.len() && bytes[idx] == b'B' && idx + 1 < bytes.len() {
        acc = "b";
        idx += 1;
    }
    let oct: i32 = t[idx..].parse().ok()?;
    if !(1..=7).contains(&oct) {
        return None;
    }
    Some(format!("{letter}{acc}{oct}"))
}

fn load_pitch_recommendations() -> (Vec<String>, bool) {
    let home = std::env::var("USERPROFILE")
        .or_else(|_| std::env::var("HOME"))
        .ok();
    if let Some(h) = home {
        let rec_path = PathBuf::from(h).join(".silica_pitch_recommendation.json");
        if let Ok(raw) = fs::read_to_string(&rec_path) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
                if let Some(arr) = val.get("selected").and_then(|v| v.as_array()) {
                    let list: Vec<String> = arr
                        .iter()
                        .filter_map(|v| v.as_str())
                        .filter_map(normalize_pitch_input)
                        .collect();
                    if !list.is_empty() {
                        return (list, true);
                    }
                }
            }
        }
    }
    (
        vec!["G3".to_string(), "D4".to_string(), "A4".to_string()],
        false,
    )
}

pub enum RecorderAction {
    None,
    BackToEditor { reload_project: bool },
    CreateProjectGroup { name: String, is_voice_color: bool },
    OutputDeviceChanged(Option<String>),
}

pub struct RecorderWorkspaceState {
    pub engine: RecorderEngine,
    pub input_devices: Vec<String>,
    pub selected_input_device: Option<String>,
    pub output_devices: Vec<String>,
    pub selected_output_device: Option<String>,

    // Reclist & navigation
    pub builtin_reclist: BuiltinReclist,
    pub is_custom_reclist: bool,
    pub reclist: ReclistPack,
    pub selected_idx: usize,
    pub search_query: String,
    pub filter_missing_only: bool,

    // Target directory / group
    pub standalone_dir: Option<PathBuf>,
    pub active_group: String,
    pub target_pitch: String,
    pub custom_pitch_draft: String,
    pub recommended_pitches: Vec<String>,
    pub recommended_from_analyzer: bool,
    pub show_new_group_popup: bool,
    pub new_group_draft: String,
    pub new_group_is_vc: bool,

    // Recorded status & QC cache for active folder
    pub recorded_quality: HashMap<String, (TakeQuality, f32)>,
    pub last_take_wave: Vec<f32>,
    pub undo_stack: Vec<UndoTakeBackup>,
    pub project_modified: bool,

    // Settings
    pub show_settings: bool,
    pub rec_style: RecordingStyle,
    pub guide_mode: GuideAudioMode,
    pub pronounce_timing: PronounceTiming,
    pub metronome_enabled: bool,
    pub bpm: f32,
    pub bgm_volume: f32,
    pub custom_bgm_path: Option<PathBuf>,
    pub custom_bgm_samples: Option<(Vec<f32>, u32)>,
    pub custom_cue_sheet: Option<CueSheet>,

    pub visuals: MonitorVisuals,
    pub monitor_mode: MonitorAudioMode,
    pub monitor_volume: f32,
    pub input_gain_db: f32,
    pub denoiser: DenoiserMode,
    pub latency_ms: u32,
    pub auto_lab: bool,
    pub auto_next: bool,

    // Status message
    pub status_msg: String,
    pub initialized: bool,
}

impl Default for RecorderWorkspaceState {
    fn default() -> Self {
        let builtin = BuiltinReclist::Japanese;
        let reclist = builtin.load();
        Self {
            engine: RecorderEngine::new(),
            input_devices: RecorderEngine::list_input_devices(),
            selected_input_device: None,
            output_devices: RecorderEngine::list_output_devices(),
            selected_output_device: None,
            builtin_reclist: builtin,
            is_custom_reclist: false,
            reclist,
            selected_idx: 0,
            search_query: String::new(),
            filter_missing_only: false,
            standalone_dir: None,
            active_group: "D4".to_string(),
            target_pitch: "D4".to_string(),
            custom_pitch_draft: String::new(),
            recommended_pitches: vec!["G3".to_string(), "D4".to_string(), "A4".to_string()],
            recommended_from_analyzer: false,
            show_new_group_popup: false,
            new_group_draft: "A4".to_string(),
            new_group_is_vc: false,
            recorded_quality: HashMap::new(),
            last_take_wave: Vec::new(),
            undo_stack: Vec::new(),
            project_modified: false,
            show_settings: false,
            rec_style: RecordingStyle::AutoBgm,
            guide_mode: GuideAudioMode::GuideBgm,
            pronounce_timing: PronounceTiming::LeadIn,
            metronome_enabled: true,
            bpm: 110.0,
            bgm_volume: 0.55,
            custom_bgm_path: None,
            custom_bgm_samples: None,
            custom_cue_sheet: None,
            visuals: MonitorVisuals::Both,
            monitor_mode: MonitorAudioMode::BgmOnly,
            monitor_volume: 0.8_f32,
            input_gain_db: 0.0_f32,
            denoiser: DenoiserMode::Off,
            latency_ms: 50,
            auto_lab: true,
            auto_next: true,
            status_msg: "Ready".to_string(),
            initialized: false,
        }
    }
}

impl RecorderWorkspaceState {
    pub fn on_enter(&mut self, project: Option<&VoiceProject>, selected_group: &str) {
        let (rec_list, from_an) = load_pitch_recommendations();
        self.recommended_pitches = rec_list;
        self.recommended_from_analyzer = from_an;
        self.output_devices = RecorderEngine::list_output_devices();
        if !self.initialized {
            self.initialized = true;
            self.input_devices = RecorderEngine::list_input_devices();
            let _ = self.engine.open_output_device(self.selected_output_device.as_deref());
            if let Err(e) = self.engine.open_input_device(None) {
                self.status_msg = format!("Mic unavailable: {e}");
            }
        } else {
            let _ = self.engine.open_output_device(self.selected_output_device.as_deref());
            if !self.engine.is_input_open() {
                let dev = self.selected_input_device.as_deref();
                if let Err(e) = self.engine.open_input_device(dev) {
                    self.status_msg = format!("Mic unavailable: {e}");
                }
            }
        }
        self.engine.set_input_gain_db(self.input_gain_db);
        if self.monitor_mode == MonitorAudioMode::BgmAndVoice {
            self.engine.set_voice_monitor(true, self.monitor_volume);
        }

        if let Some(proj) = project {
            if !self.is_custom_reclist {
                let target_b = BuiltinReclist::from_language_str(&proj.language);
                if target_b != self.builtin_reclist {
                    self.builtin_reclist = target_b;
                    self.reclist = target_b.load();
                    self.selected_idx = 0;
                }
            }
            if !selected_group.is_empty() {
                self.active_group = selected_group.to_string();
                self.sync_pitch_from_group(&self.active_group.clone());
            } else if let Some(first) = proj.groups_order.first() {
                self.active_group = first.clone();
                self.sync_pitch_from_group(&self.active_group.clone());
            }
        }
        self.refresh_recorded_map(project);
    }

    pub fn on_leave(&mut self) {
        self.engine.stop_all();
        self.phase = RecPhase::Idle;
        self.auto_phase_start = None;
        self.engine.set_voice_monitor(false, self.monitor_volume);
        self.engine.close_input();
    }

    pub fn set_output_device(&mut self, device: Option<&str>) {
        self.selected_output_device = device.map(|s| s.to_string());
        self.output_devices = RecorderEngine::list_output_devices();
        match self.engine.open_output_device(device) {
            Ok(()) => {
                self.status_msg = match device {
                    Some(name) => format!("Output: {name}"),
                    None => "Output: System Default".to_string(),
                };
            }
            Err(e) => self.status_msg = e,
        }
    }

    fn sync_pitch_from_group(&mut self, group: &str) {
        let trimmed = group.trim();
        let candidate = trimmed.rsplit('_').next().unwrap_or(trimmed);
        if let Some(norm) = normalize_pitch_input(candidate) {
            self.target_pitch = norm;
        }
    }

    fn current_output_dir(&self, project: Option<&VoiceProject>) -> Option<PathBuf> {
        if let Some(proj) = project {
            let grp = if self.active_group.is_empty() {
                "D4"
            } else {
                &self.active_group
            };
            Some(proj.root_dir.join(grp))
        } else {
            self.standalone_dir.clone()
        }
    }

    pub fn refresh_recorded_map(&mut self, project: Option<&VoiceProject>) {
        self.recorded_quality.clear();
        let Some(dir) = self.current_output_dir(project) else {
            return;
        };
        if !dir.is_dir() {
            return;
        }
        for entry in &self.reclist.entries {
            let wav = dir.join(format!("{}.wav", entry.name));
            if wav.is_file() {
                self.recorded_quality
                    .insert(entry.name.clone(), (TakeQuality::Clean, -12.0));
            }
        }
    }

    fn play_reference_tone(&mut self) {
        if self.engine.is_recording || self.engine.is_bgm_running {
            return;
        }
        let hz = note_name_to_hz(&self.target_pitch);
        let tone = synth_pitch_tone(hz, 0.85, SAMPLE_RATE as u32, self.bgm_volume * 0.65);
        self.engine.play_buffer(tone, SAMPLE_RATE as u32);
    }

    fn play_guide_pronounce_clip(&mut self) {
        if self.engine.is_recording || self.engine.is_bgm_running {
            return;
        }
        let Some(entry) = self.reclist.entries.get(self.selected_idx) else {
            return;
        };
        if let Some(path) = self.reclist.find_guide_audio(&entry.name) {
            match decode_audio_file_mono(&path) {
                Ok((mut samples, sr)) => {
                    for s in &mut samples {
                        *s = (*s * self.bgm_volume * 1.15).clamp(-0.98, 0.98);
                    }
                    self.engine.play_buffer(samples, sr);
                    self.status_msg = format!("Playing guide: {}", entry.name);
                }
                Err(e) => {
                    self.status_msg = format!("Guide audio error: {e}");
                }
            }
        } else {
            self.status_msg = "No guide_audio clip found for this take.".to_string();
        }
    }

    fn play_recorded_take(&mut self, project: Option<&VoiceProject>) {
        if self.engine.is_recording || self.engine.is_bgm_running {
            return;
        }
        let Some(dir) = self.current_output_dir(project) else {
            return;
        };
        let Some(entry) = self.reclist.entries.get(self.selected_idx) else {
            return;
        };
        let wav = dir.join(format!("{}.wav", entry.name));
        if !wav.is_file() {
            self.status_msg = "Take not recorded yet.".to_string();
            return;
        }
        match decode_audio_file_mono(&wav) {
            Ok((samples, sr)) => {
                self.last_take_wave = downsample_wave(&samples, 240);
                self.engine.play_buffer(samples, sr);
                self.status_msg = format!("Playing {}.wav", entry.name);
            }
            Err(e) => self.status_msg = format!("Playback error: {e}"),
        }
    }

    fn trigger_record_toggle(&mut self, project: Option<&VoiceProject>) {
        if self.engine.is_recording || self.engine.is_bgm_running {
            self.finish_and_save_current(project, true);
            return;
        }

        if self.current_output_dir(project).is_none() {
            if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                self.standalone_dir = Some(dir);
                self.refresh_recorded_map(project);
            } else {
                self.status_msg = "Select an output folder first.".to_string();
                return;
            }
        }

        if !self.engine.is_input_open() {
            let dev = self.selected_input_device.as_deref();
            if let Err(e) = self.engine.open_input_device(dev) {
                self.status_msg = format!("Mic error: {e}");
                return;
            }
        }

        // Update live voice monitor state
        let mon_on = self.monitor_mode == MonitorAudioMode::BgmAndVoice;
        self.engine.set_voice_monitor(mon_on, self.monitor_volume);

        // Determine guide playback & timing
        match self.rec_style {
            RecordingStyle::Manual => {
                self.start_manual_guide_audio();
                self.engine.begin_capture();
                self.status_msg = "Recording (Manual — press Space to stop)".to_string();
            }
            RecordingStyle::AutoBgm => {
                self.start_auto_bgm_sequence();
            }
        }
    }

    fn start_manual_guide_audio(&mut self) {
        let sr = SAMPLE_RATE as u32;
        match self.guide_mode {
            GuideAudioMode::NoBgm => {
                if self.metronome_enabled {
                    let mut buf = vec![0.0_f32; sr as usize * 12];
                    let beats = (12.0 * self.bpm / 60.0) as usize;
                    mix_metronome(&mut buf, sr, self.bpm, beats, 0, self.bgm_volume * 0.7);
                    self.engine.play_buffer(buf, sr);
                }
            }
            GuideAudioMode::GuideBgm => {
                if let Some((ref samples, bsr)) = self.custom_bgm_samples {
                    let mut out: Vec<f32> = samples
                        .iter()
                        .map(|&s| (s * self.bgm_volume).clamp(-0.98, 0.98))
                        .collect();
                    if self.metronome_enabled {
                        let dur = out.len() as f32 / bsr.max(1) as f32;
                        let beats = (dur * self.bpm / 60.0) as usize;
                        mix_metronome(&mut out, bsr, self.bpm, beats, 0, self.bgm_volume * 0.55);
                    }
                    self.engine.play_buffer(out, bsr);
                } else {
                    let hz = note_name_to_hz(&self.target_pitch);
                    let mut out = synth_pitch_tone(hz, 10.0, sr, self.bgm_volume * 0.40);
                    if self.metronome_enabled {
                        let beats = (10.0 * self.bpm / 60.0) as usize;
                        mix_metronome(&mut out, sr, self.bpm, beats, 0, self.bgm_volume * 0.65);
                    }
                    self.engine.play_buffer(out, sr);
                }
            }
            GuideAudioMode::GuidePronounce => {
                self.play_guide_pronounce_clip();
            }
        }
    }

    fn start_auto_bgm_sequence(&mut self) {
        let sr = SAMPLE_RATE as u32;
        self.engine.active_cue_sheet = None;
        self.engine.last_triggered_cue = 0;

        match self.guide_mode {
            GuideAudioMode::GuideBgm => {
                if let (Some((ref samples, bsr)), Some(ref cue)) =
                    (&self.custom_bgm_samples, &self.custom_cue_sheet)
                {
                    let mut out: Vec<f32> = samples
                        .iter()
                        .map(|&s| (s * self.bgm_volume).clamp(-0.98, 0.98))
                        .collect();
                    if self.metronome_enabled {
                        let dur = out.len() as f32 / (*bsr).max(1) as f32;
                        let beats = (dur * self.bpm / 60.0) as usize;
                        mix_metronome(&mut out, *bsr, self.bpm, beats, 0, self.bgm_volume * 0.5);
                    }
                    self.engine.play_buffer(out, *bsr);
                    self.engine.active_cue_sheet = Some(cue.clone());
                    self.engine.is_bgm_running = true;
                    self.engine.bgm_started_at = Some(Instant::now());
                    self.engine.active_cue_label = "Count-in".to_string();
                    self.status_msg = "Auto-BGM running (Cue Sheet)".to_string();
                    return;
                }
                let syl_beats = self
                    .reclist
                    .entries
                    .get(self.selected_idx)
                    .map(|e| e.syllable_count())
                    .unwrap_or(6);
                let hz = note_name_to_hz(&self.target_pitch);
                let (buf, rec_start, rec_stop, total_sec) = build_builtin_bgm(
                    hz,
                    self.bpm,
                    self.metronome_enabled,
                    syl_beats,
                    sr,
                    self.bgm_volume,
                );
                self.engine.play_buffer(buf, sr);
                self.engine.is_bgm_running = true;
                self.engine.bgm_started_at = Some(Instant::now());
                self.engine.builtin_rec_start_sec = (rec_start - 0.12).max(0.0);
                self.engine.builtin_rec_stop_sec = rec_stop + 0.35; // +350ms safe tail
                self.engine.builtin_total_sec = total_sec;
                self.engine.active_cue_label = "Count-in: 3".to_string();
                self.engine.active_count_in_num = Some(3);
                self.engine.active_syllable_idx = None;
                self.status_msg = format!("Count-in ({syl_beats} beats)...");
            }
            GuideAudioMode::GuidePronounce => {
                let effective_bpm = self.reclist.guide_audio_bpm.unwrap_or(self.bpm);
                let beat_sec = 60.0 / effective_bpm.clamp(60.0, 200.0) as f64;
                let syl_beats = self
                    .reclist
                    .entries
                    .get(self.selected_idx)
                    .map(|e| e.syllable_count())
                    .unwrap_or(6);
                let mut clip_44k_opt: Option<Vec<f32>> = None;
                if let Some(entry) = self.reclist.entries.get(self.selected_idx) {
                    if let Some(path) = self.reclist.find_guide_audio(&entry.name) {
                        if let Ok((clip, csr)) = decode_audio_file_mono(&path) {
                            let resamp = if csr != sr {
                                crate::dsp::resample_sinc_aa(&clip, csr, sr)
                            } else {
                                clip
                            };
                            clip_44k_opt = Some(resamp);
                        }
                    }
                }
                let clip_dur_sec = clip_44k_opt
                    .as_ref()
                    .map(|c| c.len() as f64 / sr as f64)
                    .unwrap_or(0.0);
                let sing_beats = (syl_beats + 1).max((clip_dur_sec / beat_sec).ceil() as usize);
                let lead_beats = match self.pronounce_timing {
                    PronounceTiming::LeadIn => 3usize.max((clip_dur_sec / beat_sec).ceil() as usize),
                    PronounceTiming::Overlay => 3usize,
                };
                let lead_sec = beat_sec * lead_beats as f64;
                let sing_sec = beat_sec * sing_beats as f64;
                let total_sec = lead_sec + sing_sec + 0.40;
                let mut buf = vec![0.0_f32; (total_sec * sr as f64).round() as usize];

                if let Some(clip_44k) = clip_44k_opt {
                    let start_off = match self.pronounce_timing {
                        PronounceTiming::LeadIn => 0usize,
                        PronounceTiming::Overlay => (lead_sec * sr as f64).round() as usize,
                    };
                    let clip_gain = match self.pronounce_timing {
                        PronounceTiming::LeadIn => self.bgm_volume * 1.0,
                        PronounceTiming::Overlay => self.bgm_volume * 0.55,
                    };
                    for (i, &s) in clip_44k.iter().enumerate() {
                        if start_off + i < buf.len() {
                            buf[start_off + i] =
                                (buf[start_off + i] + s * clip_gain).clamp(-0.98, 0.98);
                        }
                    }
                }
                if self.metronome_enabled {
                    mix_metronome(
                        &mut buf,
                        sr,
                        effective_bpm,
                        lead_beats + sing_beats,
                        lead_beats,
                        self.bgm_volume * 0.7,
                    );
                }

                self.engine.play_buffer(buf, sr);
                self.engine.is_bgm_running = true;
                self.engine.bgm_started_at = Some(Instant::now());
                self.engine.builtin_rec_start_sec = (lead_sec - 0.12).max(0.0);
                self.engine.builtin_rec_stop_sec = lead_sec + sing_sec + 0.35;
                self.engine.builtin_total_sec = total_sec;
                self.engine.active_cue_label = match self.pronounce_timing {
                    PronounceTiming::LeadIn => "Listen to Guide...".to_string(),
                    PronounceTiming::Overlay => "Count-in: 3".to_string(),
                };
                self.status_msg = "Guide Pronounce running...".to_string();
            }
            GuideAudioMode::NoBgm => {
                // Silent Auto-BGM with 4-beat count-in + syllable-matched capture + 1 sustain beat
                let beat_sec = 60.0 / self.bpm.clamp(60.0, 200.0) as f64;
                let syl_beats = self
                    .reclist
                    .entries
                    .get(self.selected_idx)
                    .map(|e| e.syllable_count())
                    .unwrap_or(6);
                let sing_beats = syl_beats + 1;
                let lead_sec = beat_sec * 3.0;
                let sing_sec = beat_sec * sing_beats as f64;
                let total_sec = lead_sec + sing_sec + 0.40;
                if self.metronome_enabled {
                    let mut buf = vec![0.0_f32; (total_sec * sr as f64).round() as usize];
                    mix_metronome(&mut buf, sr, self.bpm, 3 + sing_beats, 3, self.bgm_volume * 0.75);
                    self.engine.play_buffer(buf, sr);
                }
                self.engine.is_bgm_running = true;
                self.engine.bgm_started_at = Some(Instant::now());
                self.engine.builtin_rec_start_sec = (lead_sec - 0.12).max(0.0);
                self.engine.builtin_rec_stop_sec = lead_sec + sing_sec + 0.35;
                self.engine.builtin_total_sec = total_sec;
                self.engine.active_cue_label = "Count-in: 3".to_string();
                self.engine.active_count_in_num = Some(3);
                self.engine.active_syllable_idx = None;
                self.status_msg = format!("Count-in ({syl_beats} beats)...");
            }
        }
    }

    fn poll_auto_bgm(&mut self, project: Option<&VoiceProject>) {
        if !self.engine.is_bgm_running {
            return;
        }
        let Some(started) = self.engine.bgm_started_at else {
            return;
        };
        let elapsed = started.elapsed().as_secs_f64();

        // Cue-sheet driven timing
        if let Some(cue) = self.engine.active_cue_sheet.clone() {
            let mut should_start = false;
            let mut should_stop = false;
            let mut should_save_next = false;
            let mut label_update: Option<String> = None;

            for (i, ev) in cue.events.iter().enumerate() {
                if i < self.engine.last_triggered_cue {
                    continue;
                }
                if elapsed >= ev.time_sec {
                    self.engine.last_triggered_cue = i + 1;
                    if !ev.label.is_empty() {
                        label_update = Some(ev.label.clone());
                    }
                    if ev.start_rec {
                        should_start = true;
                    }
                    if ev.stop_rec {
                        should_stop = true;
                    }
                    if ev.save_and_next {
                        should_save_next = true;
                    }
                }
            }
            if let Some(lbl) = label_update {
                self.engine.active_cue_label = lbl;
            }
            if should_start && !self.engine.is_recording {
                self.engine.begin_capture();
                self.status_msg = "Recording...".to_string();
            }
            if should_stop && self.engine.is_recording {
                self.finish_and_save_current(project, false);
            }
            if should_save_next {
                if self.engine.is_recording {
                    self.finish_and_save_current(project, false);
                }
                self.engine.stop_bgm();
                if self.auto_next {
                    self.advance_next_take();
                }
            }
            return;
        }

        // Built-in / Guide Pronounce timing with live per-beat syllable cue
        let active_bpm = if self.guide_mode == GuideAudioMode::GuidePronounce {
            self.reclist.guide_audio_bpm.unwrap_or(self.bpm)
        } else {
            self.bpm
        };
        let beat_sec = 60.0 / active_bpm.clamp(60.0, 200.0) as f64;
        let sing_zero_sec = self.engine.builtin_rec_start_sec + 0.12;

        if !self.engine.is_recording {
            if elapsed >= self.engine.builtin_rec_start_sec {
                self.engine.begin_capture();
                self.engine.active_count_in_num = None;
                self.status_msg = "Recording...".to_string();
            } else {
                let rem_beats = ((sing_zero_sec - elapsed) / beat_sec).ceil() as i32;
                self.engine.active_syllable_idx = None;
                let is_lead_in = self.guide_mode == GuideAudioMode::GuidePronounce
                    && self.pronounce_timing == PronounceTiming::LeadIn;
                if is_lead_in && rem_beats > 3 {
                    self.engine.active_count_in_num = None;
                    self.engine.active_cue_label = "Listen to Guide...".to_string();
                } else {
                    let count_num = rem_beats.clamp(1, 3) as u8;
                    self.engine.active_count_in_num = Some(count_num);
                    self.engine.active_cue_label = format!("Count-in: {count_num}");
                }
            }
        }
        if self.engine.is_recording {
            if elapsed >= self.engine.builtin_rec_stop_sec {
                self.finish_and_save_current(project, true);
            } else if elapsed >= sing_zero_sec {
                self.engine.active_count_in_num = None;
                let sing_beat = ((elapsed - sing_zero_sec) / beat_sec).floor() as usize;
                let toks = self
                    .reclist
                    .entries
                    .get(self.selected_idx)
                    .map(|e| e.syllable_tokens())
                    .unwrap_or_default();
                if sing_beat < toks.len() {
                    self.engine.active_syllable_idx = Some(sing_beat);
                    self.engine.active_cue_label =
                        format!("Sing: {}  ({} / {})", toks[sing_beat], sing_beat + 1, toks.len());
                } else {
                    self.engine.active_syllable_idx = None;
                    self.engine.active_cue_label = "Hold / Release...".to_string();
                }
            } else {
                self.engine.active_count_in_num = Some(1);
                self.engine.active_syllable_idx = None;
                self.engine.active_cue_label = "Count-in: 1".to_string();
            }
        }
    }

    fn finish_and_save_current(&mut self, project: Option<&VoiceProject>, stop_bgm: bool) {
        let was_recording = self.engine.is_recording;
        if stop_bgm {
            self.engine.stop_bgm();
        }
        if !was_recording {
            self.status_msg = "Stopped".to_string();
            return;
        }

        let trim_ms = if self.rec_style == RecordingStyle::AutoBgm {
            self.latency_ms
        } else {
            0
        };
        let samples = self
            .engine
            .finish_capture_and_process(trim_ms, self.denoiser);

        if samples.len() < 400 {
            self.status_msg = "Take too short — not saved.".to_string();
            return;
        }

        let Some(dir) = self.current_output_dir(project) else {
            return;
        };
        let Some(entry) = self.reclist.entries.get(self.selected_idx).cloned() else {
            return;
        };

        let wav_path = dir.join(format!("{}.wav", entry.name));
        let lab_path = wav_path.with_extension("lab");
        let prev_wav_bytes = fs::read(&wav_path).ok();
        let prev_lab_bytes = fs::read(&lab_path).ok();

        let (qc, peak_db) = evaluate_take_quality(&samples, SAMPLE_RATE as u32);
        self.last_take_wave = downsample_wave(&samples, 240);

        match save_wav_44k_mono(&wav_path, &samples) {
            Ok(()) => {
                if self.auto_lab && !entry.phonemes.is_empty() {
                    let dur_sec = samples.len() as f64 / SAMPLE_RATE as f64;
                    let _ = write_starter_lab(&wav_path, &entry.phonemes, dur_sec);
                }
                self.undo_stack.push(UndoTakeBackup {
                    take_name: entry.name.clone(),
                    wav_path,
                    prev_wav_bytes,
                    prev_lab_bytes,
                });
                if self.undo_stack.len() > 30 {
                    self.undo_stack.remove(0);
                }
                self.recorded_quality
                    .insert(entry.name.clone(), (qc, peak_db));
                if project.is_some() {
                    self.project_modified = true;
                }
                self.status_msg = format!(
                    "Saved {}.wav ({}, {:.1} dB)",
                    entry.name,
                    qc.label(),
                    peak_db
                );
                if self.auto_next && stop_bgm {
                    self.advance_next_take();
                }
            }
            Err(e) => {
                self.status_msg = format!("Save error: {e}");
            }
        }
    }

    fn advance_next_take(&mut self) {
        let len = self.reclist.entries.len();
        if self.filter_missing_only {
            for idx in (self.selected_idx + 1)..len {
                let name = &self.reclist.entries[idx].name;
                if !self.recorded_quality.contains_key(name) {
                    self.selected_idx = idx;
                    self.last_take_wave.clear();
                    return;
                }
            }
        }
        if self.selected_idx + 1 < len {
            self.selected_idx += 1;
            self.last_take_wave.clear();
        }
    }

    fn undo_last_take(&mut self, project: Option<&VoiceProject>) {
        let Some(backup) = self.undo_stack.pop() else {
            return;
        };
        self.last_take_wave.clear();
        if let Some(bytes) = backup.prev_wav_bytes {
            let _ = fs::write(&backup.wav_path, bytes);
            if let Ok((samples, sr)) = decode_audio_file_mono(&backup.wav_path) {
                let (qc, db) = evaluate_take_quality(&samples, sr);
                self.recorded_quality.insert(backup.take_name.clone(), (qc, db));
                self.last_take_wave = downsample_wave(&samples, 240);
            }
        } else {
            let _ = fs::remove_file(&backup.wav_path);
            self.recorded_quality.remove(&backup.take_name);
        }
        let lab_path = backup.wav_path.with_extension("lab");
        if let Some(lbytes) = backup.prev_lab_bytes {
            let _ = fs::write(&lab_path, lbytes);
        } else if !backup.wav_path.is_file() {
            let _ = fs::remove_file(&lab_path);
        }
        if project.is_some() {
            self.project_modified = true;
        }
        self.status_msg = format!("Undid retake: {}", backup.take_name);
    }

    fn load_custom_bgm_file(&mut self, path: PathBuf) {
        match decode_audio_file_mono(&path) {
            Ok((samples, sr)) => {
                let cue_path = path.with_extension("txt");
                let cue = if cue_path.is_file() {
                    parse_cue_sheet(&cue_path, sr).ok()
                } else {
                    None
                };
                let cue_note = if cue.is_some() {
                    " (+ cue sheet)"
                } else {
                    ""
                };
                let fname = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("custom")
                    .to_string();
                self.custom_bgm_path = Some(path);
                self.custom_bgm_samples = Some((samples, sr));
                self.custom_cue_sheet = cue;
                self.guide_mode = GuideAudioMode::GuideBgm;
                self.status_msg = format!("Loaded BGM: {fname}{cue_note}");
            }
            Err(e) => {
                self.status_msg = format!("Failed to load BGM: {e}");
            }
        }
    }

    pub fn show_ui(
        &mut self,
        ctx: &egui::Context,
        project: Option<&VoiceProject>,
    ) -> RecorderAction {
        let mut action = RecorderAction::None;

        self.poll_auto_bgm(project);
        if self.engine.is_input_open() || self.engine.is_recording || self.engine.is_bgm_running {
            ctx.request_repaint();
        }

        // Mouse-free keyboard shortcuts (only when not typing in search/inputs or modal)
        if !ctx.wants_keyboard_input() && !self.show_new_group_popup {
            if ctx.input(|i| i.key_pressed(Key::Space)) {
                self.trigger_record_toggle(project);
            } else if ctx.input(|i| i.key_pressed(Key::P)) {
                self.play_recorded_take(project);
            } else if ctx.input(|i| i.key_pressed(Key::L)) {
                self.play_guide_pronounce_clip();
            } else if ctx.input(|i| i.key_pressed(Key::T)) {
                self.play_reference_tone();
            } else if ctx.input(|i| i.key_pressed(Key::ArrowUp)) {
                self.engine.stop_all();
                let next = self.selected_idx.saturating_sub(1);
                if next != self.selected_idx {
                    self.selected_idx = next;
                    self.last_take_wave.clear();
                }
            } else if ctx.input(|i| i.key_pressed(Key::ArrowDown)) {
                self.engine.stop_all();
                if self.selected_idx + 1 < self.reclist.entries.len() {
                    self.selected_idx += 1;
                    self.last_take_wave.clear();
                }
            } else if ctx.input(|i| i.modifiers.command && i.key_pressed(Key::Z)) {
                self.undo_last_take(project);
            }
        }

        // 1. TOP RECORDING BAR
        egui::TopBottomPanel::top("recorder_top_bar")
            .exact_height(38.0_f32)
            .show(ctx, |ui| {
                ui.spacing_mut().interact_size.y = 24.0_f32;
                ui.horizontal_centered(|ui| {
                    ui.spacing_mut().interact_size.y = 24.0_f32;
                    if ui.button("← Back to Editor").clicked() {
                        self.on_leave();
                        let reload = self.project_modified;
                        self.project_modified = false;
                        action = RecorderAction::BackToEditor {
                            reload_project: reload,
                        };
                    }
                    ui.separator();

                    // Group / Output Folder selector
                    if let Some(proj) = project {
                        ui.label(RichText::new("Group:").color(Color32::from_rgb(170, 170, 170)));
                        let cur_g = self.active_group.clone();
                        egui::ComboBox::from_id_salt("rec_group_combo")
                            .selected_text(&cur_g)
                            .width(96.0)
                            .show_ui(ui, |ui| {
                                for g in &proj.groups_order {
                                    if ui.selectable_label(&self.active_group == g, g).clicked() {
                                        self.engine.stop_all();
                                        self.phase = RecPhase::Idle;
                                        self.auto_phase_start = None;
                                        self.active_group = g.clone();
                                        self.last_take_wave.clear();
                                        self.sync_pitch_from_group(g);
                                        self.refresh_recorded_map(project);
                                    }
                                }
                            });
                        if ui.button("+").on_hover_text("New Group").clicked() {
                            self.show_new_group_popup = true;
                        }
                    } else {
                        let folder_lbl = self
                            .standalone_dir
                            .as_ref()
                            .and_then(|p| p.file_name())
                            .and_then(|s| s.to_str())
                            .map(|s| format!("Folder: {s}"))
                            .unwrap_or_else(|| "Output Folder...".to_string());
                        if ui.button(folder_lbl).clicked() {
                            if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                                self.engine.stop_all();
                                self.phase = RecPhase::Idle;
                                self.auto_phase_start = None;
                                self.standalone_dir = Some(dir);
                                self.last_take_wave.clear();
                                self.refresh_recorded_map(project);
                            }
                        }
                    }

                    ui.separator();

                    // Reclist selector (9 Built-in Defaults + Load Custom)
                    ui.label(RichText::new("Reclist:").color(Color32::from_rgb(170, 170, 170)));
                    let rec_label = if self.is_custom_reclist {
                        format!("{} (Custom)", self.reclist.name)
                    } else {
                        format!("{} ({})", self.builtin_reclist.label(), self.reclist.entries.len())
                    };
                    egui::ComboBox::from_id_salt("rec_reclist_combo")
                        .selected_text(rec_label)
                        .width(135.0)
                        .show_ui(ui, |ui| {
                            for b in BuiltinReclist::ALL {
                                let sel = !self.is_custom_reclist && self.builtin_reclist == b;
                                if ui.selectable_label(sel, b.label()).clicked() {
                                    self.engine.stop_all();
                                    self.phase = RecPhase::Idle;
                                    self.auto_phase_start = None;
                                    self.builtin_reclist = b;
                                    self.is_custom_reclist = false;
                                    self.reclist = b.load();
                                    self.selected_idx = 0;
                                    self.last_take_wave.clear();
                                    self.refresh_recorded_map(project);
                                }
                            }
                            ui.separator();
                            if ui.button("Load Custom Folder...").clicked() {
                                if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                                    match load_custom_reclist_dir(&dir) {
                                        Ok(pack) => {
                                            self.engine.stop_all();
                                            self.phase = RecPhase::Idle;
                                            self.auto_phase_start = None;
                                            self.reclist = pack;
                                            self.is_custom_reclist = true;
                                            self.selected_idx = 0;
                                            self.last_take_wave.clear();
                                            self.refresh_recorded_map(project);
                                            self.status_msg = format!(
                                                "Loaded custom reclist ({} takes)",
                                                self.reclist.entries.len()
                                            );
                                        }
                                        Err(e) => self.status_msg = e,
                                    }
                                }
                            }
                        });

                    ui.separator();

                    // Target Pitch (user chooses any pitch; Silica highlights recommended sweet spots)
                    ui.label(RichText::new("Pitch:").color(Color32::from_rgb(170, 170, 170)));
                    egui::ComboBox::from_id_salt("rec_pitch_combo")
                        .selected_text(&self.target_pitch)
                        .width(68.0_f32)
                        .show_ui(ui, |ui| {
                            ui.horizontal(|ui| {
                                let te = ui.add(
                                    egui::TextEdit::singleline(&mut self.custom_pitch_draft)
                                        .hint_text("e.g. E3, C#5")
                                        .desired_width(78.0_f32),
                                );
                                let enter = te.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                                if ui.small_button("Set").clicked() || enter {
                                    if let Some(norm) = normalize_pitch_input(&self.custom_pitch_draft) {
                                        self.target_pitch = norm;
                                        self.custom_pitch_draft.clear();
                                    }
                                }
                            });
                            ui.separator();
                            let rec_hdr = if self.recommended_from_analyzer {
                                "Recommended (Analyzed)"
                            } else {
                                "Suggested"
                            };
                            ui.label(
                                RichText::new(rec_hdr)
                                    .small()
                                    .color(Color32::from_rgb(144, 238, 145)),
                            );
                            let recs = self.recommended_pitches.clone();
                            for rp in &recs {
                                let sel = self.target_pitch.eq_ignore_ascii_case(rp);
                                if ui
                                    .selectable_label(
                                        sel,
                                        RichText::new(format!("★ {rp}")).color(Color32::from_rgb(144, 238, 145)),
                                    )
                                    .clicked()
                                {
                                    self.target_pitch = rp.clone();
                                }
                            }
                            ui.separator();
                            ui.label(RichText::new("All Pitches (C2 – C6)").small().weak());
                            egui::ScrollArea::vertical()
                                .max_height(210.0_f32)
                                .show(ui, |ui| {
                                    for midi in 36..=84 {
                                        let note = midi_to_note_name(midi);
                                        let sel = self.target_pitch.eq_ignore_ascii_case(&note);
                                        if ui.selectable_label(sel, &note).clicked() {
                                            self.target_pitch = note;
                                        }
                                    }
                                });
                        });
                    if ui.button("♪ Tone").on_hover_text("Play reference pitch (T)").clicked() {
                        self.play_reference_tone();
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let set_btn = if self.show_settings {
                            RichText::new("Settings ▸").strong().color(Color32::from_rgb(144, 238, 145))
                        } else {
                            RichText::new("Settings")
                        };
                        if ui.button(set_btn).clicked() {
                            self.show_settings = !self.show_settings;
                        }
                    });
                });
            });

        // 2. OPTIONAL RIGHT SETTINGS DRAWER
        if self.show_settings {
            egui::SidePanel::right("recorder_settings_panel")
                .exact_width(290.0)
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        ui.add_space(4.0);
                        ui.label(RichText::new("Recording Settings").strong().size(14.0));
                        ui.separator();

                        // Input Mic
                        ui.label(RichText::new("Input Mic").strong());
                        let mic_lbl = self
                            .selected_input_device
                            .as_deref()
                            .unwrap_or("System Default")
                            .to_string();
                        ui.horizontal(|ui| {
                            egui::ComboBox::from_id_salt("rec_mic_combo")
                                .selected_text(mic_lbl)
                                .width(200.0)
                                .show_ui(ui, |ui| {
                                    if ui
                                        .selectable_label(self.selected_input_device.is_none(), "System Default")
                                        .clicked()
                                    {
                                        self.selected_input_device = None;
                                        if let Err(e) = self.engine.open_input_device(None) {
                                            self.status_msg = e;
                                        }
                                    }
                                    let devs = self.input_devices.clone();
                                    for d in devs {
                                        let sel = self.selected_input_device.as_deref() == Some(d.as_str());
                                        if ui.selectable_label(sel, &d).clicked() {
                                            self.selected_input_device = Some(d.clone());
                                            match self.engine.open_input_device(Some(&d)) {
                                                Ok(()) => {
                                                    if crate::phone_mic::is_phone_usb_label(&d) {
                                                        self.status_msg = "Phone (USB) ready — tap 'Connect Mic' on your phone.".to_string();
                                                    } else {
                                                        self.status_msg = format!("Input mic: {d}");
                                                    }
                                                }
                                                Err(e) => self.status_msg = e,
                                            }
                                        }
                                    }
                                });
                            if ui.button("↻").on_hover_text("Refresh input devices").clicked() {
                                self.input_devices = RecorderEngine::list_input_devices();
                            }
                        });
                        if let Some((connected, port)) = self.engine.phone_usb_status() {
                            if connected {
                                ui.label(
                                    RichText::new(format!("Phone USB Mic connected (port {port})"))
                                        .small()
                                        .color(Color32::from_rgb(144, 238, 145)),
                                );
                            } else {
                                ui.label(
                                    RichText::new("Waiting for phone — tap 'Connect Mic' on screen")
                                        .small()
                                        .color(Color32::from_rgb(230, 184, 76)),
                                );
                            }
                        }

                        if ui
                            .add(
                                egui::Slider::new(&mut self.input_gain_db, -6.0_f32..=18.0_f32)
                                    .suffix(" dB")
                                    .text("Mic Gain"),
                            )
                            .changed()
                        {
                            self.engine.set_input_gain_db(self.input_gain_db);
                        }

                        // Output Device (Headphones / Bluetooth TWS / Speakers)
                        ui.add_space(6.0_f32);
                        ui.label(RichText::new("Output Device").strong());
                        let out_lbl = self
                            .selected_output_device
                            .as_deref()
                            .unwrap_or("System Default")
                            .to_string();
                        ui.horizontal(|ui| {
                            egui::ComboBox::from_id_salt("rec_out_combo")
                                .selected_text(out_lbl)
                                .width(200.0_f32)
                                .show_ui(ui, |ui| {
                                    if ui
                                        .selectable_label(self.selected_output_device.is_none(), "System Default")
                                        .clicked()
                                    {
                                        self.selected_output_device = None;
                                        match self.engine.open_output_device(None) {
                                            Ok(()) => {
                                                self.status_msg = "Output: System Default".to_string();
                                                action = RecorderAction::OutputDeviceChanged(None);
                                            }
                                            Err(e) => self.status_msg = e,
                                        }
                                    }
                                    let outs = self.output_devices.clone();
                                    for o in outs {
                                        let sel = self.selected_output_device.as_deref() == Some(o.as_str());
                                        if ui.selectable_label(sel, &o).clicked() {
                                            self.selected_output_device = Some(o.clone());
                                            match self.engine.open_output_device(Some(&o)) {
                                                Ok(()) => {
                                                    self.status_msg = format!("Output: {o}");
                                                    action = RecorderAction::OutputDeviceChanged(Some(o.clone()));
                                                }
                                                Err(e) => self.status_msg = e,
                                            }
                                        }
                                    }
                                });
                            if ui
                                .button("↻")
                                .on_hover_text("Refresh & reconnect output device (use after connecting Bluetooth TWS)")
                                .clicked()
                            {
                                self.output_devices = RecorderEngine::list_output_devices();
                                let cur = self.selected_output_device.as_deref();
                                match self.engine.open_output_device(cur) {
                                    Ok(()) => self.status_msg = "Output audio device refreshed.".to_string(),
                                    Err(e) => self.status_msg = e,
                                }
                            }
                        });

                        ui.add_space(8.0);
                        ui.label(RichText::new("Recording Style").strong());
                        ui.horizontal(|ui| {
                            ui.selectable_value(&mut self.rec_style, RecordingStyle::AutoBgm, "Auto-BGM");
                            ui.selectable_value(&mut self.rec_style, RecordingStyle::Manual, "Manual");
                        });

                        ui.add_space(8.0);
                        ui.label(RichText::new("Guide Audio").strong());
                        ui.horizontal(|ui| {
                            ui.selectable_value(&mut self.guide_mode, GuideAudioMode::NoBgm, "No BGM");
                            ui.selectable_value(&mut self.guide_mode, GuideAudioMode::GuideBgm, "Guide BGM");
                            ui.selectable_value(
                                &mut self.guide_mode,
                                GuideAudioMode::GuidePronounce,
                                "Guide Pronounce",
                            );
                        });

                        if self.guide_mode == GuideAudioMode::GuideBgm {
                            ui.horizontal(|ui| {
                                if ui.button("Load Custom BGM...").clicked() {
                                    if let Some(p) = rfd::FileDialog::new()
                                        .add_filter("Audio", &["wav", "mp3", "ogg"])
                                        .pick_file()
                                    {
                                        self.load_custom_bgm_file(p);
                                    }
                                }
                                if self.custom_bgm_path.is_some() && ui.button("Reset").clicked() {
                                    self.custom_bgm_path = None;
                                    self.custom_bgm_samples = None;
                                    self.custom_cue_sheet = None;
                                }
                            });
                            if let Some(ref p) = self.custom_bgm_path {
                                let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("Custom");
                                let cue_s = if self.custom_cue_sheet.is_some() {
                                    " + cue .txt"
                                } else {
                                    ""
                                };
                                ui.label(
                                    RichText::new(format!("Active: {name}{cue_s}"))
                                        .small()
                                        .color(Color32::from_rgb(144, 238, 145)),
                                );
                            }
                        } else if self.guide_mode == GuideAudioMode::GuidePronounce {
                            ui.horizontal(|ui| {
                                ui.label("Timing:");
                                ui.selectable_value(
                                    &mut self.pronounce_timing,
                                    PronounceTiming::LeadIn,
                                    "Lead-In",
                                );
                                ui.selectable_value(
                                    &mut self.pronounce_timing,
                                    PronounceTiming::Overlay,
                                    "Overlay",
                                );
                            });
                            if self.reclist.guide_audio_dir.is_none() {
                                ui.label(
                                    RichText::new("No guide_audio/ folder found for current reclist.")
                                        .small()
                                        .color(Color32::from_rgb(230, 184, 76)),
                                );
                            }
                        }

                        ui.add_space(6.0);
                        ui.checkbox(&mut self.metronome_enabled, "Metronome");
                        ui.add(egui::Slider::new(&mut self.bpm, 60.0..=200.0).text("BPM"));
                        ui.add(egui::Slider::new(&mut self.bgm_volume, 0.0..=1.0).text("Guide Vol"));

                        ui.separator();
                        ui.label(RichText::new("Monitoring").strong());
                        let prev_mon = self.monitor_mode;
                        ui.horizontal(|ui| {
                            ui.selectable_value(
                                &mut self.monitor_mode,
                                MonitorAudioMode::BgmOnly,
                                "BGM Only",
                            );
                            ui.selectable_value(
                                &mut self.monitor_mode,
                                MonitorAudioMode::BgmAndVoice,
                                "BGM + Voice",
                            );
                        });
                        if self.monitor_mode == MonitorAudioMode::BgmAndVoice {
                            let changed = ui
                                .add(
                                    egui::Slider::new(&mut self.monitor_volume, 0.0..=1.2)
                                        .text("Voice Vol"),
                                )
                                .changed();
                            ui.label(
                                RichText::new("Use headphones / Bluetooth TWS Stereo (with Phone USB or PC mic) to avoid feedback or HFP muting.")
                                    .small()
                                    .color(Color32::from_rgb(230, 184, 76)),
                            );
                            if prev_mon != self.monitor_mode || changed {
                                self.engine.set_voice_monitor(true, self.monitor_volume);
                            }
                        } else if prev_mon != self.monitor_mode {
                            self.engine.set_voice_monitor(false, self.monitor_volume);
                        }

                        ui.add_space(6.0);
                        ui.label(RichText::new("Denoiser").strong());
                        ui.horizontal(|ui| {
                            ui.selectable_value(&mut self.denoiser, DenoiserMode::Off, "Off");
                            ui.selectable_value(&mut self.denoiser, DenoiserMode::Light, "Light");
                            ui.selectable_value(&mut self.denoiser, DenoiserMode::Medium, "Medium");
                        });

                        ui.add_space(6.0);
                        ui.label(RichText::new("Visuals").strong());
                        ui.horizontal(|ui| {
                            ui.selectable_value(&mut self.visuals, MonitorVisuals::VuOnly, "VU Meter");
                            ui.selectable_value(&mut self.visuals, MonitorVisuals::WaveformOnly, "Waveform");
                            ui.selectable_value(&mut self.visuals, MonitorVisuals::Both, "Both");
                        });

                        ui.add_space(6.0);
                        ui.add(egui::Slider::new(&mut self.latency_ms, 0..=150).text("Latency (ms)"));
                        ui.checkbox(&mut self.auto_lab, "Auto .lab");
                        ui.checkbox(&mut self.auto_next, "Auto-Next");
                    });
                });
        }

        // 3. LEFT PANEL: TAKE LIST
        egui::SidePanel::left("recorder_take_list")
            .resizable(true)
            .default_width(250.0_f32)
            .width_range(200.0_f32..=360.0_f32)
            .show(ctx, |ui| {
                ui.add_space(4.0);
                let total = self.reclist.entries.len();
                let done = self.recorded_quality.len();
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Takes").strong());
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!("{done} / {total}"))
                                .monospace()
                                .color(Color32::from_rgb(144, 238, 145)),
                        );
                    });
                });
                let prog = if total > 0 {
                    done as f32 / total as f32
                } else {
                    0.0
                };
                ui.add(egui::ProgressBar::new(prog).desired_height(6.0));
                ui.add_space(4.0);

                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut self.search_query)
                            .hint_text("Filter...")
                            .desired_width(160.0),
                    );
                    let flbl = if self.filter_missing_only { "Missing" } else { "All" };
                    if ui.button(flbl).clicked() {
                        self.filter_missing_only = !self.filter_missing_only;
                    }
                });
                ui.separator();

                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        let max_chars = ((ui.available_width() - 48.0_f32) / 7.5_f32)
                            .floor()
                            .max(10.0_f32) as usize;
                        let q = self.search_query.to_lowercase();
                        for (idx, entry) in self.reclist.entries.iter().enumerate() {
                            let qc_opt = self.recorded_quality.get(&entry.name).copied();
                            if self.filter_missing_only && qc_opt.is_some() {
                                continue;
                            }
                            if !q.is_empty() && !entry.name.to_lowercase().contains(&q) {
                                continue;
                            }
                            let selected = idx == self.selected_idx;
                            let (badge, bcol) = match qc_opt {
                                Some((TakeQuality::Clean, _)) => ("✓", Color32::from_rgb(144, 238, 145)),
                                Some((TakeQuality::Clipped, _)) => ("Clip", Color32::from_rgb(235, 90, 90)),
                                Some((TakeQuality::TooQuiet, _)) => ("Low", Color32::from_rgb(230, 184, 76)),
                                Some((TakeQuality::Cutoff, _)) => ("Cut", Color32::from_rgb(230, 184, 76)),
                                None => ("○", Color32::from_rgb(100, 100, 100)),
                            };

                            let char_count = entry.name.chars().count();
                            let truncated = char_count > max_chars;
                            let display_name = if truncated {
                                let mut s: String = entry.name.chars().take(max_chars.saturating_sub(1)).collect();
                                s.push('…');
                                s
                            } else {
                                entry.name.clone()
                            };

                            ui.horizontal(|ui| {
                                let mut resp = ui.selectable_label(
                                    selected,
                                    RichText::new(&display_name).monospace().size(12.0_f32),
                                );
                                if truncated {
                                    resp = resp.on_hover_text(&entry.name);
                                }
                                if resp.clicked() {
                                    self.engine.stop_all();
                                    if self.selected_idx != idx {
                                        self.selected_idx = idx;
                                        self.last_take_wave.clear();
                                    }
                                }
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    ui.label(RichText::new(badge).small().color(bcol));
                                });
                            });
                        }
                    });
            });

        // 4. BOTTOM STATUS BAR
        egui::TopBottomPanel::bottom("recorder_status_bar")
            .exact_height(24.0)
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.label(RichText::new(&self.status_msg).small());
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new("Space: Rec/Stop  |  P: Play  |  L: Guide  |  T: Tone  |  ↑/↓: Take  |  Ctrl+Z: Undo")
                                .small()
                                .color(Color32::from_rgb(140, 140, 140)),
                        );
                    });
                });
            });

        // 5. CENTER STAGE
        egui::CentralPanel::default().show(ctx, |ui| {
            let meter = self.engine.meter_snapshot();

            // Active configuration summary row
            ui.horizontal(|ui| {
                let style_s = match self.rec_style {
                    RecordingStyle::AutoBgm => "Auto-BGM",
                    RecordingStyle::Manual => "Manual",
                };
                let guide_s = match self.guide_mode {
                    GuideAudioMode::NoBgm => "No BGM",
                    GuideAudioMode::GuideBgm => "Guide BGM",
                    GuideAudioMode::GuidePronounce => "Guide Pronounce",
                };
                let met_s = if self.metronome_enabled {
                    format!("Metronome ({:.0} BPM)", self.bpm)
                } else {
                    "Metronome Off".to_string()
                };
                ui.label(
                    RichText::new(format!("{style_s}  •  {guide_s}  •  {met_s}"))
                        .small()
                        .color(Color32::from_rgb(165, 165, 165)),
                );
                if !self.engine.active_cue_label.is_empty() {
                    ui.separator();
                    ui.label(
                        RichText::new(&self.engine.active_cue_label)
                            .strong()
                            .color(if self.engine.is_recording {
                                Color32::from_rgb(235, 95, 95)
                            } else {
                                Color32::from_rgb(144, 238, 145)
                            }),
                    );
                }
            });

            ui.add_space(10.0);

            // Giant Prompt Card
            egui::Frame::none()
                .fill(Color32::from_rgb(0x1B, 0x1B, 0x1B))
                .stroke(Stroke::new(
                    if self.engine.is_recording || self.engine.active_count_in_num.is_some() {
                        2.0_f32
                    } else {
                        1.0_f32
                    },
                    if self.engine.active_count_in_num.is_some() {
                        Color32::from_rgb(230, 184, 76)
                    } else if self.engine.is_recording {
                        Color32::from_rgb(220, 75, 75)
                    } else {
                        Color32::from_rgb(0x38, 0x38, 0x38)
                    },
                ))
                .rounding(Rounding::same(6.0))
                .inner_margin(egui::Margin::symmetric(20.0, 26.0))
                .show(ui, |ui| {
                    ui.vertical_centered(|ui| {
                        let total = self.reclist.entries.len().max(1);
                        let entry = self.reclist.entries.get(self.selected_idx);
                        let is_rec_done = entry
                            .and_then(|e| self.recorded_quality.get(&e.name))
                            .copied();
                        let status_hdr = match is_rec_done {
                            Some((qc, db)) => format!(
                                "Take {} of {}  •  Recorded ({}, {:.1} dB)",
                                self.selected_idx + 1,
                                total,
                                qc.label(),
                                db
                            ),
                            None => format!("Take {} of {}  •  Not Recorded", self.selected_idx + 1, total),
                        };
                        ui.label(
                            RichText::new(status_hdr)
                                .small()
                                .color(Color32::from_rgb(160, 160, 160)),
                        );
                        ui.add_space(10.0);

                        if let Some(e) = entry {
                            ui.label(
                                RichText::new(&e.name)
                                    .font(FontId::monospace(36.0))
                                    .strong()
                                    .color(Color32::WHITE),
                            );
                            if !e.reading.is_empty() && e.reading != e.name {
                                ui.add_space(6.0);
                                ui.label(
                                    RichText::new(&e.reading)
                                        .size(18.0)
                                        .color(Color32::from_rgb(144, 238, 145)),
                                );
                            }
                            if !e.note.is_empty() {
                                ui.add_space(4.0);
                                ui.label(
                                    RichText::new(&e.note)
                                        .size(13.0)
                                        .color(Color32::from_rgb(175, 175, 175)),
                                );
                            }

                            // Visual 3 - 2 - 1 Count-In & Live Syllable Beat Bar
                            if let Some(cnt) = self.engine.active_count_in_num {
                                ui.add_space(14.0_f32);
                                ui.horizontal(|ui| {
                                    let row_w = 3.0_f32 * 52.0_f32 + 2.0_f32 * 10.0_f32;
                                    let pad = ((ui.available_width() - row_w) * 0.5_f32).max(0.0_f32);
                                    ui.add_space(pad);
                                    for num in [3u8, 2u8, 1u8] {
                                        let active = cnt == num;
                                        let passed = cnt < num;
                                        let bg = if active {
                                            if num == 1 {
                                                Color32::from_rgb(0x2E, 0x62, 0x3B)
                                            } else {
                                                Color32::from_rgb(0x6B, 0x52, 0x1E)
                                            }
                                        } else if passed {
                                            Color32::from_rgb(0x26, 0x26, 0x26)
                                        } else {
                                            Color32::from_rgb(0x16, 0x16, 0x16)
                                        };
                                        let fg = if active {
                                            if num == 1 {
                                                Color32::from_rgb(144, 238, 145)
                                            } else {
                                                Color32::from_rgb(255, 220, 120)
                                            }
                                        } else {
                                            Color32::from_rgb(110, 110, 110)
                                        };
                                        let border = if active { fg } else { Color32::from_rgb(0x38, 0x38, 0x38) };
                                        egui::Frame::none()
                                            .fill(bg)
                                            .stroke(Stroke::new(1.5_f32, border))
                                            .rounding(Rounding::same(8.0_f32))
                                            .inner_margin(egui::Margin::symmetric(16.0_f32, 6.0_f32))
                                            .show(ui, |ui| {
                                                ui.label(
                                                    RichText::new(format!("{num}"))
                                                        .size(22.0_f32)
                                                        .strong()
                                                        .color(fg),
                                                );
                                            });
                                        if num > 1 {
                                            ui.add_space(10.0_f32);
                                        }
                                    }
                                });
                            } else if self.engine.is_recording && self.engine.is_bgm_running {
                                let toks = e.syllable_tokens();
                                if !toks.is_empty() {
                                    ui.add_space(14.0_f32);
                                    ui.horizontal_wrapped(|ui| {
                                        let est_w = toks.len() as f32 * 48.0_f32;
                                        let pad = ((ui.available_width() - est_w) * 0.5_f32).max(0.0_f32);
                                        ui.add_space(pad);
                                        for (ti, tok) in toks.iter().enumerate() {
                                            let is_cur = self.engine.active_syllable_idx == Some(ti);
                                            let is_done = self
                                                .engine
                                                .active_syllable_idx
                                                .map(|cur| ti < cur)
                                                .unwrap_or(true);
                                            let bg = if is_cur {
                                                Color32::from_rgb(0x2E, 0x62, 0x3B)
                                            } else if is_done {
                                                Color32::from_rgb(0x24, 0x2C, 0x26)
                                            } else {
                                                Color32::from_rgb(0x16, 0x16, 0x16)
                                            };
                                            let fg = if is_cur {
                                                Color32::from_rgb(144, 238, 145)
                                            } else if is_done {
                                                Color32::from_rgb(150, 180, 155)
                                            } else {
                                                Color32::from_rgb(130, 130, 130)
                                            };
                                            let border = if is_cur {
                                                Color32::from_rgb(144, 238, 145)
                                            } else {
                                                Color32::from_rgb(0x34, 0x34, 0x34)
                                            };
                                            egui::Frame::none()
                                                .fill(bg)
                                                .stroke(Stroke::new(1.2_f32, border))
                                                .rounding(Rounding::same(6.0_f32))
                                                .inner_margin(egui::Margin::symmetric(10.0_f32, 4.0_f32))
                                                .show(ui, |ui| {
                                                    ui.label(
                                                        RichText::new(tok)
                                                            .monospace()
                                                            .size(16.0_f32)
                                                            .strong()
                                                            .color(fg),
                                                    );
                                                });
                                            ui.add_space(4.0_f32);
                                        }
                                    });
                                }
                            }
                        }
                    });
                });

            ui.add_space(12.0);

            // Live Monitors (VU Meter / Waveform / Both)
            let show_vu = matches!(self.visuals, MonitorVisuals::VuOnly | MonitorVisuals::Both);
            let show_wave = matches!(
                self.visuals,
                MonitorVisuals::WaveformOnly | MonitorVisuals::Both
            );

            if show_vu {
                egui::Frame::none()
                    .fill(Color32::from_rgb(0x1B, 0x1B, 0x1B))
                    .stroke(Stroke::new(1.0_f32, Color32::from_rgb(0x34, 0x34, 0x34)))
                    .rounding(Rounding::same(5.0))
                    .inner_margin(egui::Margin::same(10.0))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("VU Meter").small().strong());
                            ui.label(
                                RichText::new(format!("{:.1} dB", meter.peak_db))
                                    .monospace()
                                    .small()
                                    .color(Color32::from_rgb(190, 190, 190)),
                            );
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                let (led_txt, led_col) = if meter.clipped {
                                    ("CLIP", Color32::from_rgb(235, 70, 70))
                                } else {
                                    ("OK", Color32::from_rgb(144, 238, 145))
                                };
                                ui.label(RichText::new(led_txt).small().strong().color(led_col));
                            });
                        });
                        let (rect, _) = ui.allocate_exact_size(
                            Vec2::new(ui.available_width(), 14.0),
                            egui::Sense::hover(),
                        );
                        let p = ui.painter();
                        p.rect_filled(rect, Rounding::same(3.0), Color32::from_rgb(0x12, 0x12, 0x12));
                        let norm = ((meter.peak_db + 60.0) / 60.0).clamp(0.0, 1.0);
                        let fill_w = rect.width() * norm;
                        let bar_col = if meter.peak_db > -1.0 {
                            Color32::from_rgb(235, 75, 75)
                        } else if meter.peak_db > -9.0 {
                            Color32::from_rgb(230, 190, 70)
                        } else {
                            Color32::from_rgb(110, 210, 125)
                        };
                        let fill_rect = Rect::from_min_size(rect.min, Vec2::new(fill_w, rect.height()));
                        p.rect_filled(fill_rect, Rounding::same(3.0), bar_col);
                    });
                ui.add_space(8.0);
            }

            if show_wave {
                egui::Frame::none()
                    .fill(Color32::from_rgb(0x1B, 0x1B, 0x1B))
                    .stroke(Stroke::new(1.0_f32, Color32::from_rgb(0x34, 0x34, 0x34)))
                    .rounding(Rounding::same(5.0))
                    .inner_margin(egui::Margin::same(10.0))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Waveform").small().strong());
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.label(
                                    RichText::new("44.1 kHz Mono")
                                        .small()
                                        .color(Color32::from_rgb(145, 145, 145)),
                                );
                            });
                        });
                        let (rect, _) = ui.allocate_exact_size(
                            Vec2::new(ui.available_width(), 72.0),
                            egui::Sense::hover(),
                        );
                        let p = ui.painter();
                        p.rect_filled(rect, Rounding::same(3.0), Color32::from_rgb(0x12, 0x12, 0x12));
                        let mid_y = rect.center().y;
                        p.line_segment(
                            [Pos2::new(rect.left(), mid_y), Pos2::new(rect.right(), mid_y)],
                            Stroke::new(1.0_f32, Color32::from_rgb(0x2D, 0x2D, 0x2D)),
                        );

                        let pts: &[f32] = if self.engine.is_recording || self.last_take_wave.is_empty() {
                            &meter.preview_peaks
                        } else {
                            &self.last_take_wave
                        };
                        let wave_col = if self.engine.is_recording {
                            Color32::from_rgb(235, 90, 90)
                        } else {
                            Color32::from_rgb(144, 238, 145)
                        };
                        if !pts.is_empty() {
                            let step = rect.width() / pts.len().max(1) as f32;
                            for (i, &amp) in pts.iter().enumerate() {
                                let x = rect.left() + i as f32 * step;
                                let h = (amp.clamp(0.0, 1.0) * rect.height() * 0.46).max(1.0);
                                p.line_segment(
                                    [Pos2::new(x, mid_y - h), Pos2::new(x, mid_y + h)],
                                    Stroke::new((step * 0.8_f32).max(1.2_f32), wave_col),
                                );
                            }
                        }
                    });
            }

            ui.add_space(14.0);

            // Transport Bar
            ui.horizontal(|ui| {
                if ui.add_sized([74.0, 34.0], egui::Button::new("↑ Prev")).clicked() {
                    self.engine.stop_all();
                    let next = self.selected_idx.saturating_sub(1);
                    if next != self.selected_idx {
                        self.selected_idx = next;
                        self.last_take_wave.clear();
                    }
                }
                if ui.add_sized([74.0, 34.0], egui::Button::new("↓ Next")).clicked() {
                    self.engine.stop_all();
                    if self.selected_idx + 1 < self.reclist.entries.len() {
                        self.selected_idx += 1;
                        self.last_take_wave.clear();
                    }
                }
                ui.separator();

                let rec_active = self.engine.is_recording || self.engine.is_bgm_running;
                let rec_txt = if rec_active {
                    "■ Stop (Space)"
                } else {
                    "● Record (Space)"
                };
                let rec_btn = egui::Button::new(RichText::new(rec_txt).strong().color(Color32::WHITE))
                    .fill(if rec_active {
                        Color32::from_rgb(185, 50, 50)
                    } else {
                        Color32::from_rgb(205, 65, 65)
                    });
                if ui.add_sized([150.0, 36.0], rec_btn).clicked() {
                    self.trigger_record_toggle(project);
                }

                if ui.add_sized([92.0, 34.0], egui::Button::new("▶ Play (P)")).clicked() {
                    self.play_recorded_take(project);
                }
                if ui.add_sized([96.0, 34.0], egui::Button::new("🔊 Guide (L)")).clicked() {
                    self.play_guide_pronounce_clip();
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .add_enabled(
                            !self.undo_stack.is_empty(),
                            egui::Button::new("↶ Undo").min_size(Vec2::new(78.0, 34.0)),
                        )
                        .clicked()
                    {
                        self.undo_last_take(project);
                    }
                });
            });
        });

        // New Group popup (when inside an open project)
        if self.show_new_group_popup {
            egui::Window::new("New Recording Group")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.label("Name:");
                        ui.text_edit_singleline(&mut self.new_group_draft);
                    });
                    ui.checkbox(&mut self.new_group_is_vc, "Voice Color");
                    ui.horizontal(|ui| {
                        if ui.button("Create").clicked() {
                            let name = self.new_group_draft.trim().to_string();
                            if !name.is_empty() {
                                self.active_group = name.clone();
                                self.sync_pitch_from_group(&name);
                                action = RecorderAction::CreateProjectGroup {
                                    name,
                                    is_voice_color: self.new_group_is_vc,
                                };
                            }
                            self.show_new_group_popup = false;
                        }
                        if ui.button("Cancel").clicked() {
                            self.show_new_group_popup = false;
                        }
                    });
                });
        }

        action
    }
}

fn downsample_wave(samples: &[f32], bins: usize) -> Vec<f32> {
    if samples.is_empty() || bins == 0 {
        return Vec::new();
    }
    let chunk = (samples.len() / bins).max(1);
    let mut out = Vec::with_capacity(bins);
    for c in samples.chunks(chunk).take(bins) {
        let peak = c.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
        out.push(peak.min(1.0));
    }
    out
}
