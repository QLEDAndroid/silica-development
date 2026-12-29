use crate::addons::{discover_addons, parse_hex_rgb, run_addon_action, run_addon_async, AddonActionContext, AddonEvent, AddonTheme, DiscoveredAddon};
use crate::audio::AudioPlayer;
use crate::recorder_ui::{RecorderAction, RecorderWorkspaceState};
use crate::svp_preview::SvpPreviewState;
use crate::importer::{run_nofs_import_async, run_s5l_import_async, ImportEvent};
use crate::dsp::{load_audio_for_editor, run_native_build, BuildConfig, BuildEvent, LoadedAudio, PitchEstimatorMode};
use crate::project::{
    compute_coverage, create_new_project, draft_sample_from_filename, evaluate_sample_health,
    import_wavs_into_group, is_silence, is_vowel, load_project, save_sample_annotation,
    wav_duration_sec, CoverageReport, HealthStatus, VoiceProject,
};
use eframe::egui::{
    self, Color32, FontId, Key, Pos2, Rect, RichText, Sense, Stroke, Vec2,
};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};

pub struct SilicaStudioApp {
    project: Option<VoiceProject>,
    selected_group: String,
    selected_sample_idx: Option<usize>,
    search_query: String,
    only_warnings: bool,

    loaded_audio: Option<LoadedAudio>,
    audio_player: AudioPlayer,

    // Timeline / Waveform Editor state (SVDBCreator-style)
    zoom_px_per_sec: f32,
    scroll_sec: f64,
    dragging_boundary: Option<usize>,
    selected_phoneme: Option<usize>,
    editing_phoneme_text: String,
    show_spectrogram: bool,

    // Right-panel build settings
    voice_name: String,
    voice_version: String,
    voice_vendor: String,
    profile_png_path: String,
    background_png_path: String,
    target_dbfs: f64,
    auto_sanitize: bool,
    export_sfpk: bool,
    synth_missing_cl_br: bool,
    pitch_mode: PitchEstimatorMode,
    analysis_threads: usize,
    show_pitch_curve: bool,
    store_llsm: bool,
    neural_align: bool,
    auto_pitch_mode: crate::r2_models::AutoPitchMode,
    import_rx: Option<Receiver<ImportEvent>>,
    is_importing: bool,

    // Background multi-threaded Rust build state
    build_rx: Option<Receiver<BuildEvent>>,
    build_progress: f32,
    is_building: bool,
    console_logs: Vec<String>,
    status_banner: String,

    // External Addon host state (strictly decoupled from core)
    addons: Vec<DiscoveredAddon>,
    show_addons_window: bool,
    selected_addon_idx: usize,
    selected_addon_mode_idx: usize,
    addon_input_path: String,
    addon_output_path: String,
    addon_voice_name: String,
    addon_vendor: String,
    addon_profile_png: String,
    addon_background_png: String,
    addon_language: String,
    addon_version: String,
    addon_vocal_modes: Vec<(String, String)>,
    addon_utau_colors: Vec<crate::addons::DetectedVoiceColor>,
    addon_utau_scanned_path: String,
    addon_utau_scan_status: String,
    addon_utau_scan_rx: Option<Receiver<Result<crate::addons::UtauScanResult, String>>>,
    addon_export_sfpk: bool,
    addon_store_llsm: bool,
    addon_create_project: bool,
    addon_running: bool,
    addon_rx: Option<Receiver<AddonEvent>>,

    // SVDBCreator QoL state: Undo/Redo, collapsible drawers, right-click menu target
    undo_stack: Vec<(Vec<String>, Vec<f64>)>,
    redo_stack: Vec<(Vec<String>, Vec<f64>)>,
    show_console: bool,
    show_inspector: bool,
    fit_requested: bool,
    ctx_menu_time: f64,
    wizard_language: String,
    selected_boundary: Option<usize>,
    show_shortcuts_window: bool,
    // v0.6.0 SVDBCreator full parity modals & group selection
    show_add_group_window: bool,
    new_group_name: String,
    new_group_is_vocal_mode: bool,
    rename_group_target: Option<String>,
    rename_group_draft: String,
    show_seq_editor: bool,
    seq_editor_text: String,
    show_coverage_window: bool,
    coverage_report: Option<CoverageReport>,
    build_selected_groups: std::collections::BTreeSet<String>,
    custom_phone_table_info: String,
    audio_devices: Vec<String>,
    last_built_nofs: Option<PathBuf>,
    active_theme_id: String,
    active_workspace: u8,
    svp_preview: SvpPreviewState,
    recorder_ui: RecorderWorkspaceState,
}

impl SilicaStudioApp {
    pub fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        Self {
            project: None,
            selected_group: String::new(),
            selected_sample_idx: None,
            search_query: String::new(),
            only_warnings: false,
            loaded_audio: None,
            audio_player: AudioPlayer::new(),
            zoom_px_per_sec: 420.0,
            scroll_sec: 0.0,
            dragging_boundary: None,
            selected_phoneme: None,
            editing_phoneme_text: String::new(),
            show_spectrogram: true,
            voice_name: "Silica Voice STD".to_string(),
            voice_version: "100".to_string(),
            voice_vendor: "Silica Creator".to_string(),
            profile_png_path: String::new(),
            background_png_path: String::new(),
            target_dbfs: -17.5,
            auto_sanitize: true,
            export_sfpk: true,
            synth_missing_cl_br: true,
            pitch_mode: PitchEstimatorMode::HarmonicRefined,
            analysis_threads: 0,
            show_pitch_curve: true,
            store_llsm: false,
            neural_align: true,
            auto_pitch_mode: crate::r2_models::AutoPitchMode::Gen1,
            import_rx: None,
            is_importing: false,
            build_rx: None,
            build_progress: 0.0,
            is_building: false,
            console_logs: vec![
                "Silica Creator ready — Open a voicebank project folder to begin.".to_string(),
            ],
            status_banner: "Ready".to_string(),
            addons: discover_addons(),
            show_addons_window: false,
            selected_addon_idx: 0,
            selected_addon_mode_idx: 0,
            addon_input_path: String::new(),
            addon_output_path: String::new(),
            addon_voice_name: "Silica Addon Voice STD".to_string(),
            addon_vendor: "Silica Creator".to_string(),
            addon_profile_png: String::new(),
            addon_background_png: String::new(),
            addon_language: "auto".to_string(),
            addon_version: "100".to_string(),
            addon_vocal_modes: Vec::new(),
            addon_utau_colors: Vec::new(),
            addon_utau_scanned_path: String::new(),
            addon_utau_scan_status: String::new(),
            addon_utau_scan_rx: None,
            addon_export_sfpk: true,
            addon_store_llsm: false,
            addon_create_project: false,
            addon_running: false,
            addon_rx: None,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            show_console: false,
            show_inspector: false,
            fit_requested: true,
            ctx_menu_time: 0.0,
            wizard_language: "Japanese".to_string(),
            selected_boundary: None,
            show_shortcuts_window: false,
            show_add_group_window: false,
            new_group_name: "D4".to_string(),
            new_group_is_vocal_mode: false,
            rename_group_target: None,
            rename_group_draft: String::new(),
            show_seq_editor: false,
            seq_editor_text: String::new(),
            show_coverage_window: false,
            coverage_report: None,
            build_selected_groups: std::collections::BTreeSet::new(),
            custom_phone_table_info: "Built-in default".to_string(),
            audio_devices: AudioPlayer::list_output_devices(),
            last_built_nofs: None,
            active_theme_id: "default".to_string(),
            active_workspace: 0,
            svp_preview: SvpPreviewState::default(),
            recorder_ui: RecorderWorkspaceState::default(),
        }
    }

    fn log(&mut self, msg: impl Into<String>) {
        let s = msg.into();
        self.status_banner = s.clone();
        self.console_logs.push(s);
        if self.console_logs.len() > 400 {
            self.console_logs.drain(0..100);
        }
    }

    fn open_project_dir(&mut self, dir: PathBuf) {
        self.audio_player.stop();
        match load_project(&dir) {
            Ok(proj) => {
                let first_g = proj.groups_order.first().cloned().unwrap_or_default();
                self.voice_name = if proj.name.ends_with("STD") { proj.name.clone() } else { format!("{} STD", proj.name) };
                self.voice_version = proj.version.clone();
                if !proj.vendor.trim().is_empty() {
                    self.voice_vendor = proj.vendor.clone();
                }
                if !proj.profile_png.trim().is_empty() {
                    self.profile_png_path = proj.profile_png.clone();
                }
                if !proj.background_png.trim().is_empty() {
                    self.background_png_path = proj.background_png.clone();
                }
                let total: usize = proj.samples_by_group.values().map(|v| v.len()).sum();
                let warns: usize = proj
                    .samples_by_group
                    .values()
                    .flatten()
                    .filter(|s| matches!(s.health, HealthStatus::Warning(_)))
                    .count();
                self.log(format!(
                    "Loaded '{}' ({} groups, {} samples, {} annotation warnings).",
                    proj.name,
                    proj.groups_order.len(),
                    total,
                    warns
                ));
                self.build_selected_groups = proj.groups_order.iter().cloned().collect();
                self.project = Some(proj);
                self.selected_group = first_g;
                self.selected_sample_idx = None;
                self.loaded_audio = None;
                self.select_sample(0);
            }
            Err(e) => {
                self.log(format!("Error loading project: {e}"));
            }
        }
    }

    fn select_sample(&mut self, idx: usize) {
        self.audio_player.stop();
        self.dragging_boundary = None;
        self.selected_phoneme = None;
        let wav_path = self
            .project
            .as_ref()
            .and_then(|p| p.samples_by_group.get(&self.selected_group))
            .and_then(|v| v.get(idx))
            .map(|s| s.wav_path.clone());
        let Some(wp) = wav_path else {
            self.selected_sample_idx = None;
            self.loaded_audio = None;
            return;
        };
        self.selected_sample_idx = Some(idx);
        self.scroll_sec = 0.0;
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.fit_requested = true;
        self.selected_boundary = None;
        match load_audio_for_editor(&wp) {
            Ok(aud) => self.loaded_audio = Some(aud),
            Err(e) => {
                self.loaded_audio = None;
                self.log(format!("Failed to decode WAV {}: {e}", wp.display()));
            }
        }
    }

    fn save_current_sample(&mut self) {
        let Some(idx) = self.selected_sample_idx else { return };
        let res = self
            .project
            .as_mut()
            .and_then(|p| p.samples_by_group.get_mut(&self.selected_group))
            .and_then(|v| v.get_mut(idx))
            .map(save_sample_annotation);
        match res {
            Some(Ok(())) => self.log("Saved phoneme boundaries to disk."),
            Some(Err(e)) => self.log(format!("Save failed: {e}")),
            None => {}
        }
    }

    fn svp_preview_addon_dir(&self) -> Option<PathBuf> {
        self.addons
            .iter()
            .find(|a| a.manifest.capabilities.iter().any(|c| c == "svp_preview"))
            .map(|a| a.dir.clone())
    }

    fn invoke_addon_ui_button(&mut self, addon_idx: usize, btn: &crate::addons::AddonUiButton) {
        if !btn.open_mode_id.is_empty() {
            if let Some(addon) = self.addons.get(addon_idx) {
                if let Some(m_idx) = addon
                    .manifest
                    .modes
                    .iter()
                    .position(|m| m.id == btn.open_mode_id)
                {
                    self.selected_addon_idx = addon_idx;
                    self.selected_addon_mode_idx = m_idx;
                    self.show_addons_window = true;
                    return;
                }
            }
        }
        let Some(addon) = self.addons.get(addon_idx).cloned() else {
            return;
        };
        let act_ctx = self.current_addon_context();
        let (tx, rx) = mpsc::channel();
        match run_addon_action(
            addon,
            btn.label.clone(),
            btn.args.clone(),
            btn.detached,
            act_ctx,
            Some(tx),
        ) {
            Ok(()) => {
                if !btn.detached {
                    self.addon_rx = Some(rx);
                    self.addon_running = true;
                    self.show_console = true;
                }
            }
            Err(e) => self.log(e),
        }
    }

    fn current_addon_context(&self) -> AddonActionContext {
        let sample_wav = self.project.as_ref().and_then(|p| {
            self.selected_sample_idx.and_then(|idx| {
                p.samples_by_group
                    .get(&self.selected_group)
                    .and_then(|v| v.get(idx))
                    .map(|s| s.wav_path.clone())
            })
        });
        AddonActionContext {
            project_dir: self.project.as_ref().map(|p| p.root_dir.clone()),
            last_nofs: self.last_built_nofs.clone(),
            group: self.selected_group.clone(),
            sample_wav,
        }
    }

    fn trigger_addon_hooks(&mut self, event_name: &str) {
        let ctx = self.current_addon_context();
        let addons_snap = self.addons.clone();
        for addon in addons_snap {
            for hook in &addon.manifest.hooks {
                if hook.event == event_name {
                    let (tx, rx) = mpsc::channel();
                    if let Err(e) = run_addon_action(
                        addon.clone(),
                        format!("hook:{}", event_name),
                        hook.args.clone(),
                        hook.detached,
                        ctx.clone(),
                        Some(tx),
                    ) {
                        self.log(e);
                    } else if !hook.detached {
                        self.addon_rx = Some(rx);
                        self.addon_running = true;
                    }
                }
            }
        }
    }

    fn apply_addon_theme(&mut self, ctx: &egui::Context, theme: Option<&AddonTheme>) {
        let mut visuals = match theme {
            Some(t) if !t.dark => egui::Visuals::light(),
            _ => egui::Visuals::dark(),
        };
        if let Some(t) = theme {
            self.active_theme_id = t.id.clone();
            if let Some([r, g, b]) = parse_hex_rgb(&t.panel_bg) {
                visuals.panel_fill = Color32::from_rgb(r, g, b);
            }
            if let Some([r, g, b]) = parse_hex_rgb(&t.window_bg) {
                visuals.window_fill = Color32::from_rgb(r, g, b);
            }
            if let Some([r, g, b]) = parse_hex_rgb(&t.extreme_bg) {
                visuals.extreme_bg_color = Color32::from_rgb(r, g, b);
            }
            if let Some([r, g, b]) = parse_hex_rgb(&t.accent) {
                visuals.selection.bg_fill = Color32::from_rgb(r, g, b);
                visuals.hyperlink_color = Color32::from_rgb(r, g, b);
            }
            if let Some([r, g, b]) = parse_hex_rgb(&t.text) {
                visuals.override_text_color = Some(Color32::from_rgb(r, g, b));
            }
            if let Some([r, g, b]) = parse_hex_rgb(&t.widget_bg) {
                visuals.widgets.inactive.bg_fill = Color32::from_rgb(r, g, b);
            }
            if let Some([r, g, b]) = parse_hex_rgb(&t.widget_hover) {
                visuals.widgets.hovered.bg_fill = Color32::from_rgb(r, g, b);
            }
            if let Some([r, g, b]) = parse_hex_rgb(&t.widget_active) {
                visuals.widgets.active.bg_fill = Color32::from_rgb(r, g, b);
            }
        } else {
            self.active_theme_id = "default".to_string();
            visuals.window_fill = Color32::from_rgb(28, 30, 34);
            visuals.panel_fill = Color32::from_rgb(24, 26, 30);
            visuals.extreme_bg_color = Color32::from_rgb(18, 20, 23);
            visuals.selection.bg_fill = Color32::from_rgb(66, 148, 76);
        }
        ctx.set_visuals(visuals);
    }

    fn start_r2_build(&mut self, out_nofs: PathBuf) {
        let Some(proj) = self.project.clone() else {
            self.log("Open a project before building.");
            return;
        };
        self.last_built_nofs = Some(out_nofs.clone());
        let cfg = BuildConfig {
            output_nofs: out_nofs,
            voice_name: self.voice_name.trim().to_string(),
            voice_version: self.voice_version.trim().to_string(),
            voice_vendor: self.voice_vendor.trim().to_string(),
            profile_png: (!self.profile_png_path.trim().is_empty()).then(|| PathBuf::from(self.profile_png_path.trim())),
            background_png: (!self.background_png_path.trim().is_empty()).then(|| PathBuf::from(self.background_png_path.trim())),
            target_dbfs: self.target_dbfs,
            auto_sanitize: self.auto_sanitize,
            export_sfpk: self.export_sfpk,
            selected_groups: self.build_selected_groups.iter().cloned().collect(),
            voice_colors: proj.vocal_mode_groups.iter().cloned().collect(),
            synth_missing_cl_br: self.synth_missing_cl_br,
            pitch_mode: self.pitch_mode,
            analysis_threads: self.analysis_threads,
            store_llsm: self.store_llsm,
            neural_align: self.neural_align,
            auto_pitch_mode: self.auto_pitch_mode,
        };
        let (tx, rx) = mpsc::channel();
        self.build_rx = Some(rx);
        self.is_building = true;
        self.show_console = true;
        self.build_progress = 0.02;
        self.log("Building voicebank...");
        std::thread::spawn(move || {
            run_native_build(proj, cfg, tx);
        });
    }

    fn poll_build_events(&mut self) {
        let mut finished = false;
        let mut events = Vec::new();
        if let Some(rx) = &self.build_rx {
            while let Ok(ev) = rx.try_recv() {
                events.push(ev);
            }
        }
        for ev in events {
            match ev {
                BuildEvent::Log(m) => self.log(m),
                BuildEvent::Progress(p) => self.build_progress = p.clamp(0.0, 1.0),
                BuildEvent::Finished(Ok(msg)) => {
                    self.log(format!("BUILD SUCCEEDED: {msg}"));
                    self.trigger_addon_hooks("on_build_complete");
                    finished = true;
                }
                BuildEvent::Finished(Err(err)) => {
                    self.log(format!("BUILD FAILED: {err}"));
                    finished = true;
                }
            }
        }
        if finished {
            self.is_building = false;
            self.build_rx = None;
        }

        // Poll external addon stdout/stderr & completion
        let mut addon_done = false;
        let mut addon_events = Vec::new();
        if let Some(rx) = &self.addon_rx {
            while let Ok(ev) = rx.try_recv() {
                addon_events.push(ev);
            }
        }
        for ev in addon_events {
            match ev {
                AddonEvent::Log(line) => self.log(line),
                AddonEvent::Finished(Ok(msg)) => {
                    self.log(msg);
                    addon_done = true;
                }
                AddonEvent::Finished(Err(err)) => {
                    self.log(err);
                    addon_done = true;
                }
            }
        }
        if addon_done {
            self.addon_running = false;
            self.addon_rx = None;
        }

        // Poll .nofs / .s5l background importer
        let mut import_done_dir: Option<PathBuf> = None;
        let mut import_finished = false;
        let mut imp_events = Vec::new();
        if let Some(rx) = &self.import_rx {
            while let Ok(ev) = rx.try_recv() {
                imp_events.push(ev);
            }
        }
        for ev in imp_events {
            match ev {
                ImportEvent::Log(m) => self.log(m),
                ImportEvent::Progress(p) => self.build_progress = p.clamp(0.0, 1.0),
                ImportEvent::Finished(Ok(dir)) => {
                    import_done_dir = Some(dir);
                    import_finished = true;
                }
                ImportEvent::Finished(Err(err)) => {
                    self.log(format!("IMPORT FAILED: {err}"));
                    import_finished = true;
                }
            }
        }
        if import_finished {
            self.is_importing = false;
            self.import_rx = None;
        }
        if let Some(dir) = import_done_dir {
            self.open_project_dir(dir);
        }
    }

    fn undo_annotation(&mut self) {
        if let Some((prev_ph, prev_b)) = self.undo_stack.pop() {
            if let (Some(proj), Some(s_idx)) = (self.project.as_mut(), self.selected_sample_idx) {
                if let Some(smp) = proj.samples_by_group.get_mut(&self.selected_group).and_then(|v| v.get_mut(s_idx)) {
                    self.redo_stack.push((smp.phonemes.clone(), smp.boundaries.clone()));
                    smp.phonemes = prev_ph;
                    smp.boundaries = prev_b;
                    smp.dirty = true;
                    smp.health = evaluate_sample_health(&smp.phonemes, &smp.boundaries);
                }
            }
            self.status_banner = "Undo".to_string();
        }
    }

    fn redo_annotation(&mut self) {
        if let Some((next_ph, next_b)) = self.redo_stack.pop() {
            if let (Some(proj), Some(s_idx)) = (self.project.as_mut(), self.selected_sample_idx) {
                if let Some(smp) = proj.samples_by_group.get_mut(&self.selected_group).and_then(|v| v.get_mut(s_idx)) {
                    self.undo_stack.push((smp.phonemes.clone(), smp.boundaries.clone()));
                    smp.phonemes = next_ph;
                    smp.boundaries = next_b;
                    smp.dirty = true;
                    smp.health = evaluate_sample_health(&smp.phonemes, &smp.boundaries);
                }
            }
            self.status_banner = "Redo".to_string();
        }
    }

    fn step_sample(&mut self, delta: isize) {
        let count = self
            .project
            .as_ref()
            .and_then(|p| p.samples_by_group.get(&self.selected_group))
            .map(|v| v.len())
            .unwrap_or(0);
        if count == 0 {
            return;
        }
        let cur = self.selected_sample_idx.unwrap_or(0) as isize;
        let next = (cur + delta).clamp(0, (count - 1) as isize) as usize;
        if self.selected_sample_idx != Some(next) {
            self.select_sample(next);
        }
    }

    fn render_addons_window(&mut self, ctx: &egui::Context) {
        if !self.show_addons_window {
            return;
        }
        let mut open = self.show_addons_window;
        egui::Window::new("Addons")
            .open(&mut open)
            .resizable(true)
            .default_width(540.0)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("External addons are loaded dynamically from ./addons/<name>/addon.json")
                            .small()
                            .color(Color32::LIGHT_GRAY),
                    );
                    if ui.button("Reload").clicked() {
                        self.addons = discover_addons();
                        self.selected_addon_idx = 0;
                        self.selected_addon_mode_idx = 0;
                    }
                });
                ui.separator();

                if self.addons.is_empty() {
                    ui.label("No external addons found.");
                    ui.label(
                        RichText::new("Place an addon folder containing addon.json inside the 'addons/' directory next to silica-studio.exe and click Reload.")
                            .small()
                            .color(Color32::GRAY),
                    );
                    return;
                }

                if self.selected_addon_idx >= self.addons.len() {
                    self.selected_addon_idx = 0;
                }
                let addon = self.addons[self.selected_addon_idx].clone();
                if self.selected_addon_mode_idx >= addon.manifest.modes.len() {
                    self.selected_addon_mode_idx = 0;
                }

                ui.horizontal(|ui| {
                    ui.label("Addon:");
                    egui::ComboBox::from_id_salt("addon_picker")
                        .selected_text(format!("{} v{}", addon.manifest.name, addon.manifest.version))
                        .show_ui(ui, |ui| {
                            for (i, a) in self.addons.iter().enumerate() {
                                if ui
                                    .selectable_label(
                                        self.selected_addon_idx == i,
                                        format!("{} v{}", a.manifest.name, a.manifest.version),
                                    )
                                    .clicked()
                                {
                                    self.selected_addon_idx = i;
                                    self.selected_addon_mode_idx = 0;
                                }
                            }
                        });
                });
                ui.label(RichText::new(&addon.manifest.description).small().color(Color32::LIGHT_GRAY));
                ui.add_space(6.0);

                if addon.manifest.modes.is_empty() {
                    ui.label("This addon defines no runnable modes.");
                    return;
                }
                let mode = addon.manifest.modes[self.selected_addon_mode_idx].clone();

                if addon.manifest.modes.len() > 1 {
                    ui.horizontal(|ui| {
                        ui.label("Mode:");
                        egui::ComboBox::from_id_salt("addon_mode_picker")
                            .selected_text(&mode.label)
                            .show_ui(ui, |ui| {
                                for (i, m) in addon.manifest.modes.iter().enumerate() {
                                    ui.selectable_value(&mut self.selected_addon_mode_idx, i, &m.label);
                                }
                            });
                    });
                }

                ui.horizontal(|ui| {
                    ui.label("Input:");
                    ui.add(egui::TextEdit::singleline(&mut self.addon_input_path).desired_width(310.0));
                    if ui.button("Browse...").clicked() {
                        let picked = if mode.input_kind == "dir" {
                            rfd::FileDialog::new().pick_folder()
                        } else {
                            let mut dlg = rfd::FileDialog::new();
                            if !mode.file_filter_exts.is_empty() {
                                let ext_refs: Vec<&str> =
                                    mode.file_filter_exts.iter().map(|s| s.as_str()).collect();
                                let fname = if mode.file_filter_name.is_empty() {
                                    "Supported Files"
                                } else {
                                    mode.file_filter_name.as_str()
                                };
                                dlg = dlg.add_filter(fname, &ext_refs);
                            }
                            dlg.pick_file()
                        };
                        if let Some(p) = picked {
                            self.addon_input_path = p.display().to_string();
                            // Auto-fill Voice Name & Output .nofs filename from .ddi stem or UTAU character.txt / folder name
                            let mut inferred = String::new();
                            if p.is_dir() {
                                let char_txt = p.join("character.txt");
                                if let Ok(raw) = std::fs::read_to_string(&char_txt) {
                                    for ln in raw.lines() {
                                        if let Some(rest) = ln.strip_prefix("name=").or_else(|| ln.strip_prefix("Name=")) {
                                            let t = rest.trim();
                                            if !t.is_empty() {
                                                inferred = t.to_string();
                                                break;
                                            }
                                        }
                                    }
                                }
                                if inferred.is_empty() {
                                    inferred = p.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
                                }
                            } else if let Some(stem) = p.file_stem() {
                                inferred = stem.to_string_lossy().replace('_', " ").trim().to_string();
                            }
                            if !inferred.is_empty() {
                                let nice_name = if inferred.to_ascii_uppercase().ends_with("STD") {
                                    inferred
                                } else {
                                    format!("{inferred} STD")
                                };
                                self.addon_voice_name = nice_name.clone();
                                let file_slug = nice_name.replace(' ', "_");
                                let out_dir = PathBuf::from(&self.addon_output_path)
                                    .parent()
                                    .map(|d| d.to_path_buf())
                                    .filter(|d| !d.as_os_str().is_empty())
                                    .unwrap_or_else(|| PathBuf::from("."));
                                self.addon_output_path = out_dir.join(format!("{file_slug}.nofs")).display().to_string();
                            }
                        }
                    }
                });

                ui.horizontal(|ui| {
                    ui.label("Voice Name:");
                    ui.add(egui::TextEdit::singleline(&mut self.addon_voice_name).desired_width(220.0));
                    ui.label("Language:");
                    egui::ComboBox::from_id_salt("addon_lang_picker")
                        .selected_text(&self.addon_language)
                        .width(100.0)
                        .show_ui(ui, |ui| {
                            for lang in ["auto", "japanese", "english", "mandarin", "cantonese", "spanish", "korean"] {
                                ui.selectable_value(&mut self.addon_language, lang.to_string(), lang);
                            }
                        });
                });

                ui.horizontal(|ui| {
                    ui.label("Output .nofs:");
                    ui.add(egui::TextEdit::singleline(&mut self.addon_output_path).desired_width(310.0));
                    if ui.button("Save As...").clicked() {
                        let def_name = format!(
                            "{}.nofs",
                            self.addon_voice_name.trim().replace(' ', "_")
                        );
                        if let Some(p) = rfd::FileDialog::new()
                            .set_file_name(&def_name)
                            .add_filter("Voicebank (.nofs)", &["nofs"])
                            .save_file()
                        {
                            self.addon_output_path = p.display().to_string();
                        }
                    }
                });

                ui.horizontal(|ui| {
                    ui.label("Vendor:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.addon_vendor)
                            .hint_text("Silica Creator")
                            .desired_width(220.0),
                    );
                });
                ui.horizontal(|ui| {
                    ui.label("Profile PNG:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.addon_profile_png)
                            .hint_text("Optional profile.png avatar")
                            .desired_width(220.0),
                    );
                    if ui.button("Browse...").clicked() {
                        if let Some(p) = rfd::FileDialog::new().add_filter("PNG Image", &["png"]).pick_file() {
                            self.addon_profile_png = p.display().to_string();
                        }
                    }
                    if !self.addon_profile_png.is_empty() && ui.button("Clear").clicked() {
                        self.addon_profile_png.clear();
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Background PNG:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.addon_background_png)
                            .hint_text("Optional background.png artwork")
                            .desired_width(200.0),
                    );
                    if ui.button("Browse...").clicked() {
                        if let Some(p) = rfd::FileDialog::new().add_filter("PNG Image", &["png"]).pick_file() {
                            self.addon_background_png = p.display().to_string();
                        }
                    }
                    if !self.addon_background_png.is_empty() && ui.button("Clear").clicked() {
                        self.addon_background_png.clear();
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Version:");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.addon_version)
                            .hint_text("100")
                            .desired_width(120.0),
                    );
                });

                let is_voc_mode = mode.subcommand.eq_ignore_ascii_case("vocaloid");
                let is_utau_mode = mode.subcommand.eq_ignore_ascii_case("utau");
                if is_utau_mode {
                    let cur_in = self.addon_input_path.trim().to_string();
                    let mut trigger_scan = !cur_in.is_empty()
                        && cur_in != self.addon_utau_scanned_path
                        && Path::new(&cur_in).is_dir();
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Detected UTAU Voice Colors:").strong());
                        if ui.small_button("Scan Colors").clicked() && !cur_in.is_empty() {
                            trigger_scan = true;
                        }
                        if !self.addon_utau_scan_status.is_empty() {
                            ui.label(RichText::new(&self.addon_utau_scan_status).size(11.0).color(Color32::from_gray(170)));
                        }
                    });
                    if let Some(rx) = &self.addon_utau_scan_rx {
                        if let Ok(scan_res) = rx.try_recv() {
                            self.addon_utau_scan_rx = None;
                            match scan_res {
                                Ok(res) => {
                                    self.addon_utau_scan_status = format!("{} color(s) found", res.colors.len());
                                    self.addon_utau_colors = res.colors;
                                    if !res.name.is_empty() {
                                        self.addon_voice_name = if res.name.ends_with("STD") {
                                            res.name.clone()
                                        } else {
                                            format!("{} STD", res.name)
                                        };
                                    }
                                    if !res.vendor.is_empty() {
                                        self.addon_vendor = res.vendor;
                                    }
                                    if !res.profile_png.is_empty() {
                                        self.addon_profile_png = res.profile_png;
                                    }
                                    if !res.background_png.is_empty() {
                                        self.addon_background_png = res.background_png;
                                    }
                                }
                                Err(e) => {
                                    self.addon_utau_scan_status = e;
                                    self.addon_utau_colors.clear();
                                }
                            }
                        } else {
                            ctx.request_repaint();
                        }
                    }
                    if trigger_scan && self.addon_utau_scan_rx.is_none() {
                        self.addon_utau_scanned_path = cur_in.clone();
                        self.addon_utau_scan_status = "Scanning...".to_string();
                        let (tx_s, rx_s) = mpsc::channel();
                        self.addon_utau_scan_rx = Some(rx_s);
                        crate::addons::scan_utau_colors_async(addon.clone(), PathBuf::from(&cur_in), tx_s);
                    }
                    if !self.addon_utau_colors.is_empty() {
                        egui::ScrollArea::vertical().max_height(110.0).id_salt("utau_vc_scroll").show(ui, |ui| {
                            for col in &mut self.addon_utau_colors {
                                ui.horizontal(|ui| {
                                    ui.checkbox(&mut col.enabled, "");
                                    let p_info = if col.pitches.is_empty() {
                                        format!("{} ({} oto)", col.orig_name, col.entries)
                                    } else {
                                        format!("{} [{}] ({} oto)", col.orig_name, col.pitches.join(","), col.entries)
                                    };
                                    ui.label(RichText::new(p_info).size(11.5));
                                    let role_btn = egui::Button::new(
                                        RichText::new(if col.is_base { "Main" } else { "Color" })
                                            .size(10.5)
                                            .color(Color32::WHITE),
                                    )
                                    .fill(if col.is_base {
                                        Color32::from_rgb(56, 128, 86)
                                    } else {
                                        Color32::from_rgb(122, 74, 186)
                                    });
                                    if ui
                                        .add(role_btn)
                                        .on_hover_text("Click to toggle whether this color is Main (Base pitch layers) or a Voice Color")
                                        .clicked()
                                    {
                                        col.is_base = !col.is_base;
                                    }
                                    ui.label(RichText::new("Alias:").size(11.0).color(Color32::from_gray(170)));
                                    ui.add(
                                        egui::TextEdit::singleline(&mut col.alias)
                                            .hint_text(if col.is_base { "Main" } else { "e.g. W / C" })
                                            .desired_width(58.0),
                                    );
                                });
                            }
                        });
                    }
                }

                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Extra Voice Colors (Optional):").strong());
                    if ui.small_button("+ Add Color").clicked() {
                        let idx = self.addon_vocal_modes.len() + 1;
                        self.addon_vocal_modes.push((format!("Color{idx}"), String::new()));
                    }
                });
                let mut remove_vm_idx: Option<usize> = None;
                for (vi, (vm_name, vm_path)) in self.addon_vocal_modes.iter_mut().enumerate() {
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(vm_name)
                                .hint_text("Soft / Dark")
                                .desired_width(78.0),
                        );
                        ui.add(
                            egui::TextEdit::singleline(vm_path)
                                .hint_text(if is_voc_mode { "Path to .ddi or bank folder" } else { "Path to UTAU bank folder" })
                                .desired_width(175.0),
                        );
                        if ui.small_button("Browse...").clicked() {
                            let picked = if is_voc_mode {
                                rfd::FileDialog::new()
                                    .add_filter("VOCALOID DDI", &["ddi"])
                                    .pick_file()
                                    .or_else(|| rfd::FileDialog::new().pick_folder())
                            } else {
                                rfd::FileDialog::new().pick_folder()
                            };
                            if let Some(p) = picked {
                                *vm_path = p.display().to_string();
                            }
                        }
                        if ui.small_button("X").clicked() {
                            remove_vm_idx = Some(vi);
                        }
                    });
                }
                if let Some(ri) = remove_vm_idx {
                    self.addon_vocal_modes.remove(ri);
                }

                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.checkbox(&mut self.addon_export_sfpk, "Export .sfpk");
                    ui.checkbox(&mut self.addon_store_llsm, "High-Detail Mode")
                        .on_hover_text("Stores full harmonic and breath detail (larger file; Standard mode is smaller and recommended for most voicebanks)");
                    ui.checkbox(&mut self.addon_create_project, "Create Project")
                        .on_hover_text("Export an editable Silica Creator project folder (.wav + .lab) to manually adjust boundaries");
                });

                ui.add_space(6.0);
                let can_run = !self.addon_running
                    && !self.addon_input_path.trim().is_empty()
                    && !self.addon_output_path.trim().is_empty();
                let run_btn = egui::Button::new(
                    RichText::new(if self.addon_running { "Running Addon..." } else { "Run Addon" })
                        .strong()
                        .color(Color32::WHITE),
                )
                .fill(Color32::from_rgb(56, 114, 186));
                if ui.add_enabled(can_run, run_btn).clicked() {
                    let (tx, rx) = mpsc::channel();
                    self.addon_rx = Some(rx);
                    self.addon_running = true;
                    self.show_console = true;
                    let mut run_mode = mode;
                    if is_utau_mode && !self.addon_utau_colors.is_empty() {
                        let enabled_names: Vec<String> = self
                            .addon_utau_colors
                            .iter()
                            .filter(|c| c.enabled)
                            .map(|c| c.orig_name.clone())
                            .collect();
                        if !enabled_names.is_empty() && enabled_names.len() < self.addon_utau_colors.len() {
                            run_mode.extra_args.push("--color".to_string());
                            run_mode.extra_args.push(enabled_names.join(","));
                        }
                        let base_names: Vec<String> = self
                            .addon_utau_colors
                            .iter()
                            .filter(|c| c.enabled && c.is_base)
                            .map(|c| {
                                let al = c.alias.trim();
                                if !al.is_empty() { al.to_string() } else { c.orig_name.clone() }
                            })
                            .collect();
                        if !base_names.is_empty() {
                            run_mode.extra_args.push("--base-color".to_string());
                            run_mode.extra_args.push(base_names.join(","));
                        }
                        for c in &self.addon_utau_colors {
                            if c.enabled {
                                let al = c.alias.trim();
                                if !al.is_empty() && !al.eq_ignore_ascii_case(&c.orig_name) {
                                    run_mode.extra_args.push("--color-alias".to_string());
                                    run_mode.extra_args.push(format!("{}={al}", c.orig_name));
                                }
                            }
                        }
                    }
                    for (vm_name, vm_path) in &self.addon_vocal_modes {
                        let nm = vm_name.trim();
                        let pt = vm_path.trim();
                        if !nm.is_empty() && !pt.is_empty() {
                            run_mode.extra_args.push("--voice-color".to_string());
                            run_mode.extra_args.push(format!("{nm}={pt}"));
                        }
                    }
                    if self.addon_create_project {
                        run_mode.extra_args.push("--export-project-only".to_string());
                    }
                    run_addon_async(
                        addon,
                        run_mode,
                        PathBuf::from(self.addon_input_path.trim()),
                        PathBuf::from(self.addon_output_path.trim()),
                        self.addon_voice_name.clone(),
                        self.addon_vendor.clone(),
                        self.addon_profile_png.clone(),
                        self.addon_background_png.clone(),
                        self.addon_language.clone(),
                        self.addon_version.clone(),
                        self.addon_export_sfpk,
                        self.addon_store_llsm,
                        tx,
                    );
                }
            });
        self.show_addons_window = open;
    }
}

fn phoneme_color(ph: &str) -> Color32 {
    // Exact SVDBCreator 1.0.3.1 SpectrogramComponent::getPhoneColour palette
    if is_silence(ph) || ph == "cl" || ph == "br" {
        Color32::from_rgb(0x55, 0x55, 0x55) // sil / pau
    } else if is_vowel(ph) {
        Color32::from_rgb(0x4a, 0x90, 0xd9) // vowel (blue)
    } else if matches!(ph, "p" | "py" | "t" | "ty" | "k" | "ky" | "b" | "by" | "d" | "dy" | "g" | "gy" | "ch" | "ts" | "q" | "dx") {
        Color32::from_rgb(0xd9, 0x4a, 0x4a) // stop (red)
    } else if matches!(ph, "s" | "sh" | "h" | "hy" | "hh" | "f" | "z" | "j" | "th" | "dh" | "v" | "zh") {
        Color32::from_rgb(0x4a, 0xd9, 0x4a) // fricative (green)
    } else if matches!(ph, "m" | "my" | "n" | "ny" | "ng" | "N") {
        Color32::from_rgb(0xd9, 0xd9, 0x4a) // nasal (yellow)
    } else if matches!(ph, "r" | "ry" | "l" | "w" | "y") {
        Color32::from_rgb(0x9b, 0x59, 0xb6) // liquid / approximant (purple)
    } else {
        Color32::from_rgb(0xd9, 0x8c, 0x4a) // other (orange)
    }
}

impl eframe::App for SilicaStudioApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_build_events();
        if self.is_building || self.is_importing || self.addon_running || self.audio_player.is_playing() {
            ctx.request_repaint();
        }

        // Global Editor shortcuts (only active in Voicebank Editor workspace)
        if self.active_workspace == 0 {
        if ctx.input(|i| i.modifiers.command && i.key_pressed(Key::S)) {
            self.save_current_sample();
        }
        if ctx.input(|i| i.modifiers.command && !i.modifiers.shift && i.key_pressed(Key::Z)) && !ctx.wants_keyboard_input() {
            self.undo_annotation();
        }
        if ctx.input(|i| i.modifiers.command && i.modifiers.shift && i.key_pressed(Key::Z)) && !ctx.wants_keyboard_input() {
            self.redo_annotation();
        }
        if ctx.input(|i| i.key_pressed(Key::Home)) && !ctx.wants_keyboard_input() {
            self.scroll_sec = 0.0;
        }
        if ctx.input(|i| i.modifiers.command && i.key_pressed(Key::ArrowDown)) {
            self.step_sample(1);
        }
        if ctx.input(|i| i.modifiers.command && i.key_pressed(Key::ArrowUp)) {
            self.step_sample(-1);
        }
        if ctx.input(|i| i.key_pressed(Key::F1)) {
            self.show_shortcuts_window = !self.show_shortcuts_window;
        }
        // mLabeler-style phoneme stepping (Tab / Shift+Tab), audition (Enter), and 1ms/10ms boundary nudge (Left/Right)
        if self.project.is_some() && !ctx.wants_keyboard_input() {
            let tab_next = ctx.input(|i| i.key_pressed(Key::Tab) && !i.modifiers.shift);
            let tab_prev = ctx.input(|i| i.key_pressed(Key::Tab) && i.modifiers.shift);
            let enter_play = ctx.input(|i| i.key_pressed(Key::Enter));
            let nudge_left = ctx.input(|i| !i.modifiers.command && i.key_pressed(Key::ArrowLeft));
            let nudge_right = ctx.input(|i| !i.modifiers.command && i.key_pressed(Key::ArrowRight));
            let shift_held = ctx.input(|i| i.modifiers.shift);

            if let (Some(proj), Some(s_idx)) = (self.project.as_mut(), self.selected_sample_idx) {
                if let Some(smp) = proj.samples_by_group.get_mut(&self.selected_group).and_then(|v| v.get_mut(s_idx)) {
                    let n_ph = smp.phonemes.len();
                    if n_ph > 0 {
                        if tab_next {
                            let next = self.selected_phoneme.map(|i| (i + 1).min(n_ph - 1)).unwrap_or(0);
                            self.selected_phoneme = Some(next);
                            self.editing_phoneme_text = smp.phonemes[next].clone();
                        } else if tab_prev {
                            let prev = self.selected_phoneme.map(|i| i.saturating_sub(1)).unwrap_or(0);
                            self.selected_phoneme = Some(prev);
                            self.editing_phoneme_text = smp.phonemes[prev].clone();
                        }
                        if enter_play {
                            if let (Some(p_idx), Some(aud)) = (self.selected_phoneme, &self.loaded_audio) {
                                if p_idx < n_ph {
                                    self.audio_player.play_slice(
                                        &aud.samples,
                                        aud.sample_rate,
                                        smp.boundaries[p_idx],
                                        smp.boundaries[p_idx + 1],
                                    );
                                }
                            }
                        }
                        if nudge_left || nudge_right {
                            if let Some(bi) = self.selected_boundary {
                                if bi >= 1 && bi + 1 < smp.boundaries.len() {
                                    let step = if shift_held { 0.010_f64 } else { 0.001_f64 };
                                    let delta = if nudge_right { step } else { -step };
                                    let lo = smp.boundaries[bi - 1] + 0.005;
                                    let hi = smp.boundaries[bi + 1] - 0.005;
                                    if lo <= hi {
                                        self.undo_stack.push((smp.phonemes.clone(), smp.boundaries.clone()));
                                        self.redo_stack.clear();
                                        smp.boundaries[bi] = (smp.boundaries[bi] + delta).clamp(lo, hi);
                                        smp.dirty = true;
                                        smp.health = evaluate_sample_health(&smp.phonemes, &smp.boundaries);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if ctx.input(|i| i.key_pressed(Key::Space)) && !ctx.wants_keyboard_input() {
            if self.audio_player.is_playing() {
                self.audio_player.stop();
            } else if let Some(aud) = &self.loaded_audio {
                self.audio_player
                    .play_slice(&aud.samples, aud.sample_rate, 0.0, aud.duration_sec);
            }
        }
        }

        // 1. TOP MENU BAR + SVDBCreator-STYLE CONTROL STRIP
        egui::TopBottomPanel::top("top_menubar")
            .exact_height(24.0)
            .show(ctx, |ui| {
                egui::menu::bar(ui, |ui| {
                    ui.menu_button("File", |ui| {
                        if ui.add_enabled(self.project.is_some(), egui::Button::new("Back to Wizard")).clicked() {
                            self.audio_player.stop();
                            self.project = None;
                            self.loaded_audio = None;
                            self.selected_sample_idx = None;
                            ui.close_menu();
                        }
                        if ui.button("Open Project...").clicked() {
                            if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                                self.open_project_dir(dir);
                            }
                            ui.close_menu();
                        }
                        if ui.button(RichText::new("● Recording Mode").color(Color32::from_rgb(235, 110, 110))).clicked() {
                            self.audio_player.stop();
                            self.active_workspace = 2;
                            if self.audio_player.active_device_name != "System Default" {
                                self.recorder_ui.selected_output_device = Some(self.audio_player.active_device_name.clone());
                            }
                            self.recorder_ui.on_enter(self.project.as_ref(), &self.selected_group);
                            ui.close_menu();
                        }
                        if ui.add_enabled(self.project.is_some(), egui::Button::new("Import WAVs into Group...")).clicked() {
                            if let Some(files) = rfd::FileDialog::new().add_filter("WAV Audio", &["wav"]).pick_files() {
                                let grp = self.selected_group.clone();
                                if let Some(proj) = self.project.as_mut() {
                                    match import_wavs_into_group(proj, &grp, &files) {
                                        Ok(n) => self.log(format!("Imported {n} WAV file(s) into group '{grp}'.")),
                                        Err(e) => self.log(format!("Import error: {e}")),
                                    }
                                }
                            }
                            ui.close_menu();
                        }
                        let file_import_btns: Vec<(usize, crate::addons::AddonUiButton)> = self
                            .addons
                            .iter()
                            .enumerate()
                            .flat_map(|(ai, a)| {
                                a.manifest
                                    .ui_buttons
                                    .iter()
                                    .filter(|b| b.placement == "file_import")
                                    .cloned()
                                    .map(move |b| (ai, b))
                            })
                            .collect();
                        if !file_import_btns.is_empty() {
                            ui.separator();
                            for (ai, btn) in file_import_btns {
                                let resp = ui.button(&btn.label);
                                let resp = if !btn.tooltip.is_empty() { resp.on_hover_text(&btn.tooltip) } else { resp };
                                if resp.clicked() {
                                    self.invoke_addon_ui_button(ai, &btn);
                                    ui.close_menu();
                                }
                            }
                        }
                        if ui.add_enabled(self.selected_sample_idx.is_some(), egui::Button::new("Save Annotation (Ctrl+S)")).clicked() {
                            self.save_current_sample();
                            ui.close_menu();
                        }
                        ui.separator();
                        if ui.add_enabled(self.project.is_some() && !self.is_building, egui::Button::new("Build Voicebank...")).clicked() {
                            let def_name = format!("{}.nofs", self.voice_name.trim().replace(' ', "_"));
                            if let Some(out) = rfd::FileDialog::new()
                                .set_file_name(&def_name)
                                .add_filter("Voicebank (.nofs)", &["nofs"])
                                .save_file()
                            {
                                self.start_r2_build(out);
                            }
                            ui.close_menu();
                        }
                    });
                    ui.menu_button("Transport", |ui| {
                        let lbl = if self.audio_player.is_playing() { "Stop (Space)" } else { "Play (Space)" };
                        if ui.add_enabled(self.loaded_audio.is_some(), egui::Button::new(lbl)).clicked() {
                            if self.audio_player.is_playing() {
                                self.audio_player.stop();
                            } else if let Some(aud) = &self.loaded_audio {
                                self.audio_player.play_slice(&aud.samples, aud.sample_rate, 0.0, aud.duration_sec);
                            }
                            ui.close_menu();
                        }
                    });
                    ui.menu_button("Edit", |ui| {
                        if ui.add_enabled(!self.undo_stack.is_empty(), egui::Button::new("Undo (Ctrl+Z)")).clicked() {
                            self.undo_annotation();
                            ui.close_menu();
                        }
                        if ui.add_enabled(!self.redo_stack.is_empty(), egui::Button::new("Redo (Ctrl+Shift+Z)")).clicked() {
                            self.redo_annotation();
                            ui.close_menu();
                        }
                        ui.separator();
                        if ui.add_enabled(self.selected_sample_idx.is_some(), egui::Button::new("Draft Labels from Filename (Current)")).clicked() {
                            if let (Some(proj), Some(s_idx)) = (self.project.as_mut(), self.selected_sample_idx) {
                                if let Some(smp) = proj.samples_by_group.get_mut(&self.selected_group).and_then(|v| v.get_mut(s_idx)) {
                                    self.undo_stack.push((smp.phonemes.clone(), smp.boundaries.clone()));
                                    self.redo_stack.clear();
                                    let dur = self.loaded_audio.as_ref().map(|a| a.duration_sec).unwrap_or_else(|| wav_duration_sec(&smp.wav_path));
                                    draft_sample_from_filename(smp, dur);
                                }
                            }
                            self.status_banner = "Drafted labels from filename".to_string();
                            ui.close_menu();
                        }
                        if ui.add_enabled(self.project.is_some(), egui::Button::new("Draft Labels from Filenames (All in Group)")).clicked() {
                            let grp = self.selected_group.clone();
                            let mut cnt = 0usize;
                            if let Some(proj) = self.project.as_mut() {
                                if let Some(smps) = proj.samples_by_group.get_mut(&grp) {
                                    for smp in smps.iter_mut() {
                                        let dur = wav_duration_sec(&smp.wav_path);
                                        draft_sample_from_filename(smp, dur);
                                        let _ = save_sample_annotation(smp);
                                        cnt += 1;
                                    }
                                }
                            }
                            self.log(format!("Drafted labels from filenames for {cnt} take(s) in '{grp}'."));
                            ui.close_menu();
                        }
                    });
                    ui.menu_button("View", |ui| {
                        ui.checkbox(&mut self.show_spectrogram, "Show Spectrogram Lane");
                        ui.checkbox(&mut self.show_pitch_curve, "Show Pitch Curve (F0)");
                        ui.checkbox(&mut self.show_inspector, "Show Inspector / Settings");
                        ui.checkbox(&mut self.show_console, "Show Build Console");
                        if ui.button("Fit Audio to View").clicked() {
                            self.fit_requested = true;
                            ui.close_menu();
                        }
                    });
                    ui.menu_button("Settings", |ui| {
                        ui.menu_button("Pitch Estimator", |ui| {
                            ui.selectable_value(&mut self.pitch_mode, PitchEstimatorMode::HarmonicRefined, "Harmonic");
                            ui.selectable_value(&mut self.pitch_mode, PitchEstimatorMode::YinFast, "YIN");
                            ui.selectable_value(&mut self.pitch_mode, PitchEstimatorMode::SwiftF0Onnx, "SwiftF0");
                        });
                        ui.menu_button("Analysis Threads", |ui| {
                            ui.selectable_value(&mut self.analysis_threads, 0, "Auto (All Cores)");
                            for n in [1usize, 2, 4, 8, 16] {
                                ui.selectable_value(&mut self.analysis_threads, n, format!("{n} thread(s)"));
                            }
                        });
                        ui.menu_button("Audio Output Device", |ui| {
                            if ui.selectable_label(self.audio_player.active_device_name == "System Default", "System Default").clicked() {
                                let _ = self.audio_player.select_device(None);
                                self.recorder_ui.set_output_device(None);
                                ui.close_menu();
                            }
                            let devs = self.audio_devices.clone();
                            for d in devs {
                                if ui.selectable_label(self.audio_player.active_device_name == d, &d).clicked() {
                                    if let Err(e) = self.audio_player.select_device(Some(&d)) {
                                        self.log(format!("Audio device error: {e}"));
                                    }
                                    self.recorder_ui.set_output_device(Some(&d));
                                    ui.close_menu();
                                }
                            }
                            ui.separator();
                            if ui.button("Refresh Devices").clicked() {
                                self.audio_devices = AudioPlayer::list_output_devices();
                                let cur = if self.audio_player.active_device_name == "System Default" {
                                    None
                                } else {
                                    Some(self.audio_player.active_device_name.clone())
                                };
                                self.recorder_ui.set_output_device(cur.as_deref());
                            }
                        });
                        ui.menu_button("Theme", |ui| {
                            if ui.selectable_label(self.active_theme_id == "default", "Silica Dark (Default)").clicked() {
                                self.apply_addon_theme(ctx, None);
                                ui.close_menu();
                            }
                            let addon_themes: Vec<(String, AddonTheme)> = self
                                .addons
                                .iter()
                                .flat_map(|a| {
                                    a.manifest
                                        .themes
                                        .iter()
                                        .cloned()
                                        .map(move |t| (a.manifest.name.clone(), t))
                                })
                                .collect();
                            if !addon_themes.is_empty() {
                                ui.separator();
                                for (aname, th) in addon_themes {
                                    let lbl = format!("{} ({})", th.name, aname);
                                    if ui.selectable_label(self.active_theme_id == th.id, lbl).clicked() {
                                        self.apply_addon_theme(ctx, Some(&th));
                                        ui.close_menu();
                                    }
                                }
                            }
                        });
                    });
                    ui.menu_button("Addons", |ui| {
                        if ui.button("Manage Addons...").clicked() {
                            self.show_addons_window = true;
                            ui.close_menu();
                        }
                        if ui.button("Reload Addons").clicked() {
                            self.addons = discover_addons();
                            ui.close_menu();
                        }
                        let menu_btns: Vec<(DiscoveredAddon, crate::addons::AddonUiButton)> = self
                            .addons
                            .iter()
                            .flat_map(|a| {
                                a.manifest
                                    .ui_buttons
                                    .iter()
                                    .filter(|b| b.placement == "menu" || b.placement == "both")
                                    .cloned()
                                    .map(move |b| (a.clone(), b))
                            })
                            .collect();
                        if !menu_btns.is_empty() {
                            ui.separator();
                            for (addon, btn) in menu_btns {
                                let resp = ui.button(&btn.label);
                                let resp = if !btn.tooltip.is_empty() { resp.on_hover_text(&btn.tooltip) } else { resp };
                                if resp.clicked() {
                                    let act_ctx = self.current_addon_context();
                                    let (tx, rx) = mpsc::channel();
                                    match run_addon_action(addon, btn.label.clone(), btn.args.clone(), btn.detached, act_ctx, Some(tx)) {
                                        Ok(()) => {
                                            if !btn.detached {
                                                self.addon_rx = Some(rx);
                                                self.addon_running = true;
                                                self.show_console = true;
                                            }
                                        }
                                        Err(e) => self.log(e),
                                    }
                                    ui.close_menu();
                                }
                            }
                        }
                    });
                    ui.separator();
                    if ui.selectable_label(self.active_workspace == 0, RichText::new("Editor").strong()).clicked() {
                        if self.active_workspace == 2 {
                            self.recorder_ui.on_leave();
                            if self.recorder_ui.project_modified {
                                self.recorder_ui.project_modified = false;
                                if let Some(root) = self.project.as_ref().map(|p| p.root_dir.clone()) {
                                    self.open_project_dir(root);
                                }
                            }
                        }
                        self.active_workspace = 0;
                    }

                    if let Some(pdir) = self.svp_preview_addon_dir() {
                        self.svp_preview.addon_dir = Some(pdir);
                        if ui.selectable_label(self.active_workspace == 1, RichText::new("Silica Studio").strong().color(Color32::from_rgb(138, 198, 64))).clicked() {
                            if self.active_workspace == 2 {
                                self.recorder_ui.on_leave();
                            }
                            self.active_workspace = 1;
                        }
                    } else if self.active_workspace == 1 {
                        self.active_workspace = 0;
                    }
                });
            });

        if self.active_workspace == 2 {
            match self.recorder_ui.show_ui(ctx, self.project.as_ref()) {
                RecorderAction::None => {}
                RecorderAction::BackToEditor { reload_project } => {
                    self.active_workspace = 0;
                    if reload_project {
                        if let Some(root) = self.project.as_ref().map(|p| p.root_dir.clone()) {
                            self.open_project_dir(root);
                        }
                    }
                }
                RecorderAction::CreateProjectGroup { name, is_voice_color } => {
                    match crate::project::validate_group_dirname(&name) {
                        Ok(safe_name) => {
                            if let Some(proj) = self.project.as_mut() {
                                let wav_root = if proj.root_dir.join("wav").is_dir() {
                                    proj.root_dir.join("wav")
                                } else {
                                    proj.root_dir.clone()
                                };
                                let gdir = wav_root.join(&safe_name);
                                let _ = std::fs::create_dir_all(&gdir);
                                if !proj.groups_order.contains(&safe_name) {
                                    proj.groups_order.push(safe_name.clone());
                                }
                                proj.samples_by_group.entry(safe_name.clone()).or_default();
                                if is_voice_color {
                                    proj.vocal_mode_groups.insert(safe_name.clone());
                                }
                                let _ = crate::project::save_project_manifest(proj);
                                self.selected_group = safe_name;
                            }
                            self.recorder_ui.refresh_recorded_map(self.project.as_ref());
                        }
                        Err(e) => self.log(format!("Create group blocked: {e}")),
                    }
                }
                RecorderAction::OutputDeviceChanged(dev) => {
                    if let Err(e) = self.audio_player.select_device(dev.as_deref()) {
                        self.log(format!("Audio device error: {e}"));
                    }
                }
            }
            return;
        }

        if self.active_workspace == 1 {
            let proj_ref = self.project.as_ref();
            let last_nofs_ref = self.last_built_nofs.as_deref();
            self.svp_preview.show_ui(ctx, proj_ref, last_nofs_ref, &mut self.audio_player);
            return;
        }

        if self.project.is_some() {
        egui::TopBottomPanel::top("top_toolbar")
            .exact_height(34.0)
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.label(
                        RichText::new("SILICA CREATOR")
                            .strong()
                            .size(13.5)
                            .color(Color32::from_rgb(112, 206, 120)),
                    );
                    ui.separator();
                    if ui.button("Open Project...").clicked() {
                        if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                            self.open_project_dir(dir);
                        }
                    }
                    if ui
                        .add_enabled(self.selected_sample_idx.is_some(), egui::Button::new("Save"))
                        .clicked()
                    {
                        self.save_current_sample();
                    }
                    ui.separator();
                    let play_lbl = if self.audio_player.is_playing() { "Stop" } else { "Play" };
                    if ui
                        .add_enabled(self.loaded_audio.is_some(), egui::Button::new(play_lbl))
                        .clicked()
                    {
                        if self.audio_player.is_playing() {
                            self.audio_player.stop();
                        } else if let Some(aud) = &self.loaded_audio {
                            self.audio_player
                                .play_slice(&aud.samples, aud.sample_rate, 0.0, aud.duration_sec);
                        }
                    }
                    ui.checkbox(&mut self.show_spectrogram, "Spectrogram");
                    ui.separator();
                    let build_btn = egui::Button::new(
                        RichText::new(if self.is_building { "Building..." } else { "Build Voicebank" })
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .fill(Color32::from_rgb(66, 148, 76));
                    if ui.add_enabled(self.project.is_some() && !self.is_building, build_btn).clicked() {
                        let def_name = format!(
                            "{}.nofs",
                            self.voice_name.trim().replace(' ', "_")
                        );
                        if let Some(out) = rfd::FileDialog::new()
                            .set_file_name(&def_name)
                            .add_filter("Voicebank (.nofs)", &["nofs"])
                            .save_file()
                        {
                            self.start_r2_build(out);
                        }
                    }
                    if self.is_building {
                        ui.add(egui::ProgressBar::new(self.build_progress).desired_width(140.0).show_percentage());
                    }
                    let tb_btns: Vec<(DiscoveredAddon, crate::addons::AddonUiButton)> = self
                        .addons
                        .iter()
                        .flat_map(|a| {
                            a.manifest
                                .ui_buttons
                                .iter()
                                .filter(|b| b.placement == "toolbar" || b.placement == "both")
                                .cloned()
                                .map(move |b| (a.clone(), b))
                        })
                        .collect();
                    for (addon, btn) in tb_btns {
                        let mut eb = egui::Button::new(RichText::new(&btn.label).strong().color(Color32::WHITE));
                        if let Some([r, g, b]) = parse_hex_rgb(&btn.color_hex) {
                            eb = eb.fill(Color32::from_rgb(r, g, b));
                        }
                        let resp = ui.add(eb);
                        let resp = if !btn.tooltip.is_empty() { resp.on_hover_text(&btn.tooltip) } else { resp };
                        if resp.clicked() {
                            let act_ctx = self.current_addon_context();
                            let (tx, rx) = mpsc::channel();
                            match run_addon_action(addon, btn.label.clone(), btn.args.clone(), btn.detached, act_ctx, Some(tx)) {
                                Ok(()) => {
                                    if !btn.detached {
                                        self.addon_rx = Some(rx);
                                        self.addon_running = true;
                                        self.show_console = true;
                                    }
                                }
                                Err(e) => self.log(e),
                            }
                        }
                    }
                    if ui.add_enabled(self.loaded_audio.is_some(), egui::Button::new("Fit")).clicked() {
                        self.fit_requested = true;
                    }
                    if ui.add_enabled(self.selected_sample_idx.is_some(), egui::Button::new("Edit Sequence")).clicked() {
                        if let (Some(proj), Some(s_idx)) = (&self.project, self.selected_sample_idx) {
                            if let Some(smp) = proj.samples_by_group.get(&self.selected_group).and_then(|v| v.get(s_idx)) {
                                self.seq_editor_text = smp.phonemes.join(" ");
                                self.show_seq_editor = true;
                            }
                        }
                    }
                    if ui.add_enabled(self.project.is_some(), egui::Button::new("Coverage")).clicked() {
                        if let Some(proj) = &self.project {
                            self.coverage_report = Some(compute_coverage(proj, &self.selected_group));
                            self.show_coverage_window = true;
                        }
                    }
                    if ui.add_enabled(!self.undo_stack.is_empty(), egui::Button::new("Undo")).clicked() {
                        self.undo_annotation();
                    }
                    if ui.add_enabled(!self.redo_stack.is_empty(), egui::Button::new("Redo")).clicked() {
                        self.redo_annotation();
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let addon_lbl = format!("Addons ({})", self.addons.len());
                        if ui.selectable_label(self.show_addons_window, addon_lbl).clicked() {
                            self.show_addons_window = !self.show_addons_window;
                        }
                        if ui.selectable_label(self.show_inspector, "Inspector").clicked() {
                            self.show_inspector = !self.show_inspector;
                        }
                        if ui.selectable_label(self.show_console, "Console").clicked() {
                            self.show_console = !self.show_console;
                        }
                    });
                });
            });

        }

        // 2. SVDBCreator-STYLE THIN STATUS BAR + COLLAPSIBLE BUILD CONSOLE
        egui::TopBottomPanel::bottom("bottom_status_bar")
            .exact_height(22.0)
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.label(RichText::new(&self.status_banner).small().color(Color32::from_rgb(0x90, 0xEE, 0x91)));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new("Space: Play | Enter: Audition | Ctrl+Scroll: Zoom | Shift+Drag: Ripple | F1: Shortcuts")
                                .small()
                                .color(Color32::from_gray(145)),
                        );
                    });
                });
            });

        if self.show_console {
            egui::SidePanel::right("right_build_log")
                .resizable(true)
                .default_width(340.0)
                .min_width(220.0)
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Build Log").strong().size(12.5));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("Hide").clicked() {
                                self.show_console = false;
                            }
                            if ui.small_button("Clear Log").clicked() {
                                self.console_logs.clear();
                                self.status_banner = "Build Log cleared".to_string();
                            }
                        });
                    });
                    ui.separator();
                    let log_buf = self.console_logs.join("\n");
                    egui::ScrollArea::vertical()
                        .stick_to_bottom(true)
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            let mut log_ref: &str = log_buf.as_str();
                            ui.add(
                                egui::TextEdit::multiline(&mut log_ref)
                                    .font(egui::TextStyle::Monospace)
                                    .desired_width(f32::INFINITY)
                                    .desired_rows(24)
                                    .frame(false),
                            );
                        });
                });
        }

        // 3. LEFT PANEL: SVDBCreator-STYLE FILE LIST (only shown when a project is open)
        if self.project.is_some() {
            egui::SidePanel::left("left_explorer")
                .resizable(true)
                .default_width(300.0)
                .min_width(220.0)
                .frame(egui::Frame::none().fill(Color32::from_rgb(0x19, 0x19, 0x19)).inner_margin(egui::Margin::same(6.0_f32)))
                .show(ctx, |ui| {
                    let mut remove_cur_group = false;
                    let mut make_default_group = false;
                    let mut wavs_to_import: Option<Vec<PathBuf>> = None;
                    let groups: Vec<String> = self
                        .project
                        .as_ref()
                        .map(|p| p.groups_order.clone())
                        .unwrap_or_default();
                    let is_def = groups.first().map(|g| g == &self.selected_group).unwrap_or(false);
                    ui.horizontal(|ui| {
                        ui.label("Group:");
                        egui::ComboBox::from_id_salt("svdb_group_combo")
                            .selected_text(if is_def { format!("{} (default)", self.selected_group) } else { self.selected_group.clone() })
                            .width(115.0)
                            .show_ui(ui, |ui| {
                                for g in &groups {
                                    if ui.selectable_value(&mut self.selected_group, g.clone(), g).changed() {
                                        self.selected_sample_idx = None;
                                    }
                                }
                            });
                        if ui.small_button("+").on_hover_text("Add pitch group").clicked() {
                            self.show_add_group_window = true;
                        }
                        if ui.add_enabled(groups.len() > 1, egui::Button::new("-").small()).on_hover_text("Remove pitch group").clicked() {
                            remove_cur_group = true;
                        }
                        if ui.add_enabled(!is_def, egui::Button::new("Default").small()).clicked() {
                            make_default_group = true;
                        }
                    });
                    ui.horizontal(|ui| {
                        if ui.small_button("+ Import WAVs...").clicked() {
                            wavs_to_import = rfd::FileDialog::new().add_filter("WAV Audio", &["wav"]).pick_files();
                        }
                    });
                    if remove_cur_group {
                        let rem = self.selected_group.clone();
                        if let Some(p) = self.project.as_mut() {
                            p.groups_order.retain(|g| g != &rem);
                            p.samples_by_group.remove(&rem);
                            self.build_selected_groups.remove(&rem);
                            self.selected_group = p.groups_order.first().cloned().unwrap_or_default();
                            self.selected_sample_idx = None;
                            self.loaded_audio = None;
                        }
                        return;
                    }
                    if make_default_group {
                        let cur = self.selected_group.clone();
                        if let Some(p) = self.project.as_mut() {
                            p.groups_order.retain(|g| g != &cur);
                            p.groups_order.insert(0, cur);
                        }
                        return;
                    }
                    if let Some(files) = wavs_to_import {
                        let grp = self.selected_group.clone();
                        if let Some(p) = self.project.as_mut() {
                            match import_wavs_into_group(p, &grp, &files) {
                                Ok(n) => self.log(format!("Imported {n} WAV file(s) into '{grp}'.")),
                                Err(e) => self.log(format!("Import error: {e}")),
                            }
                        }
                    }
                    if let Some(proj) = &self.project {
                        ui.add_space(4.0);

                        if let Some(smps) = proj.samples_by_group.get(&self.selected_group) {
                            let ok_cnt = smps.iter().filter(|s| !matches!(s.health, HealthStatus::Warning(_))).count();
                            let total_cnt = smps.len().max(1);
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(format!("{ok_cnt}/{} takes ready", smps.len()))
                                        .small()
                                        .color(Color32::from_gray(190)),
                                );
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    let frac = ok_cnt as f32 / total_cnt as f32;
                                    let (bar_r, _) = ui.allocate_exact_size(Vec2::new(64.0, 8.0), Sense::hover());
                                    ui.painter().rect_filled(bar_r, 4.0_f32, Color32::from_rgb(0x30, 0x30, 0x30));
                                    let fill_r = Rect::from_min_max(
                                        bar_r.min,
                                        Pos2::new(bar_r.left() + bar_r.width() * frac, bar_r.bottom()),
                                    );
                                    ui.painter().rect_filled(fill_r, 4.0_f32, Color32::from_rgb(0x4A, 0xD9, 0x4A));
                                });
                            });
                            ui.add_space(3.0);
                            ui.add(
                                egui::TextEdit::singleline(&mut self.search_query)
                                    .hint_text("Search filename or phoneme...")
                                    .desired_width(f32::INFINITY),
                            );
                            ui.checkbox(&mut self.only_warnings, "Only annotation warnings");
                            ui.add_space(3.0);

                            let mut clicked_idx: Option<usize> = None;
                            let q = self.search_query.to_lowercase();
                            egui::ScrollArea::vertical().show(ui, |ui| {
                                for (idx, smp) in smps.iter().enumerate() {
                                    let is_warn = matches!(smp.health, HealthStatus::Warning(_));
                                    if self.only_warnings && !is_warn {
                                        continue;
                                    }
                                    if !q.is_empty() && !smp.sample_id.to_lowercase().contains(&q) {
                                        continue;
                                    }
                                    let selected = self.selected_sample_idx == Some(idx);
                                    let row_h = 22.0_f32;
                                    let (row_r, resp) = ui.allocate_exact_size(
                                        Vec2::new(ui.available_width(), row_h),
                                        Sense::click(),
                                    );
                                    let bg = if selected {
                                        Color32::from_rgb(0x2A, 0x4A, 0x32)
                                    } else if idx % 2 == 0 {
                                        Color32::from_rgb(0x1C, 0x1C, 0x1C)
                                    } else {
                                        Color32::from_rgb(0x19, 0x19, 0x19)
                                    };
                                    ui.painter().rect_filled(row_r, 0.0_f32, bg);
                                    if selected {
                                        let bar = Rect::from_min_max(
                                            Pos2::new(row_r.right() - 3.0_f32, row_r.top()),
                                            row_r.max,
                                        );
                                        ui.painter().rect_filled(bar, 0.0_f32, Color32::from_rgb(0x90, 0xEE, 0x91));
                                    }
                                    let dot_col = if is_warn {
                                        Color32::from_rgb(0xFF, 0x8A, 0x5C)
                                    } else {
                                        Color32::from_rgb(0x8F, 0xD4, 0xFF)
                                    };
                                    ui.painter().circle_filled(
                                        Pos2::new(row_r.left() + 9.0_f32, row_r.center().y),
                                        3.2_f32,
                                        dot_col,
                                    );
                                    let dirty_mark = if smp.dirty { "*" } else { "" };
                                    ui.painter().text(
                                        Pos2::new(row_r.left() + 18.0_f32, row_r.center().y),
                                        egui::Align2::LEFT_CENTER,
                                        format!("{}{}.wav", smp.sample_id, dirty_mark),
                                        FontId::proportional(12.5_f32),
                                        Color32::from_gray(232),
                                    );
                                    if let HealthStatus::Warning(ref w) = smp.health {
                                        resp.clone().on_hover_text(w);
                                    }
                                    if resp.clicked() {
                                        clicked_idx = Some(idx);
                                    }
                                }
                            });
                            if let Some(idx) = clicked_idx {
                                self.select_sample(idx);
                            }
                        }
                    }
                });
        }

        // 4. COLLAPSIBLE RIGHT PANEL: VOICEBANK PROPERTIES & PHONEME INSPECTOR
        if self.project.is_some() && self.show_inspector {
        egui::SidePanel::right("right_inspector")
            .resizable(true)
            .default_width(240.0)
            .min_width(200.0)
            .show(ctx, |ui| {
                ui.heading("Voicebank Settings");
                ui.separator();
                ui.label("Display Name");
                ui.text_edit_singleline(&mut self.voice_name);
                ui.label("Version");
                ui.text_edit_singleline(&mut self.voice_version);
                ui.label("Vendor");
                ui.text_edit_singleline(&mut self.voice_vendor);
                ui.label("Profile Image (profile.png)");
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut self.profile_png_path).hint_text("Optional avatar PNG").desired_width(135.0));
                    if ui.button("...").on_hover_text("Browse profile.png").clicked() {
                        if let Some(p) = rfd::FileDialog::new().add_filter("PNG Image", &["png"]).pick_file() {
                            self.profile_png_path = p.display().to_string();
                        }
                    }
                    if !self.profile_png_path.is_empty() && ui.button("X").clicked() {
                        self.profile_png_path.clear();
                    }
                });
                ui.label("Background Image (background.png)");
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut self.background_png_path).hint_text("Optional standing PNG").desired_width(135.0));
                    if ui.button("...").on_hover_text("Browse background.png").clicked() {
                        if let Some(p) = rfd::FileDialog::new().add_filter("PNG Image", &["png"]).pick_file() {
                            self.background_png_path = p.display().to_string();
                        }
                    }
                    if !self.background_png_path.is_empty() && ui.button("X").clicked() {
                        self.background_png_path.clear();
                    }
                });
                ui.add(egui::Slider::new(&mut self.target_dbfs, -24.0..=-12.0).text("Loudness (dB)"));
                ui.checkbox(&mut self.auto_sanitize, "Auto-clean labels");
                ui.checkbox(&mut self.export_sfpk, "Also export installer package (.sfpk)");
                ui.checkbox(&mut self.synth_missing_cl_br, "Auto-fill missing cl / br (only if unrecorded)");
                ui.checkbox(&mut self.neural_align, "Neural Boundary Refiner (1D-CNN)").on_hover_text("Refines phoneme boundaries with the bundled 1D-CNN boundary refiner");
                ui.checkbox(&mut self.store_llsm, "High-Detail Voice Mode (Larger File)").on_hover_text("Stores full harmonic and breath detail; leave unchecked for standard compact voicebanks");
                ui.horizontal(|ui| {
                    ui.label("Auto-Pitch Tuning:");
                    let ap_label = match self.auto_pitch_mode {
                        crate::r2_models::AutoPitchMode::Gen1 => "Classic (Recommended)",
                        crate::r2_models::AutoPitchMode::Gen3 => "Experimental (Gen-3)",
                        crate::r2_models::AutoPitchMode::Off => "Off",
                    };
                    egui::ComboBox::from_id_salt("auto_pitch_mode")
                        .selected_text(ap_label)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut self.auto_pitch_mode, crate::r2_models::AutoPitchMode::Gen1, "Classic (Recommended)");
                            ui.selectable_value(&mut self.auto_pitch_mode, crate::r2_models::AutoPitchMode::Gen3, "Experimental (Gen-3)");
                            ui.selectable_value(&mut self.auto_pitch_mode, crate::r2_models::AutoPitchMode::Off, "Off");
                        });
                });
                let mut toggle_vm_group: Option<String> = None;
                let mut alias_edit: Option<(String, String)> = None;
                let mut rename_commit: Option<(String, String)> = None;
                let mut import_color_folder: Option<PathBuf> = None;
                let mut dup_alias_warning: Option<String> = None;
                if let Some(proj) = &self.project {
                    if !proj.groups_order.is_empty() {
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Pitch / Voice Color Groups:").strong().size(12.0));
                            if ui.small_button("+ Import Color Folder...").on_hover_text("Import a folder of WAVs as a new Voice Color group").clicked() {
                                import_color_folder = rfd::FileDialog::new().pick_folder();
                            }
                        });
                        let mut seen_al: std::collections::HashSet<String> = std::collections::HashSet::new();
                        for g in &proj.groups_order {
                            if !self.build_selected_groups.contains(g) {
                                continue;
                            }
                            let eff = proj.group_aliases.get(g).filter(|s| !s.trim().is_empty()).unwrap_or(g).trim().to_string();
                            if !seen_al.insert(eff.clone()) {
                                dup_alias_warning = Some(eff);
                            }
                        }
                        if let Some(dup) = &dup_alias_warning {
                            ui.label(
                                RichText::new(format!("Warning: duplicate alias '{}' (will auto-suffix pitch on build)", dup))
                                    .size(10.5)
                                    .color(Color32::from_rgb(240, 185, 70)),
                            );
                        }
                        for g in &proj.groups_order {
                            let is_vm = proj.vocal_mode_groups.contains(g);
                            let is_renaming = self.rename_group_target.as_deref() == Some(g.as_str());
                            ui.horizontal(|ui| {
                                let mut checked = self.build_selected_groups.contains(g);
                                if ui.checkbox(&mut checked, if is_renaming { "" } else { g.as_str() }).changed() {
                                    if checked {
                                        self.build_selected_groups.insert(g.clone());
                                    } else {
                                        self.build_selected_groups.remove(g);
                                    }
                                }
                                if is_renaming {
                                    ui.add(egui::TextEdit::singleline(&mut self.rename_group_draft).desired_width(86.0));
                                    if ui.small_button("OK").clicked() {
                                        rename_commit = Some((g.clone(), self.rename_group_draft.trim().to_string()));
                                    }
                                    if ui.small_button("X").clicked() {
                                        self.rename_group_target = None;
                                    }
                                } else {
                                    let vm_btn = egui::Button::new(
                                        RichText::new(if is_vm { "Voice Color" } else { "Base" })
                                            .size(10.5)
                                            .color(if is_vm { Color32::WHITE } else { Color32::from_gray(190) }),
                                    )
                                    .fill(if is_vm {
                                        Color32::from_rgb(122, 74, 186)
                                    } else {
                                        Color32::from_rgb(48, 52, 60)
                                    });
                                    if ui
                                        .add(vm_btn)
                                        .on_hover_text("Switch between Base Pitch and Voice Color")
                                        .clicked()
                                    {
                                        toggle_vm_group = Some(g.clone());
                                    }
                                    if ui.small_button("Rename").on_hover_text("Rename this group / Voice Color folder").clicked() {
                                        self.rename_group_target = Some(g.clone());
                                        self.rename_group_draft = g.clone();
                                    }
                                }
                            });
                            if is_vm {
                                ui.horizontal(|ui| {
                                    ui.add_space(20.0);
                                    ui.label(RichText::new("Alias:").size(10.5).color(Color32::from_gray(170)));
                                    let mut cur_al = proj.group_aliases.get(g).cloned().unwrap_or_default();
                                    let resp = ui.add(
                                        egui::TextEdit::singleline(&mut cur_al)
                                            .hint_text("e.g. W_D4 / Whisper")
                                            .desired_width(115.0),
                                    );
                                    if resp.changed() {
                                        alias_edit = Some((g.clone(), cur_al));
                                    }
                                });
                            }
                        }
                    }
                }
                if let Some(tg) = toggle_vm_group {
                    if let Some(proj) = self.project.as_mut() {
                        if proj.vocal_mode_groups.contains(&tg) {
                            proj.vocal_mode_groups.remove(&tg);
                        } else {
                            proj.vocal_mode_groups.insert(tg.clone());
                        }
                        let _ = crate::project::save_project_manifest(proj);
                    }
                }
                if let Some((g_key, new_al)) = alias_edit {
                    if let Some(proj) = self.project.as_mut() {
                        if new_al.trim().is_empty() {
                            proj.group_aliases.remove(&g_key);
                        } else {
                            proj.group_aliases.insert(g_key, new_al.trim().to_string());
                        }
                        let _ = crate::project::save_project_manifest(proj);
                    }
                }
                if let Some(folder) = import_color_folder {
                    let gname = folder
                        .file_name()
                        .map(|s| s.to_string_lossy().trim().to_string())
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| "VoiceColor".to_string());
                    let wavs: Vec<PathBuf> = std::fs::read_dir(&folder)
                        .into_iter()
                        .flatten()
                        .flatten()
                        .map(|e| e.path())
                        .filter(|p| p.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("wav")).unwrap_or(false))
                        .collect();
                    if wavs.is_empty() {
                        self.log(format!("No .wav files found in {}", folder.display()));
                    } else if let Some(proj) = self.project.as_mut() {
                        let wav_root = if proj.root_dir.join("wav").is_dir() {
                            proj.root_dir.join("wav")
                        } else {
                            proj.root_dir.clone()
                        };
                        let _ = std::fs::create_dir_all(wav_root.join(&gname));
                        if !proj.groups_order.contains(&gname) {
                            proj.groups_order.push(gname.clone());
                            proj.samples_by_group.insert(gname.clone(), Vec::new());
                        }
                        proj.vocal_mode_groups.insert(gname.clone());
                        match import_wavs_into_group(proj, &gname, &wavs) {
                            Ok(n) => {
                                let _ = crate::project::save_project_manifest(proj);
                                self.build_selected_groups.insert(gname.clone());
                                self.selected_group = gname.clone();
                                self.log(format!("Imported {} WAV(s) as Voice Color '{}'.", n, gname));
                            }
                            Err(e) => self.log(format!("Import Color Folder error: {e}")),
                        }
                    }
                }
                if let Some((old_g, new_g)) = rename_commit {
                    self.rename_group_target = None;
                    if !new_g.is_empty() && new_g != old_g {
                        let res = if let Some(proj) = self.project.as_mut() {
                            crate::project::rename_project_group(proj, &old_g, &new_g)
                        } else {
                            Ok(())
                        };
                        match res {
                            Ok(()) => {
                                if self.build_selected_groups.remove(&old_g) {
                                    self.build_selected_groups.insert(new_g.clone());
                                }
                                if self.selected_group == old_g {
                                    self.selected_group = new_g.clone();
                                }
                                self.log(format!("Renamed group '{}' -> '{}'.", old_g, new_g));
                            }
                            Err(e) => self.log(format!("Rename failed: {e}")),
                        }
                    }
                }
                ui.separator();

                ui.heading("Selected Phoneme");
                if let (Some(proj), Some(s_idx), Some(p_idx)) = (
                    self.project.as_mut(),
                    self.selected_sample_idx,
                    self.selected_phoneme,
                ) {
                    if let Some(smp) = proj
                        .samples_by_group
                        .get_mut(&self.selected_group)
                        .and_then(|v| v.get_mut(s_idx))
                    {
                        if p_idx < smp.phonemes.len() {
                            let dt_ms = (smp.boundaries[p_idx + 1] - smp.boundaries[p_idx]) * 1000.0;
                            ui.label(format!("Span: {:.1} ms", dt_ms));
                            ui.horizontal(|ui| {
                                ui.label("Label:");
                                let resp = ui.text_edit_singleline(&mut self.editing_phoneme_text);
                                if resp.changed() && !self.editing_phoneme_text.trim().is_empty() {
                                    smp.phonemes[p_idx] = self.editing_phoneme_text.trim().to_string();
                                    smp.dirty = true;
                                    smp.health = evaluate_sample_health(&smp.phonemes, &smp.boundaries);
                                }
                            });
                            if ui.button("Audition Phoneme").clicked() {
                                if let Some(aud) = &self.loaded_audio {
                                    self.audio_player.play_slice(
                                        &aud.samples,
                                        aud.sample_rate,
                                        smp.boundaries[p_idx],
                                        smp.boundaries[p_idx + 1],
                                    );
                                }
                            }
                        }
                    }
                } else {
                    ui.label(RichText::new("Click any phoneme ribbon on the waveform to inspect, rename, or audition it.").weak());
                }
            });
        }

        // 5. CENTER WORKSPACE: WAVEFORM + SPECTROGRAM + DRAGGABLE PHONEME BOUNDARIES
        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(Color32::from_rgb(0x24, 0x24, 0x24)))
            .show(ctx, |ui| {
            if self.project.is_none() {
                // EXACT SVDBCreator Centered Startup Wizard
                let avail = ui.available_size();
                let card_w = 430.0_f32;
                let card_h = 260.0_f32;
                let top_pad = ((avail.y - card_h) * 0.42_f32).max(24.0_f32);
                let left_pad = ((avail.x - card_w) * 0.5_f32).max(16.0_f32);

                ui.add_space(top_pad);
                ui.horizontal(|ui| {
                    ui.add_space(left_pad);
                    ui.vertical(|ui| {
                        ui.set_width(card_w);
                        ui.vertical_centered(|ui| {
                            ui.label(
                                RichText::new("Silica Creator")
                                    .strong()
                                    .size(24.0_f32)
                                    .color(Color32::WHITE),
                            );
                        });
                        ui.add_space(20.0);

                        egui::Grid::new("wizard_form_grid")
                            .num_columns(2)
                            .spacing([14.0_f32, 10.0_f32])
                            .show(ui, |ui| {
                                ui.label(RichText::new("Database Name:").size(13.0_f32));
                                ui.add(
                                    egui::TextEdit::singleline(&mut self.voice_name)
                                        .desired_width(280.0_f32),
                                );
                                ui.end_row();

                                ui.label(RichText::new("Language:").size(13.0_f32));
                                egui::ComboBox::from_id_salt("wizard_lang_combo")
                                    .selected_text(&self.wizard_language)
                                    .width(280.0_f32)
                                    .show_ui(ui, |ui| {
                                        for opt in ["Japanese", "English", "Mandarin", "Cantonese", "Spanish", "Korean", "French", "German", "Portuguese"] {
                                            ui.selectable_value(&mut self.wizard_language, opt.to_string(), opt);
                                        }
                                    });
                                ui.end_row();

                                ui.label(RichText::new("Phone Table:").size(13.0_f32));
                                ui.horizontal(|ui| {
                                    if ui.button("Load Phone Table...").clicked() {
                                        if let Some(pt_file) = rfd::FileDialog::new().add_filter("Phone Table JSON", &["json"]).pick_file() {
                                            if let Ok(raw) = std::fs::read_to_string(&pt_file) {
                                                if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
                                                    let cnt = val.get("phones").and_then(|v| v.as_array()).map(|a| a.len()).unwrap_or(0);
                                                    let fname = pt_file.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
                                                    self.custom_phone_table_info = format!("{cnt} phones ({fname})");
                                                    self.log(format!("Loaded custom phone table: {} ({cnt} phones)", pt_file.display()));
                                                }
                                            }
                                        }
                                    }
                                    ui.label(
                                        RichText::new(&self.custom_phone_table_info)
                                            .size(12.0_f32)
                                            .color(Color32::from_rgb(0x90, 0xEE, 0x91)),
                                    );
                                });
                                ui.end_row();

                                ui.label(RichText::new("Output Format:").size(13.0_f32));
                                ui.label(
                                    RichText::new("Voicebank Project")
                                        .size(12.5_f32)
                                        .color(Color32::from_rgb(0x90, 0xEE, 0x91)),
                                );
                                ui.end_row();
                            });

                        ui.add_space(18.0);
                        let half_w = (card_w - 10.0_f32) * 0.5_f32;
                        ui.horizontal(|ui| {
                            if ui.add_sized([half_w, 34.0_f32], egui::Button::new("Create New Project...")).clicked() {
                                if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                                    let vname = if self.voice_name.trim().is_empty() { "my_voice" } else { self.voice_name.trim() };
                                    match create_new_project(&dir, vname, &self.wizard_language) {
                                        Ok(proj) => {
                                            self.selected_group = proj.groups_order.first().cloned().unwrap_or_default();
                                            self.build_selected_groups = proj.groups_order.iter().cloned().collect();
                                            self.selected_sample_idx = None;
                                            self.loaded_audio = None;
                                            self.project = Some(proj);
                                            self.log(format!("Created new project '{}' in {}", vname, dir.display()));
                                        }
                                        Err(e) => self.log(format!("Failed to create project: {e}")),
                                    }
                                }
                            }
                            ui.add_space(4.0);
                            if ui.add_sized([half_w, 34.0_f32], egui::Button::new("Open Existing...")).clicked() {
                                if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                                    self.open_project_dir(dir);
                                }
                            }
                        });
                        ui.add_space(8.0);
                        ui.horizontal(|ui| {
                            if ui.add_enabled(!self.is_importing, egui::Button::new("Import .nofs...").min_size(Vec2::new(half_w, 34.0_f32))).clicked() {
                                if let Some(nofs_f) = rfd::FileDialog::new().add_filter("Voicebank (.nofs)", &["nofs"]).pick_file() {
                                    if let Some(dest) = rfd::FileDialog::new().pick_folder() {
                                        let (tx, rx) = mpsc::channel();
                                        self.import_rx = Some(rx);
                                        self.is_importing = true;
                                        self.show_console = true;
                                        run_nofs_import_async(nofs_f, dest, tx);
                                    }
                                }
                            }
                            ui.add_space(4.0);
                            if ui.add_enabled(!self.is_importing, egui::Button::new("Import .s5l...").min_size(Vec2::new(half_w, 34.0_f32))).clicked() {
                                if let Some(s5l_f) = rfd::FileDialog::new().add_filter("Voicebank (.s5l)", &["s5l"]).pick_file() {
                                    if let Some(dest) = rfd::FileDialog::new().pick_folder() {
                                        let (tx, rx) = mpsc::channel();
                                        self.import_rx = Some(rx);
                                        self.is_importing = true;
                                        self.show_console = true;
                                        run_s5l_import_async(s5l_f, dest, tx);
                                    }
                                }
                            }
                        });
                        let wiz_btns: Vec<(usize, crate::addons::AddonUiButton)> = self
                            .addons
                            .iter()
                            .enumerate()
                            .flat_map(|(ai, a)| {
                                a.manifest
                                    .ui_buttons
                                    .iter()
                                    .filter(|b| b.placement == "file_import" || b.placement == "wizard")
                                    .cloned()
                                    .map(move |b| (ai, b))
                            })
                            .collect();
                        if !wiz_btns.is_empty() {
                            ui.add_space(6.0);
                            for pair in wiz_btns.chunks(2) {
                                ui.horizontal(|ui| {
                                    for (idx_in_row, (ai, btn)) in pair.iter().enumerate() {
                                        if idx_in_row > 0 {
                                            ui.add_space(4.0);
                                        }
                                        let w = if pair.len() == 1 { card_w } else { half_w };
                                        let mut eb = egui::Button::new(&btn.label).min_size(Vec2::new(w, 34.0_f32));
                                        if let Some([r, g, b]) = parse_hex_rgb(&btn.color_hex) {
                                            eb = eb.fill(Color32::from_rgb(r, g, b));
                                        }
                                        let resp = ui.add(eb);
                                        let resp = if !btn.tooltip.is_empty() { resp.on_hover_text(&btn.tooltip) } else { resp };
                                        if resp.clicked() {
                                            self.invoke_addon_ui_button(*ai, btn);
                                        }
                                    }
                                });
                            }
                        }
                        ui.add_space(8.0);
                        if ui
                            .add_sized(
                                [card_w, 34.0_f32],
                                egui::Button::new(
                                    RichText::new("● Recording Mode")
                                        .strong()
                                        .color(Color32::from_rgb(235, 110, 110)),
                                ),
                            )
                            .clicked()
                        {
                            self.audio_player.stop();
                            self.active_workspace = 2;
                            if self.audio_player.active_device_name != "System Default" {
                                self.recorder_ui.selected_output_device = Some(self.audio_player.active_device_name.clone());
                            }
                            self.recorder_ui.on_enter(self.project.as_ref(), &self.selected_group);
                        }
                    });
                });
                return;
            }

            let Some(aud) = &self.loaded_audio else {
                ui.centered_and_justified(|ui| {
                    ui.label(RichText::new("Select a take on the left to inspect its waveform, spectrogram, and phoneme boundaries.").size(14.0_f32).weak());
                });
                return;
            };
            let Some(s_idx) = self.selected_sample_idx else { return };
            let Some(proj) = self.project.as_mut() else { return };
            let Some(smp) = proj
                .samples_by_group
                .get_mut(&self.selected_group)
                .and_then(|v| v.get_mut(s_idx))
            else {
                return;
            };

            ui.horizontal(|ui| {
                ui.label(RichText::new(&smp.sample_id).strong());
                ui.separator();
                ui.label(format!("{:.2}s | {} phonemes", aud.duration_sec, smp.phonemes.len()));
                if let HealthStatus::Warning(ref w) = smp.health {
                    ui.separator();
                    ui.label(RichText::new(format!("Warning: {w}")).color(Color32::from_rgb(245, 185, 75)));
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.add(egui::Slider::new(&mut self.zoom_px_per_sec, 10.0..=3200.0).text("Zoom"));
                });
            });

            let avail = ui.available_size();
            let (rect, resp) = ui.allocate_exact_size(
                Vec2::new(avail.x.max(200.0), avail.y.max(220.0)),
                Sense::click_and_drag(),
            );
            let painter = ui.painter_at(rect);
            if self.fit_requested && aud.duration_sec > 0.01 && rect.width() > 40.0 {
                // Find active non-silence span so takes with long leading silence (e.g. 12s) auto-center on speech
                let mut act_start = 0.0_f64;
                let mut act_end = aud.duration_sec;
                if let (Some(first_ns), Some(last_ns)) = (
                    smp.phonemes.iter().position(|p| !is_silence(p)),
                    smp.phonemes.iter().rposition(|p| !is_silence(p)),
                ) {
                    if last_ns + 1 < smp.boundaries.len() {
                        let s0 = (smp.boundaries[first_ns] - 0.35).max(0.0);
                        let s1 = (smp.boundaries[last_ns + 1] + 0.35).min(aud.duration_sec);
                        if s1 > s0 + 0.1 {
                            act_start = s0;
                            act_end = s1;
                        }
                    }
                }
                let span = (act_end - act_start).max(0.1);
                self.zoom_px_per_sec = ((rect.width() - 16.0) / span as f32).clamp(10.0, 3200.0);
                self.scroll_sec = act_start;
                self.fit_requested = false;
            }
            painter.rect_filled(rect, 2.0_f32, Color32::from_rgb(0x11, 0x11, 0x11));

            // mLabeler-style Cursor-Centered Zoom (Ctrl+Scroll), Scroll Pan, and Middle-Mouse Drag Pan
            if resp.hovered() {
                let scroll_y = ui.input(|i| i.raw_scroll_delta.y);
                let ctrl = ui.input(|i| i.modifiers.ctrl || i.modifiers.command);
                let pointer_x = ui.input(|i| i.pointer.hover_pos()).map(|p| p.x).unwrap_or(rect.center().x);
                if scroll_y.abs() > 0.1 {
                    if ctrl {
                        let old_zoom = self.zoom_px_per_sec;
                        let anchor_sec = self.scroll_sec + ((pointer_x - rect.left()) / old_zoom) as f64;
                        let new_zoom = (old_zoom * (1.0 + scroll_y * 0.0025)).clamp(10.0, 3200.0);
                        self.zoom_px_per_sec = new_zoom;
                        self.scroll_sec = (anchor_sec - ((pointer_x - rect.left()) / new_zoom) as f64)
                            .clamp(0.0, (aud.duration_sec - 0.05).max(0.0));
                    } else {
                        self.scroll_sec = (self.scroll_sec - scroll_y as f64 / self.zoom_px_per_sec as f64)
                            .clamp(0.0, (aud.duration_sec - 0.05).max(0.0));
                    }
                }
                if ui.input(|i| i.pointer.button_down(egui::PointerButton::Middle)) {
                    let dx = ui.input(|i| i.pointer.delta().x);
                    if dx.abs() > 0.0 {
                        self.scroll_sec = (self.scroll_sec - dx as f64 / self.zoom_px_per_sec as f64)
                            .clamp(0.0, (aud.duration_sec - 0.05).max(0.0));
                    }
                }
            }

            let ruler_h = 20.0_f32;
            let ribbon_h = 26.0_f32;
            let header_h = ruler_h + ribbon_h;
            let ruler_rect = Rect::from_min_max(rect.min, Pos2::new(rect.right(), rect.top() + ruler_h));
            let body_rect = Rect::from_min_max(Pos2::new(rect.left(), rect.top() + header_h), rect.max);

            let (wave_rect, spec_rect) = if self.show_spectrogram && aud.spec_cols > 1 && aud.spec_bins > 1 {
                let split_y = body_rect.top() + body_rect.height() * 0.42_f32;
                (
                    Rect::from_min_max(body_rect.min, Pos2::new(body_rect.right(), split_y - 1.0_f32)),
                    Some(Rect::from_min_max(Pos2::new(body_rect.left(), split_y + 1.0_f32), body_rect.max)),
                )
            } else {
                (body_rect, None)
            };

            let sec_to_x = |t: f64| -> f32 {
                rect.left() + ((t - self.scroll_sec) as f32) * self.zoom_px_per_sec
            };
            let x_to_sec = |x: f32| -> f64 {
                self.scroll_sec + ((x - rect.left()) / self.zoom_px_per_sec) as f64
            };

            // Time Ruler (SynthV-style)
            painter.rect_filled(ruler_rect, 0.0_f32, Color32::from_rgb(30, 32, 36));
            painter.line_segment(
                [Pos2::new(ruler_rect.left(), ruler_rect.bottom()), Pos2::new(ruler_rect.right(), ruler_rect.bottom())],
                Stroke::new(1.0_f32, Color32::from_rgb(56, 60, 66)),
            );
            let step_sec = if self.zoom_px_per_sec > 700.0 { 0.1 } else if self.zoom_px_per_sec > 260.0 { 0.25 } else { 0.5 };
            let t_start = (self.scroll_sec / step_sec).floor() * step_sec;
            let mut t_tick = t_start.max(0.0);
            while sec_to_x(t_tick) <= rect.right() && t_tick <= aud.duration_sec + step_sec {
                let tx = sec_to_x(t_tick);
                if tx >= rect.left() {
                    painter.line_segment(
                        [Pos2::new(tx, ruler_rect.bottom() - 6.0_f32), Pos2::new(tx, ruler_rect.bottom())],
                        Stroke::new(1.0_f32, Color32::from_gray(115)),
                    );
                    painter.text(
                        Pos2::new(tx + 3.0_f32, ruler_rect.top() + 3.0_f32),
                        egui::Align2::LEFT_TOP,
                        format!("{t_tick:.2}s"),
                        FontId::proportional(10.5_f32),
                        Color32::from_gray(165),
                    );
                }
                t_tick += step_sec;
            }

            // Dedicated Waveform Lane
            painter.rect_filled(wave_rect, 0.0_f32, Color32::from_rgb(22, 24, 27));
            let mid_y = wave_rect.center().y;
            let half_h = wave_rect.height() * 0.44_f32;
            painter.line_segment(
                [Pos2::new(wave_rect.left(), mid_y), Pos2::new(wave_rect.right(), mid_y)],
                Stroke::new(1.0_f32, Color32::from_gray(48)),
            );
            let px_w = wave_rect.width().max(1.0) as usize;
            let wave_col = Color32::from_rgb(0x5E, 0x9C, 0x66);
            for px in 0..px_w {
                let t0 = x_to_sec(wave_rect.left() + px as f32);
                let t1 = x_to_sec(wave_rect.left() + (px + 1) as f32);
                if t1 < 0.0 || t0 > aud.duration_sec {
                    continue;
                }
                let s0 = ((t0.max(0.0) * aud.sample_rate as f64) as usize).min(aud.samples.len().saturating_sub(1));
                let s1 = ((t1.min(aud.duration_sec) * aud.sample_rate as f64) as usize).max(s0 + 1).min(aud.samples.len());
                let mut mn = 0.0f32;
                let mut mx = 0.0f32;
                for &s in &aud.samples[s0..s1] {
                    mn = mn.min(s);
                    mx = mx.max(s);
                }
                let x = wave_rect.left() + px as f32;
                painter.line_segment(
                    [Pos2::new(x, mid_y - mx * half_h), Pos2::new(x, mid_y - mn * half_h)],
                    Stroke::new(1.0_f32, wave_col),
                );
            }

            // Dedicated Spectrogram Lane (cleanly below Waveform, SVDBCreator-style)
            if let Some(srect) = spec_rect {
                painter.line_segment(
                    [Pos2::new(rect.left(), srect.top() - 1.0_f32), Pos2::new(rect.right(), srect.top() - 1.0_f32)],
                    Stroke::new(1.0_f32, Color32::from_rgb(56, 60, 66)),
                );
                painter.rect_filled(srect, 0.0_f32, Color32::from_rgb(16, 18, 20));
                let col_dt = aud.duration_sec / aud.spec_cols as f64;
                let bin_h = srect.height() / aud.spec_bins as f32;
                for c in 0..aud.spec_cols {
                    let x0 = sec_to_x(c as f64 * col_dt);
                    let x1 = sec_to_x((c + 1) as f64 * col_dt);
                    if x1 < srect.left() || x0 > srect.right() {
                        continue;
                    }
                    for b in 0..aud.spec_bins {
                        let v = aud.spec_data[c * aud.spec_bins + b];
                        if v < 0.06 {
                            continue;
                        }
                        // Clean SVDBCreator-style dark-slate -> teal -> warm amber intensity ramp
                        let col = if v < 0.55 {
                            let t = v / 0.55;
                            Color32::from_rgb(
                                (20.0 + t * 24.0) as u8,
                                (28.0 + t * 115.0) as u8,
                                (42.0 + t * 88.0) as u8,
                            )
                        } else {
                            let t = (v - 0.55) / 0.45;
                            Color32::from_rgb(
                                (44.0 + t * 195.0) as u8,
                                (143.0 + t * 82.0) as u8,
                                (130.0 - t * 65.0) as u8,
                            )
                        };
                        let y1 = srect.bottom() - b as f32 * bin_h;
                        let y0 = y1 - bin_h;
                        painter.rect_filled(Rect::from_min_max(Pos2::new(x0, y0), Pos2::new(x1.max(x0 + 1.0), y1)), 0.0_f32, col);
                    }
                }
                let max_spec_hz = (aud.sample_rate as f32 * 0.5) * (aud.spec_bins as f32 / 128.0);
                for (hz, lbl) in [(500.0_f32, "500"), (1000.0_f32, "1k"), (2000.0_f32, "2k"), (4000.0_f32, "4k")] {
                    if hz < max_spec_hz {
                        let gy = srect.bottom() - (hz / max_spec_hz) * srect.height();
                        painter.line_segment(
                            [Pos2::new(srect.left(), gy), Pos2::new(srect.right(), gy)],
                            Stroke::new(0.6_f32, Color32::from_rgba_unmultiplied(180, 180, 180, 35)),
                        );
                        painter.text(
                            Pos2::new(srect.right() - 4.0_f32, gy - 1.0_f32),
                            egui::Align2::RIGHT_BOTTOM,
                            lbl,
                            FontId::proportional(9.5_f32),
                            Color32::from_rgba_unmultiplied(200, 200, 200, 130),
                        );
                    }
                }
                if self.show_pitch_curve && aud.f0_curve.len() == aud.spec_cols {
                    let pitch_col = Color32::from_rgb(0xE0, 0x5A, 0x5A);
                    let mut prev_pt: Option<Pos2> = None;
                    for c in 0..aud.spec_cols {
                        let f = aud.f0_curve[c];
                        if f > 65.0 && f < max_spec_hz {
                            let cx = sec_to_x((c as f64 + 0.5) * col_dt);
                            let cy = (srect.bottom() - (f / max_spec_hz) * srect.height()).clamp(srect.top(), srect.bottom());
                            if cx >= srect.left() && cx <= srect.right() {
                                let pt = Pos2::new(cx, cy);
                                if let Some(p0) = prev_pt {
                                    if (pt.x - p0.x) < 28.0_f32 && (pt.y - p0.y).abs() < 40.0_f32 {
                                        painter.line_segment([p0, pt], Stroke::new(1.6_f32, pitch_col));
                                    }
                                }
                                prev_pt = Some(pt);
                            } else {
                                prev_pt = None;
                            }
                        } else {
                            prev_pt = None;
                        }
                    }
                }
            }

            // Draw Phoneme Ribbons (sharp SynthV 1px-rounded blocks)
            let rib_top = ruler_rect.bottom() + 2.0_f32;
            let rib_bot = ruler_rect.bottom() + ribbon_h - 2.0_f32;
            for i in 0..smp.phonemes.len() {
                let x0 = sec_to_x(smp.boundaries[i]);
                let x1 = sec_to_x(smp.boundaries[i + 1]);
                if x1 < rect.left() || x0 > rect.right() {
                    continue;
                }
                let r_seg = Rect::from_min_max(
                    Pos2::new(x0.max(rect.left()), rib_top),
                    Pos2::new(x1.min(rect.right()), rib_bot),
                );
                let mut fill = phoneme_color(&smp.phonemes[i]);
                if self.selected_phoneme == Some(i) {
                    fill = Color32::from_rgb(
                        fill.r().saturating_add(45),
                        fill.g().saturating_add(45),
                        fill.b().saturating_add(45),
                    );
                }
                let bar_bg = if self.selected_phoneme == Some(i) {
                    Color32::from_rgb(0x2A, 0x4A, 0x32)
                } else {
                    Color32::from_rgb(0x16, 0x16, 0x18)
                };
                painter.rect_filled(r_seg, 0.0_f32, bar_bg);
                let accent = Rect::from_min_max(r_seg.min, Pos2::new(r_seg.right(), r_seg.top() + 2.5_f32));
                painter.rect_filled(accent, 0.0_f32, fill);
                if r_seg.width() > 16.0 {
                    painter.text(
                        r_seg.center(),
                        egui::Align2::CENTER_CENTER,
                        &smp.phonemes[i],
                        FontId::proportional(12.5_f32),
                        Color32::WHITE,
                    );
                }
            }

            // Vertical boundary lines + drag hit-testing
            for bi in 1..smp.boundaries.len().saturating_sub(1) {
                let bx = sec_to_x(smp.boundaries[bi]);
                if bx < rect.left() || bx > rect.right() {
                    continue;
                }
                let active = self.dragging_boundary == Some(bi) || self.selected_boundary == Some(bi);
                let col = if active { Color32::from_rgb(0xFF, 0xFF, 0x80) } else { Color32::from_rgb(0xD8, 0xC8, 0x48) };
                painter.line_segment(
                    [Pos2::new(bx, rect.top()), Pos2::new(bx, rect.bottom())],
                    Stroke::new(if active { 2.5_f32 } else { 1.2_f32 }, col),
                );
            }

            // Handle mouse drag on interior boundaries or click on phoneme ribbon
            if let Some(pos) = resp.interact_pointer_pos() {
                if resp.drag_started() {
                    let mut best: Option<(usize, f32)> = None;
                    for bi in 1..smp.boundaries.len().saturating_sub(1) {
                        let d = (sec_to_x(smp.boundaries[bi]) - pos.x).abs();
                        if d < 9.0 && best.map(|(_, bd)| d < bd).unwrap_or(true) {
                            best = Some((bi, d));
                        }
                    }
                    self.dragging_boundary = best.map(|(bi, _)| bi);
                    if let Some(bi) = self.dragging_boundary {
                        self.selected_boundary = Some(bi);
                        self.undo_stack.push((smp.phonemes.clone(), smp.boundaries.clone()));
                        if self.undo_stack.len() > 64 {
                            self.undo_stack.remove(0);
                        }
                        self.redo_stack.clear();
                    }
                }
                if let Some(bi) = self.dragging_boundary {
                    if resp.dragged() && bi >= 1 && bi + 1 < smp.boundaries.len() {
                        let ripple = ui.input(|i| i.modifiers.shift);
                        if ripple {
                            let old_t = smp.boundaries[bi];
                            let lo = smp.boundaries[bi - 1] + 0.005;
                            let last_interior = smp.boundaries.len().saturating_sub(2);
                            let max_shift = (aud.duration_sec - 0.005) - smp.boundaries[last_interior];
                            let min_shift = lo - old_t;
                            if min_shift <= max_shift {
                                let delta = (x_to_sec(pos.x) - old_t).clamp(min_shift, max_shift);
                                for k in bi..=last_interior {
                                    smp.boundaries[k] += delta;
                                }
                                smp.dirty = true;
                                smp.health = evaluate_sample_health(&smp.phonemes, &smp.boundaries);
                            }
                        } else {
                            let lo = smp.boundaries[bi - 1] + 0.005;
                            let hi = smp.boundaries[bi + 1] - 0.005;
                            if lo <= hi {
                                let t = x_to_sec(pos.x).clamp(lo, hi);
                                smp.boundaries[bi] = t;
                                smp.dirty = true;
                                smp.health = evaluate_sample_health(&smp.phonemes, &smp.boundaries);
                            }
                        }
                    }
                }
                if resp.drag_stopped() {
                    self.dragging_boundary = None;
                }
                if resp.clicked() {
                    let t = x_to_sec(pos.x);
                    if pos.y <= ruler_rect.bottom() {
                        let start_t = t.clamp(0.0, (aud.duration_sec - 0.05).max(0.0));
                        self.audio_player.play_slice(&aud.samples, aud.sample_rate, start_t, aud.duration_sec);
                    }
                    for i in 0..smp.phonemes.len() {
                        if t >= smp.boundaries[i] && t <= smp.boundaries[i + 1] {
                            self.selected_phoneme = Some(i);
                            self.editing_phoneme_text = smp.phonemes[i].clone();
                            break;
                        }
                    }
                }
            }

            // SVDBCreator-style Right-Click Context Menu on Spectrogram/Waveform
            if resp.secondary_clicked() {
                if let Some(pos) = resp.interact_pointer_pos() {
                    self.ctx_menu_time = x_to_sec(pos.x).clamp(0.0, aud.duration_sec.max(0.0));
                }
            }
            let ctx_t = self.ctx_menu_time;
            resp.context_menu(|ui| {
                let region_idx = (0..smp.phonemes.len())
                    .find(|&i| ctx_t >= smp.boundaries[i] && ctx_t <= smp.boundaries[i + 1]);
                let nearest_b = (1..smp.boundaries.len().saturating_sub(1))
                    .map(|bi| (bi, (smp.boundaries[bi] - ctx_t).abs()))
                    .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                    .filter(|&(_, dt)| dt < 0.04)
                    .map(|(bi, _)| bi);

                if let Some(ri) = region_idx {
                    ui.label(RichText::new(format!("Region: '{}' ({:.3}s)", smp.phonemes[ri], ctx_t)).strong());
                    ui.separator();
                    if ui.button("Audition Phoneme").clicked() {
                        self.audio_player.play_slice(&aud.samples, aud.sample_rate, smp.boundaries[ri], smp.boundaries[ri + 1]);
                        ui.close_menu();
                    }
                    if ui.button("Split Region Here").clicked() {
                        let lo = smp.boundaries[ri] + 0.01;
                        let hi = smp.boundaries[ri + 1] - 0.01;
                        if ctx_t > lo && ctx_t < hi {
                            self.undo_stack.push((smp.phonemes.clone(), smp.boundaries.clone()));
                            self.redo_stack.clear();
                            let ph_clone = smp.phonemes[ri].clone();
                            smp.boundaries.insert(ri + 1, ctx_t);
                            smp.phonemes.insert(ri + 1, ph_clone);
                            smp.dirty = true;
                            smp.health = evaluate_sample_health(&smp.phonemes, &smp.boundaries);
                        }
                        ui.close_menu();
                    }
                    if ui.add_enabled(smp.phonemes.len() > 1, egui::Button::new("Delete Region (merge right)")).clicked() {
                        self.undo_stack.push((smp.phonemes.clone(), smp.boundaries.clone()));
                        self.redo_stack.clear();
                        if ri + 1 < smp.phonemes.len() {
                            smp.phonemes.remove(ri);
                            smp.boundaries.remove(ri + 1);
                        } else if ri > 0 {
                            smp.phonemes.remove(ri);
                            smp.boundaries.remove(ri);
                        }
                        smp.dirty = true;
                        smp.health = evaluate_sample_health(&smp.phonemes, &smp.boundaries);
                        ui.close_menu();
                    }
                    ui.menu_button("Change Phone", |ui| {
                        for ph_opt in ["sil", "pau", "cl", "br", "a", "i", "u", "e", "o", "N", "k", "s", "t", "n", "h", "m", "y", "r", "w"] {
                            if ui.button(ph_opt).clicked() {
                                self.undo_stack.push((smp.phonemes.clone(), smp.boundaries.clone()));
                                self.redo_stack.clear();
                                smp.phonemes[ri] = ph_opt.to_string();
                                smp.dirty = true;
                                smp.health = evaluate_sample_health(&smp.phonemes, &smp.boundaries);
                                ui.close_menu();
                            }
                        }
                    });
                }
                if let Some(bi) = nearest_b {
                    ui.separator();
                    if ui.button("Delete Boundary (merge regions)").clicked() {
                        self.undo_stack.push((smp.phonemes.clone(), smp.boundaries.clone()));
                        self.redo_stack.clear();
                        smp.boundaries.remove(bi);
                        if bi < smp.phonemes.len() {
                            smp.phonemes.remove(bi);
                        }
                        smp.dirty = true;
                        smp.health = evaluate_sample_health(&smp.phonemes, &smp.boundaries);
                        ui.close_menu();
                    }
                }
            });

            // Playhead cursor
            if let Some(ph_sec) = self.audio_player.playhead_sec() {
                let px = sec_to_x(ph_sec);
                if px >= rect.left() && px <= rect.right() {
                    painter.line_segment(
                        [Pos2::new(px, rect.top()), Pos2::new(px, rect.bottom())],
                        Stroke::new(2.0_f32, Color32::from_rgb(255, 95, 115)),
                    );
                }
            }
        });
 
        self.render_addons_window(ctx);
        if self.show_shortcuts_window {
            let mut open = self.show_shortcuts_window;
            egui::Window::new("Keyboard & Mouse Controls")
                .open(&mut open)
                .resizable(false)
                .default_width(390.0)
                .show(ctx, |ui| {
                    egui::Grid::new("shortcuts_grid").num_columns(2).spacing([16.0_f32, 6.0_f32]).show(ui, |ui| {
                        for (k, d) in [
                            ("Space", "Play / Stop full take"),
                            ("Enter", "Audition selected phoneme"),
                            ("Tab / Shift+Tab", "Select next / previous phoneme"),
                            ("Drag boundary", "Move single boundary"),
                            ("Shift + Drag boundary", "Ripple move all following boundaries"),
                            ("Left / Right Arrow", "Nudge selected boundary (+/- 1 ms)"),
                            ("Shift + Left / Right", "Nudge selected boundary (+/- 10 ms)"),
                            ("Ctrl + Mouse Wheel", "Zoom centered on cursor"),
                            ("Mouse Wheel / Middle-Drag", "Pan timeline left / right"),
                            ("Right-Click on canvas", "Split, merge, delete, or change phoneme"),
                            ("Ctrl + Up / Down", "Previous / Next take in list"),
                            ("Ctrl + Z / Ctrl + Shift + Z", "Undo / Redo"),
                            ("Ctrl + S", "Save labels"),
                            ("Home", "Jump to start of audio"),
                            ("F1", "Toggle this shortcuts window"),
                        ] {
                            ui.label(RichText::new(k).strong().color(Color32::from_rgb(0x90, 0xEE, 0x91)));
                            ui.label(d);
                            ui.end_row();
                        }
                    });
                });
            self.show_shortcuts_window = open;
        }

        // Add Pitch Group Modal
        if self.show_add_group_window {
            let mut open = self.show_add_group_window;
            let mut close_now = false;
            egui::Window::new("Add Pitch Group")
                .open(&mut open)
                .resizable(false)
                .default_width(260.0)
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.label("Group Name:");
                        ui.add(
                            egui::TextEdit::singleline(&mut self.new_group_name)
                                .hint_text("C4 or Soft_C4")
                                .desired_width(130.0),
                        );
                    });
                    ui.checkbox(&mut self.new_group_is_vocal_mode, "Voice Color (Expression Group)");
                    ui.add_space(6.0);
                    if ui.button("Create Group").clicked() {
                        match crate::project::validate_group_dirname(&self.new_group_name) {
                            Ok(g) => {
                                if let Some(p) = self.project.as_mut() {
                                    if !p.groups_order.contains(&g) {
                                        let wav_parent = if p.root_dir.join("wav").is_dir() {
                                            p.root_dir.join("wav")
                                        } else {
                                            p.root_dir.clone()
                                        };
                                        let _ = std::fs::create_dir_all(wav_parent.join(&g));
                                        p.groups_order.push(g.clone());
                                        p.samples_by_group.insert(g.clone(), Vec::new());
                                        if self.new_group_is_vocal_mode
                                            || crate::project::is_group_vocal_mode(&g, &p.vocal_mode_groups)
                                        {
                                            p.vocal_mode_groups.insert(g.clone());
                                        }
                                        let _ = crate::project::save_project_manifest(p);
                                        self.build_selected_groups.insert(g.clone());
                                        self.selected_group = g;
                                        self.selected_sample_idx = None;
                                        self.loaded_audio = None;
                                    }
                                }
                                self.new_group_is_vocal_mode = false;
                                close_now = true;
                            }
                            Err(e) => self.log(format!("Create group blocked: {e}")),
                        }
                    }
                });
            self.show_add_group_window = open && !close_now;
        }

        // Edit Phoneme Sequence Modal
        if self.show_seq_editor {
            let mut open = self.show_seq_editor;
            let mut close_now = false;
            egui::Window::new("Edit Phoneme Sequence")
                .open(&mut open)
                .resizable(true)
                .default_width(440.0)
                .show(ctx, |ui| {
                    ui.label("Space-separated phonemes (boundaries will redistribute evenly if count changes):");
                    ui.add(egui::TextEdit::singleline(&mut self.seq_editor_text).desired_width(f32::INFINITY));
                    ui.add_space(6.0);
                    if ui.button("Apply Sequence").clicked() {
                        let new_phs: Vec<String> = self
                            .seq_editor_text
                            .split_whitespace()
                            .map(|s| s.to_string())
                            .collect();
                        if !new_phs.is_empty() {
                            if let (Some(proj), Some(s_idx)) = (self.project.as_mut(), self.selected_sample_idx) {
                                if let Some(smp) = proj.samples_by_group.get_mut(&self.selected_group).and_then(|v| v.get_mut(s_idx)) {
                                    self.undo_stack.push((smp.phonemes.clone(), smp.boundaries.clone()));
                                    self.redo_stack.clear();
                                    let total_dur = *smp.boundaries.last().unwrap_or(&1.0);
                                    if new_phs.len() != smp.phonemes.len() {
                                        let n = new_phs.len();
                                        smp.boundaries = (0..=n)
                                            .map(|i| total_dur * (i as f64 / n as f64))
                                            .collect();
                                    }
                                    smp.phonemes = new_phs;
                                    smp.dirty = true;
                                    smp.health = evaluate_sample_health(&smp.phonemes, &smp.boundaries);
                                }
                            }
                            close_now = true;
                        }
                    }
                });
            self.show_seq_editor = open && !close_now;
        }

        // Phoneme Coverage Report Modal
        if self.show_coverage_window {
            let mut open = self.show_coverage_window;
            egui::Window::new("Phoneme Coverage Report")
                .open(&mut open)
                .resizable(true)
                .default_width(420.0)
                .show(ctx, |ui| {
                    if let Some(rep) = &self.coverage_report {
                        let pct = if rep.total > 0 { rep.covered as f32 / rep.total as f32 } else { 0.0 };
                        ui.label(
                            RichText::new(format!(
                                "Group '{}' coverage: {}/{} phonemes ({:.1}%)",
                                self.selected_group,
                                rep.covered,
                                rep.total,
                                pct * 100.0
                            ))
                            .strong()
                            .color(Color32::from_rgb(0x90, 0xEE, 0x91)),
                        );
                        ui.add(egui::ProgressBar::new(pct).show_percentage());
                        ui.add_space(6.0);
                        if rep.missing.is_empty() {
                            ui.label("All core phonemes are covered!");
                        } else {
                            ui.label(format!("Missing ({}):", rep.missing.len()));
                            ui.label(
                                RichText::new(rep.missing.join("  "))
                                    .monospace()
                                    .color(Color32::from_rgb(0xFF, 0x8A, 0x5C)),
                            );
                        }
                    }
                });
            self.show_coverage_window = open;
        }
    }
}
