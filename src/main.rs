mod addons;
mod audio;
mod dsp;
mod nofs;
mod project;
mod sfpk;
mod ui;

use eframe::egui;

fn apply_synthv_core_theme(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = egui::vec2(6.0_f32, 4.0_f32);
    style.spacing.button_padding = egui::vec2(8.0_f32, 3.5_f32);
    style.spacing.window_margin = egui::Margin::same(8.0_f32);

    let r2 = egui::Rounding::same(2.0_f32);
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = egui::Color32::from_rgb(32, 34, 37);
    visuals.window_fill = egui::Color32::from_rgb(36, 38, 42);
    visuals.extreme_bg_color = egui::Color32::from_rgb(20, 22, 24);
    visuals.faint_bg_color = egui::Color32::from_rgb(40, 43, 48);
    visuals.window_rounding = r2;
    visuals.menu_rounding = r2;
    visuals.window_stroke = egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(58, 62, 68));

    visuals.selection.bg_fill = egui::Color32::from_rgb(66, 148, 76);
    visuals.selection.stroke = egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(132, 220, 140));

    let border = egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(56, 60, 66));
    let hover_border = egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(98, 178, 106));

    visuals.widgets.noninteractive.rounding = r2;
    visuals.widgets.noninteractive.bg_fill = egui::Color32::from_rgb(32, 34, 37);
    visuals.widgets.noninteractive.bg_stroke = border;
    visuals.widgets.noninteractive.fg_stroke =
        egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(198, 202, 208));

    visuals.widgets.inactive.rounding = r2;
    visuals.widgets.inactive.bg_fill = egui::Color32::from_rgb(44, 47, 52);
    visuals.widgets.inactive.bg_stroke = border;
    visuals.widgets.inactive.fg_stroke =
        egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(218, 222, 228));

    visuals.widgets.hovered.rounding = r2;
    visuals.widgets.hovered.bg_fill = egui::Color32::from_rgb(54, 58, 64);
    visuals.widgets.hovered.bg_stroke = hover_border;
    visuals.widgets.hovered.fg_stroke = egui::Stroke::new(1.0_f32, egui::Color32::WHITE);

    visuals.widgets.active.rounding = r2;
    visuals.widgets.active.bg_fill = egui::Color32::from_rgb(66, 148, 76);
    visuals.widgets.active.bg_stroke = hover_border;
    visuals.widgets.active.fg_stroke = egui::Stroke::new(1.0_f32, egui::Color32::WHITE);

    visuals.widgets.open.rounding = r2;
    visuals.widgets.open.bg_fill = egui::Color32::from_rgb(48, 52, 58);
    visuals.widgets.open.bg_stroke = hover_border;

    style.visuals = visuals;
    ctx.set_style(style);
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Silica Creator — R2 Standard Voicebank Studio")
            .with_inner_size([1380.0, 840.0])
            .with_min_inner_size([960.0, 620.0]),
        ..Default::default()
    };

    eframe::run_native(
        "Silica Creator",
        options,
        Box::new(|cc| {
            apply_synthv_core_theme(&cc.egui_ctx);
            Ok(Box::new(ui::SilicaStudioApp::new(cc)))
        }),
    )
}
