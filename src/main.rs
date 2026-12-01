mod addons;
mod audio;
mod dsp;
mod nofs;
mod project;
mod sfpk;
mod ui;

use eframe::egui;

fn apply_svdbcreator_theme(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = egui::vec2(6.0_f32, 4.0_f32);
    style.spacing.button_padding = egui::vec2(8.0_f32, 3.0_f32);
    style.spacing.window_margin = egui::Margin::same(8.0_f32);

    let r2 = egui::Rounding::same(2.0_f32);
    let mut visuals = egui::Visuals::dark();
    // Exact SVDBCreator 1.0.3.1 color tokens (MainWindow.cpp / AnnotationEditor.cpp / AudioFileList.cpp)
    visuals.panel_fill = egui::Color32::from_rgb(0x20, 0x20, 0x27);       // 0xff202027
    visuals.window_fill = egui::Color32::from_rgb(0x23, 0x23, 0x28);      // 0xff232328
    visuals.extreme_bg_color = egui::Color32::from_rgb(0x11, 0x11, 0x11); // 0xff111111
    visuals.faint_bg_color = egui::Color32::from_rgb(0x19, 0x19, 0x19);   // 0xff191919
    visuals.window_rounding = r2;
    visuals.menu_rounding = r2;
    visuals.window_stroke = egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(0x33, 0x33, 0x33));

    // Signature SVDBCreator SynthV mint-green highlight (#90EE91) & dark forest selection (#1a2d22)
    visuals.selection.bg_fill = egui::Color32::from_rgb(0x2a, 0x4a, 0x32); // 0xff2a4a32
    visuals.selection.stroke = egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(0x90, 0xEE, 0x91));

    let border = egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(0x33, 0x33, 0x33));
    let hover_border = egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(0x90, 0xEE, 0x91));

    visuals.widgets.noninteractive.rounding = r2;
    visuals.widgets.noninteractive.bg_fill = egui::Color32::from_rgb(0x20, 0x20, 0x27);
    visuals.widgets.noninteractive.bg_stroke = border;
    visuals.widgets.noninteractive.fg_stroke =
        egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(0xcc, 0xcc, 0xcc));

    visuals.widgets.inactive.rounding = r2;
    visuals.widgets.inactive.bg_fill = egui::Color32::from_rgb(0x2b, 0x2b, 0x2b);
    visuals.widgets.inactive.bg_stroke = border;
    visuals.widgets.inactive.fg_stroke =
        egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(0xd6, 0xd6, 0xe0));

    visuals.widgets.hovered.rounding = r2;
    visuals.widgets.hovered.bg_fill = egui::Color32::from_rgb(0x35, 0x35, 0x3c);
    visuals.widgets.hovered.bg_stroke = hover_border;
    visuals.widgets.hovered.fg_stroke = egui::Stroke::new(1.0_f32, egui::Color32::WHITE);

    visuals.widgets.active.rounding = r2;
    visuals.widgets.active.bg_fill = egui::Color32::from_rgb(0x2a, 0x5a, 0x3a);
    visuals.widgets.active.bg_stroke = hover_border;
    visuals.widgets.active.fg_stroke = egui::Stroke::new(1.0_f32, egui::Color32::WHITE);

    visuals.widgets.open.rounding = r2;
    visuals.widgets.open.bg_fill = egui::Color32::from_rgb(0x2b, 0x2b, 0x32);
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
            apply_svdbcreator_theme(&cc.egui_ctx);
            Ok(Box::new(ui::SilicaStudioApp::new(cc)))
        }),
    )
}
