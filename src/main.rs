mod addons;
mod audio;
mod dsp;
mod nofs;
mod project;
mod sfpk;
mod ui;

use eframe::egui;

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Silica Studio — R2 Standard Voicebank Creator")
            .with_inner_size([1360.0, 820.0])
            .with_min_inner_size([960.0, 620.0]),
        ..Default::default()
    };

    eframe::run_native(
        "Silica Studio",
        options,
        Box::new(|cc| {
            let mut visuals = egui::Visuals::dark();
            visuals.panel_fill = egui::Color32::from_rgb(24, 27, 33);
            visuals.window_fill = egui::Color32::from_rgb(28, 31, 38);
            cc.egui_ctx.set_visuals(visuals);
            Ok(Box::new(ui::SilicaStudioApp::new(cc)))
        }),
    )
}
