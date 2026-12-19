#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod addons;
mod boundary_refiner;
mod audio;
mod dsp;
mod importer;
mod nofs;
mod phone_mic;
mod project;
mod r2_models;
mod recorder;
mod recorder_ui;
mod sfpk;
mod swiftf0;
mod svp_preview;
mod ui;

use eframe::egui;

fn load_system_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    let latin_candidates = [
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ];
    for path in latin_candidates {
        if let Ok(bytes) = std::fs::read(path) {
            fonts.font_data.insert(
                "system_ui".to_owned(),
                egui::FontData::from_owned(bytes),
            );
            fonts
                .families
                .entry(egui::FontFamily::Proportional)
                .or_default()
                .insert(0, "system_ui".to_owned());
            break;
        }
    }

    // Load CJK (Japanese, Chinese, Korean) fallback fonts so kana/kanji/hanzi/hangul render crisply
    let cjk_candidates = [
        ("cjk_jp", r"C:\Windows\Fonts\YuGothM.ttc"),
        ("cjk_jp2", r"C:\Windows\Fonts\meiryo.ttc"),
        ("cjk_jp3", r"C:\Windows\Fonts\msgothic.ttc"),
        ("cjk_zh", r"C:\Windows\Fonts\msyh.ttc"),
        ("cjk_kr", r"C:\Windows\Fonts\malgun.ttf"),
        ("cjk_lin", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        ("cjk_lin2", "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
    ];
    for (key, path) in cjk_candidates {
        if let Ok(bytes) = std::fs::read(path) {
            fonts.font_data.insert(key.to_owned(), egui::FontData::from_owned(bytes));
            fonts
                .families
                .entry(egui::FontFamily::Proportional)
                .or_default()
                .push(key.to_owned());
            fonts
                .families
                .entry(egui::FontFamily::Monospace)
                .or_default()
                .push(key.to_owned());
        }
    }
    ctx.set_fonts(fonts);
}

fn apply_silica_theme(ctx: &egui::Context) {
    load_system_fonts(ctx);

    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = egui::vec2(6.0_f32, 4.0_f32);
    style.spacing.button_padding = egui::vec2(10.0_f32, 4.0_f32);
    style.spacing.window_margin = egui::Margin::same(10.0_f32);

    let r4 = egui::Rounding::same(4.0_f32);
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = egui::Color32::from_rgb(0x24, 0x24, 0x24);
    visuals.window_fill = egui::Color32::from_rgb(0x24, 0x24, 0x24);
    visuals.extreme_bg_color = egui::Color32::from_rgb(0x19, 0x19, 0x19);
    visuals.faint_bg_color = egui::Color32::from_rgb(0x1E, 0x1E, 0x1E);
    visuals.window_rounding = r4;
    visuals.menu_rounding = r4;
    visuals.window_stroke = egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(0x3C, 0x3C, 0x3C));

    visuals.selection.bg_fill = egui::Color32::from_rgb(0x2A, 0x4A, 0x32);
    visuals.selection.stroke = egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(0x90, 0xEE, 0x91));

    let border = egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(0x42, 0x42, 0x42));
    let hover_border = egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(0x70, 0x70, 0x70));

    visuals.widgets.noninteractive.rounding = r4;
    visuals.widgets.noninteractive.bg_fill = egui::Color32::from_rgb(0x24, 0x24, 0x24);
    visuals.widgets.noninteractive.bg_stroke = border;
    visuals.widgets.noninteractive.fg_stroke =
        egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(0xD8, 0xD8, 0xD8));

    visuals.widgets.inactive.rounding = r4;
    visuals.widgets.inactive.bg_fill = egui::Color32::from_rgb(0x26, 0x26, 0x26);
    visuals.widgets.inactive.bg_stroke = border;
    visuals.widgets.inactive.fg_stroke =
        egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(0xEA, 0xEA, 0xEA));

    visuals.widgets.hovered.rounding = r4;
    visuals.widgets.hovered.bg_fill = egui::Color32::from_rgb(0x32, 0x32, 0x32);
    visuals.widgets.hovered.bg_stroke = hover_border;
    visuals.widgets.hovered.fg_stroke = egui::Stroke::new(1.0_f32, egui::Color32::WHITE);

    visuals.widgets.active.rounding = r4;
    visuals.widgets.active.bg_fill = egui::Color32::from_rgb(0x2A, 0x5A, 0x3A);
    visuals.widgets.active.bg_stroke =
        egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(0x90, 0xEE, 0x91));
    visuals.widgets.active.fg_stroke = egui::Stroke::new(1.0_f32, egui::Color32::WHITE);

    visuals.widgets.open.rounding = r4;
    visuals.widgets.open.bg_fill = egui::Color32::from_rgb(0x2C, 0x2C, 0x2C);
    visuals.widgets.open.bg_stroke = hover_border;

    style.visuals = visuals;
    ctx.set_style(style);
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Silica Creator")
            .with_inner_size([1360.0, 820.0])
            .with_min_inner_size([960.0, 620.0]),
        ..Default::default()
    };

    eframe::run_native(
        "Silica Creator",
        options,
        Box::new(|cc| {
            apply_silica_theme(&cc.egui_ctx);
            Ok(Box::new(ui::SilicaStudioApp::new(cc)))
        }),
    )
}
