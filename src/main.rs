//! Dub Studio — true native Rust desktop app built on `eframe` + `egui` (`wgpu`),
//! matching Craft Launcher's zero-WebView single-process architecture.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod engine;
mod media;
mod theme;
mod translit;

use std::sync::Arc;

fn main() -> eframe::Result {
    let icon = eframe::icon_data::from_png_bytes(include_bytes!("../icons/128x128.png")).ok();
    let mut viewport = egui::ViewportBuilder::default()
        .with_title("Dub Studio")
        .with_inner_size([1440.0, 920.0])
        .with_min_inner_size([1060.0, 680.0]);
    if let Some(ic) = icon {
        viewport = viewport.with_icon(Arc::new(ic));
    }

    let options = eframe::NativeOptions {
        viewport,
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };

    eframe::run_native(
        "Dub Studio",
        options,
        Box::new(|cc| {
            egui_extras::install_image_loaders(&cc.egui_ctx);
            Ok(Box::new(app::DubStudioApp::new(cc)))
        }),
    )
}
