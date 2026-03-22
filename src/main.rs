mod app;
mod model;
mod trainer;
mod ui;

use app::BtorchApp;

fn main() -> eframe::Result<()> {
    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("btorch — Visual Neural Network Builder")
            .with_inner_size([1280.0, 800.0]),
        ..Default::default()
    };

    eframe::run_native(
        "btorch",
        native_options,
        Box::new(|cc| Ok(Box::new(BtorchApp::new(cc)))),
    )
}
