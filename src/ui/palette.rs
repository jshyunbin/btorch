use egui::{Pos2, Ui};

use crate::model::layer::LayerType;

const PALETTE_LAYERS: &[LayerType] = &[
    LayerType::Input,
    LayerType::Linear,
    LayerType::Conv2d,
    LayerType::MaxPool2d,
    LayerType::ReLU,
    LayerType::Sigmoid,
    LayerType::Dropout,
    LayerType::Output,
];

pub struct Palette;

impl Palette {
    /// Draw the layer palette sidebar. Returns the layer type if a button was
    /// clicked (user wants to add that layer to the canvas).
    pub fn show(ui: &mut Ui) -> Option<LayerType> {
        let mut result = None;

        ui.heading("Layers");
        ui.separator();

        for layer_type in PALETTE_LAYERS {
            let name = layer_type.display_name();
            let color = layer_color(layer_type);
            let (rect, response) =
                ui.allocate_exact_size(egui::vec2(ui.available_width(), 30.0), egui::Sense::click());

            if ui.is_rect_visible(rect) {
                let painter = ui.painter();
                let bg = if response.hovered() {
                    color.gamma_multiply(1.2)
                } else {
                    color
                };
                painter.rect_filled(rect, 4.0, bg);
                painter.text(
                    rect.center(),
                    egui::Align2::CENTER_CENTER,
                    name,
                    egui::FontId::proportional(13.0),
                    egui::Color32::WHITE,
                );
            }

            if response.clicked() {
                result = Some(layer_type.clone());
            }

            ui.add_space(4.0);
        }

        result
    }
}

fn layer_color(layer_type: &LayerType) -> egui::Color32 {
    match layer_type {
        LayerType::Input => egui::Color32::from_rgb(70, 130, 180),
        LayerType::Output => egui::Color32::from_rgb(180, 70, 70),
        LayerType::Linear => egui::Color32::from_rgb(60, 150, 90),
        LayerType::Conv2d => egui::Color32::from_rgb(150, 90, 180),
        LayerType::MaxPool2d => egui::Color32::from_rgb(180, 140, 50),
        LayerType::ReLU | LayerType::Sigmoid => egui::Color32::from_rgb(80, 160, 160),
        LayerType::Dropout => egui::Color32::from_rgb(130, 130, 130),
    }
}

/// Default canvas placement for a newly added layer (cascade offset).
pub fn default_node_pos(n: usize) -> Pos2 {
    Pos2::new(200.0 + (n % 5) as f32 * 40.0, 100.0 + n as f32 * 80.0)
}
