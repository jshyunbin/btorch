use egui::Ui;

use crate::model::layer::ParamValue;
use crate::app::BtorchApp;

impl BtorchApp {
    /// Draw the properties panel for the currently selected node.
    pub fn show_properties(&mut self, ui: &mut Ui) {
        ui.heading("Properties");
        ui.separator();

        let selected = match self.selected_node {
            Some(id) => id,
            None => {
                ui.label("Select a node to edit its parameters.");
                return;
            }
        };

        let node = match self.graph.nodes.get_mut(&selected) {
            Some(n) => n,
            None => {
                self.selected_node = None;
                return;
            }
        };

        ui.label(format!("Type: {}", node.layer_type.display_name()));
        if let Some(shape) = &node.inferred_shape {
            let shape_str: Vec<String> = shape.iter().map(|s| s.to_string()).collect();
            ui.label(format!("Output shape: [{}]", shape_str.join(", ")));
        }
        ui.separator();

        let mut changed = false;
        for (key, value) in node.params.fields.iter_mut() {
            match value {
                ParamValue::Int(v) => {
                    let mut tmp = *v as i32;
                    if ui
                        .add(egui::DragValue::new(&mut tmp).prefix(format!("{}: ", key)))
                        .changed()
                    {
                        *v = tmp as i64;
                        changed = true;
                    }
                }
                ParamValue::Float(v) => {
                    let mut tmp = *v as f32;
                    if ui
                        .add(
                            egui::DragValue::new(&mut tmp)
                                .prefix(format!("{}: ", key))
                                .speed(0.01)
                                .range(0.0..=1.0),
                        )
                        .changed()
                    {
                        *v = tmp as f64;
                        changed = true;
                    }
                }
                ParamValue::Bool(v) => {
                    if ui.checkbox(v, key.as_str()).changed() {
                        changed = true;
                    }
                }
                ParamValue::Str(v) => {
                    if ui.text_edit_singleline(v).changed() {
                        changed = true;
                    }
                }
            }
        }

        if changed {
            self.refresh_code();
        }
    }
}
