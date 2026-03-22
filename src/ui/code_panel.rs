use egui::Ui;

/// Displays the generated PyTorch code in a read-only text area.
pub fn show_code_panel(ui: &mut Ui, code: &str) {
    ui.heading("Generated PyTorch Code");
    ui.separator();

    egui::ScrollArea::vertical()
        .id_salt("code_scroll")
        .show(ui, |ui| {
            ui.add(
                egui::TextEdit::multiline(&mut code.to_owned())
                    .font(egui::TextStyle::Monospace)
                    .desired_width(f32::INFINITY)
                    .desired_rows(30),
            );
        });
}
