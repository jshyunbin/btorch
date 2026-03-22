use egui::{CentralPanel, Context, SidePanel};

use crate::model::{
    codegen::generate_pytorch,
    graph::{ModelGraph, Node, NodeId},
    shape::infer_shapes,
};
use crate::trainer::runner::TrainJob;
use crate::ui::{
    canvas::{CanvasState, show_canvas},
    code_panel::show_code_panel,
    palette::{Palette, default_node_pos},
};

pub struct BtorchApp {
    pub graph: ModelGraph,
    pub selected_node: Option<NodeId>,
    pub canvas: CanvasState,
    pub generated_code: String,
    pub train_job: Option<TrainJob>,
    pub train_log: Vec<String>,
}

impl Default for BtorchApp {
    fn default() -> Self {
        Self {
            graph: ModelGraph::new(),
            selected_node: None,
            canvas: CanvasState::new(),
            generated_code: "# Add layers to generate code.\n".to_string(),
            train_job: None,
            train_log: Vec::new(),
        }
    }
}

impl BtorchApp {
    pub fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        Self::default()
    }

    /// Re-run shape inference and code generation after graph changes.
    pub fn refresh_code(&mut self) {
        infer_shapes(&mut self.graph);
        self.generated_code = generate_pytorch(&self.graph);
    }

    fn poll_trainer(&mut self) {
        use crate::trainer::runner::TrainUpdate;
        if let Some(job) = &self.train_job {
            let updates = job.poll();
            let mut done = false;
            for update in updates {
                match update {
                    TrainUpdate::Log(s) => self.train_log.push(s),
                    TrainUpdate::Epoch { epoch, loss } => {
                        self.train_log.push(format!("Epoch {} — loss: {:.4}", epoch, loss));
                    }
                    TrainUpdate::Done => {
                        self.train_log.push("Training complete.".to_string());
                        done = true;
                    }
                    TrainUpdate::Error(e) => {
                        self.train_log.push(format!("[stderr] {}", e));
                    }
                }
            }
            if done {
                self.train_job = None;
            }
        }
    }
}

impl eframe::App for BtorchApp {
    fn update(&mut self, ctx: &Context, _frame: &mut eframe::Frame) {
        self.poll_trainer();

        // ── Left sidebar: palette + properties ──────────────────────────
        SidePanel::left("palette_panel")
            .resizable(true)
            .min_width(160.0)
            .max_width(240.0)
            .show(ctx, |ui| {
                let node_count = self.graph.nodes.len();
                if let Some(layer_type) = Palette::show(ui) {
                    let pos = default_node_pos(node_count);
                    let node = Node::new(layer_type, pos);
                    let id = self.graph.add_node(node);
                    self.selected_node = Some(id);
                    self.refresh_code();
                }

                ui.separator();
                self.show_properties(ui);

                // Train button
                ui.separator();
                if self.train_job.is_none() {
                    if ui.button("▶  Run Training").clicked() {
                        match crate::trainer::runner::TrainJob::spawn(&self.generated_code) {
                            Ok(job) => {
                                self.train_log.clear();
                                self.train_job = Some(job);
                            }
                            Err(e) => self.train_log.push(format!("Error: {}", e)),
                        }
                    }
                } else {
                    ui.label("Training running…");
                }

                // Training log
                if !self.train_log.is_empty() {
                    ui.separator();
                    ui.heading("Training Log");
                    egui::ScrollArea::vertical()
                        .id_salt("train_log")
                        .max_height(200.0)
                        .show(ui, |ui| {
                            for line in &self.train_log {
                                ui.label(line);
                            }
                        });
                }
            });

        // ── Right panel: generated code ──────────────────────────────────
        SidePanel::right("code_panel")
            .resizable(true)
            .min_width(300.0)
            .show(ctx, |ui| {
                show_code_panel(ui, &self.generated_code);
            });

        // ── Central canvas ───────────────────────────────────────────────
        CentralPanel::default().show(ctx, |ui| {
            let changed = show_canvas(ui, &mut self.graph, &mut self.canvas, &mut self.selected_node);
            if changed {
                self.refresh_code();
            }
        });

        // Request repaint while training
        if self.train_job.is_some() {
            ctx.request_repaint();
        }
    }
}
