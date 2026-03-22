use egui::{Color32, FontId, Painter, Pos2, Rect, Sense, Stroke, Ui, Vec2};

use crate::model::{graph::{ModelGraph, NodeId}, layer::LayerType};

const NODE_WIDTH: f32 = 140.0;
const NODE_HEIGHT: f32 = 48.0;
const PORT_RADIUS: f32 = 6.0;

#[derive(Default)]
pub struct CanvasState {
    pub pan: Vec2,
    pub zoom: f32,
    /// Node being connected: (source node id, source port screen pos)
    pub connecting: Option<(NodeId, Pos2)>,
}

impl CanvasState {
    pub fn new() -> Self {
        Self {
            pan: Vec2::ZERO,
            zoom: 1.0,
            connecting: None,
        }
    }

    pub fn to_screen(&self, pos: Pos2) -> Pos2 {
        Pos2::new(pos.x * self.zoom + self.pan.x, pos.y * self.zoom + self.pan.y)
    }

    pub fn to_canvas(&self, pos: Pos2) -> Pos2 {
        Pos2::new(
            (pos.x - self.pan.x) / self.zoom,
            (pos.y - self.pan.y) / self.zoom,
        )
    }
}

/// Draw the node-graph canvas. Returns (selected node, any graph change).
pub fn show_canvas(
    ui: &mut Ui,
    graph: &mut ModelGraph,
    canvas: &mut CanvasState,
    selected: &mut Option<NodeId>,
) -> bool {
    let mut graph_changed = false;

    let (resp, painter) = ui.allocate_painter(ui.available_size(), Sense::click_and_drag());
    let origin = resp.rect.min;

    // ── Zoom ────────────────────────────────────────────────────────────
    if resp.hovered() {
        let scroll = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll != 0.0 {
            let factor = 1.0 + scroll * 0.001;
            canvas.zoom = (canvas.zoom * factor).clamp(0.3, 3.0);
        }
    }

    // ── Pan (drag on empty space) ────────────────────────────────────────
    if resp.dragged_by(egui::PointerButton::Middle)
        || (resp.dragged_by(egui::PointerButton::Primary) && *selected == None)
    {
        canvas.pan += resp.drag_delta();
    }

    // Background grid
    draw_grid(&painter, resp.rect, canvas);

    // ── Edges ────────────────────────────────────────────────────────────
    let edges: Vec<_> = graph.edges.clone();
    for edge in &edges {
        if let (Some(from), Some(to)) = (graph.nodes.get(&edge.from), graph.nodes.get(&edge.to)) {
            let from_screen = origin + to_vec(canvas.to_screen(from.pos)) + Vec2::new(NODE_WIDTH * canvas.zoom, NODE_HEIGHT * canvas.zoom * 0.5);
            let to_screen = origin + to_vec(canvas.to_screen(to.pos))
                + Vec2::new(0.0, NODE_HEIGHT * canvas.zoom * 0.5);

            draw_bezier(&painter, from_screen, to_screen, Color32::from_rgb(180, 180, 200), true);

            // Shape label at midpoint
            if let Some(shape) = &from.inferred_shape {
                let mid = Pos2::new(
                    (from_screen.x + to_screen.x) * 0.5,
                    (from_screen.y + to_screen.y) * 0.5,
                );
                let shape_str: Vec<String> = shape.iter().map(|s| s.to_string()).collect();
                painter.text(
                    mid,
                    egui::Align2::CENTER_CENTER,
                    format!("[{}]", shape_str.join("×")),
                    FontId::proportional(11.0),
                    Color32::from_rgb(200, 200, 120),
                );
            }
        }
    }

    // ── Nodes ────────────────────────────────────────────────────────────
    let node_ids: Vec<NodeId> = graph.nodes.keys().copied().collect();
    let mut node_to_connect: Option<NodeId> = None;

    for id in &node_ids {
        let node = graph.nodes.get_mut(id).unwrap();
        let screen_pos = origin + to_vec(canvas.to_screen(node.pos));
        let node_rect = Rect::from_min_size(
            screen_pos,
            Vec2::new(NODE_WIDTH * canvas.zoom, NODE_HEIGHT * canvas.zoom),
        );

        let color = node_color(&node.layer_type);
        let is_selected = *selected == Some(*id);

        // Draw node body
        painter.rect_filled(node_rect, 6.0 * canvas.zoom, color);
        if is_selected {
            painter.rect_stroke(node_rect, 6.0 * canvas.zoom, Stroke::new(2.0, Color32::WHITE));
        }

        // Label
        painter.text(
            node_rect.center(),
            egui::Align2::CENTER_CENTER,
            node.layer_type.display_name(),
            FontId::proportional(13.0 * canvas.zoom),
            Color32::WHITE,
        );

        // Output port (right side)
        let out_port = Pos2::new(
            node_rect.max.x,
            node_rect.center().y,
        );
        painter.circle_filled(out_port, PORT_RADIUS * canvas.zoom, Color32::from_rgb(220, 220, 120));

        // Input port (left side)
        let in_port = Pos2::new(node_rect.min.x, node_rect.center().y);
        painter.circle_filled(in_port, PORT_RADIUS * canvas.zoom, Color32::from_rgb(120, 220, 220));

        // Interaction: detect click & drag
        let node_resp = ui.interact(node_rect, egui::Id::new(id), Sense::click_and_drag());
        if node_resp.clicked() {
            *selected = Some(*id);
        }
        if node_resp.dragged_by(egui::PointerButton::Primary) {
            let delta = node_resp.drag_delta() / canvas.zoom;
            node.pos += delta;
            graph_changed = true;
        }

        // Port click: start or complete a connection
        let out_port_rect = Rect::from_center_size(out_port, Vec2::splat(PORT_RADIUS * canvas.zoom * 2.5));
        let out_resp = ui.interact(out_port_rect, egui::Id::new(("out", id)), Sense::click());
        if out_resp.clicked() {
            canvas.connecting = Some((*id, out_port));
        }

        let in_port_rect = Rect::from_center_size(in_port, Vec2::splat(PORT_RADIUS * canvas.zoom * 2.5));
        let in_resp = ui.interact(in_port_rect, egui::Id::new(("in", id)), Sense::click());
        if in_resp.clicked() {
            node_to_connect = Some(*id);
        }
    }

    // Complete connection
    if let (Some(to_id), Some((from_id, _))) = (node_to_connect, canvas.connecting) {
        if from_id != to_id {
            graph.add_edge(from_id, to_id);
            graph_changed = true;
        }
        canvas.connecting = None;
    }

    // Draw in-progress connection line
    if let Some((_, from_pos)) = canvas.connecting {
        if let Some(cursor) = ui.input(|i| i.pointer.hover_pos()) {
            draw_bezier(&painter, from_pos, cursor, Color32::from_rgb(255, 220, 100), false);
        }
        // Cancel with Escape
        if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
            canvas.connecting = None;
        }
    }

    // Delete selected node with Delete/Backspace
    if ui.input(|i| i.key_pressed(egui::Key::Delete) || i.key_pressed(egui::Key::Backspace)) {
        if let Some(id) = *selected {
            graph.remove_node(id);
            *selected = None;
            graph_changed = true;
        }
    }

    graph_changed
}

fn draw_grid(painter: &Painter, rect: Rect, canvas: &CanvasState) {
    let grid_spacing = 40.0 * canvas.zoom;
    let color = Color32::from_rgba_premultiplied(60, 60, 70, 255);

    let offset_x = canvas.pan.x % grid_spacing;
    let offset_y = canvas.pan.y % grid_spacing;

    let mut x = rect.min.x + offset_x;
    while x < rect.max.x {
        painter.line_segment([Pos2::new(x, rect.min.y), Pos2::new(x, rect.max.y)], Stroke::new(0.5, color));
        x += grid_spacing;
    }
    let mut y = rect.min.y + offset_y;
    while y < rect.max.y {
        painter.line_segment([Pos2::new(rect.min.x, y), Pos2::new(rect.max.x, y)], Stroke::new(0.5, color));
        y += grid_spacing;
    }
}

fn draw_bezier(painter: &Painter, from: Pos2, to: Pos2, color: Color32, arrowhead: bool) {
    let dx = (to.x - from.x).abs().max(80.0);
    let cp1 = Pos2::new(from.x + dx * 0.5, from.y);
    let cp2 = Pos2::new(to.x - dx * 0.5, to.y);

    // Approximate bezier with line segments
    const STEPS: usize = 20;
    let mut points = Vec::with_capacity(STEPS + 1);
    for i in 0..=STEPS {
        let t = i as f32 / STEPS as f32;
        let p = cubic_bezier(from, cp1, cp2, to, t);
        points.push(p);
    }
    for i in 0..STEPS {
        painter.line_segment([points[i], points[i + 1]], Stroke::new(1.5, color));
    }

    if arrowhead {
        let tip = points[STEPS];
        let prev = points[STEPS - 1];
        let d = tip - prev;
        let len = d.length().max(0.001);
        let dir = d / len;
        let perp = Vec2::new(-dir.y, dir.x);
        let alen = 10.0;
        let awidth = 5.0;
        painter.line_segment(
            [tip, tip - dir * alen + perp * awidth],
            Stroke::new(1.5, color),
        );
        painter.line_segment(
            [tip, tip - dir * alen - perp * awidth],
            Stroke::new(1.5, color),
        );
    }
}

fn cubic_bezier(p0: Pos2, p1: Pos2, p2: Pos2, p3: Pos2, t: f32) -> Pos2 {
    let u = 1.0 - t;
    let tt = t * t;
    let uu = u * u;
    let ttt = tt * t;
    let uuu = uu * u;
    Pos2::new(
        uuu * p0.x + 3.0 * uu * t * p1.x + 3.0 * u * tt * p2.x + ttt * p3.x,
        uuu * p0.y + 3.0 * uu * t * p1.y + 3.0 * u * tt * p2.y + ttt * p3.y,
    )
}

fn node_color(layer_type: &LayerType) -> Color32 {
    match layer_type {
        LayerType::Input => Color32::from_rgb(50, 110, 160),
        LayerType::Output => Color32::from_rgb(160, 50, 50),
        LayerType::Linear => Color32::from_rgb(40, 130, 70),
        LayerType::Conv2d => Color32::from_rgb(130, 70, 160),
        LayerType::MaxPool2d => Color32::from_rgb(160, 120, 30),
        LayerType::ReLU | LayerType::Sigmoid => Color32::from_rgb(60, 140, 140),
        LayerType::Dropout => Color32::from_rgb(110, 110, 110),
    }
}

fn to_vec(pos: Pos2) -> Vec2 {
    Vec2::new(pos.x, pos.y)
}
