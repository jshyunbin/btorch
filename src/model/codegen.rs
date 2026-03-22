use std::collections::HashMap;

use super::graph::{ModelGraph, NodeId};
use super::layer::LayerType;

/// Generate a PyTorch Python script from the model graph.
pub fn generate_pytorch(graph: &ModelGraph) -> String {
    let order = match graph.topological_order() {
        Some(o) => o,
        None => return "# Error: graph contains a cycle\n".to_string(),
    };

    if order.is_empty() {
        return "# No layers yet. Add layers to generate code.\n".to_string();
    }

    let mut input_size: Option<i64> = None;
    let mut output_size: Option<i64> = None;

    // ── Assign Python variable names (self.linear_1, etc.) ──────────────────
    let mut type_counts: HashMap<String, usize> = HashMap::new();
    let mut var_names: HashMap<NodeId, String> = HashMap::new();

    for id in &order {
        let node = match graph.nodes.get(id) {
            Some(n) => n,
            None => continue,
        };
        match node.layer_type {
            LayerType::Input | LayerType::Output => {}
            _ => {
                let key = node.layer_type.display_name().to_lowercase();
                let count = type_counts.entry(key.clone()).or_insert(0);
                *count += 1;
                var_names.insert(*id, format!("{}_{}", key, count));
            }
        }
    }

    // ── Build __init__ lines ─────────────────────────────────────────────────
    let mut init_lines: Vec<String> = Vec::new();

    for id in &order {
        let node = match graph.nodes.get(id) {
            Some(n) => n,
            None => continue,
        };

        let varname = match var_names.get(id) {
            Some(v) => v,
            None => continue, // Input/Output
        };

        let nn_expr = match &node.layer_type {
            LayerType::Input | LayerType::Output => continue,
            LayerType::Linear => {
                let in_f = node.params.get_int("in_features").unwrap_or(128);
                let out_f = node.params.get_int("out_features").unwrap_or(64);
                format!("nn.Linear({}, {})", in_f, out_f)
            }
            LayerType::Conv2d => {
                let in_c = node.params.get_int("in_channels").unwrap_or(1);
                let out_c = node.params.get_int("out_channels").unwrap_or(32);
                let k = node.params.get_int("kernel_size").unwrap_or(3);
                let stride = node.params.get_int("stride").unwrap_or(1);
                let padding = node.params.get_int("padding").unwrap_or(0);
                format!(
                    "nn.Conv2d({}, {}, kernel_size={}, stride={}, padding={})",
                    in_c, out_c, k, stride, padding
                )
            }
            LayerType::MaxPool2d => {
                let k = node.params.get_int("kernel_size").unwrap_or(2);
                let stride = node.params.get_int("stride").unwrap_or(k);
                format!("nn.MaxPool2d(kernel_size={}, stride={})", k, stride)
            }
            LayerType::ReLU => "nn.ReLU()".to_string(),
            LayerType::Sigmoid => "nn.Sigmoid()".to_string(),
            LayerType::Dropout => {
                let p = node.params.get_float("p").unwrap_or(0.5);
                format!("nn.Dropout(p={})", p)
            }
        };

        init_lines.push(format!("        self.{} = {}", varname, nn_expr));
    }

    // ── Build forward() lines ────────────────────────────────────────────────
    let mut forward_lines: Vec<String> = Vec::new();
    let mut node_out_var: HashMap<NodeId, String> = HashMap::new();
    let mut last_var = "x".to_string();

    for id in &order {
        let node = match graph.nodes.get(id) {
            Some(n) => n,
            None => continue,
        };

        match node.layer_type {
            LayerType::Input => {
                input_size = node.params.get_int("features");
                node_out_var.insert(*id, "x".to_string());
            }
            LayerType::Output => {
                output_size = node.params.get_int("classes");
                // return uses whatever the predecessor's var is
                let preds = graph.predecessors(*id);
                let prev = preds
                    .first()
                    .and_then(|p| node_out_var.get(p))
                    .cloned()
                    .unwrap_or_else(|| "x".to_string());
                forward_lines.push(format!("        return {}", prev));
            }
            _ => {
                let varname = match var_names.get(id) {
                    Some(v) => v.clone(),
                    None => continue,
                };
                let preds = graph.predecessors(*id);
                let prev = preds
                    .first()
                    .and_then(|p| node_out_var.get(p))
                    .cloned()
                    .unwrap_or_else(|| "x".to_string());
                forward_lines.push(format!("        x = self.{}({})", varname, prev));
                node_out_var.insert(*id, "x".to_string());
                last_var = "x".to_string();
            }
        }
    }

    // If no Output node, end with return
    let has_output = order.iter().any(|id| {
        graph
            .nodes
            .get(id)
            .map(|n| matches!(n.layer_type, LayerType::Output))
            .unwrap_or(false)
    });
    if !has_output && !forward_lines.is_empty() {
        forward_lines.push(format!("        return {}", last_var));
    }

    // ── Assemble code ────────────────────────────────────────────────────────
    let mut code = String::new();
    code.push_str("import torch\n");
    code.push_str("import torch.nn as nn\n");
    code.push_str("import torch.optim as optim\n");
    code.push_str("\n");
    code.push_str("# ── Model Definition ─────────────────────────────────\n");
    code.push_str("class Model(nn.Module):\n");
    code.push_str("    def __init__(self):\n");
    code.push_str("        super().__init__()\n");
    for line in &init_lines {
        code.push_str(line);
        code.push('\n');
    }
    code.push_str("\n");
    code.push_str("    def forward(self, x):\n");
    if forward_lines.is_empty() {
        code.push_str("        return x\n");
    } else {
        for line in &forward_lines {
            code.push_str(line);
            code.push('\n');
        }
    }
    code.push_str("\n");
    code.push_str("# ── Training Loop ────────────────────────────────────\n");
    code.push_str("model = Model()\n");
    code.push_str("criterion = nn.CrossEntropyLoss()\n");
    code.push_str("optimizer = optim.Adam(model.parameters(), lr=1e-3)\n");
    code.push_str("\n");
    code.push_str("def train(dataloader, epochs=10):\n");
    code.push_str("    model.train()\n");
    code.push_str("    for epoch in range(epochs):\n");
    code.push_str("        total_loss = 0.0\n");
    code.push_str("        for batch_x, batch_y in dataloader:\n");
    code.push_str("            optimizer.zero_grad()\n");
    code.push_str("            output = model(batch_x)\n");
    code.push_str("            loss = criterion(output, batch_y)\n");
    code.push_str("            loss.backward()\n");
    code.push_str("            optimizer.step()\n");
    code.push_str("            total_loss += loss.item()\n");
    code.push_str("        avg_loss = total_loss / len(dataloader)\n");
    code.push_str("        print(f\"epoch={epoch+1} loss={avg_loss:.4f}\")\n");

    if let Some(in_sz) = input_size {
        code.push_str("\n");
        code.push_str("# ── Smoke Test ───────────────────────────────────────\n");
        code.push_str("if __name__ == \"__main__\":\n");
        code.push_str(&format!("    x = torch.randn(1, {})\n", in_sz));
        code.push_str("    out = model(x)\n");
        if let Some(out_sz) = output_size {
            code.push_str(&format!(
                "    assert out.shape == (1, {}), f\"got {{out.shape}}\"\n",
                out_sz
            ));
        }
        code.push_str("    print(\"Forward pass OK, output shape:\", out.shape)\n");
    }

    code
}
