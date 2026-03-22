use super::graph::ModelGraph;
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

    let mut layers: Vec<String> = Vec::new();
    let mut input_size: Option<i64> = None;
    let mut output_size: Option<i64> = None;

    for id in &order {
        let node = match graph.nodes.get(id) {
            Some(n) => n,
            None => continue,
        };

        let layer_str = match &node.layer_type {
            LayerType::Input => {
                input_size = node.params.get_int("features");
                continue; // Not a real nn layer
            }
            LayerType::Output => {
                output_size = node.params.get_int("classes");
                continue; // Not a real nn layer
            }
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
        layers.push(layer_str);
    }

    let mut code = String::new();
    code.push_str("import torch\n");
    code.push_str("import torch.nn as nn\n");
    code.push_str("import torch.optim as optim\n");
    code.push_str("\n");
    code.push_str("# ── Model Definition ─────────────────────────────────\n");
    code.push_str("class Model(nn.Module):\n");
    code.push_str("    def __init__(self):\n");
    code.push_str("        super().__init__()\n");
    code.push_str("        self.net = nn.Sequential(\n");

    for (i, layer) in layers.iter().enumerate() {
        let comma = if i + 1 < layers.len() { "," } else { "" };
        code.push_str(&format!("            {}{}\n", layer, comma));
    }

    code.push_str("        )\n");
    code.push_str("\n");
    code.push_str("    def forward(self, x):\n");
    code.push_str("        return self.net(x)\n");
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
        code.push_str(&format!(
            "    x = torch.randn(1, {})\n",
            in_sz
        ));
        code.push_str("    out = model(x)\n");
        if let Some(out_sz) = output_size {
            code.push_str(&format!("    assert out.shape == (1, {}), f\"got {{out.shape}}\"\n", out_sz));
        }
        code.push_str("    print(\"Forward pass OK, output shape:\", out.shape)\n");
    }

    code
}
