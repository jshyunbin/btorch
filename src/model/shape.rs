use super::graph::ModelGraph;
use super::layer::LayerType;

/// Propagates tensor shapes through the graph in topological order.
/// Stores results in `node.inferred_shape`.
pub fn infer_shapes(graph: &mut ModelGraph) {
    let order = match graph.topological_order() {
        Some(o) => o,
        None => return, // cycle — skip inference
    };

    for id in order {
        let preds = graph.predecessors(id);
        let input_shape = if preds.is_empty() {
            None
        } else {
            // Use first predecessor's output shape as input shape
            preds
                .first()
                .and_then(|pred_id| graph.nodes.get(pred_id))
                .and_then(|n| n.inferred_shape.clone())
        };

        let node = graph.nodes.get_mut(&id).unwrap();
        node.inferred_shape = compute_output_shape(&node.layer_type, &node.params, input_shape);
    }
}

fn compute_output_shape(
    layer_type: &LayerType,
    params: &super::layer::LayerParams,
    input_shape: Option<Vec<usize>>,
) -> Option<Vec<usize>> {
    match layer_type {
        LayerType::Input => {
            let features = params.get_int("features")? as usize;
            Some(vec![features])
        }
        LayerType::Linear => {
            let out = params.get_int("out_features")? as usize;
            Some(vec![out])
        }
        LayerType::ReLU | LayerType::Sigmoid => {
            // Pass-through: same shape as input
            input_shape
        }
        LayerType::Dropout => {
            input_shape
        }
        LayerType::Conv2d => {
            let input = input_shape?;
            // Expect input shape [C, H, W]
            if input.len() < 3 {
                return None;
            }
            let h = input[1] as i64;
            let w = input[2] as i64;
            let out_channels = params.get_int("out_channels")? as usize;
            let kernel = params.get_int("kernel_size")? as i64;
            let stride = params.get_int("stride").unwrap_or(1);
            let padding = params.get_int("padding").unwrap_or(0);

            let h_out = ((h + 2 * padding - kernel) / stride + 1).max(1) as usize;
            let w_out = ((w + 2 * padding - kernel) / stride + 1).max(1) as usize;
            Some(vec![out_channels, h_out, w_out])
        }
        LayerType::MaxPool2d => {
            let input = input_shape?;
            if input.len() < 3 {
                return None;
            }
            let c = input[0];
            let h = input[1] as i64;
            let w = input[2] as i64;
            let kernel = params.get_int("kernel_size")? as i64;
            let stride = params.get_int("stride").unwrap_or(kernel);

            let h_out = ((h - kernel) / stride + 1).max(1) as usize;
            let w_out = ((w - kernel) / stride + 1).max(1) as usize;
            Some(vec![c, h_out, w_out])
        }
        LayerType::Output => {
            let classes = params.get_int("classes")? as usize;
            Some(vec![classes])
        }
    }
}
