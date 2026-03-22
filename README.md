# btorch - use blocks to build pytorch models 

Design deep learning models using a block-based node graph, then instantly see the generated PyTorch code and run training — no coding required.

## Features

- **Drag-and-drop node graph** — add layers from the palette and connect them with edges
- **Live PyTorch codegen** — generates an explicit `forward()` method that mirrors your graph's data flow
- **Shape inference** — tensor shapes are propagated through the graph and displayed on edges
- **Training runner** — spawns a `python3` subprocess and streams epoch/loss output in real time
- **Pan & zoom canvas** — navigate large graphs with scroll-to-zoom and middle-click pan

## Supported Layers

| Layer | Parameters |
|---|---|
| Input | features |
| Linear | in_features, out_features |
| Conv2d | in_channels, out_channels, kernel_size, stride, padding |
| MaxPool2d | kernel_size, stride |
| ReLU | — |
| Sigmoid | — |
| Dropout | p |
| Output | classes |

## Getting Started

### Prerequisites

- [Rust](https://rustup.rs) (stable)
- A wgpu-capable display (standard on macOS, Linux with Vulkan/OpenGL, Windows with DX12/Vulkan)
- For training: `python3` on PATH with `torch` installed

### Run

```sh
cargo run
```

## Usage

1. Click a layer button in the left palette to add a node to the canvas
2. Click a node's yellow output port, then click another node's cyan input port to connect them
3. Select a node to edit its parameters in the right panel
4. The code panel shows the generated PyTorch class, updated live
5. Press **Delete** / **Backspace** to remove the selected node

## Generated Code Example

```python
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_1 = nn.Linear(784, 256)
        self.relu_1 = nn.ReLU()
        self.linear_2 = nn.Linear(256, 10)

    def forward(self, x):
        x = self.linear_1(x)
        x = self.relu_1(x)
        x = self.linear_2(x)
        return x
```

## Tech Stack

- **GUI**: [eframe](https://github.com/emilk/egui/tree/master/crates/eframe) 0.29 + [egui](https://github.com/emilk/egui) 0.29 (wgpu backend)
- **Serialization**: serde + serde_json
- **IDs**: uuid v1
- **Ordered maps**: indexmap v2

## License

MIT — see [LICENSE](LICENSE)
