use egui::Pos2;
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use super::layer::{LayerParams, LayerType};

pub type NodeId = Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Node {
    pub id: NodeId,
    pub layer_type: LayerType,
    pub params: LayerParams,
    #[serde(with = "pos2_serde")]
    pub pos: Pos2,
    pub inferred_shape: Option<Vec<usize>>,
}

impl Node {
    pub fn new(layer_type: LayerType, pos: Pos2) -> Self {
        let params = layer_type.default_params();
        Self {
            id: Uuid::new_v4(),
            layer_type,
            params,
            pos,
            inferred_shape: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Edge {
    pub from: NodeId,
    pub to: NodeId,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ModelGraph {
    pub nodes: IndexMap<NodeId, Node>,
    pub edges: Vec<Edge>,
}

impl ModelGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_node(&mut self, node: Node) -> NodeId {
        let id = node.id;
        self.nodes.insert(id, node);
        id
    }

    pub fn remove_node(&mut self, id: NodeId) {
        self.nodes.shift_remove(&id);
        self.edges.retain(|e| e.from != id && e.to != id);
    }

    pub fn add_edge(&mut self, from: NodeId, to: NodeId) {
        // Prevent duplicate edges
        if !self.edges.iter().any(|e| e.from == from && e.to == to) {
            self.edges.push(Edge { from, to });
        }
    }

    pub fn remove_edge(&mut self, from: NodeId, to: NodeId) {
        self.edges.retain(|e| !(e.from == from && e.to == to));
    }

    /// Returns node IDs in topological order (inputs first).
    /// Returns None if the graph has cycles.
    pub fn topological_order(&self) -> Option<Vec<NodeId>> {
        let mut in_degree: IndexMap<NodeId, usize> = self
            .nodes
            .keys()
            .map(|&id| (id, 0))
            .collect();

        for edge in &self.edges {
            *in_degree.entry(edge.to).or_insert(0) += 1;
        }

        let mut queue: std::collections::VecDeque<NodeId> = in_degree
            .iter()
            .filter(|(_, &deg)| deg == 0)
            .map(|(&id, _)| id)
            .collect();

        let mut order = Vec::new();
        while let Some(id) = queue.pop_front() {
            order.push(id);
            for edge in self.edges.iter().filter(|e| e.from == id) {
                let deg = in_degree.get_mut(&edge.to).unwrap();
                *deg -= 1;
                if *deg == 0 {
                    queue.push_back(edge.to);
                }
            }
        }

        if order.len() == self.nodes.len() {
            Some(order)
        } else {
            None // cycle detected
        }
    }

    /// Returns the predecessor node IDs for a given node.
    pub fn predecessors(&self, id: NodeId) -> Vec<NodeId> {
        self.edges
            .iter()
            .filter(|e| e.to == id)
            .map(|e| e.from)
            .collect()
    }
}

mod pos2_serde {
    use egui::Pos2;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    struct Pos2Helper {
        x: f32,
        y: f32,
    }

    pub fn serialize<S: Serializer>(pos: &Pos2, s: S) -> Result<S::Ok, S::Error> {
        Pos2Helper { x: pos.x, y: pos.y }.serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Pos2, D::Error> {
        let h = Pos2Helper::deserialize(d)?;
        Ok(Pos2::new(h.x, h.y))
    }
}
