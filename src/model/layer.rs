use indexmap::IndexMap;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum LayerType {
    Input,
    Linear,
    Conv2d,
    MaxPool2d,
    ReLU,
    Sigmoid,
    Dropout,
    Output,
}

impl LayerType {
    pub fn display_name(&self) -> &'static str {
        match self {
            LayerType::Input => "Input",
            LayerType::Linear => "Linear",
            LayerType::Conv2d => "Conv2d",
            LayerType::MaxPool2d => "MaxPool2d",
            LayerType::ReLU => "ReLU",
            LayerType::Sigmoid => "Sigmoid",
            LayerType::Dropout => "Dropout",
            LayerType::Output => "Output",
        }
    }

    pub fn default_params(&self) -> LayerParams {
        let mut fields = IndexMap::new();
        match self {
            LayerType::Linear => {
                fields.insert("in_features".to_string(), ParamValue::Int(128));
                fields.insert("out_features".to_string(), ParamValue::Int(64));
            }
            LayerType::Conv2d => {
                fields.insert("in_channels".to_string(), ParamValue::Int(1));
                fields.insert("out_channels".to_string(), ParamValue::Int(32));
                fields.insert("kernel_size".to_string(), ParamValue::Int(3));
                fields.insert("stride".to_string(), ParamValue::Int(1));
                fields.insert("padding".to_string(), ParamValue::Int(0));
            }
            LayerType::MaxPool2d => {
                fields.insert("kernel_size".to_string(), ParamValue::Int(2));
                fields.insert("stride".to_string(), ParamValue::Int(2));
            }
            LayerType::Dropout => {
                fields.insert("p".to_string(), ParamValue::Float(0.5));
            }
            LayerType::Input => {
                fields.insert("features".to_string(), ParamValue::Int(784));
            }
            LayerType::Output => {
                fields.insert("classes".to_string(), ParamValue::Int(10));
            }
            _ => {}
        }
        LayerParams { fields }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ParamValue {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
}

impl ParamValue {
    pub fn as_int(&self) -> Option<i64> {
        if let ParamValue::Int(v) = self {
            Some(*v)
        } else {
            None
        }
    }

    pub fn as_float(&self) -> Option<f64> {
        match self {
            ParamValue::Float(v) => Some(*v),
            ParamValue::Int(v) => Some(*v as f64),
            _ => None,
        }
    }
}

impl std::fmt::Display for ParamValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ParamValue::Int(v) => write!(f, "{}", v),
            ParamValue::Float(v) => write!(f, "{}", v),
            ParamValue::Bool(v) => write!(f, "{}", v),
            ParamValue::Str(v) => write!(f, "\"{}\"", v),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerParams {
    pub fields: IndexMap<String, ParamValue>,
}

impl LayerParams {
    pub fn get_int(&self, key: &str) -> Option<i64> {
        self.fields.get(key)?.as_int()
    }

    pub fn get_float(&self, key: &str) -> Option<f64> {
        self.fields.get(key)?.as_float()
    }
}
