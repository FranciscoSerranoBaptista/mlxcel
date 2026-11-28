// Copyright 2025-2026 Lablup Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! NVIDIA ModelOpt `MIXED_PRECISION` declaration checks (issue #3437), copied
//! from the root crate's `models::modelopt_mixed_precision` with only the
//! detection half kept: it decides `Qwen3 ModelArgs::group_size()` for a
//! ModelOpt export. The MXFP8 repack is not part of this crate.

use serde_json::Value;

/// ModelOpt NVFP4 block size.
const NVFP4_GROUP: i64 = 16;
/// MLX `mxfp8` block size.
const MXFP8_GROUP: i64 = 32;

/// Whether `qc` declares a ModelOpt mixed-precision export: `quant_method`
/// `modelopt` or `modelopt_fp4`, `quant_algo` `MIXED_PRECISION`, and a
/// `quantized_layers` object. Says nothing about whether its layers load;
/// [`mixed_precision_mxfp8_layers`] decides that.
pub(crate) fn is_mixed_precision_declaration(qc: &Value) -> bool {
    let text = |key: &str| {
        qc.get(key)
            .and_then(Value::as_str)
            .map(|v| v.trim().to_ascii_lowercase())
    };
    matches!(
        text("quant_method").as_deref(),
        Some("modelopt" | "modelopt_fp4")
    ) && text("quant_algo").as_deref() == Some("mixed_precision")
        && qc.get("quantized_layers").is_some_and(Value::is_object)
}

/// The MXFP8 layer paths of a mixed-precision declaration, after checking
/// that every layer is one mlxcel loads: NVFP4 or W4A16_NVFP4 at group size
/// 16, or MXFP8 at group size 32, with at least one NVFP4 layer. A missing
/// `group_size` takes the format's own block size. Any other algorithm or
/// group size is an error naming the layer.
///
/// Used by: [`crate::models::gemma4::is_modelopt_nvfp4`] (detection),
/// [`repack_mixed_precision_mxfp8_layers`], and the Raon-1 mini config check
/// (`raon1_mini_quant.rs`)
pub(crate) fn mixed_precision_mxfp8_layers(qc: &Value) -> Result<Vec<String>, String> {
    let Some(layers) = qc.get("quantized_layers").and_then(Value::as_object) else {
        return Err("ModelOpt MIXED_PRECISION export has no quantized_layers object".into());
    };
    let mut mxfp8 = Vec::new();
    let mut nvfp4 = 0usize;
    for (path, entry) in layers {
        let algo = entry
            .get("quant_algo")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_uppercase();
        let group = entry.get("group_size").and_then(Value::as_i64);
        let (want, is_mxfp8) = match algo.as_str() {
            "NVFP4" | "W4A16_NVFP4" => (NVFP4_GROUP, false),
            "MXFP8" => (MXFP8_GROUP, true),
            other => {
                return Err(format!(
                    "ModelOpt MIXED_PRECISION layer {path} uses quant_algo {other:?}; only \
                     NVFP4, W4A16_NVFP4 and MXFP8 layers load"
                ));
            }
        };
        if group.is_some_and(|g| g != want) {
            return Err(format!(
                "ModelOpt MIXED_PRECISION layer {path} ({algo}) has group_size {group:?}; \
                 {algo} needs {want}"
            ));
        }
        if is_mxfp8 {
            mxfp8.push(path.clone());
        } else {
            nvfp4 += 1;
        }
    }
    if nvfp4 == 0 {
        return Err("ModelOpt MIXED_PRECISION export lists no NVFP4 layer".into());
    }
    mxfp8.sort();
    Ok(mxfp8)
}
