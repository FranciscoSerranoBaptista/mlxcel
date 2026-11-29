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

//! The Qwen3 backbone, the Qwen3-Embedding wrapper and the load-time helpers
//! they reach (config sanitizing, the bf16 -> f16 policy, RoPE resolution and
//! model-type detection). Copied from the root crate's `models` module with
//! every other family removed.

pub mod detection;
pub(crate) mod embedding_sanitize;
pub(crate) mod modelopt_mixed_precision;
pub mod qwen3;
pub mod qwen3_embedding;
pub mod rope_overrides;
pub mod rope_utils;
pub mod sanitize;

#[cfg(test)]
pub(crate) mod embedding_test_support;

pub use detection::get_model_type;
pub use qwen3_embedding::Qwen3EmbeddingModel;
pub(crate) use sanitize::config_has_quantization_metadata;
pub use sanitize::{
    bf16_to_f16_at_load, convert_bf16_weights, convert_bf16_weights_with_keep,
    sanitize_config_json, warn_bf16_precision,
};

/// Supported model types.
///
/// The root crate's enum lists every family it serves; only the embedding
/// variant this crate can load remains.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelType {
    Qwen3Embedding, // Qwen3-Embedding (qwen3 + 1_Pooling lasttoken)
}

impl ModelType {
    /// `(display_name, family)` for this variant.
    pub const fn metadata(self) -> (&'static str, &'static str) {
        match self {
            ModelType::Qwen3Embedding => ("Qwen3-Embedding (last-token)", "Embedding"),
        }
    }

    /// Short human-readable label. See [`metadata`].
    ///
    /// [`metadata`]: ModelType::metadata
    pub const fn display_name(self) -> &'static str {
        self.metadata().0
    }

    /// Family grouping label. See [`metadata`].
    ///
    /// [`metadata`]: ModelType::metadata
    pub const fn family(self) -> &'static str {
        self.metadata().1
    }
}
