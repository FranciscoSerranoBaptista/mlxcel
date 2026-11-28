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

//! Model-type detection, reduced to the embedding-layout rules.
//!
//! The root crate's `detect_model_type_with_probes` classifies every family it
//! serves. This crate loads only Qwen3-Embedding, so it keeps the DFlash
//! drafter rejection and the embedding-layout probe verbatim, and maps only
//! `model_type: qwen3` to a family; every other checkpoint is an error.

use anyhow::Result;
use mlxcel_core::drafter::dflash::is_dflash_drafter_config;
use serde_json::Value;
use std::path::Path;

use super::ModelType;
use super::sanitize::sanitize_config_json;

/// Canonical error for "this directory is a DFlash speculative drafter, not a
/// model you can load standalone" (#1168).
///
/// Every entry point that resolves a checkpoint directory goes through
/// [`get_model_type`], so raising the rejection there gives the offline
/// `mlxcel generate -m`, server startup, and the distributed stage loaders one
/// shared message instead of each one surfacing a different weight-map symptom.
///
/// Before this arm existed, a DFlash drafter passed to `-m` (or reached by the
/// offline `--draft-model` path, which loads the drafter as a full model) was
/// classified `ModelType::Qwen3` from its `"model_type": "qwen3"`, routed to
/// `Qwen3Model::load`, and died on its first weight lookup with
/// `Weight not found: model.embed_tokens.weight`. That message names a tensor,
/// not the problem.
fn dflash_drafter_not_standalone_error(model_path: &Path) -> anyhow::Error {
    anyhow::anyhow!(
        "{path} is a DFlash-family speculative drafter checkpoint (Qwen 3.5 DFlash, \
         LFM2 DSpark, Muse Glimmer assistant or Laguna DFlash), not a standalone model. \
         Its config.json declares the DFlashDraftModel, Lfm2DSparkDraftModel, \
         MuseGlimmerAssistantModel or DFlashLagunaForCausalLM architecture and/or a \
         dflash_config block, and \
         its weights carry no embed_tokens and no lm_head because such a drafter \
         borrows both from the target model when it binds. Pass a full model to -m, \
         and pass this directory to --draft-model on `mlxcel-server` to use it as a \
         drafter.",
        path = model_path.display(),
    )
}

/// `model_type` values that are encoder-only and never generate text. A
/// `BertForMaskedLM` / `ModernBertForMaskedLM` checkpoint loads as an
/// embedder with its MLM head dropped.
const ENCODER_ONLY_MODEL_TYPES: &[&str] = &[
    "bert",
    "xlm-roberta",
    "modernbert",
    "siglip",
    "embedding_gemma2",
    "embedding_gemma2_text",
];

pub(crate) fn is_encoder_only_model_type(model_type: &str) -> bool {
    ENCODER_ONLY_MODEL_TYPES.contains(&model_type)
}

/// `architectures[0]` values that mark an embedding export outright.
const EMBEDDING_ARCHITECTURES: &[&str] = &[
    "BertModel",
    "XLMRobertaModel",
    "ModernBertModel",
    "SiglipModel",
    "SiglipTextModel",
    "EmbeddingGemma2Model",
    "LlamaBidirectionalModel",
    "LlamaNemotronVLModel",
    "Lfm2BidirectionalModel",
    "Lfm2BidirectionalForMaskedLM",
    "ColIdefics3",
    "ColQwen2_5",
    "ColQwen2ForRetrieval",
];

fn first_architecture(config: &Value) -> Option<&str> {
    config
        .get("architectures")
        .or_else(|| {
            config
                .get("text_config")
                .and_then(|c| c.get("architectures"))
        })
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(Value::as_str)
}

/// `config.architectures[0]` ends with `ForSequenceClassification`.
pub(crate) fn is_sequence_classification_architecture(config: &Value) -> bool {
    first_architecture(config).is_some_and(|arch| arch.ends_with("ForSequenceClassification"))
}

/// `config.architectures[0]` names an embedding export (including the two
/// flag-gated decoders: `Gemma3TextModel` with `use_bidirectional_attention`
/// and `Ministral3Model` with `is_causal: false`).
pub(crate) fn config_has_embedding_architecture(config: &Value) -> bool {
    let Some(arch) = first_architecture(config) else {
        return false;
    };
    if EMBEDDING_ARCHITECTURES.contains(&arch) {
        return true;
    }
    let flag = |key: &str| config.get(key).and_then(Value::as_bool);
    match arch {
        "Gemma3TextModel" => flag("use_bidirectional_attention") == Some(true),
        "Ministral3Model" => flag("is_causal") == Some(false),
        _ => false,
    }
}

/// `<model_dir>/modules.json` lists a sentence-transformers module whose
/// `type` ends with `.Pooling`. A file whose only extra module is
/// `1_LogitScore` (Qwen3-VL-Reranker) does not qualify.
fn modules_json_has_pooling(model_path: &Path) -> bool {
    let Ok(raw) = std::fs::read_to_string(model_path.join("modules.json")) else {
        return false;
    };
    let Ok(modules) = serde_json::from_str::<Value>(&raw) else {
        return false;
    };
    modules_json_value_has_pooling(&modules)
}

pub(crate) fn modules_json_value_has_pooling(modules: &Value) -> bool {
    modules.as_array().is_some_and(|entries| {
        entries.iter().any(|entry| {
            entry
                .get("type")
                .and_then(Value::as_str)
                .is_some_and(|ty| ty.ends_with(".Pooling"))
        })
    })
}

/// Map the `model_type` of a detected embedding layout to its family.
pub(crate) fn embedding_variant_for_model_type(model_type: &str) -> Option<ModelType> {
    Some(match model_type {
        "qwen3" => ModelType::Qwen3Embedding,
        _ => return None,
    })
}

/// Recognize an embedding checkpoint before the `model_type` dispatch.
///
/// Returns `Ok(Some(variant))` when the checkpoint is an embedding export:
/// its `model_type` is an encoder-only family, `config.architectures[0]` is
/// an embedding architecture, `modules.json` carries a `.Pooling` module, or
/// `1_Pooling/config.json` exists. A checkpoint whose `architectures[0]`
/// ends with `ForSequenceClassification` is a reranker, never an embedder.
/// `Ok(None)` means "not an embedding checkpoint, continue with the
/// generation dispatch"; `Err` means the layout says embedding but the
/// `model_type` has no embedding family, which is reported rather than
/// misrouted to a causal generator.
pub(crate) fn is_embedding_checkpoint(
    model_path: &Path,
    config: &Value,
) -> Result<Option<ModelType>> {
    let Some(model_type_raw) = config
        .get("model_type")
        .or_else(|| {
            config
                .get("text_config")
                .and_then(|tc| tc.get("model_type"))
        })
        .and_then(Value::as_str)
    else {
        return Ok(None);
    };
    let model_type = model_type_raw.to_ascii_lowercase();

    if is_sequence_classification_architecture(config) {
        return Ok(None);
    }

    let encoder_only = is_encoder_only_model_type(&model_type);
    let layout_says_embedding = encoder_only
        || config_has_embedding_architecture(config)
        || modules_json_has_pooling(model_path)
        || model_path.join("1_Pooling").join("config.json").exists();
    if !layout_says_embedding {
        return Ok(None);
    }

    match embedding_variant_for_model_type(&model_type) {
        Some(variant) => Ok(Some(variant)),
        None => Err(anyhow::anyhow!(
            "{} is an embedding checkpoint (sentence-transformers pooling layout or embedding \
             architecture), but model_type `{model_type_raw}` has no embedding family in \
             mlxcel; see docs/embeddings.md for the supported families",
            model_path.display()
        )),
    }
}

/// Detect model type from config.json.
///
/// The root crate's version runs the full family dispatch through
/// `detect_model_type_with_probes`; here only the steps that can produce
/// `ModelType::Qwen3Embedding` remain, in the same order: the DFlash drafter
/// rejection, then the embedding-layout probe.
pub fn get_model_type(model_path: &Path) -> Result<ModelType> {
    let config_path = model_path.join("config.json");
    let config_str = std::fs::read_to_string(config_path)?;
    let config_str = sanitize_config_json(&config_str);
    let v: serde_json::Value = serde_json::from_str(&config_str)?;
    if is_dflash_drafter_config(&v) {
        return Err(dflash_drafter_not_standalone_error(model_path));
    }
    if let Some(embedding) = is_embedding_checkpoint(model_path, &v)? {
        return Ok(embedding);
    }
    Err(anyhow::anyhow!(
        "{} is not a Qwen3-Embedding checkpoint; mlxcel-embed loads only Qwen3-Embedding \
         (a `qwen3` config with a sentence-transformers pooling layout)",
        model_path.display()
    ))
}
