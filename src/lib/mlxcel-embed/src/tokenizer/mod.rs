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

//! Tokenizer loading, reduced to the HuggingFace `tokenizer.json` path
//! Qwen3-Embedding ships. Copied from the root crate's `tokenizer` module;
//! the SentencePiece, tiktoken, PLaMo, slow-BPE and remote-override paths are
//! removed and the kept bodies are verbatim.

mod added_tokens;

use anyhow::Result;
use std::path::Path;

/// Unified tokenizer. The root crate also has SentencePiece (tokenizer.model)
/// and Tiktoken (.tiktoken) variants; this crate loads `tokenizer.json` only.
/// `#[non_exhaustive]` keeps downstream `match` arms that name a wildcard
/// (written against the root crate) compiling without an unreachable-pattern
/// warning.
#[non_exhaustive]
pub enum MlxcelTokenizer {
    HuggingFace(tokenizers::Tokenizer),
}

impl MlxcelTokenizer {
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        match self {
            Self::HuggingFace(t) => {
                let encoding = t
                    .encode(text, add_special_tokens)
                    .map_err(|e| anyhow::anyhow!("Tokenization failed: {}", e))?;
                Ok(encoding.get_ids().to_vec())
            }
        }
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        match self {
            Self::HuggingFace(t) => t
                .decode(ids, skip_special_tokens)
                .map_err(|e| anyhow::anyhow!("Decode failed: {}", e)),
        }
    }

    /// Returns the underlying HuggingFace `tokenizers::Tokenizer` when this
    /// instance was constructed from a `tokenizer.json` file.
    ///
    /// `None` for SentencePiece or Tiktoken tokenizers. Used by Axis B
    /// language steering to feed the tokenizer vocabulary into the
    /// [`mlxcel_core::lang_analyzer`] classifier.
    pub fn hf_tokenizer(&self) -> Option<&tokenizers::Tokenizer> {
        match self {
            Self::HuggingFace(t) => Some(t),
        }
    }

    /// The number of ids this vocabulary can decode, i.e. the exclusive
    /// upper bound for iterating [`Self::token_piece_bytes`] (#1485).
    ///
    /// Used by the DRY breaker-head derivation
    /// (`crate::server::dry_breakers::decode_vocab_texts`), which scans the
    /// whole vocabulary surface once. The model's logit row may be padded
    /// wider; padded ids decode to nothing and can never be breaker heads,
    /// so the tokenizer's own bound is the right one.
    pub fn vocab_size(&self) -> usize {
        match self {
            Self::HuggingFace(t) => t.get_vocab_size(true),
        }
    }

    /// The id a vocabulary entry holds, by its exact spelling.
    ///
    /// Used by FIM discovery ([`Self::fim_tokens`]), which asks the vocabulary
    /// about a fixed list of marker spellings.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        match self {
            Self::HuggingFace(t) => t.token_to_id(token),
        }
    }
}

/// Repair Gemma-family `tokenizer.json` exports that dropped the
/// BOS-inserting post-processor (issue #686).
///
/// `tokenizer_class: "GemmaTokenizer"` semantics in transformers prepend
/// `<bos>` on every encode with special tokens (`add_bos_token` defaults to
/// true), and Gemma model quality collapses without it: measured on the #686
/// docs corpus, dropping BOS costs gemma-3-4b ~3.6 nats/token and
/// gemma-4-12b ~6.6 nats/token of teacher-forced NLL. Gemma 3 checkpoints
/// ship a `TemplateProcessing` post-processor that inserts `<bos>`, but
/// current Gemma 4 exports ship a passthrough post-processor, so every
/// raw-text path (CLI `generate`, `/v1/completions`, teacher-forced scoring)
/// silently ran BOS-less. Chat-template paths were unaffected because the
/// Gemma 4 template emits `{{ bos_token }}` itself.
///
/// The repair installs the exact `TemplateProcessing` Gemma 3 ships
/// (`<bos> $A` single, `<bos> $A <bos>:1 $B:1` pair) when ALL hold:
/// - `tokenizer_config.json` declares a Gemma tokenizer class, or an
///   explicit `"add_bos_token": true`;
/// - `add_bos_token` is not explicitly `false`;
/// - the configured `bos_token` resolves to a vocab id; and
/// - an encode probe shows the loaded post-processor does NOT already
///   insert that id (so correct exports such as Gemma 3 are untouched).
fn ensure_bos_post_processor(tokenizer: &mut tokenizers::Tokenizer, model_path: &Path) {
    let config_path = model_path.join("tokenizer_config.json");
    let Ok(raw) = std::fs::read_to_string(&config_path) else {
        return;
    };
    let Ok(config) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return;
    };

    let add_bos = config.get("add_bos_token").and_then(|v| v.as_bool());
    if add_bos == Some(false) {
        return;
    }
    let tokenizer_class = config
        .get("tokenizer_class")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let is_gemma_class = matches!(tokenizer_class, "GemmaTokenizer" | "GemmaTokenizerFast");
    if add_bos != Some(true) && !is_gemma_class {
        return;
    }

    // bos_token is either a plain string or an AddedToken-style object.
    let bos_token = match config.get("bos_token") {
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(serde_json::Value::Object(o)) => o
            .get("content")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string(),
        _ => String::new(),
    };
    if bos_token.is_empty() {
        return;
    }
    let Some(bos_id) = tokenizer.token_to_id(&bos_token) else {
        return;
    };

    // Probe: a correct export already inserts BOS on encode-with-specials.
    if let Ok(probe) = tokenizer.encode("bos probe", true)
        && probe.get_ids().first() == Some(&bos_id)
    {
        return;
    }

    let template = tokenizers::processors::template::TemplateProcessing::builder()
        .try_single(format!("{bos_token} $A"))
        .and_then(|builder| builder.try_pair(format!("{bos_token} $A {bos_token}:1 $B:1")))
        .and_then(|builder| {
            builder
                .special_tokens(vec![(bos_token.clone(), bos_id)])
                .build()
                .map_err(|e| e.to_string())
        });
    match template {
        Ok(template) => {
            tokenizer.with_post_processor(Some(template));
            tracing::info!(
                model_path = %model_path.display(),
                bos_token,
                bos_id,
                "tokenizer.json lacks the Gemma BOS post-processor; installed \
                 the standard `<bos> $A` TemplateProcessing (issue #686)"
            );
        }
        Err(err) => {
            tracing::warn!(
                model_path = %model_path.display(),
                error = %err,
                "failed to install the Gemma BOS post-processor; raw-text \
                 encodes will remain BOS-less"
            );
        }
    }
}

/// Drop the padding and truncation a `tokenizer.json` may carry.
///
/// `transformers`' fast tokenizers never apply them on a plain encode: the
/// serialized values only seed defaults, and every call re-sets padding and
/// truncation from its own (off by default) arguments. The `tokenizers` crate
/// applies them on every `encode` instead. A checkpoint that serializes
/// `padding: Fixed(9000)` (Nemotron-Parse does) would otherwise turn every
/// prompt into 9000 ids, and a serialized `max_length` would silently cut
/// long prompts.
pub(crate) fn clear_serialized_padding_and_truncation(tokenizer: &mut tokenizers::Tokenizer) {
    tokenizer.with_padding(None);
    // Clearing truncation cannot fail: only a `Some` config is validated.
    let _ = tokenizer.with_truncation(None);
}

pub fn load_tokenizer(model_path: &Path) -> Result<MlxcelTokenizer> {
    // Try HuggingFace tokenizer.json first
    let tokenizer_json_path = model_path.join("tokenizer.json");
    if tokenizer_json_path.exists() {
        let mut tokenizer = tokenizers::Tokenizer::from_file(&tokenizer_json_path)
            .map_err(|e| anyhow::anyhow!(e))?;
        clear_serialized_padding_and_truncation(&mut tokenizer);
        // Added tokens declared only in tokenizer_config.json (Granite Vision's
        // `<image>`, issue #1683) are registered the way transformers does.
        added_tokens::reconcile_config_added_tokens(&mut tokenizer, model_path);
        ensure_bos_post_processor(&mut tokenizer, model_path);
        return Ok(MlxcelTokenizer::HuggingFace(tokenizer));
    }

    Err(anyhow::anyhow!(
        "No tokenizer found in {:?} (mlxcel-embed loads tokenizer.json only)",
        model_path
    ))
}
