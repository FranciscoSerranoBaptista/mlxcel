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

//! Load-time sanitizing and the bf16 -> f16 dtype policy, copied from the
//! root crate's `models::sanitize` with everything Qwen3-Embedding does not
//! reach removed. The bodies below are verbatim.

use serde_json::Value;

/// Whether `config.json` declares any quantization, at the top level or under
/// `text_config`, under either the MLX `quantization` key or the HuggingFace
/// `quantization_config` key. This is the predicate the load-time bf16 -> f16
/// policy keys on: a quantized checkpoint keeps its bf16 side-data.
///
/// The nested `quantization_config` case is what keeps Kimi K3 bf16
/// (issue #1334): its top level has no MLX `quantization` block, and its
/// `text_config.quantization_config` is a compressed-tensors
/// `mxfp4-pack-quantized` declaration (`quant_method: "compressed-tensors"`)
/// rather than an MLX pair, but it is quantization metadata all the same, so
/// the model loads bf16 like every other quantized family instead of having
/// its dense projections converted around uint8 / uint32 expert planes.
pub(crate) fn config_has_quantization_metadata(config: &Value) -> bool {
    fn has_quantization(obj: &Value) -> bool {
        obj.get("quantization").is_some() || obj.get("quantization_config").is_some()
    }

    has_quantization(config) || config.get("text_config").is_some_and(has_quantization)
}

pub(crate) const NVFP4_SOURCE_GROUP_SIZE: usize = 16;

/// The `format` a compressed-tensors (llm-compressor) checkpoint declares for
/// packed NVFP4 weights.
const COMPRESSED_TENSORS_NVFP4_FORMAT: &str = "nvfp4-pack-quantized";

/// The ModelOpt-shaped declaration of a compressed-tensors NVFP4 checkpoint,
/// or `None` when `quantization_config` is not one.
///
/// compressed-tensors writes `quant_method: "compressed-tensors"` and `format:
/// "nvfp4-pack-quantized"` with the same `config_groups` shape ModelOpt uses,
/// so the groups are carried over and
/// [`is_modelopt_nvfp4`] stays the one judge of them
/// (4-bit float weights at group size 16 in every group).
///
/// Used by: [`modelopt_quantization_config`], [`modelopt_nvfp4_group_size`]
fn compressed_tensors_nvfp4_as_modelopt(quantization_config: &Value) -> Option<Value> {
    let text = |key: &str| {
        quantization_config
            .get(key)
            .and_then(Value::as_str)
            .map(|value| value.trim().to_ascii_lowercase())
    };
    if text("quant_method").as_deref() != Some("compressed-tensors")
        || text("format").as_deref() != Some(COMPRESSED_TENSORS_NVFP4_FORMAT)
    {
        return None;
    }
    Some(serde_json::json!({
        "quant_method": "modelopt",
        "quant_algo": "NVFP4",
        "config_groups": quantization_config.get("config_groups").cloned().unwrap_or(Value::Null),
    }))
}

/// The group size a family loads a ModelOpt NVFP4 checkpoint's layers with,
/// for a family whose config reader only knows MLX's `quantization` block.
///
/// The direct transcode keeps ModelOpt's 16-element NVFP4 blocks, so a family
/// that would otherwise fall back to its affine default of 64 loads every
/// repacked linear with the wrong group size. `None` unless
/// `quantization_config` declares ModelOpt NVFP4.
///
/// Used by: the `group_size()` accessors of PhiMoE, Mistral 4, Qwen3 and
/// Qwen3-MoE and Llama/Qwen2.5
pub(crate) fn modelopt_nvfp4_group_size(quantization_config: Option<&Value>) -> Option<i32> {
    let qc = quantization_config?;
    let declared = is_modelopt_nvfp4(qc)
        || compressed_tensors_nvfp4_as_modelopt(qc)
            .is_some_and(|as_modelopt| is_modelopt_nvfp4(&as_modelopt));
    declared.then_some(NVFP4_SOURCE_GROUP_SIZE as i32)
}

/// Whether bf16 tensors should be cast to f16 when loading this checkpoint.
///
/// Single source of truth for the load-time dtype policy. Every load path calls
/// this: `load_text_weights` here, `loading::vlm::finish_vlm_weights_common`
/// for every VLM family, and `embeddings::loader::load_embedding_weights`. Do
/// not re-implement the rule at a call site. Each site that previously owned a
/// copy drifted, which is how CUDA stayed on bf16 for VLM and embedding models
/// long after the text path gained an opt-in.
///
/// The one predicate underneath all three arms is "does this device execute
/// bf16 natively", not "which vendor is this". That is worth stating because
/// the arms do not look alike, and the reason is historical rather than
/// technical: this conversion was originally written for the Apple Silicon
/// generations that cannot execute bf16, back when the project targeted Apple
/// Silicon only. CUDA, VLM, and embedding support each arrived later and each
/// grew its own copy of the decision. So the Apple arm is the original rule
/// preserved verbatim, and the CUDA arms are the same question asked of
/// hardware the original author had no reason to consider. Read the ordering
/// as sediment, not as a hierarchy.
///
/// Apple Silicon keeps its long-standing behavior: no Apple GPU has a native
/// bf16 ALU, Metal's `bfloat` is storage-only, so bf16 is converted unless the
/// checkpoint is quantized.
///
/// Pre-Ampere CUDA (sm_70 Volta, sm_75 Turing) is the same hardware situation
/// and is converted by default, quantized checkpoints included. Those parts
/// have no bf16 ALU, no bf16 tensor-core atom, and no cuBLAS bf16 GEMM, so a
/// bf16 operand is converted rather than executed. Measured on a Tesla V100
/// with qwen3.8-27B-4bit: prefill 85.3 s against 4.8 s, decode 118.1 against
/// 49.2 ms per token, with `qmm_naive` spending 199.1 s against 11.4 s over an
/// identical 994 launches. A quantized checkpoint keeps its packed planes as
/// u32; only the bf16 side-data moves. `MLXCEL_CUDA_F16_NORMALIZE=0` opts out.
///
/// Ampere and later keep the opt-in behavior from issue #636, because there
/// bf16 is native and the promotion patch already yields a single-dtype graph.
/// Human-readable reason for a load-time bf16 -> f16 conversion, for the
/// message printed to the user. Mirrors the arms of [`bf16_to_f16_at_load`].
fn bf16_conversion_reason() -> &'static str {
    match mlxcel_core::hardware::cuda_compute_capability() {
        Some((major, minor)) if major < 8 => {
            if major == 7 && minor >= 5 {
                "Turing (sm_75), which has no native bf16"
            } else {
                "Volta (sm_70), which has no native bf16"
            }
        }
        Some(_) => "CUDA f16 normalization (MLXCEL_CUDA_F16_NORMALIZE)",
        None => "Apple Silicon fp16 optimization",
    }
}

pub fn is_embedding_gemma2_config(config: &Value) -> bool {
    let mt = config
        .get("model_type")
        .and_then(Value::as_str)
        .or_else(|| {
            config
                .get("text_config")
                .and_then(|c| c.get("model_type"))
                .and_then(Value::as_str)
        })
        .unwrap_or("");
    if matches!(mt, "embedding_gemma2" | "embedding_gemma2_text") {
        return true;
    }
    config
        .get("architectures")
        .or_else(|| {
            config
                .get("text_config")
                .and_then(|c| c.get("architectures"))
        })
        .and_then(Value::as_array)
        .is_some_and(|archs| {
            archs
                .iter()
                .filter_map(Value::as_str)
                .any(|a| a == "EmbeddingGemma2Model")
        })
}

/// Whether `config` describes an Inkling 2 checkpoint (`inkling2`,
/// `inkling2_loop`, or their `_text` towers).
///
/// Used by: [`bf16_to_f16_at_load`].
fn is_inkling2_config(config: &Value) -> bool {
    let is_inkling2 = |model_type: Option<&str>| {
        matches!(
            model_type,
            Some("inkling2" | "inkling2_loop" | "inkling2_text" | "inkling2_loop_text")
        )
    };
    is_inkling2(config.get("model_type").and_then(Value::as_str))
        || is_inkling2(
            config
                .get("text_config")
                .and_then(|text| text.get("model_type"))
                .and_then(Value::as_str),
        )
}

/// Whether `config` describes an Inkling checkpoint: the HMLP-wrapped
/// `inkling_mm_model`, the standalone `inkling` text model, or a config whose
/// `text_config` is `inkling_text`. `inkling2` is a different family.
///
/// Used by: [`bf16_to_f16_at_load`].
fn is_inkling_config(config: &Value) -> bool {
    let is_inkling = |model_type: Option<&str>| {
        matches!(
            model_type,
            Some("inkling" | "inkling_mm_model" | "inkling_text")
        )
    };
    is_inkling(config.get("model_type").and_then(Value::as_str))
        || is_inkling(
            config
                .get("text_config")
                .and_then(|text| text.get("model_type"))
                .and_then(Value::as_str),
        )
}

fn is_sapiens2_config(config: &Value) -> bool {
    config
        .get("architectures")
        .and_then(Value::as_array)
        .is_some_and(|architectures| {
            architectures
                .iter()
                .filter_map(Value::as_str)
                .any(|name| name.starts_with("Sapiens2"))
        })
        || (config.get("backbone_config").is_some()
            && config.get("head_config").is_some()
            && config
                .get("task")
                .and_then(Value::as_str)
                .is_some_and(|task| {
                    matches!(task, "pose" | "seg" | "normal" | "pointmap" | "matting")
                }))
}

pub fn bf16_to_f16_at_load(is_quantized: bool, config: Option<&Value>) -> bool {
    // Measurement instrument for dtype-policy A/B runs, not a supported
    // configuration: it loads every checkpoint uniformly bf16. This is what
    // found the Gemma3n mixture cost documented on `gemma3n_bf16_key`, and the
    // control that says the win there is the uniformity rather than the dtype,
    // since on families with no forced-bf16 subset the two land within noise.
    // f16 stays the default for everything else.
    if std::env::var("MLXCEL_KEEP_BF16").is_ok() {
        return false;
    }
    // EmbeddingGemma 2 specifies BFloat16-only execution: float16 overflows its
    // activation dynamic range across the PLE + bidirectional Gemma 4 stack.
    if config.is_some_and(is_embedding_gemma2_config) {
        return false;
    }
    // Published Sapiens2 checkpoints are bf16. An authentic upstream pose
    // comparison found that converting them to f16 moves 15 of 308 decoded
    // keypoints beyond the family's 1.5 px parity bound (maximum 1671.9 px).
    // Keep the family uniform in its checkpoint dtype on every backend so the
    // default CLI path preserves the published output.
    if config.is_some_and(is_sapiens2_config) {
        return false;
    }
    // Inkling stays in its checkpoint dtype (issue #1549). The native
    // `thinkingmachines/Inkling-Small-NVFP4` export declares its quantization
    // only in the `hf_quant_config.json` sidecar, so it read as unquantized
    // and its bf16 dense weights were cast to f16; every greedy token then
    // decoded to id 0 on an M3 Ultra, while the same checkpoint loaded bf16
    // matched mlx-vlm. Affine MLX conversions already stay bf16 as quantized
    // checkpoints, and the f32 community checkpoints have no bf16 to convert.
    if config.is_some_and(is_inkling_config) {
        return false;
    }
    // Inkling 2 is the same case (issue #3228): the native Mini export declares
    // `quantization_config: {modelopt, NVFP4}` but no MLX `quantization` block,
    // and mlx-vlm keeps its bf16 dense weights, f32 queries and f32 router.
    if config.is_some_and(is_inkling2_config) {
        return false;
    }
    if pre_ampere_cuda() {
        // Quantized checkpoints included, unlike every other arm: the packed
        // planes are u32 and do not move, so only the bf16 side-data converts,
        // and that side-data is what the pre-Ampere penalty is paid on.
        return cuda_f16_normalize_for_config(config);
    }
    if should_convert_bf16_to_f16() {
        return !is_quantized;
    }
    cuda_f16_normalize_for_config(config) && !is_quantized
}

/// True when opt-in CUDA load-time bf16 -> f16 normalization applies to this
/// model (issue #636).
///
/// CUDA-only and default-off. Metal / Apple Silicon is driven by
/// [`should_convert_bf16_to_f16`] and is unaffected. Returns true only when:
/// - the MLX CUDA backend is active at runtime, and
/// - `MLXCEL_CUDA_F16_NORMALIZE` is set to a truthy value (opt-in; unset or a
///   falsy value keeps bf16 so bf16 models remain available), and
/// - the model is not on the conservative f16-fragile exception list.
fn cuda_f16_normalize_for_config(config: Option<&Value>) -> bool {
    if !mlxcel_core::cuda_is_available() {
        return false;
    }
    // Pre-Ampere CUDA flips the default. The comment above says the base CUDA
    // policy keeps bf16 because the hardware has "native bf16 ALUs", and that
    // premise is false below compute capability 8.0: sm_70 and sm_75 have no
    // bf16 ALU, no bf16 tensor-core atom, and no cuBLAS bf16 GEMM, so every
    // bf16 operand is converted rather than executed. Measured on a Tesla V100
    // (see docs/benchmark_results/): `qmm_naive` spends 199.1 s against 11.4 s
    // over an identical 994 launches purely on operand conversion in its inner
    // loop, a 17.5x penalty, and end-to-end prefill on qwen3.8-27B-4bit goes
    // from 85.3 s to 4.8 s. Decode gains 2.40x through `qmv`. Ampere and later
    // are untouched: they keep the opt-in behavior this function shipped with.
    if pre_ampere_cuda() {
        if env_flag_disabled("MLXCEL_CUDA_F16_NORMALIZE") {
            return false;
        }
        // Measurement instrument for the pre-Ampere fragile-list question, not
        // a shipping knob. The list arrived in #732 for Ampere and later, where
        // the commit's own words are that f16 yields "no AsType reduction and
        // no throughput gain": with zero upside, excluding a family on a
        // suspicion costs nothing, and no fragile family was ever actually run
        // in f16 there. Below sm_80 the upside is 17.9x on prefill, so the
        // same suspicion has to be paid for. This flag forces conversion so the
        // suspicion can be tested instead of inherited.
        if env_flag_enabled("MLXCEL_CUDA_F16_FRAGILE") {
            return true;
        }
        return !config.is_some_and(is_f16_fragile_below_ampere);
    }
    if !env_flag_enabled("MLXCEL_CUDA_F16_NORMALIZE") {
        return false;
    }
    !config.is_some_and(is_f16_fragile_family)
}

/// True on a CUDA device below compute capability 8.0 (Volta, Turing), which
/// have no bf16 hardware of any kind.
///
/// The boundary is 8.0 rather than 7.0 because Turing shares Volta's situation
/// here: `cute/arch/mma_sm70.hpp` and `mma_sm75.hpp` carry no BF16 MMA atom and
/// CUDA's own `cuda_bf16.hpp` guards its arithmetic on `__CUDA_ARCH__ >= 800`.
/// The tensor-core *atom* boundary is a different, three-way split and is not
/// this predicate's business; see the Turing follow-up issue.
fn pre_ampere_cuda() -> bool {
    matches!(
        mlxcel_core::hardware::cuda_compute_capability(),
        Some((major, _)) if major < 8
    )
}

/// Parse a boolean-ish environment flag as an explicit *opt out*. Unlike
/// [`env_flag_enabled`], an unset variable is false here, so a default-on
/// policy stays on until someone turns it off.
fn env_flag_disabled(name: &str) -> bool {
    std::env::var(name).ok().is_some_and(|raw| {
        let v = raw.trim();
        v == "0"
            || v.eq_ignore_ascii_case("false")
            || v.eq_ignore_ascii_case("off")
            || v.eq_ignore_ascii_case("no")
    })
}

/// Parse a boolean-ish environment flag. Unset, empty, `0`, `false`, `off`, and
/// `no` (any case) are false; anything else is true.
fn env_flag_enabled(name: &str) -> bool {
    std::env::var(name).ok().is_some_and(|raw| {
        let v = raw.trim();
        !(v.is_empty()
            || v == "0"
            || v.eq_ignore_ascii_case("false")
            || v.eq_ignore_ascii_case("off")
            || v.eq_ignore_ascii_case("no"))
    })
}

/// Conservative f16-fragile family check for CUDA f16 normalization.
///
/// f16's narrow dynamic range (max ~65504) clips wide-range activations and
/// softcapped logits, so these families keep bf16 even when normalization is
/// requested. Detection is heuristic (softcap/logit-scale config keys plus a
/// known-family substring list): families it does not recognize are treated
/// as healthy and normalized, which is why the whole path stays opt-in and
/// default-off. Extend the list when a new fragile family surfaces.
/// The f16-fragile verdict as it applies below compute capability 8.0.
///
/// A positive list rather than the sm_80+ list minus exemptions, because every
/// family on that list has now been measured here and only one of them breaks.
///
/// The list arrived in #732 for Ampere and later, where that commit records f16
/// as yielding "no AsType reduction and no throughput gain". With no upside,
/// excluding a family on a suspicion costs nothing, and that PR's test plan ran
/// no fragile family in f16 at all. Below sm_80 the exclusion costs about 1.6x
/// on decode, so each entry was measured on a Tesla V100 against wikitext-2,
/// f16 against bf16, at the sample sizes noted:
///
/// - **Apertus** (`apertus`, xIELU squares its input): f16 produces NaN at
///   every one of 508 scored positions from the first token, while bf16 scores
///   24.27 with none. This is the entry the list was right about, and the
///   mechanism is the reason: squaring grows a value past f16's 65504 into inf,
///   and a subtraction of infinities is NaN. **Stays fragile.**
/// - **Gemma** (`gemma*`, final-logit softcapping): perplexity moves +0.09% over
///   10208 tokens with no non-finite value, decode goes 6.12 to 9.79 tok/s, and
///   output holds across four prompts at 200 greedy tokens. Softcapping is
///   `tanh(x / c) * c`, which bounds a value rather than growing it, the
///   opposite of what exhausts an f16 exponent. **Not fragile.**
/// - **gpt-oss** (`gpt_oss`, "wide dynamic range"): over 10208 tokens the two
///   window sizes disagree in sign, +3.92% at 128 and -0.95% at 512, for a
///   token-weighted -0.02% and no non-finite value. A 508-token sample had
///   shown +3.83% and looked systematic; it was one short window. **Not
///   fragile.**
/// - **Cohere/Command-R** (`cohere*`, `command*`, `logit_scale`): the argument
///   here needs no conversion at all. `c4ai-command-r7b-12-2024-4bit` ships 483
///   F16 tensors and zero bf16, so it already executes in f16 on every backend
///   while the list claims f16 is unsafe for it, and it scores 20.25 and 13.15
///   at the two windows with no non-finite value. The shipping configuration
///   contradicts the entry. **Not fragile.**
///
/// The generic `softcap` / `logit_scale` config triggers are dropped here too.
/// Both families that carry them, Gemma and Cohere, measured clean, and the
/// mechanism explains why: a cap bounds the value it is applied to.
///
/// A family this list does not know, whose activations genuinely grow, would
/// convert and could produce the Apertus failure. `MLXCEL_CUDA_F16_NORMALIZE=0`
/// is the way out, and the perplexity harness fails on a single non-finite
/// value precisely so that such a family is caught rather than shipped.
fn is_f16_fragile_below_ampere(config: &Value) -> bool {
    let model_type = config
        .get("model_type")
        .and_then(Value::as_str)
        .or_else(|| {
            config
                .get("text_config")
                .and_then(|c| c.get("model_type"))
                .and_then(Value::as_str)
        })
        .unwrap_or("");
    // Squaring activations and an unnormalized residual stream are the measured
    // failures. BitNet's relu^2 is not listed because the text loader excludes
    // it separately through `is_bitnet`; nanochat is listed here as well as
    // excluded through `is_nanochat`, since its residual overflows f16.
    // Limite is listed for its dtype-dependent norm epsilon (#2360).
    const MEASURED_FRAGILE: &[&str] = &["apertus", "nanochat", "limite"];
    MEASURED_FRAGILE
        .iter()
        .any(|needle| model_type.contains(needle))
}

fn is_f16_fragile_family(config: &Value) -> bool {
    // Softcap / logit-scaling config keys imply wide dynamic range. Checked
    // at the top level and under `text_config`, mirroring the `model_type`
    // fallback below, so nested multimodal configs are not a blind spot.
    for key in [
        "attn_logit_softcapping",
        "final_logit_softcapping",
        "logit_softcapping",
        "logits_soft_cap",
        "logit_scale",
    ] {
        let capped = |c: &Value| {
            c.get(key)
                .and_then(Value::as_f64)
                .is_some_and(|v| v != 0.0 && v != 1.0)
        };
        if capped(config) || config.get("text_config").is_some_and(capped) {
            return true;
        }
    }
    let model_type = config
        .get("model_type")
        .and_then(Value::as_str)
        .or_else(|| {
            config
                .get("text_config")
                .and_then(|c| c.get("model_type"))
                .and_then(Value::as_str)
        })
        .unwrap_or("");
    // Gemma (norms + softcap), Cohere/Command-R (logit scale), Apertus (xIELU
    // x^2), and gpt-oss (wide dynamic range) are the known-fragile families.
    const FRAGILE_SUBSTRINGS: &[&str] = &[
        "gemma", "cohere", "command", "apertus", "gpt_oss", "gpt-oss",
    ];
    FRAGILE_SUBSTRINGS
        .iter()
        .any(|needle| model_type.contains(needle))
}

/// Returns true when bf16 tensors should be cast to f16 at load time.
///
/// All Apple Silicon GPUs (M1–M5) lack native bf16 ALU hardware.  Metal's
/// `bfloat` type is storage-only — arithmetic is emulated via f32
/// upcast/truncate, yielding f32 throughput.  f16 is strictly better:
/// - M3/M4: fp16 co-issue provides ~2x compute throughput over bf16/f32.
/// - M1/M2: fp16 and fp32 have identical throughput, no penalty from converting.
/// - M5: already benefits from conversion (crash avoidance + performance).
///
/// Non-Apple backends (Unknown silicon_gen) keep bf16 as-is.
pub(crate) fn should_convert_bf16_to_f16() -> bool {
    let hw = mlxcel_core::hardware::get_hardware();
    hw.is_apple_silicon()
}

/// Emit a one-line stderr note when a full-precision bf16 model is loaded,
/// unless suppressed by `MLXCEL_NO_PRECISION_WARNING` env var.
///
/// Used by: load_text_weights, load_vlm_weights_common
pub fn warn_bf16_precision() {
    if std::env::var("MLXCEL_NO_PRECISION_WARNING").is_err() {
        eprintln!(
            "Note: This model uses bf16 weights. On Apple Silicon, quantized models (4bit/8bit) are significantly faster. Consider using a quantized variant from mlx-community."
        );
    }
}

/// Cast every bf16 tensor in the weight map to f16.
///
/// Returns `true` if any bf16 tensors were found and converted, `false` otherwise.
///
/// Used by: load_text_weights, load_vlm_weights_common, Florence-2 (called
/// directly from `Florence2Model::load`, `Florence2TextModel::load`, and
/// `Florence2DaViT::load`, each of which skips the conversion when the
/// checkpoint declares quantization metadata)
#[must_use]
pub fn convert_bf16_weights(weights: &mut mlxcel_core::weights::WeightMap) -> bool {
    convert_bf16_weights_with_keep(weights, |_| false)
}

/// Cast bf16 tensors to f16, except keys selected by a model-specific policy.
///
/// Returns `true` if any bf16 tensors were found, whether converted or kept.
///
/// Used by: load_text_weights, load_vlm_weights_common, load_internvl_vlm,
/// load_plamo2_vl
#[must_use]
pub fn convert_bf16_weights_with_keep<F>(
    weights: &mut mlxcel_core::weights::WeightMap,
    keep_bf16: F,
) -> bool
where
    F: Fn(&str) -> bool,
{
    let bf16_keys: Vec<String> = weights
        .iter()
        .filter(|(_, v)| mlxcel_core::array_dtype(v) == mlxcel_core::dtype::BFLOAT16)
        .map(|(k, _)| k.clone())
        .collect();

    if bf16_keys.is_empty() {
        return false;
    }

    let (keep_keys, convert_keys): (Vec<_>, Vec<_>) =
        bf16_keys.into_iter().partition(|key| keep_bf16(key));

    if !convert_keys.is_empty() {
        // The message used to say "for Apple Silicon fp16 optimization"
        // unconditionally, which dates from when that was the only backend
        // this conversion ran on. It now also runs on pre-Ampere CUDA, where
        // that wording is simply wrong, so name the device that actually
        // triggered it.
        eprintln!(
            "Converting {} bf16 weight tensors to f16 for {}.",
            convert_keys.len(),
            bf16_conversion_reason()
        );
        for key in convert_keys {
            if let Some(tensor) = weights.get(&key) {
                let converted = mlxcel_core::astype(tensor, mlxcel_core::dtype::FLOAT16);
                // Materialize the cast now so decode graphs consume f16
                // weights directly instead of carrying a bf16->f16 astype
                // node through every projection.
                mlxcel_core::eval(&converted);
                weights.insert(key, converted);
            }
        }
    }

    if !keep_keys.is_empty() {
        eprintln!(
            "Keeping {} bf16 weight tensors for a model-specific precision policy.",
            keep_keys.len()
        );
        for key in keep_keys {
            if let Some(tensor) = weights.get(&key) {
                mlxcel_core::eval(tensor);
            }
        }
    }

    true
}

/// Sanitize config JSON string by replacing non-standard JSON values.
pub fn sanitize_config_json(config_str: &str) -> String {
    config_str
        .replace("Infinity", "1e38")
        .replace("-Infinity", "-1e38")
        .replace("NaN", "0.0")
}

/// Whether a `quantization_config` object declares NVIDIA ModelOpt NVFP4:
/// `quant_method: "modelopt"`, `quant_algo: "NVFP4"` or `"W4A16_NVFP4"` (the
/// same weight format with the activations left unquantized), and every config
/// group's weights 4-bit float at group size 16, the `{weight, weight_scale,
/// weight_scale_2}` triplet layout the sanitize layer repacks at load.
///
/// A ModelOpt `MIXED_PRECISION` export (`quant_method` `modelopt_fp4`) counts
/// too when every `quantized_layers` entry is NVFP4, W4A16_NVFP4 or MXFP8
/// ([`crate::models::modelopt_mixed_precision`], issue #3437).
///
/// Used by: [`validate_quantization_scheme`], and `load_text_weights` /
/// `modelopt_nvfp4_group_size` in `src/models/sanitize.rs`, which apply the
/// same repack to every text family (issue #2351), and Raon1Mini
pub(crate) fn is_modelopt_nvfp4(obj: &serde_json::Value) -> bool {
    use crate::models::modelopt_mixed_precision as mixed;
    if mixed::is_mixed_precision_declaration(obj) {
        return mixed::mixed_precision_mxfp8_layers(obj).is_ok();
    }
    let method = obj
        .get("quant_method")
        .and_then(|v| v.as_str())
        .map(|v| v.trim().to_ascii_lowercase());
    if method.as_deref() != Some("modelopt") {
        return false;
    }

    let algo = obj
        .get("quant_algo")
        .and_then(|v| v.as_str())
        .map(|v| v.trim().to_ascii_lowercase());
    // `W4A16_NVFP4` is the same weight format with unquantized activations:
    // the triplets on disk are identical, and activations are not this
    // loader's concern.
    if !matches!(algo.as_deref(), Some("nvfp4" | "w4a16_nvfp4")) {
        return false;
    }

    let Some(groups) = obj.get("config_groups").and_then(|v| v.as_object()) else {
        return false;
    };
    !groups.is_empty()
        && groups.values().all(|group| {
            group
                .get("weights")
                .and_then(|weights| {
                    let bits = weights.get("num_bits").and_then(|v| v.as_i64())?;
                    let group_size = weights.get("group_size").and_then(|v| v.as_i64())?;
                    let ty = weights
                        .get("type")
                        .and_then(|v| v.as_str())
                        .unwrap_or_default()
                        .trim()
                        .to_ascii_lowercase();
                    Some(bits == 4 && group_size == 16 && ty == "float")
                })
                .unwrap_or(false)
        })
}
