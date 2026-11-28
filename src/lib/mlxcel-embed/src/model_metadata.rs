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

//! Static model-kind lookup, reduced to the one family this crate loads.

use crate::models::ModelType;

/// `true` for every family served through `/v1/embeddings` rather than the
/// text-generation loader.
pub(crate) fn is_embedding_model_type(model_type: ModelType) -> bool {
    match model_type {
        ModelType::Qwen3Embedding => true,
    }
}
