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

//! Qwen3-Embedding inference, sliced out of the `mlxcel` crate.
//!
//! The module paths match the root crate (`embeddings`, `models`,
//! `tokenizer`, `initialize_runtime_checked`), so a consumer can depend on
//! this crate under the name `mlxcel` without changing its imports. Only the
//! Qwen3-Embedding family is loadable; every other family the root crate's
//! embedding dispatcher knows is rejected at load.

pub mod embeddings;
pub mod execution;
pub(crate) mod model_metadata;
pub mod models;
pub mod tokenizer;

#[cfg(test)]
pub(crate) mod test_support;

pub use execution::runtime::{
    GpuArchMismatch, RuntimeDevice, RuntimeSetup, initialize_runtime, initialize_runtime_checked,
};
