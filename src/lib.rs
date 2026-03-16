//! # tibet-oomllama — Sovereign LLM Runtime
//!
//! OomLlama is a Rust-native LLM inference engine with custom .oom model format,
//! Q2/Q4/Q8 quantization, lazy-loading, and optional TIBET provenance signing.
//!
//! ## Core Features
//!
//! - **OOM Format**: Custom binary format with OOML magic, block-based quantization
//! - **Q2/Q4/Q8 Quantization**: SIMD-optimized (AVX2/AVX512) dequantization
//! - **Lazy Layer Loading**: Only active layer in VRAM, 70B on single GPU
//! - **KV-Cache + Flash Attention**: TurboEngine for fast inference
//! - **Multi-GPU**: Dual GPU layer striping (e.g., dual RTX 3060)
//! - **GGUF → OOM**: Convert any GGUF model to native .oom format
//! - **SafeTensors → OOM**: Direct HuggingFace conversion (single quant step)
//!
//! ## Optional Features
//!
//! - `tibet` — TIBET provenance token signing for inference audit
//! - `betti` — Betti resource allocation manager
//! - `cuda` — CUDA GPU acceleration via Candle
//! - `full` — All optional features

// ── Core Engine Modules ──────────────────────────────────────
pub mod oom_inference;
pub mod quant;
pub mod oomllama;
pub mod oomllama_turbo;
pub mod multi_gpu;
pub mod gguf2oom;
pub mod safetensors2oom;

// ── Optional Modules (feature-gated) ─────────────────────────
#[cfg(feature = "tibet")]
pub mod tibet;

#[cfg(feature = "betti")]
pub mod betti;

// ── Re-exports ───────────────────────────────────────────────
pub use oomllama::OomLlama;
pub use oomllama_turbo::{TurboEngine, TurboConfig, ModelKVCache, LayerPin, PinStrategy};
pub use multi_gpu::{MultiGPUConfig, MultiGPUManager, LayerStrategy};
pub use gguf2oom::{OomQuantLevel, convert_gguf_to_oom, convert_gguf_to_oom_with_quant};
pub use quant::OomLoader;

/// tibet-oomllama version
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
