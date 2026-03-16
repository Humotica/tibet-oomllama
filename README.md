# tibet-oomllama

Sovereign LLM runtime with native `.oom` model format, Q2/Q4/Q8 quantization, and lazy-loading inference.

> *7B model in 1GB RAM. 70B on a single GPU. No cloud required.*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![crates.io](https://img.shields.io/crates/v/tibet-oomllama.svg)](https://crates.io/crates/tibet-oomllama)

## What is OomLlama?

OomLlama is a Rust-native LLM inference engine built for sovereignty. It runs transformer models locally using a custom binary format (`.oom`) with aggressive quantization and lazy layer loading.

**Key numbers:**
- Q2: 14.2x compression (70B model in ~10GB)
- Q4: 7.5x compression (70B model in ~18GB)
- Q8: 2x compression (70B model in ~35GB)
- Lazy loading: only 1 layer in VRAM at a time

## Features

### Core Engine
- **OOM Format** &mdash; Custom binary format with `OOML` magic, block-based quantization
- **Q2/Q4/Q8 Quantization** &mdash; SIMD-optimized dequantization (AVX2/AVX512)
- **Lazy Layer Loading** &mdash; Only active layer in VRAM, 70B on single RTX 3060
- **KV-Cache + Flash Attention** &mdash; TurboEngine for fast autoregressive generation
- **Multi-GPU** &mdash; Dual GPU layer striping (e.g., dual RTX 3060 = 24GB)

### Model Converters
- **GGUF to OOM** &mdash; Convert any GGUF model to native `.oom` format
- **SafeTensors to OOM** &mdash; Direct HuggingFace conversion (single quantization step, higher fidelity)

### Optional Integrations
- **TIBET** &mdash; Provenance token signing for inference audit trails
- **Betti** &mdash; GPU/CPU resource allocation manager

## Installation

```bash
cargo add tibet-oomllama
```

With CUDA GPU support:
```bash
cargo add tibet-oomllama --features cuda
```

With all optional features:
```bash
cargo add tibet-oomllama --features full
```

## CLI Tools

### oomllama - Inference

```bash
oomllama --model model.oom --gpu 0 "Hello world"
oomllama --model model.oom --max-tokens 100 "Tell me a story"
```

### gguf2oom - GGUF Converter

```bash
# Convert with Q8 (best quality, default)
gguf2oom model.gguf model.oom

# Convert with Q4 (good balance, ~2x smaller)
gguf2oom --q4 model.gguf model.oom

# Convert with Q2 (smallest, some quality loss)
gguf2oom --q2 model.gguf model.oom

# Show GGUF file info
gguf2oom --info model.gguf
```

### safetensors2oom - SafeTensors Converter

```bash
safetensors2oom ./model-dir/ output.oom
safetensors2oom ./model-dir/ output.oom --q4
```

### quantize - Direct Quantization

```bash
quantize ./safetensors-dir/ output.oom q2
quantize ./safetensors-dir/ output.oom q4
```

## Library Usage

```rust
use tibet_oomllama::OomLlama;
use tibet_oomllama::quant::OomLoader;
use tibet_oomllama::gguf2oom::{convert_gguf_to_oom_with_quant, OomQuantLevel};

// Convert a GGUF model to OOM format
convert_gguf_to_oom_with_quant(
    "model.gguf",
    "model.oom",
    OomQuantLevel::Q4,
    None,
).unwrap();

// Load and inspect an OOM model
let loader = OomLoader::load("model.oom").unwrap();
println!("Tensors: {}", loader.tensors.len());
```

## OOM File Format

```
Header:  OOML (4B) + version (4B) + n_tensors (4B)
Tensors: Per tensor:
           name_len (4B) + name + quant_type (1B)
           n_blocks (4B) + total_values (4B)
           Per block: scale (4B) + min (4B) + data_len (4B) + data
```

Quantization blocks (256 values each):
- **Q2**: 2 bits/value = 64 bytes/block + 8 bytes header = 72 bytes
- **Q4**: 4 bits/value = 128 bytes/block + 8 bytes header = 136 bytes
- **Q8**: 8 bits/value = 256 bytes/block + 8 bytes header = 264 bytes
- **F32**: 32 bits/value = 1024 bytes/block (norms, biases)

## Architecture

```
tibet-oomllama
  oom_inference.rs    OOM format spec + transformer primitives
  quant.rs            SIMD Q2/Q4/Q8 dequantization + OomLoader
  oomllama.rs         GhostLlama inference engine (lazy loading)
  oomllama_turbo.rs   KV-Cache + Layer Pinning + Flash Attention
  multi_gpu.rs        Dual GPU layer distribution
  gguf2oom.rs         GGUF format reader + OOM writer
  safetensors2oom.rs  SafeTensors converter
```

## Feature Flags

| Feature | Description |
|---------|-------------|
| `cuda` | CUDA GPU acceleration via Candle |
| `tibet` | TIBET provenance token signing |
| `betti` | Betti resource allocation manager |
| `full` | All optional features |

## Supported Models

Auto-detected from filename:
- **Llama 3.3 70B** &mdash; 80 layers, 8192 hidden, 128256 vocab
- **Qwen 2.5 32B** &mdash; 64 layers, 5120 hidden, 152064 vocab
- **TinyLlama 1.1B** &mdash; 22 layers, 2048 hidden (default fallback)

## Relation to TIBET Ecosystem

```
tibet-core         (Token, Chain, Provider)
tibet-context      (Layers, Gate, Builder)
tibet-oomllama     (OOM engine, Quantization, Inference)  <- you are here
tibet-cobol        (COBOL Bridge, Shadow, Manifest)
```

## License

MIT &mdash; [Humotica](https://humotica.com)
