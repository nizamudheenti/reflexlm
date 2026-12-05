# slmforge

**Unified pretraining, continual pretraining (CPT), SFT, and reference-free post-training toolkit built specifically for Small Language Models (SLMs) and fast System-1 inference.**

Modern reasoning models (System-2) spend hundreds of tokens inside `<think>` blocks. Production routing, classification, tool-calling, extraction, and edge/mobile workloads need **System-1 SLMs (100M–4B params)** that answer directly in tens of milliseconds with minimal KV-cache footprint.

`slmforge` connects every stage of the SLM lifecycle directly to your inference SLA:

```mermaid
flowchart LR
    A[Pretrain<br/>WSD + Packing] --> B[CPT<br/>Replay Buffer Mixing]
    B --> C[System-1 SFT<br/>Strip Thinking + Assistant Mask]
    C --> D[Post-Train<br/>SimPO / ORPO / Sys-1 Distill]
    D --> E[System-1 Audit<br/>GQA KV-Cache + Roofline + vLLM]
```

## Key Features

- **Pretraining (`pretrain`):** Compact GQA + SwiGLU SLM presets (`sys1-150m`, `sys1-350m`, `sys1-1b`), constant-length EOS sequence packing, and **Warmup-Stable-Decay (WSD)** & Cosine LR schedules.
- **Continual Pretraining (`cpt`):** Built-in **replay-buffer mixing** (`mix_cpt_replay_stream`) to adapt SLMs to new domains without catastrophic forgetting.
- **System-1 SFT (`sft`):** Assistant-only loss masking (`-100` on prompt tokens), `max_target_tokens` conciseness capping, and automatic **System-2 thinking-tag stripping** (`<think>`, Gemma4 `<|channel>thought`, Plan-Re-Act `/*PLANNING*/.../*FINAL_ANSWER*/`).
- **Reference-Free Post-Training (`posttrain`):** Single-GPU-friendly **SimPO** (with optional System-1 length shaping), **ORPO**, **DPO**, and **System-1 Knowledge Distillation** (KL + CE).
- **Inference-Aware Auditing (`audit`):** Computes exact parameter counts, weights + GQA KV-cache VRAM (`fp16`/`bf16`/`int8`/`int4`, `fp8` KV), memory-bandwidth roofline decode speed (`tok/s`), System-1 latency SLA pass/fail, and ready-to-run `vllm serve` commands.

## Installation

```bash
pip install slmforge
# With PyTorch / Hugging Face / PEFT extras:
pip install "slmforge[hf]"
```

## Quickstart (CLI)

```bash
# 1. Generate a full Pretrain -> CPT -> SFT -> Post-Train YAML recipe
slmforge init --preset sys1-350m --output slmforge.yaml

# 2. Audit System-1 VRAM, GQA KV-cache, and latency SLA on an L4 GPU
slmforge audit --config slmforge.yaml --hardware L4 --weight-dtype bf16 --kv-dtype fp8 --concurrency 16

# 3. Distill a System-2 trace into a clean System-1 target
slmforge strip-thinking "<think>Checking weather API...</think>Sunny, 22C in Paris."
```

## Quickstart (Python)

```python
from slmforge import (
    SLMArchitectureConfig,
    audit_system1_budget,
    mix_cpt_replay_stream,
    simpo_loss,
    strip_system2_thinking,
)

# 1. Audit your SLM architecture against a 250ms System-1 SLA
arch = SLMArchitectureConfig(name="sys1-350m", num_layers=20, num_heads=16, num_kv_heads=4)
report = audit_system1_budget(arch, hardware="L4", kv_dtype="fp8", target_output_tokens=48, system1_sla_ms=250.0)
print(report.est_decode_tok_s, report.est_response_latency_ms, report.vllm_command)

# 2. Clean System-2 teacher traces for System-1 SFT
clean = strip_system2_thinking("<think>Step 1...</think>{\"intent\": \"refund\"}")

# 3. Mix 15% general replay data into domain CPT to prevent forgetting
cpt_docs = mix_cpt_replay_stream(domain_docs, general_docs, replay_ratio=0.15)

# 4. Reference-free SimPO loss with System-1 length shaping
loss = simpo_loss(chosen_avg_logp=-0.4, rejected_avg_logp=-0.9, beta=2.0, gamma=0.5, length_penalty=0.05, chosen_len=24, rejected_len=140)
```

## Roadmap

- [ ] Native PyTorch / FSDP2 trainer backend for `pretrain` & `cpt`
- [ ] Hugging Face + PEFT LoRA / QLoRA runner for `sft` & `simpo`/`orpo`
- [ ] GGUF / ONNX / AWQ export helpers for edge & mobile System-1 deployment
- [ ] Built-in System-1 latency & schema-compliance evaluation harness

## License

Apache License 2.0
