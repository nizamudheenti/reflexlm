# reflexlm

[![PyPI version](https://img.shields.io/pypi/v/reflexlm.svg)](https://pypi.org/project/reflexlm/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](https://opensource.org/licenses/Apache-2.0)

**Unified pretraining, continual pretraining (CPT), SFT, and reference-free post-training toolkit built specifically for Small Language Models (SLMs) and fast System-1 inference.**

Modern reasoning models (System-2) spend hundreds of tokens inside `<think>` blocks. Production routing, classification, tool-calling, extraction, and edge/mobile workloads need **System-1 SLMs (100M–4B params)** that answer directly in tens of milliseconds with minimal KV-cache footprint.

`reflexlm` connects every stage of the SLM lifecycle directly to your inference SLA:

```mermaid
flowchart LR
    A["Pretrain<br/>WSD + EOS Packing"] --> B["CPT<br/>Replay Buffer Mixing"]
    B --> C["System-1 SFT<br/>Strip Thinking + Assistant Mask"]
    C --> D["Post-Train<br/>SimPO / ORPO / DPO / Distill"]
    D --> E["System-1 Audit<br/>TTFT + GQA KV + vLLM"]
```

## Key Features

- **Pretraining (`pretrain`):** Compact GQA + RMSNorm + SwiGLU SLM presets (`sys1-150m`, `sys1-350m`, `sys1-1b`), constant-length EOS sequence packing, deterministic cross-process tokenization, and **Warmup-Stable-Decay (WSD)** & Cosine LR schedules.
- **Continual Pretraining (`cpt`):** Built-in **replay-buffer mixing** (`mix_cpt_replay_stream`) to adapt SLMs to new domains without catastrophic forgetting.
- **System-1 SFT (`sft`):** Assistant-only loss masking (`-100` on prompt tokens), `max_target_tokens` conciseness capping, and robust **System-2 thinking-tag stripping** (closed `<think>...</think>`, R1/Qwen orphan `</think>`, truncated unclosed `<think>`, Gemma4 `<|channel>thought...<channel|>`, and Plan-Re-Act `/*PLANNING*/.../*FINAL_ANSWER*/`).
- **Reference-Free Post-Training (`posttrain`):** Single-GPU-friendly **SimPO** (with optional System-1 length shaping), **ORPO**, **DPO**, and **System-1 Knowledge Distillation** (KL + CE).
- **Optional PyTorch Engine (`reflexlm.torch_backend`):** Real Llama-style `CompactSLM` (`nn.Module` with GQA, RMSNorm, SwiGLU, tied embeddings), batch `torch_simpo_loss`, and `run_torch_lm_steps` causal-LM trainer.
- **Inference-Aware Auditing (`audit`):** Computes exact parameter counts, weights + GQA KV-cache VRAM (`fp16`/`bf16`/`int8`/`int4`, `fp8` KV), prefill TTFT + decode roofline latency (`ms`), System-1 SLA pass/fail, and ready-to-run `vllm serve` commands.

## Installation

```bash
pip install reflexlm
# Optional PyTorch / Hugging Face / PEFT backends:
pip install "reflexlm[torch]"
pip install "reflexlm[hf]"
```

## Quickstart (CLI)

```bash
# 1. Generate a full Pretrain -> CPT -> SFT -> Post-Train YAML recipe
reflexlm init --preset sys1-350m --output reflexlm.yaml

# 2. Validate JSONL datasets and plan/pack any pipeline stage
reflexlm plan pretrain --config reflexlm.yaml
reflexlm plan cpt --config reflexlm.yaml
reflexlm plan sft --config reflexlm.yaml
reflexlm plan posttrain --config reflexlm.yaml

# 3. Audit System-1 VRAM, GQA KV-cache, TTFT, and decode latency SLA on an L4 GPU
reflexlm audit --config reflexlm.yaml --hardware L4 --weight-dtype bf16 --kv-dtype fp8 --concurrency 16

# 4. Distill a System-2 trace into a clean System-1 target
reflexlm strip-thinking "<think>Checking weather API...</think>Sunny, 22C in Paris."
```

## JSONL Dataset Schemas

- **Pretrain / CPT (`data/pretrain.jsonl`, `data/domain_cpt.jsonl`):**
  ```json
  {"text": "Domain document or pretraining passage..."}
  ```
- **System-1 SFT (`data/sft.jsonl`) — supports `prompt`/`response` or OpenAI chat `messages`:**
  ```json
  {"prompt": "Classify intent: Cancel my order", "response": "<think>User wants cancellation</think>{\"intent\": \"cancel_order\"}"}
  {"messages": [{"role": "user", "content": "2 + 2?"}, {"role": "assistant", "content": "4"}]}
  ```
- **Post-Training Preferences (`data/preferences.jsonl`):**
  ```json
  {"prompt": "Summarize status", "chosen": "All systems operational.", "rejected": "Well, let me think carefully through every subsystem..."}
  ```

## Quickstart (Python)

```python
from reflexlm import (
    SLMArchitectureConfig,
    audit_system1_budget,
    mix_cpt_replay_stream,
    simpo_loss,
    strip_system2_thinking,
)

# 1. Audit your SLM architecture against a 250ms System-1 SLA (TTFT + decode)
arch = SLMArchitectureConfig(name="sys1-350m", num_layers=20, num_heads=16, num_kv_heads=4)
report = audit_system1_budget(
    arch,
    hardware="L4",
    kv_dtype="fp8",
    prompt_tokens=256,
    target_output_tokens=48,
    system1_sla_ms=250.0,
)
print(report.est_ttft_ms, report.est_decode_tok_s, report.est_response_latency_ms)
print(report.vllm_command)

# 2. Clean System-2 teacher traces for System-1 SFT
clean = strip_system2_thinking("Reasoning first...</think>{\"intent\": \"refund\"}")

# 3. Mix 15% general replay data into domain CPT to prevent forgetting
cpt_docs = mix_cpt_replay_stream(["domain doc"] * 20, ["general doc"] * 5, replay_ratio=0.15)

# 4. Reference-free SimPO loss with System-1 length shaping
loss = simpo_loss(
    chosen_avg_logp=-0.4,
    rejected_avg_logp=-0.9,
    beta=2.0,
    gamma=0.5,
    length_penalty=0.05,
    chosen_len=24,
    rejected_len=140,
)
```

## License

Apache License 2.0
