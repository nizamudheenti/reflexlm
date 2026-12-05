# SPDX-License-Identifier: Apache-2.0
"""System-1 inference budget, prefill TTFT, and roofline decode latency auditor for SLMs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

from slmforge.config import SLMArchitectureConfig

WeightDtype = Literal["fp16", "bf16", "int8", "int4"]
KvDtype = Literal["fp16", "bf16", "fp8"]

_WEIGHT_BYTES: dict[str, float] = {
    "fp16": 2.0,
    "bf16": 2.0,
    "int8": 1.0,
    "int4": 0.55,  # includes group-quantization scale/zero-point overhead
}

_KV_BYTES: dict[str, float] = {
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
}

# Hardware profiles: (vram_gb, memory_bandwidth_gb_s, dense_fp16_tflops)
HARDWARE_PROFILES: dict[str, tuple[float, float, float]] = {
    "H100": (80.0, 3350.0, 989.0),
    "A100": (80.0, 2039.0, 312.0),
    "L4": (24.0, 300.0, 121.0),
    "RTX4090": (24.0, 1008.0, 165.0),
    "RTX3090": (24.0, 936.0, 71.0),
    "T4": (16.0, 320.0, 65.0),
    "AppleM4Pro": (48.0, 273.0, 22.0),
    "CPU": (32.0, 50.0, 2.0),
}


@dataclass(frozen=True, slots=True)
class System1BudgetReport:
    """Inference-aware VRAM, KV-cache, TTFT, and System-1 latency audit for an SLM."""

    model_name: str
    params_millions: float
    weights_gb: float
    kv_cache_per_seq_mb: float
    total_vram_gb: float
    hardware: str
    fits_in_memory: bool
    est_ttft_ms: float
    est_decode_tok_s: float
    est_response_latency_ms: float
    meets_system1_sla: bool
    vllm_command: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def audit_system1_budget(
    arch: SLMArchitectureConfig,
    *,
    hardware: str = "L4",
    weight_dtype: WeightDtype = "bf16",
    kv_dtype: KvDtype = "fp8",
    context_len: int | None = None,
    concurrency: int = 16,
    prompt_tokens: int = 256,
    target_output_tokens: int = 64,
    system1_sla_ms: float = 500.0,
) -> System1BudgetReport:
    """Compute exact VRAM, GQA KV-cache footprint, prefill TTFT, and System-1 decode latency."""
    if hardware not in HARDWARE_PROFILES:
        known = ", ".join(sorted(HARDWARE_PROFILES))
        raise ValueError(f"Unknown hardware {hardware!r}. Known: {known}")
    if weight_dtype not in _WEIGHT_BYTES:
        raise ValueError(f"Unknown weight_dtype {weight_dtype!r}")
    if kv_dtype not in _KV_BYTES:
        raise ValueError(f"Unknown kv_dtype {kv_dtype!r}")
    if context_len is not None and context_len <= 0:
        raise ValueError("context_len must be positive when specified")
    if concurrency <= 0:
        raise ValueError("concurrency must be positive")
    if prompt_tokens < 0:
        raise ValueError("prompt_tokens must be non-negative")
    if target_output_tokens <= 0:
        raise ValueError("target_output_tokens must be positive")
    if system1_sla_ms <= 0.0:
        raise ValueError("system1_sla_ms must be positive")

    vram_gb, mem_bw_gb_s, fp16_tflops = HARDWARE_PROFILES[hardware]
    seq_len = context_len if context_len is not None else arch.max_seq_len

    params = arch.estimate_parameters()
    weights_gb = (params * _WEIGHT_BYTES[weight_dtype]) / (1024**3)

    # KV cache per sequence: 2 (K & V) * layers * kv_heads * head_dim * seq_len * kv_bytes
    kv_bytes_per_seq = (
        2 * arch.num_layers * arch.num_kv_heads * arch.head_dim * seq_len * _KV_BYTES[kv_dtype]
    )
    kv_per_seq_mb = kv_bytes_per_seq / (1024**2)
    total_kv_gb = (kv_bytes_per_seq * concurrency) / (1024**3)

    # ~15% activation + runtime workspace overhead
    total_vram_gb = (weights_gb + total_kv_gb) * 1.15
    fits = total_vram_gb <= vram_gb

    # Prefill TTFT roofline: max(weight-read time, compute 2*N*P FLOPs at ~55% MFU)
    effective_bw = mem_bw_gb_s * 0.70
    effective_flops = fp16_tflops * 1e12 * 0.55
    prefill_compute_s = (
        (2.0 * params * prompt_tokens) / max(effective_flops, 1.0) if prompt_tokens > 0 else 0.0
    )
    prefill_mem_s = weights_gb / max(effective_bw, 1e-6) if prompt_tokens > 0 else 0.0
    est_ttft_ms = max(prefill_compute_s, prefill_mem_s) * 1000.0

    # Memory-bandwidth roofline for decode (active KV scales with prompt + half output)
    active_seq_ratio = min(1.0, (prompt_tokens + 0.5 * target_output_tokens) / max(seq_len, 1))
    active_kv_gb = (kv_per_seq_mb * active_seq_ratio) / 1024.0
    bytes_per_step_gb = weights_gb + active_kv_gb
    est_tok_s = effective_bw / max(bytes_per_step_gb, 1e-6)
    est_decode_ms = (target_output_tokens / est_tok_s) * 1000.0
    est_total_ms = est_ttft_ms + est_decode_ms

    dtype_flag = {
        "fp16": " --dtype half",
        "bf16": " --dtype bfloat16",
        "int8": " --quantization fp8",
        "int4": " --quantization awq",
    }[weight_dtype]
    kv_flag = " --kv-cache-dtype fp8" if kv_dtype == "fp8" else ""
    vllm_cmd = (
        f"vllm serve {arch.name} --max-model-len {seq_len} "
        f"--enable-prefix-caching{dtype_flag}{kv_flag}"
    )

    return System1BudgetReport(
        model_name=arch.name,
        params_millions=round(params / 1e6, 2),
        weights_gb=round(weights_gb, 3),
        kv_cache_per_seq_mb=round(kv_per_seq_mb, 2),
        total_vram_gb=round(total_vram_gb, 3),
        hardware=hardware,
        fits_in_memory=fits,
        est_ttft_ms=round(est_ttft_ms, 2),
        est_decode_tok_s=round(est_tok_s, 1),
        est_response_latency_ms=round(est_total_ms, 1),
        meets_system1_sla=est_total_ms <= system1_sla_ms,
        vllm_command=vllm_cmd,
    )
