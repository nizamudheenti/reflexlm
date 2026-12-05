# SPDX-License-Identifier: Apache-2.0
"""System-1 inference budget & roofline latency auditor for SLMs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from slmforge.config import SLMArchitectureConfig

WeightDtype = Literal["fp16", "bf16", "int8", "int4"]
KvDtype = Literal["fp16", "bf16", "fp8"]

_WEIGHT_BYTES: dict[WeightDtype, float] = {
    "fp16": 2.0,
    "bf16": 2.0,
    "int8": 1.0,
    "int4": 0.55,  # includes group-quantization scale/zero-point overhead
}

_KV_BYTES: dict[KvDtype, float] = {
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
}

# Hardware profiles: (vram_gb, memory_bandwidth_gb_s)
HARDWARE_PROFILES: dict[str, tuple[float, float]] = {
    "H100": (80.0, 3350.0),
    "A100": (80.0, 2039.0),
    "L4": (24.0, 300.0),
    "RTX4090": (24.0, 1008.0),
    "RTX3090": (24.0, 936.0),
    "T4": (16.0, 320.0),
    "AppleM4Pro": (48.0, 273.0),
    "CPU": (32.0, 50.0),
}


@dataclass(frozen=True, slots=True)
class System1BudgetReport:
    """Inference-aware VRAM, KV-cache, and System-1 latency audit for an SLM."""

    model_name: str
    params_millions: float
    weights_gb: float
    kv_cache_per_seq_mb: float
    total_vram_gb: float
    hardware: str
    fits_in_memory: bool
    est_decode_tok_s: float
    est_response_latency_ms: float
    meets_system1_sla: bool
    vllm_command: str


def audit_system1_budget(
    arch: SLMArchitectureConfig,
    *,
    hardware: str = "L4",
    weight_dtype: WeightDtype = "bf16",
    kv_dtype: KvDtype = "fp8",
    context_len: int | None = None,
    concurrency: int = 16,
    target_output_tokens: int = 64,
    system1_sla_ms: float = 500.0,
) -> System1BudgetReport:
    """Compute exact VRAM, GQA KV-cache footprint, and System-1 decode latency."""
    if hardware not in HARDWARE_PROFILES:
        known = ", ".join(sorted(HARDWARE_PROFILES))
        raise ValueError(f"Unknown hardware {hardware!r}. Known: {known}")
    if concurrency <= 0:
        raise ValueError("concurrency must be positive")
    if target_output_tokens <= 0:
        raise ValueError("target_output_tokens must be positive")

    vram_gb, mem_bw_gb_s = HARDWARE_PROFILES[hardware]
    seq_len = context_len or arch.max_seq_len

    params = arch.estimate_parameters()
    weights_gb = (params * _WEIGHT_BYTES[weight_dtype]) / (1024**3)

    # KV cache per sequence: 2 (K & V) * layers * kv_heads * head_dim * seq_len * kv_bytes
    kv_bytes_per_seq = (
        2 * arch.num_layers * arch.num_kv_heads * arch.head_dim * seq_len * _KV_BYTES[kv_dtype]
    )
    kv_per_seq_mb = kv_bytes_per_seq / (1024**2)
    total_kv_gb = (kv_bytes_per_seq * concurrency) / (1024**3)

    # ~15% activation + CUDA/runtime overhead
    total_vram_gb = (weights_gb + total_kv_gb) * 1.15
    fits = total_vram_gb <= vram_gb

    # Memory-bandwidth roofline for single-stream decode (approx 70% achievable BW utilization)
    effective_bw = mem_bw_gb_s * 0.70
    bytes_per_step_gb = weights_gb + (kv_per_seq_mb / 1024.0)
    est_tok_s = effective_bw / max(bytes_per_step_gb, 1e-6)
    est_latency_ms = (target_output_tokens / est_tok_s) * 1000.0

    kv_flag = f" --kv-cache-dtype {kv_dtype}" if kv_dtype == "fp8" else ""
    quant_flag = " --quantization awq" if weight_dtype == "int4" else ""
    vllm_cmd = (
        f"vllm serve {arch.name} --max-model-len {seq_len} "
        f"--enable-prefix-caching{kv_flag}{quant_flag}"
    )

    return System1BudgetReport(
        model_name=arch.name,
        params_millions=round(params / 1e6, 2),
        weights_gb=round(weights_gb, 3),
        kv_cache_per_seq_mb=round(kv_per_seq_mb, 2),
        total_vram_gb=round(total_vram_gb, 3),
        hardware=hardware,
        fits_in_memory=fits,
        est_decode_tok_s=round(est_tok_s, 1),
        est_response_latency_ms=round(est_latency_ms, 1),
        meets_system1_sla=est_latency_ms <= system1_sla_ms,
        vllm_command=vllm_cmd,
    )
