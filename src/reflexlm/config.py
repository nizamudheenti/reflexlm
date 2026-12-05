# SPDX-License-Identifier: Apache-2.0
"""Typed configurations for System-1 SLM pretraining, CPT, SFT, and post-training."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class SLMArchitectureConfig(BaseModel):
    """Compact decoder-only Transformer architecture (GQA + SwiGLU) for SLMs."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(
        default="sys1-350m", min_length=1, description="Human-readable SLM preset name."
    )
    vocab_size: int = Field(default=32_000, ge=8)
    hidden_size: int = Field(default=1024, gt=0)
    intermediate_size: int = Field(default=2816, gt=0)
    num_layers: int = Field(default=20, gt=0)
    num_heads: int = Field(default=16, gt=0)
    num_kv_heads: int = Field(default=4, gt=0, description="GQA KV heads for low-VRAM inference.")
    max_seq_len: int = Field(default=4096, gt=0)
    tie_embeddings: bool = Field(default=True, description="Tie input/output embeddings for SLMs.")

    @model_validator(mode="after")
    def _validate_heads(self) -> SLMArchitectureConfig:
        if self.hidden_size % self.num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        return self

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    def estimate_parameters(self) -> int:
        """Estimate total trainable parameter count (Llama-style GQA + SwiGLU)."""
        embed = self.vocab_size * self.hidden_size
        lm_head = 0 if self.tie_embeddings else embed
        kv_dim = self.num_kv_heads * self.head_dim
        attn = (2 * self.hidden_size * self.hidden_size) + (2 * self.hidden_size * kv_dim)
        mlp = 3 * self.hidden_size * self.intermediate_size
        norms = (2 * self.num_layers + 1) * self.hidden_size
        return embed + lm_head + self.num_layers * (attn + mlp) + norms


class PretrainConfig(BaseModel):
    """Stage 1: From-scratch SLM pretraining configuration."""

    model_config = ConfigDict(extra="forbid")

    dataset_path: str = Field(default="data/pretrain.jsonl", min_length=1)
    output_dir: str = Field(default="runs/pretrain", min_length=1)
    seq_len: int = Field(default=2048, gt=0)
    micro_batch_size: int = Field(default=8, gt=0)
    grad_accum_steps: int = Field(default=4, gt=0)
    total_steps: int = Field(default=10_000, gt=0)
    warmup_steps: int = Field(default=500, ge=0)
    decay_steps: int = Field(default=1500, ge=0)
    schedule: Literal["wsd", "cosine"] = "wsd"
    peak_lr: float = Field(default=6e-4, gt=0)
    min_lr: float = Field(default=6e-5, ge=0)
    weight_decay: float = Field(default=0.1, ge=0)
    pack_sequences: bool = True
    seed: int = 42

    @model_validator(mode="after")
    def _validate_schedule(self) -> PretrainConfig:
        if self.min_lr > self.peak_lr:
            raise ValueError("min_lr cannot exceed peak_lr")
        if self.warmup_steps > self.total_steps:
            raise ValueError("warmup_steps cannot exceed total_steps")
        if self.schedule == "wsd" and self.warmup_steps + self.decay_steps > self.total_steps:
            raise ValueError(
                "warmup_steps + decay_steps cannot exceed total_steps for WSD schedule"
            )
        return self


class CPTConfig(BaseModel):
    """Stage 2: Continual Pretraining (CPT) with replay buffer to avoid forgetting."""

    model_config = ConfigDict(extra="forbid")

    base_checkpoint: str = Field(default="runs/pretrain/latest", min_length=1)
    domain_dataset_path: str = Field(default="data/domain_cpt.jsonl", min_length=1)
    replay_dataset_path: str | None = Field(
        default="data/general_replay.jsonl",
        description="General corpus mixed in to prevent catastrophic forgetting in SLMs.",
    )
    replay_ratio: float = Field(
        default=0.15,
        ge=0.0,
        lt=1.0,
        description="Fraction of general replay samples mixed into CPT.",
    )
    output_dir: str = Field(default="runs/cpt", min_length=1)
    seq_len: int = Field(default=4096, gt=0)
    micro_batch_size: int = Field(default=4, gt=0)
    total_steps: int = Field(default=2000, gt=0)
    warmup_steps: int = Field(default=100, ge=0)
    decay_steps: int = Field(default=400, ge=0)
    peak_lr: float = Field(default=1.5e-4, gt=0)
    min_lr: float = Field(default=1.5e-5, ge=0)
    weight_decay: float = Field(default=0.1, ge=0)
    seed: int = 42

    @model_validator(mode="after")
    def _validate_schedule(self) -> CPTConfig:
        if self.min_lr > self.peak_lr:
            raise ValueError("min_lr cannot exceed peak_lr")
        if self.warmup_steps + self.decay_steps > self.total_steps:
            raise ValueError("warmup_steps + decay_steps cannot exceed total_steps")
        return self


class SFTConfig(BaseModel):
    """Stage 3: System-1 Supervised Fine-Tuning (concise, direct, assistant-only loss)."""

    model_config = ConfigDict(extra="forbid")

    base_checkpoint: str = Field(default="runs/cpt/latest", min_length=1)
    dataset_path: str = Field(default="data/sft.jsonl", min_length=1)
    output_dir: str = Field(default="runs/sft", min_length=1)
    max_seq_len: int = Field(default=2048, gt=0)
    max_target_tokens: int = Field(
        default=256,
        gt=0,
        description="System-1 response length budget to discourage verbose drift.",
    )
    strip_thinking_tags: bool = Field(
        default=True,
        description="Strip System-2 <think>/planning blocks when distilling into System-1.",
    )
    assistant_only_loss: bool = True
    use_lora: bool = True
    lora_r: int = Field(default=16, gt=0)
    lora_alpha: int = Field(default=32, gt=0)
    lora_target_modules: list[str] = Field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj"]
    )
    micro_batch_size: int = Field(default=4, gt=0)
    learning_rate: float = Field(default=2e-4, gt=0)
    epochs: int = Field(default=3, gt=0)
    seed: int = 42

    @model_validator(mode="after")
    def _validate_sft(self) -> SFTConfig:
        if self.max_target_tokens > self.max_seq_len:
            raise ValueError("max_target_tokens cannot exceed max_seq_len")
        if self.use_lora and not self.lora_target_modules:
            raise ValueError("lora_target_modules cannot be empty when use_lora=True")
        return self


class PostTrainConfig(BaseModel):
    """Stage 4: Reference-free / System-1 post-training (SimPO, ORPO, DPO, Distillation)."""

    model_config = ConfigDict(extra="forbid")

    base_checkpoint: str = Field(default="runs/sft/latest", min_length=1)
    dataset_path: str = Field(default="data/preferences.jsonl", min_length=1)
    output_dir: str = Field(default="runs/posttrain", min_length=1)
    method: Literal["simpo", "orpo", "dpo", "sys1_distill"] = Field(
        default="simpo",
        description="SimPO and ORPO need no reference model, ideal for single-GPU SLMs.",
    )
    beta: float = Field(default=2.0, gt=0)
    gamma: float = Field(
        default=0.5,
        ge=0.0,
        description="SimPO target reward margin separating chosen vs rejected responses.",
    )
    length_penalty: float = Field(
        default=0.05,
        ge=0.0,
        description="Extra System-1 conciseness penalty on overly verbose completions.",
    )
    distill_temperature: float = Field(default=2.0, gt=0)
    distill_alpha: float = Field(default=0.7, ge=0.0, le=1.0)
    micro_batch_size: int = Field(default=4, gt=0)
    learning_rate: float = Field(default=5e-5, gt=0)
    total_steps: int = Field(default=1000, gt=0)
    seed: int = 42


class PipelineConfig(BaseModel):
    """Full end-to-end System-1 SLM recipe."""

    model_config = ConfigDict(extra="forbid")

    architecture: SLMArchitectureConfig = Field(default_factory=SLMArchitectureConfig)
    pretrain: PretrainConfig = Field(default_factory=PretrainConfig)
    cpt: CPTConfig = Field(default_factory=CPTConfig)
    sft: SFTConfig = Field(default_factory=SFTConfig)
    posttrain: PostTrainConfig = Field(default_factory=PostTrainConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> PipelineConfig:
        loaded = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if loaded is None:
            loaded = {}
        if not isinstance(loaded, dict):
            raise ValueError(f"YAML recipe root must be a mapping, got {type(loaded).__name__}")
        return cls.model_validate(loaded)

    def to_yaml(self, path: str | Path) -> None:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(
            yaml.safe_dump(self.model_dump(), sort_keys=False),
            encoding="utf-8",
        )
