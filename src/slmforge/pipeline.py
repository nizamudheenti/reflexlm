# SPDX-License-Identifier: Apache-2.0
"""Stage orchestration for Pretrain, CPT, SFT, and Post-Training pipelines."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from slmforge.config import (
    CPTConfig,
    PostTrainConfig,
    PretrainConfig,
    SFTConfig,
    SLMArchitectureConfig,
)
from slmforge.data import (
    build_sft_loss_mask,
    mix_cpt_replay_stream,
    pack_token_sequences,
    strip_system2_thinking,
)
from slmforge.losses import dpo_loss, orpo_loss, simpo_loss
from slmforge.schedules import cosine_lr, wsd_lr


@dataclass(frozen=True, slots=True)
class StageSummary:
    """Structured telemetry returned by a training/preparation stage."""

    stage: str
    examples_in: int
    examples_out: int
    tokens_total: int
    peak_lr: float
    final_lr: float
    notes: str


def _simple_tokenize(text: str, vocab_size: int = 32_000) -> list[int]:
    """Deterministic lightweight hash tokenizer for dependency-free dry runs."""
    return [1 + (abs(hash(tok)) % (vocab_size - 2)) for tok in text.split()]


def plan_pretrain_stage(
    arch: SLMArchitectureConfig,
    cfg: PretrainConfig,
    texts: Sequence[str],
) -> StageSummary:
    """Prepare packed token blocks and LR schedule summary for SLM pretraining."""
    seqs = [_simple_tokenize(t, arch.vocab_size) for t in texts]
    eos_id = arch.vocab_size - 1
    blocks = (
        pack_token_sequences(seqs, cfg.seq_len, eos_id)
        if cfg.pack_sequences
        else [s[: cfg.seq_len] for s in seqs if s]
    )
    lr_fn = (
        (
            lambda s: wsd_lr(
                s,
                total_steps=cfg.total_steps,
                warmup_steps=cfg.warmup_steps,
                decay_steps=cfg.decay_steps,
                peak_lr=cfg.peak_lr,
                min_lr=cfg.min_lr,
            )
        )
        if cfg.schedule == "wsd"
        else (
            lambda s: cosine_lr(
                s,
                total_steps=cfg.total_steps,
                warmup_steps=cfg.warmup_steps,
                peak_lr=cfg.peak_lr,
                min_lr=cfg.min_lr,
            )
        )
    )
    return StageSummary(
        stage="pretrain",
        examples_in=len(texts),
        examples_out=len(blocks),
        tokens_total=sum(len(b) for b in blocks),
        peak_lr=cfg.peak_lr,
        final_lr=lr_fn(cfg.total_steps),
        notes=f"schedule={cfg.schedule}, packed={cfg.pack_sequences}, seq_len={cfg.seq_len}",
    )


def plan_cpt_stage(
    arch: SLMArchitectureConfig,
    cfg: CPTConfig,
    domain_texts: Sequence[str],
    replay_texts: Sequence[str] = (),
) -> StageSummary:
    """Mix domain corpus with general replay buffer and pack blocks for CPT."""
    mixed = mix_cpt_replay_stream(
        domain_texts,
        replay_texts,
        replay_ratio=cfg.replay_ratio,
        seed=cfg.seed,
    )
    seqs = [_simple_tokenize(t, arch.vocab_size) for t in mixed]
    blocks = pack_token_sequences(seqs, cfg.seq_len, eos_token_id=arch.vocab_size - 1)
    final_lr = wsd_lr(
        cfg.total_steps,
        total_steps=cfg.total_steps,
        warmup_steps=cfg.warmup_steps,
        decay_steps=cfg.decay_steps,
        peak_lr=cfg.peak_lr,
        min_lr=cfg.min_lr,
    )
    return StageSummary(
        stage="cpt",
        examples_in=len(domain_texts),
        examples_out=len(blocks),
        tokens_total=sum(len(b) for b in blocks),
        peak_lr=cfg.peak_lr,
        final_lr=final_lr,
        notes=f"replay_ratio={cfg.replay_ratio}, mixed_docs={len(mixed)}",
    )


def plan_sft_stage(
    arch: SLMArchitectureConfig,
    cfg: SFTConfig,
    pairs: Sequence[tuple[str, str]],
) -> StageSummary:
    """Prepare System-1 SFT examples (strip thinking tags + assistant-only loss mask)."""
    masked_examples = []
    truncated = 0
    for prompt, response in pairs:
        target_text = strip_system2_thinking(response) if cfg.strip_thinking_tags else response
        ex = build_sft_loss_mask(
            _simple_tokenize(prompt, arch.vocab_size),
            _simple_tokenize(target_text, arch.vocab_size),
            max_seq_len=cfg.max_seq_len,
            max_target_tokens=cfg.max_target_tokens,
            eos_token_id=arch.vocab_size - 1,
            assistant_only=cfg.assistant_only_loss,
        )
        if ex.truncated_target:
            truncated += 1
        masked_examples.append(ex)

    return StageSummary(
        stage="sft",
        examples_in=len(pairs),
        examples_out=len(masked_examples),
        tokens_total=sum(len(e.input_ids) for e in masked_examples),
        peak_lr=cfg.learning_rate,
        final_lr=cfg.learning_rate,
        notes=(
            f"lora={cfg.use_lora}(r={cfg.lora_r}), "
            f"strip_thinking={cfg.strip_thinking_tags}, truncated_targets={truncated}"
        ),
    )


def evaluate_posttrain_step(
    cfg: PostTrainConfig,
    *,
    chosen_avg_logp: float,
    rejected_avg_logp: float,
    chosen_len: int = 32,
    rejected_len: int = 128,
    ref_chosen_logp: float = 0.0,
    ref_rejected_logp: float = 0.0,
    sft_nll: float = 1.0,
) -> float:
    """Compute one preference-optimization step loss according to `cfg.method`."""
    if cfg.method == "simpo":
        return simpo_loss(
            chosen_avg_logp,
            rejected_avg_logp,
            beta=cfg.beta,
            gamma=cfg.gamma,
            length_penalty=cfg.length_penalty,
            chosen_len=chosen_len,
            rejected_len=rejected_len,
        )
    if cfg.method == "orpo":
        return orpo_loss(
            sft_nll,
            chosen_avg_logp,
            rejected_avg_logp,
            beta=cfg.beta,
        )
    if cfg.method == "dpo":
        return dpo_loss(
            chosen_avg_logp,
            rejected_avg_logp,
            ref_chosen_logp,
            ref_rejected_logp,
            beta=cfg.beta,
        )
    raise ValueError(
        "Use `system1_distill_loss` directly with student/teacher logits for sys1_distill."
    )
