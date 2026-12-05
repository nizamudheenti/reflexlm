# SPDX-License-Identifier: Apache-2.0
"""Stage orchestration for Pretrain, CPT, SFT, and Post-Training pipelines."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from reflexlm.config import (
    CPTConfig,
    PipelineConfig,
    PostTrainConfig,
    PretrainConfig,
    SFTConfig,
    SLMArchitectureConfig,
)
from reflexlm.data import (
    DeterministicTokenizer,
    PreferenceExample,
    build_sft_loss_mask,
    load_preference_jsonl,
    load_sft_jsonl,
    load_text_jsonl,
    mix_cpt_replay_stream,
    pack_token_sequences,
    strip_system2_thinking,
)
from reflexlm.losses import dpo_loss, orpo_loss, simpo_loss
from reflexlm.schedules import cosine_lr, wsd_lr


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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def plan_pretrain_stage(
    arch: SLMArchitectureConfig,
    cfg: PretrainConfig,
    texts: Sequence[str],
    *,
    tokenizer: DeterministicTokenizer | None = None,
) -> StageSummary:
    """Prepare packed token blocks and LR schedule summary for SLM pretraining."""
    tok = tokenizer or DeterministicTokenizer(arch.vocab_size)
    seqs = [tok.encode(t) for t in texts]
    blocks = (
        pack_token_sequences(seqs, cfg.seq_len, tok.eos_token_id)
        if cfg.pack_sequences
        else [s[: cfg.seq_len] for s in seqs if s]
    )
    final_lr = (
        wsd_lr(
            cfg.total_steps,
            total_steps=cfg.total_steps,
            warmup_steps=cfg.warmup_steps,
            decay_steps=cfg.decay_steps,
            peak_lr=cfg.peak_lr,
            min_lr=cfg.min_lr,
        )
        if cfg.schedule == "wsd"
        else cosine_lr(
            cfg.total_steps,
            total_steps=cfg.total_steps,
            warmup_steps=cfg.warmup_steps,
            peak_lr=cfg.peak_lr,
            min_lr=cfg.min_lr,
        )
    )
    return StageSummary(
        stage="pretrain",
        examples_in=len(texts),
        examples_out=len(blocks),
        tokens_total=sum(len(b) for b in blocks),
        peak_lr=cfg.peak_lr,
        final_lr=final_lr,
        notes=f"schedule={cfg.schedule}, packed={cfg.pack_sequences}, seq_len={cfg.seq_len}",
    )


def plan_cpt_stage(
    arch: SLMArchitectureConfig,
    cfg: CPTConfig,
    domain_texts: Sequence[str],
    replay_texts: Sequence[str] = (),
    *,
    tokenizer: DeterministicTokenizer | None = None,
) -> StageSummary:
    """Mix domain corpus with general replay buffer and pack blocks for CPT."""
    tok = tokenizer or DeterministicTokenizer(arch.vocab_size)
    mixed = mix_cpt_replay_stream(
        domain_texts,
        replay_texts,
        replay_ratio=cfg.replay_ratio,
        seed=cfg.seed,
    )
    seqs = [tok.encode(t) for t in mixed]
    blocks = pack_token_sequences(seqs, cfg.seq_len, eos_token_id=tok.eos_token_id)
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
    *,
    tokenizer: DeterministicTokenizer | None = None,
) -> StageSummary:
    """Prepare System-1 SFT examples (strip thinking tags + assistant-only loss mask)."""
    tok = tokenizer or DeterministicTokenizer(arch.vocab_size)
    masked_examples = []
    truncated = 0
    skipped_empty = 0

    for prompt, response in pairs:
        target_text = (
            strip_system2_thinking(response) if cfg.strip_thinking_tags else response.strip()
        )
        if not target_text:
            skipped_empty += 1
            continue
        ex = build_sft_loss_mask(
            tok.encode(prompt),
            tok.encode(target_text),
            max_seq_len=cfg.max_seq_len,
            max_target_tokens=cfg.max_target_tokens,
            eos_token_id=tok.eos_token_id,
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
            f"lora={cfg.use_lora}(r={cfg.lora_r}), strip_thinking={cfg.strip_thinking_tags}, "
            f"truncated_targets={truncated}, skipped_empty={skipped_empty}"
        ),
    )


def plan_posttrain_stage(
    arch: SLMArchitectureConfig,
    cfg: PostTrainConfig,
    preferences: Sequence[PreferenceExample],
    *,
    tokenizer: DeterministicTokenizer | None = None,
) -> StageSummary:
    """Validate and summarize preference pairs for System-1 post-training."""
    tok = tokenizer or DeterministicTokenizer(arch.vocab_size)
    total_tokens = 0
    concise_wins = 0
    for item in preferences:
        chosen_clean = strip_system2_thinking(item.chosen)
        p_ids = tok.encode(item.prompt)
        c_ids = tok.encode(chosen_clean or item.chosen)
        r_ids = tok.encode(item.rejected)
        if len(c_ids) <= len(r_ids):
            concise_wins += 1
        total_tokens += len(p_ids) + len(c_ids) + len(r_ids)

    return StageSummary(
        stage="posttrain",
        examples_in=len(preferences),
        examples_out=len(preferences),
        tokens_total=total_tokens,
        peak_lr=cfg.learning_rate,
        final_lr=cfg.learning_rate,
        notes=f"method={cfg.method}, concise_chosen={concise_wins}/{len(preferences)}",
    )


def evaluate_posttrain_step(
    cfg: PostTrainConfig,
    *,
    chosen_avg_logp: float,
    rejected_avg_logp: float,
    chosen_len: int = 32,
    rejected_len: int = 128,
    ref_chosen_logp: float = -0.5,
    ref_rejected_logp: float = -0.5,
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


def run_stage_from_files(
    cfg: PipelineConfig,
    stage: str,
    *,
    base_dir: str | Path = ".",
) -> StageSummary:
    """Load JSONL dataset(s) referenced in `cfg` and execute the stage preparation/audit."""
    root = Path(base_dir)
    tok = DeterministicTokenizer(cfg.architecture.vocab_size)

    if stage == "pretrain":
        texts = load_text_jsonl(root / cfg.pretrain.dataset_path)
        return plan_pretrain_stage(cfg.architecture, cfg.pretrain, texts, tokenizer=tok)

    if stage == "cpt":
        domain = load_text_jsonl(root / cfg.cpt.domain_dataset_path)
        replay: list[str] = []
        if cfg.cpt.replay_dataset_path:
            replay_path = root / cfg.cpt.replay_dataset_path
            if replay_path.is_file():
                replay = load_text_jsonl(replay_path)
        return plan_cpt_stage(cfg.architecture, cfg.cpt, domain, replay, tokenizer=tok)

    if stage == "sft":
        pairs = load_sft_jsonl(root / cfg.sft.dataset_path)
        return plan_sft_stage(cfg.architecture, cfg.sft, pairs, tokenizer=tok)

    if stage == "posttrain":
        prefs = load_preference_jsonl(root / cfg.posttrain.dataset_path)
        return plan_posttrain_stage(cfg.architecture, cfg.posttrain, prefs, tokenizer=tok)

    raise ValueError(f"Unknown stage {stage!r}. Expected: pretrain, cpt, sft, posttrain")
