# SPDX-License-Identifier: Apache-2.0
"""slmforge: Pretraining, CPT, SFT, and Post-Training for System-1 SLMs."""

from slmforge.config import (
    CPTConfig,
    PipelineConfig,
    PostTrainConfig,
    PretrainConfig,
    SFTConfig,
    SLMArchitectureConfig,
)
from slmforge.data import (
    IGNORE_INDEX,
    DeterministicTokenizer,
    MaskedSFTExample,
    PreferenceExample,
    build_sft_loss_mask,
    load_preference_jsonl,
    load_sft_jsonl,
    load_text_jsonl,
    mix_cpt_replay_stream,
    pack_token_sequences,
    strip_system2_thinking,
)
from slmforge.inference import HARDWARE_PROFILES, System1BudgetReport, audit_system1_budget
from slmforge.losses import (
    dpo_loss,
    orpo_loss,
    simpo_loss,
    system1_distill_loss,
)
from slmforge.pipeline import (
    StageSummary,
    evaluate_posttrain_step,
    plan_cpt_stage,
    plan_posttrain_stage,
    plan_pretrain_stage,
    plan_sft_stage,
    run_stage_from_files,
)
from slmforge.schedules import cosine_lr, wsd_lr

__version__ = "0.2.0"

__all__ = [
    "CPTConfig",
    "DeterministicTokenizer",
    "HARDWARE_PROFILES",
    "IGNORE_INDEX",
    "MaskedSFTExample",
    "PipelineConfig",
    "PostTrainConfig",
    "PreferenceExample",
    "PretrainConfig",
    "SFTConfig",
    "SLMArchitectureConfig",
    "StageSummary",
    "System1BudgetReport",
    "__version__",
    "audit_system1_budget",
    "build_sft_loss_mask",
    "cosine_lr",
    "dpo_loss",
    "evaluate_posttrain_step",
    "load_preference_jsonl",
    "load_sft_jsonl",
    "load_text_jsonl",
    "mix_cpt_replay_stream",
    "orpo_loss",
    "pack_token_sequences",
    "plan_cpt_stage",
    "plan_posttrain_stage",
    "plan_pretrain_stage",
    "plan_sft_stage",
    "run_stage_from_files",
    "simpo_loss",
    "strip_system2_thinking",
    "system1_distill_loss",
    "wsd_lr",
]
