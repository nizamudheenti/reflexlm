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
    build_sft_loss_mask,
    mix_cpt_replay_stream,
    pack_token_sequences,
    strip_system2_thinking,
)
from slmforge.inference import System1BudgetReport, audit_system1_budget
from slmforge.losses import (
    dpo_loss,
    orpo_loss,
    simpo_loss,
    system1_distill_loss,
)
from slmforge.schedules import cosine_lr, wsd_lr

__version__ = "0.1.0"

__all__ = [
    "CPTConfig",
    "PipelineConfig",
    "PostTrainConfig",
    "PretrainConfig",
    "SFTConfig",
    "SLMArchitectureConfig",
    "System1BudgetReport",
    "__version__",
    "audit_system1_budget",
    "build_sft_loss_mask",
    "cosine_lr",
    "dpo_loss",
    "mix_cpt_replay_stream",
    "orpo_loss",
    "pack_token_sequences",
    "simpo_loss",
    "strip_system2_thinking",
    "system1_distill_loss",
    "wsd_lr",
]
