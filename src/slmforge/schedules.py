# SPDX-License-Identifier: Apache-2.0
"""Learning-rate schedules optimized for SLM pretraining and continual pretraining."""

from __future__ import annotations

import math


def cosine_lr(
    step: int,
    *,
    total_steps: int,
    warmup_steps: int,
    peak_lr: float,
    min_lr: float = 0.0,
) -> float:
    """Linear warmup followed by cosine decay to `min_lr`."""
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if step < 0:
        raise ValueError("step must be non-negative")

    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps

    if step >= total_steps:
        return min_lr

    decay_span = max(1, total_steps - warmup_steps)
    progress = (step - warmup_steps) / decay_span
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (peak_lr - min_lr) * cosine


def wsd_lr(
    step: int,
    *,
    total_steps: int,
    warmup_steps: int,
    decay_steps: int,
    peak_lr: float,
    min_lr: float = 0.0,
) -> float:
    """Warmup-Stable-Decay (WSD) schedule — ideal for SLM pretraining & CPT branching.

    Keeping a flat stable plateau allows resuming continual pretraining (CPT) from any
    pre-decay checkpoint without re-warming the schedule from scratch.
    """
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if step < 0:
        raise ValueError("step must be non-negative")
    if warmup_steps + decay_steps > total_steps:
        raise ValueError("warmup_steps + decay_steps cannot exceed total_steps")

    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps

    decay_start = total_steps - decay_steps
    if step < decay_start:
        return peak_lr

    if step >= total_steps or decay_steps == 0:
        return min_lr

    progress = (step - decay_start) / decay_steps
    # 1 - sqrt decay (commonly used in MiniCPM / WSD SLM recipes)
    return min_lr + (peak_lr - min_lr) * (1.0 - math.sqrt(progress))
