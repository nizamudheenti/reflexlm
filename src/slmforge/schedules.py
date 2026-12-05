# SPDX-License-Identifier: Apache-2.0
"""Learning-rate schedules optimized for SLM pretraining and continual pretraining."""

from __future__ import annotations

import math


def _validate_common(
    *,
    step: int,
    total_steps: int,
    warmup_steps: int,
    peak_lr: float,
    min_lr: float,
) -> None:
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if step < 0:
        raise ValueError("step must be non-negative")
    if warmup_steps < 0:
        raise ValueError("warmup_steps must be non-negative")
    if warmup_steps > total_steps:
        raise ValueError("warmup_steps cannot exceed total_steps")
    if peak_lr <= 0.0:
        raise ValueError("peak_lr must be positive")
    if min_lr < 0.0:
        raise ValueError("min_lr must be non-negative")
    if min_lr > peak_lr:
        raise ValueError("min_lr cannot exceed peak_lr")


def cosine_lr(
    step: int,
    *,
    total_steps: int,
    warmup_steps: int,
    peak_lr: float,
    min_lr: float = 0.0,
) -> float:
    """Linear warmup followed by cosine decay to `min_lr`."""
    _validate_common(
        step=step,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        peak_lr=peak_lr,
        min_lr=min_lr,
    )

    if step >= total_steps:
        return min_lr

    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps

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
    if decay_steps < 0:
        raise ValueError("decay_steps must be non-negative")
    _validate_common(
        step=step,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        peak_lr=peak_lr,
        min_lr=min_lr,
    )
    if warmup_steps + decay_steps > total_steps:
        raise ValueError("warmup_steps + decay_steps cannot exceed total_steps")

    if step >= total_steps:
        return min_lr

    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps

    decay_start = total_steps - decay_steps
    if step < decay_start:
        return peak_lr

    if decay_steps == 0:
        return min_lr

    progress = (step - decay_start) / decay_steps
    return min_lr + (peak_lr - min_lr) * (1.0 - math.sqrt(progress))
