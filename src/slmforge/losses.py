# SPDX-License-Identifier: Apache-2.0
"""Post-training loss functions tailored for SLMs and System-1 models.

Includes reference-free preference optimization (SimPO, ORPO) ideal for single-GPU
SLMs, standard DPO, and System-1 knowledge distillation.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def _log_sigmoid(x: float) -> float:
    """Numerically stable log(sigmoid(x)) = -log(1 + exp(-x))."""
    if x >= 0.0:
        return -math.log1p(math.exp(-x))
    return x - math.log1p(math.exp(x))


def _validate_logp(value: float, name: str) -> None:
    if not math.isfinite(value) or value > 0.0:
        raise ValueError(f"{name} must be a finite log-probability <= 0.0, got {value}")


def _log_odds(avg_logp: float, name: str = "avg_logp") -> float:
    """Numerically stable log(p / (1 - p)) from log(p), where avg_logp <= 0."""
    _validate_logp(avg_logp, name)
    clamped = min(avg_logp, -1e-12)
    log_1_minus_p = math.log(-math.expm1(clamped))
    return clamped - log_1_minus_p


def simpo_loss(
    chosen_avg_logp: float,
    rejected_avg_logp: float,
    *,
    beta: float = 2.0,
    gamma: float = 0.5,
    length_penalty: float = 0.0,
    chosen_len: int = 1,
    rejected_len: int = 1,
) -> float:
    """SimPO (Simple Preference Optimization) loss with optional System-1 length shaping.

    Reference-model-free and length-normalized, making it ideal for single-GPU SLMs.
    When `length_penalty > 0`, adds a mild conciseness margin favoring shorter chosen
    System-1 responses over verbose rejected ones.
    """
    _validate_logp(chosen_avg_logp, "chosen_avg_logp")
    _validate_logp(rejected_avg_logp, "rejected_avg_logp")
    if beta <= 0.0 or not math.isfinite(beta):
        raise ValueError("beta must be finite and positive")
    if gamma < 0.0 or not math.isfinite(gamma):
        raise ValueError("gamma must be finite and non-negative")
    if length_penalty < 0.0 or not math.isfinite(length_penalty):
        raise ValueError("length_penalty must be finite and non-negative")
    if chosen_len <= 0 or rejected_len <= 0:
        raise ValueError("chosen_len and rejected_len must be positive")

    margin = beta * (chosen_avg_logp - rejected_avg_logp) - gamma
    if length_penalty > 0.0:
        margin += length_penalty * math.log(rejected_len / chosen_len)
    return -_log_sigmoid(margin)


def dpo_loss(
    policy_chosen_logp: float,
    policy_rejected_logp: float,
    ref_chosen_logp: float,
    ref_rejected_logp: float,
    *,
    beta: float = 0.1,
) -> float:
    """Direct Preference Optimization (DPO) loss."""
    _validate_logp(policy_chosen_logp, "policy_chosen_logp")
    _validate_logp(policy_rejected_logp, "policy_rejected_logp")
    _validate_logp(ref_chosen_logp, "ref_chosen_logp")
    _validate_logp(ref_rejected_logp, "ref_rejected_logp")
    if beta <= 0.0 or not math.isfinite(beta):
        raise ValueError("beta must be finite and positive")
    pi_logratios = policy_chosen_logp - policy_rejected_logp
    ref_logratios = ref_chosen_logp - ref_rejected_logp
    return -_log_sigmoid(beta * (pi_logratios - ref_logratios))


def orpo_loss(
    sft_nll: float,
    chosen_avg_logp: float,
    rejected_avg_logp: float,
    *,
    beta: float = 0.1,
) -> float:
    """ORPO (Odds Ratio Preference Optimization) loss.

    Unifies SFT and preference alignment in a single reference-free pass.
    """
    if not math.isfinite(sft_nll) or sft_nll < 0.0:
        raise ValueError("sft_nll must be finite and non-negative")
    if beta < 0.0 or not math.isfinite(beta):
        raise ValueError("beta must be finite and non-negative")
    log_odds_ratio = _log_odds(chosen_avg_logp, "chosen_avg_logp") - _log_odds(
        rejected_avg_logp, "rejected_avg_logp"
    )
    odds_loss = -_log_sigmoid(log_odds_ratio)
    return sft_nll + beta * odds_loss


def _log_softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    scaled = [z / temperature for z in logits]
    m = max(scaled)
    exps = [math.exp(z - m) for z in scaled]
    log_sum = m + math.log(sum(exps))
    return [z - log_sum for z in scaled]


def system1_distill_loss(
    student_logits: Sequence[float],
    teacher_logits: Sequence[float],
    target_index: int,
    *,
    temperature: float = 2.0,
    alpha: float = 0.7,
) -> float:
    """System-1 Knowledge Distillation loss (KL from teacher + CE on concise target).

    Distills a larger System-2 teacher's final-answer token distribution into a fast
    System-1 SLM: `alpha * T^2 * KL(p_teacher || p_student) + (1 - alpha) * CE(student, y)`.
    """
    if len(student_logits) != len(teacher_logits) or not student_logits:
        raise ValueError("student_logits and teacher_logits must have the same non-empty length")
    if not all(math.isfinite(x) for x in student_logits) or not all(
        math.isfinite(x) for x in teacher_logits
    ):
        raise ValueError("student_logits and teacher_logits must contain finite values")
    if not 0 <= target_index < len(student_logits):
        raise ValueError("target_index out of range")
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError("temperature must be finite and positive")
    if not 0.0 <= alpha <= 1.0 or not math.isfinite(alpha):
        raise ValueError("alpha must be in [0.0, 1.0]")

    student_log_probs_t = _log_softmax(student_logits, temperature=temperature)
    teacher_log_probs_t = _log_softmax(teacher_logits, temperature=temperature)
    kl = sum(
        math.exp(t_lp) * (t_lp - s_lp)
        for s_lp, t_lp in zip(student_log_probs_t, teacher_log_probs_t, strict=True)
    )
    student_log_probs = _log_softmax(student_logits, temperature=1.0)
    ce = -student_log_probs[target_index]
    return max(0.0, alpha * (temperature**2) * kl + (1.0 - alpha) * ce)
