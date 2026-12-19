# SPDX-License-Identifier: Apache-2.0
"""Verifiable-reward GRPO advantages, clipped surrogate loss, and System-1 format verifiers."""

from __future__ import annotations

import json
import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class VerifierResult:
    """Outcome of a deterministic rule/schema verifier for RLVR."""

    passed: bool
    reward: float
    reason: str


@dataclass(frozen=True)
class GRPOStepMetrics:
    """Summary metrics for a single GRPO policy-gradient step."""

    loss: float
    mean_advantage: float
    clip_fraction: float
    approx_kl: float


def compute_grpo_advantages(
    rewards: Sequence[float],
    *,
    normalize_std: bool = True,
    eps: float = 1e-4,
) -> list[float]:
    """Compute group-relative GRPO advantages with exact zero-variance handling.

    When every reward in the group is identical, naive floating-point mean
    subtraction can leave a 1-ULP residual that ``/ (std + eps)`` amplifies
    into a non-zero policy gradient. Detecting exact group ties up front
    guarantees strictly zero advantages.
    """
    if not rewards:
        raise ValueError("rewards must not be empty.")
    if eps <= 0 or not math.isfinite(eps):
        raise ValueError("eps must be finite and positive.")

    vals = [float(r) for r in rewards]
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("All rewards must be finite numbers.")

    if min(vals) == max(vals):
        return [0.0] * len(vals)

    mean = math.fsum(vals) / len(vals)
    centered = [v - mean for v in vals]
    if not normalize_std:
        return centered

    variance = math.fsum(c * c for c in centered) / len(vals)
    std = math.sqrt(variance)
    denom = std + eps
    return [c / denom for c in centered]


def grpo_clipped_loss(
    logprobs_new: Sequence[float],
    logprobs_old: Sequence[float],
    advantages: Sequence[float],
    *,
    clip_eps: float = 0.2,
    kl_beta: float = 0.0,
    ref_logprobs: Sequence[float] | None = None,
) -> GRPOStepMetrics:
    """Compute scalar PPO/GRPO clipped surrogate loss and diagnostic metrics."""
    n = len(logprobs_new)
    if n == 0 or len(logprobs_old) != n or len(advantages) != n:
        raise ValueError(
            "logprobs_new, logprobs_old, and advantages must have equal non-zero length."
        )
    if ref_logprobs is not None and len(ref_logprobs) != n:
        raise ValueError("ref_logprobs must match logprobs_new length.")
    if clip_eps <= 0 or not math.isfinite(clip_eps):
        raise ValueError("clip_eps must be finite and positive.")

    losses: list[float] = []
    kls: list[float] = []
    clipped = 0

    for i in range(n):
        lp_new = float(logprobs_new[i])
        lp_old = float(logprobs_old[i])
        adv = float(advantages[i])
        if not (math.isfinite(lp_new) and math.isfinite(lp_old) and math.isfinite(adv)):
            raise ValueError("logprobs and advantages must be finite.")

        ratio = math.exp(max(-20.0, min(20.0, lp_new - lp_old)))
        clipped_ratio = max(1.0 - clip_eps, min(1.0 + clip_eps, ratio))
        if ratio != clipped_ratio:
            clipped += 1

        surr1 = ratio * adv
        surr2 = clipped_ratio * adv
        obj = -min(surr1, surr2)

        kl_term = 0.0
        if kl_beta > 0.0 and ref_logprobs is not None:
            diff = float(ref_logprobs[i]) - lp_new
            # Schulman k3 unbiased non-negative KL estimator: exp(diff) - diff - 1
            kl_term = math.exp(max(-20.0, min(20.0, diff))) - diff - 1.0
            obj += kl_beta * kl_term
        kls.append(kl_term)
        losses.append(obj)

    return GRPOStepMetrics(
        loss=math.fsum(losses) / n,
        mean_advantage=math.fsum(float(a) for a in advantages) / n,
        clip_fraction=clipped / n,
        approx_kl=math.fsum(kls) / n,
    )


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant: {token}")


def verify_json_schema_output(
    text: str,
    *,
    required_keys: Collection[str],
    allowed_keys: Collection[str] | None = None,
) -> VerifierResult:
    """Verify that model output is a strict finite JSON object matching key constraints."""
    try:
        parsed = json.loads(text.strip(), parse_constant=_reject_nonfinite)
    except (json.JSONDecodeError, ValueError) as exc:
        return VerifierResult(passed=False, reward=0.0, reason=f"Invalid JSON: {exc}")

    if not isinstance(parsed, dict):
        return VerifierResult(passed=False, reward=0.0, reason="Output must be a JSON object.")

    missing = [k for k in required_keys if k not in parsed]
    if missing:
        return VerifierResult(
            passed=False,
            reward=0.25,
            reason=f"Missing required keys: {', '.join(sorted(missing))}",
        )

    if allowed_keys is not None:
        allowed_set = set(allowed_keys) | set(required_keys)
        extra = [k for k in parsed if k not in allowed_set]
        if extra:
            return VerifierResult(
                passed=False,
                reward=0.5,
                reason=f"Unexpected keys: {', '.join(sorted(extra))}",
            )

    return VerifierResult(passed=True, reward=1.0, reason="Valid JSON schema output.")


def verify_tool_call_format(
    text: str,
    *,
    allowed_tools: Collection[str],
) -> VerifierResult:
    """Verify structured JSON tool-call output ``{"name": str, "arguments": dict}``."""
    base = verify_json_schema_output(
        text, required_keys=("name", "arguments"), allowed_keys=("name", "arguments")
    )
    if not base.passed:
        return base

    parsed: dict[str, Any] = json.loads(text.strip(), parse_constant=_reject_nonfinite)
    name = parsed.get("name")
    arguments = parsed.get("arguments")
    if not isinstance(name, str) or name not in allowed_tools:
        return VerifierResult(
            passed=False, reward=0.25, reason=f"Unknown or invalid tool: {name!r}"
        )
    if not isinstance(arguments, dict):
        return VerifierResult(
            passed=False, reward=0.5, reason="Tool 'arguments' must be an object."
        )
    return VerifierResult(passed=True, reward=1.0, reason=f"Valid tool call for '{name}'.")


def apply_system1_length_penalty(
    base_reward: float,
    token_count: int,
    *,
    target_tokens: int,
    penalty_per_token: float = 0.005,
    min_reward: float = 0.0,
) -> float:
    """Penalize over-long completions to keep System-1 SLM responses within latency SLAs."""
    if token_count < 0 or target_tokens < 0:
        raise ValueError("token_count and target_tokens must be non-negative.")
    if penalty_per_token < 0 or not math.isfinite(penalty_per_token):
        raise ValueError("penalty_per_token must be finite and non-negative.")
    overflow = max(0, token_count - target_tokens)
    shaped = base_reward - (overflow * penalty_per_token)
    return max(min_reward, shaped)
