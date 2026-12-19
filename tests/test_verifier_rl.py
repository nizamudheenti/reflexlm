# SPDX-License-Identifier: Apache-2.0
"""Unit tests for verifiable-reward GRPO and System-1 format verifiers."""

from __future__ import annotations

import math

import pytest

from slmforge import (
    apply_system1_length_penalty,
    compute_grpo_advantages,
    grpo_clipped_loss,
    verify_json_schema_output,
    verify_tool_call_format,
)


def test_grpo_advantages_constant_rewards_exact_zero() -> None:
    # Values like 1.2 or 0.3 can produce 1-ULP float residuals under naive sum/N.
    for val in (0.0, 0.2, 0.3, 1.2, 1.2000000476837158):
        adv = compute_grpo_advantages([val] * 8)
        assert adv == [0.0] * 8
        assert compute_grpo_advantages([val] * 8, normalize_std=False) == [0.0] * 8


def test_grpo_advantages_normalized_and_unnormalized() -> None:
    adv = compute_grpo_advantages([0.0, 1.0, 0.0, 1.0])
    assert math.isclose(sum(adv), 0.0, abs_tol=1e-9)
    assert adv[1] > 0.0 and adv[0] < 0.0

    unnorm = compute_grpo_advantages([0.0, 1.0, 0.0, 1.0], normalize_std=False)
    assert unnorm == [-0.5, 0.5, -0.5, 0.5]


def test_grpo_advantages_rejects_empty_or_nonfinite() -> None:
    with pytest.raises(ValueError):
        compute_grpo_advantages([])
    with pytest.raises(ValueError):
        compute_grpo_advantages([1.0, float("nan")])
    with pytest.raises(ValueError):
        compute_grpo_advantages([1.0, float("inf")])


def test_grpo_clipped_loss_and_kl_penalty() -> None:
    metrics = grpo_clipped_loss(
        logprobs_new=[-1.0, -0.5],
        logprobs_old=[-1.0, -1.2],
        advantages=[1.0, 1.0],
        clip_eps=0.2,
        kl_beta=0.1,
        ref_logprobs=[-1.0, -1.0],
    )
    assert metrics.clip_fraction == 0.5
    assert metrics.approx_kl > 0.0
    assert math.isfinite(metrics.loss)


def test_json_schema_and_tool_call_verifiers() -> None:
    ok = verify_json_schema_output(
        '{"intent": "refund", "confidence": 0.9}',
        required_keys=("intent",),
        allowed_keys=("intent", "confidence"),
    )
    assert ok.passed and ok.reward == 1.0

    bad_nan = verify_json_schema_output('{"intent": NaN}', required_keys=("intent",))
    assert not bad_nan.passed and bad_nan.reward == 0.0

    missing = verify_json_schema_output("{}", required_keys=("intent",))
    assert not missing.passed and missing.reward == 0.25

    tool_ok = verify_tool_call_format(
        '{"name": "get_weather", "arguments": {"city": "Paris"}}',
        allowed_tools={"get_weather"},
    )
    assert tool_ok.passed and tool_ok.reward == 1.0

    tool_unknown = verify_tool_call_format(
        '{"name": "rm_rf", "arguments": {}}',
        allowed_tools={"get_weather"},
    )
    assert not tool_unknown.passed


def test_system1_length_penalty() -> None:
    assert apply_system1_length_penalty(1.0, 32, target_tokens=48) == 1.0
    assert math.isclose(
        apply_system1_length_penalty(1.0, 68, target_tokens=48, penalty_per_token=0.01), 0.8
    )
    assert apply_system1_length_penalty(1.0, 500, target_tokens=48, penalty_per_token=0.01) == 0.0
