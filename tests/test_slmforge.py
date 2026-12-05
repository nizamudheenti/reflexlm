# SPDX-License-Identifier: Apache-2.0
"""Unit tests for slmforge configs, data, schedules, losses, inference auditor, and CLI."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from click.testing import CliRunner

from slmforge.cli import main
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
    build_sft_loss_mask,
    mix_cpt_replay_stream,
    pack_token_sequences,
    strip_system2_thinking,
)
from slmforge.inference import audit_system1_budget
from slmforge.losses import dpo_loss, orpo_loss, simpo_loss, system1_distill_loss
from slmforge.pipeline import (
    evaluate_posttrain_step,
    plan_cpt_stage,
    plan_pretrain_stage,
    plan_sft_stage,
)
from slmforge.schedules import cosine_lr, wsd_lr


def test_architecture_parameter_estimate_and_validation() -> None:
    arch = SLMArchitectureConfig(
        name="sys1-350m",
        vocab_size=32_000,
        hidden_size=1024,
        intermediate_size=2816,
        num_layers=20,
        num_heads=16,
        num_kv_heads=4,
    )
    params = arch.estimate_parameters()
    assert 200_000_000 < params < 350_000_000

    with pytest.raises(ValueError, match="num_kv_heads"):
        SLMArchitectureConfig(num_heads=16, num_kv_heads=3)


def test_pipeline_config_yaml_round_trip(tmp_path: Path) -> None:
    cfg = PipelineConfig()
    out = tmp_path / "recipe.yaml"
    cfg.to_yaml(out)
    reloaded = PipelineConfig.from_yaml(out)
    assert reloaded == cfg


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("<think>Step 1\nStep 2</think>Paris", "Paris"),
        ("<|channel>thought\nReasoning here<channel|>42", "42"),
        ("/*PLANNING*/1. Check DB/*FINAL_ANSWER*/Done.", "Done."),
        ("Direct System-1 answer", "Direct System-1 answer"),
    ],
)
def test_strip_system2_thinking(raw: str, expected: str) -> None:
    assert strip_system2_thinking(raw) == expected


def test_pack_token_sequences_constant_blocks() -> None:
    blocks = pack_token_sequences([[1, 2], [3, 4, 5], [6]], max_seq_len=4, eos_token_id=99)
    # [1,2,99,3], [4,5,99,6], [99]
    assert blocks == [[1, 2, 99, 3], [4, 5, 99, 6], [99]]


def test_mix_cpt_replay_stream_preserves_domain_and_ratio() -> None:
    domain = [f"domain_{i}" for i in range(85)]
    replay = [f"general_{i}" for i in range(20)]
    mixed = mix_cpt_replay_stream(domain, replay, replay_ratio=0.15, seed=7)
    assert len(mixed) == 100
    assert sum(1 for x in mixed if x.startswith("domain_")) == 85
    assert sum(1 for x in mixed if x.startswith("general_")) == 15


def test_build_sft_loss_mask_assistant_only_and_target_cap() -> None:
    ex = build_sft_loss_mask(
        prompt_ids=[10, 11, 12],
        response_ids=[20, 21, 22, 23],
        max_seq_len=16,
        max_target_tokens=3,
        eos_token_id=99,
        assistant_only=True,
    )
    assert ex.truncated_target is True
    assert ex.input_ids == [10, 11, 12, 20, 21, 22]
    assert ex.labels == [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 20, 21, 22]


def test_wsd_and_cosine_schedules() -> None:
    assert wsd_lr(
        0, total_steps=100, warmup_steps=10, decay_steps=20, peak_lr=1e-3
    ) == pytest.approx(1e-4)
    assert wsd_lr(
        50, total_steps=100, warmup_steps=10, decay_steps=20, peak_lr=1e-3
    ) == pytest.approx(1e-3)
    assert wsd_lr(
        100, total_steps=100, warmup_steps=10, decay_steps=20, peak_lr=1e-3, min_lr=1e-5
    ) == pytest.approx(1e-5)

    assert cosine_lr(0, total_steps=100, warmup_steps=10, peak_lr=1e-3) == pytest.approx(1e-4)
    assert cosine_lr(
        100, total_steps=100, warmup_steps=10, peak_lr=1e-3, min_lr=1e-5
    ) == pytest.approx(1e-5)


def test_posttrain_losses_behave_monotonically() -> None:
    # SimPO: shorter chosen response gets lower loss when length_penalty > 0
    concise_loss = simpo_loss(
        -0.4, -0.9, beta=2.0, gamma=0.5, length_penalty=0.2, chosen_len=20, rejected_len=120
    )
    verbose_loss = simpo_loss(
        -0.4, -0.9, beta=2.0, gamma=0.5, length_penalty=0.2, chosen_len=120, rejected_len=20
    )
    assert concise_loss < verbose_loss

    # DPO & ORPO return finite positive losses
    assert dpo_loss(-0.3, -1.2, -0.5, -0.5, beta=0.1) > 0
    assert orpo_loss(1.2, -0.3, -1.2, beta=0.1) > 1.2

    # System-1 distillation: matching teacher logits lowers loss vs mismatched logits
    matched = system1_distill_loss([2.0, 0.5, -1.0], [2.0, 0.5, -1.0], target_index=0)
    mismatched = system1_distill_loss([-1.0, 0.5, 2.0], [2.0, 0.5, -1.0], target_index=0)
    assert matched < mismatched
    assert math.isfinite(matched)


def test_pipeline_stage_planners() -> None:
    arch = SLMArchitectureConfig()
    pre = plan_pretrain_stage(
        arch,
        PretrainConfig(seq_len=8, total_steps=50, warmup_steps=5, decay_steps=10),
        ["hello world foo bar"] * 4,
    )
    assert pre.stage == "pretrain"
    assert pre.tokens_total > 0

    cpt = plan_cpt_stage(
        arch,
        CPTConfig(seq_len=8, total_steps=50, warmup_steps=5, decay_steps=10),
        ["domain doc"] * 8,
        ["general doc"] * 4,
    )
    assert cpt.stage == "cpt"
    assert "replay_ratio=0.15" in cpt.notes

    sft = plan_sft_stage(
        arch,
        SFTConfig(max_seq_len=32, max_target_tokens=16),
        [("What is 2+2?", "<think>add</think>4")],
    )
    assert sft.stage == "sft"
    assert sft.examples_out == 1

    loss = evaluate_posttrain_step(
        PostTrainConfig(method="simpo"), chosen_avg_logp=-0.3, rejected_avg_logp=-1.0
    )
    assert loss > 0


def test_audit_system1_budget_and_cli(tmp_path: Path) -> None:
    arch = SLMArchitectureConfig(name="sys1-350m")
    report = audit_system1_budget(
        arch, hardware="L4", weight_dtype="bf16", kv_dtype="fp8", concurrency=16
    )
    assert report.fits_in_memory is True
    assert report.est_decode_tok_s > 100.0
    assert "--kv-cache-dtype fp8" in report.vllm_command

    runner = CliRunner()
    recipe = tmp_path / "slmforge.yaml"
    res_init = runner.invoke(main, ["init", "--preset", "sys1-150m", "--output", str(recipe)])
    assert res_init.exit_code == 0
    assert recipe.exists()

    res_audit = runner.invoke(
        main, ["audit", "--config", str(recipe), "--hardware", "L4", "--json-output"]
    )
    assert res_audit.exit_code == 0
    payload = json.loads(res_audit.output)
    assert payload["model_name"] == "sys1-150m"
    assert payload["fits_in_memory"] is True

    res_strip = runner.invoke(main, ["strip-thinking", "<think>hmm</think>OK"])
    assert res_strip.exit_code == 0
    assert res_strip.output.strip() == "OK"
