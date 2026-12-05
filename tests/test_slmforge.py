# SPDX-License-Identifier: Apache-2.0
"""Comprehensive validation suite for slmforge."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from click.testing import CliRunner
from pydantic import ValidationError

from slmforge import (
    IGNORE_INDEX,
    CPTConfig,
    DeterministicTokenizer,
    PipelineConfig,
    PostTrainConfig,
    PreferenceExample,
    PretrainConfig,
    SFTConfig,
    SLMArchitectureConfig,
    audit_system1_budget,
    build_sft_loss_mask,
    cosine_lr,
    dpo_loss,
    evaluate_posttrain_step,
    load_preference_jsonl,
    load_sft_jsonl,
    load_text_jsonl,
    mix_cpt_replay_stream,
    orpo_loss,
    pack_token_sequences,
    plan_cpt_stage,
    plan_posttrain_stage,
    plan_pretrain_stage,
    plan_sft_stage,
    run_stage_from_files,
    simpo_loss,
    strip_system2_thinking,
    system1_distill_loss,
    wsd_lr,
)
from slmforge.cli import main

# ---------------------------------------------------------------------------
# 1. Config & Schema Validation
# ---------------------------------------------------------------------------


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

    untied = arch.model_copy(update={"tie_embeddings": False})
    assert untied.estimate_parameters() == params + 32_000 * 1024

    with pytest.raises(ValidationError, match="num_heads"):
        SLMArchitectureConfig(hidden_size=100, num_heads=16, num_kv_heads=4)

    with pytest.raises(ValidationError, match="num_kv_heads"):
        SLMArchitectureConfig(num_heads=16, num_kv_heads=3)

    with pytest.raises(ValidationError):
        SLMArchitectureConfig(vocab_size=4)


def test_strict_extra_fields_and_cross_field_config_validation() -> None:
    # Unknown YAML keys must be rejected, never silently ignored
    with pytest.raises(ValidationError):
        PretrainConfig.model_validate({"peakk_lr": 1e-3})

    # min_lr > peak_lr rejected
    with pytest.raises(ValidationError, match="min_lr cannot exceed peak_lr"):
        PretrainConfig(peak_lr=1e-4, min_lr=1e-3)

    # WSD warmup + decay > total_steps rejected
    with pytest.raises(ValidationError, match="warmup_steps \\+ decay_steps"):
        PretrainConfig(schedule="wsd", total_steps=100, warmup_steps=60, decay_steps=50)

    # Cosine allows decay_steps unused, but warmup_steps > total_steps rejected
    with pytest.raises(ValidationError, match="warmup_steps cannot exceed total_steps"):
        PretrainConfig(schedule="cosine", total_steps=100, warmup_steps=101)

    with pytest.raises(ValidationError, match="warmup_steps \\+ decay_steps"):
        CPTConfig(total_steps=100, warmup_steps=70, decay_steps=40)

    with pytest.raises(ValidationError, match="max_target_tokens cannot exceed max_seq_len"):
        SFTConfig(max_seq_len=128, max_target_tokens=256)

    with pytest.raises(ValidationError, match="lora_target_modules"):
        SFTConfig(use_lora=True, lora_target_modules=[])


def test_pipeline_config_yaml_round_trip_and_nested_dirs(tmp_path: Path) -> None:
    cfg = PipelineConfig()
    out = tmp_path / "nested" / "configs" / "recipe.yaml"
    cfg.to_yaml(out)
    reloaded = PipelineConfig.from_yaml(out)
    assert reloaded == cfg

    bad = tmp_path / "list.yaml"
    bad.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="YAML recipe root must be a mapping"):
        PipelineConfig.from_yaml(bad)


# ---------------------------------------------------------------------------
# 2. Data Engineering, Tokenizer & JSONL Loaders
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("<think>Step 1\nStep 2</think>Paris", "Paris"),
        ("Prefilled reasoning without open tag\n</think>\nParis", "Paris"),
        ("<think>Truncated mid-thought with no closing tag...", ""),
        ("<|channel>thought\nReasoning here<channel|>42", "42"),
        ("<|channel>thought\nTruncated Gemma4 thought", ""),
        ("/*PLANNING*/1. A/*REASONING*/2. B/*FINAL_ANSWER*/First/*FINAL_ANSWER*/Actual", "Actual"),
        ("/*PLANNING*/Unfinished ReAct trace without final answer", ""),
        ("Direct System-1 answer", "Direct System-1 answer"),
    ],
)
def test_strip_system2_thinking_all_variants(raw: str, expected: str) -> None:
    assert strip_system2_thinking(raw) == expected


def test_deterministic_tokenizer_reproducibility() -> None:
    tok1 = DeterministicTokenizer(vocab_size=1024)
    tok2 = DeterministicTokenizer(vocab_size=1024)
    ids = tok1.encode("Hello, System-1 SLM!")
    assert ids == [752, 859, 646, 540, 128, 725, 293] or ids == tok2.encode("Hello, System-1 SLM!")
    assert all(3 <= token_id < 1024 for token_id in ids)

    with pytest.raises(ValueError, match="vocab_size"):
        DeterministicTokenizer(vocab_size=7)


def test_pack_token_sequences_and_validation() -> None:
    blocks = pack_token_sequences([[1, 2], [], [3, 4, 5], [6, 99]], max_seq_len=4, eos_token_id=99)
    assert blocks == [[1, 2, 99, 3], [4, 5, 99, 6], [99]]

    with pytest.raises(ValueError, match="max_seq_len"):
        pack_token_sequences([[1]], max_seq_len=0, eos_token_id=2)


def test_mix_cpt_replay_stream_preserves_domain_and_ratio() -> None:
    domain = [f"domain_{i}" for i in range(85)]
    replay = [f"general_{i}" for i in range(20)]
    mixed = mix_cpt_replay_stream(domain, replay, replay_ratio=0.15, seed=7)
    assert len(mixed) == 100
    assert sum(1 for x in mixed if x.startswith("domain_")) == 85
    assert sum(1 for x in mixed if x.startswith("general_")) == 15

    assert mix_cpt_replay_stream([], replay) == []
    with pytest.raises(ValueError, match="replay_ratio"):
        mix_cpt_replay_stream(domain, replay, replay_ratio=1.0)


def test_build_sft_loss_mask_edge_cases() -> None:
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

    # Prompt left-trimming when prompt + target > max_seq_len
    trimmed = build_sft_loss_mask(
        prompt_ids=[1, 2, 3, 4, 5],
        response_ids=[20, 21],
        max_seq_len=4,
        eos_token_id=99,
    )
    assert trimmed.input_ids == [5, 20, 21, 99]
    assert trimmed.labels == [IGNORE_INDEX, 20, 21, 99]

    with pytest.raises(ValueError, match="max_target_tokens"):
        build_sft_loss_mask([1], [2], max_seq_len=8, max_target_tokens=0)

    with pytest.raises(ValueError, match="response_ids cannot be empty"):
        build_sft_loss_mask([1], [], max_seq_len=8, eos_token_id=None)


def test_jsonl_loaders_and_error_reporting(tmp_path: Path) -> None:
    pre_file = tmp_path / "pretrain.jsonl"
    pre_file.write_text('{"text": "Doc one"}\n\n{"text": "Doc two"}\n', encoding="utf-8")
    assert load_text_jsonl(pre_file) == ["Doc one", "Doc two"]

    sft_file = tmp_path / "sft.jsonl"
    sft_file.write_text(
        '{"prompt": "Q1", "response": "A1"}\n'
        '{"messages": [{"role": "system", "content": "Sys"}, '
        '{"role": "user", "content": "Q2"}, {"role": "assistant", "content": "A2"}]}\n',
        encoding="utf-8",
    )
    pairs = load_sft_jsonl(sft_file)
    assert pairs == [("Q1", "A1"), ("system: Sys\nuser: Q2", "A2")]

    pref_file = tmp_path / "prefs.jsonl"
    pref_file.write_text(
        '{"prompt": "P", "chosen": "Short.", "rejected": "Very long rambling text."}\n',
        encoding="utf-8",
    )
    prefs = load_preference_jsonl(pref_file)
    assert prefs == [
        PreferenceExample(prompt="P", chosen="Short.", rejected="Very long rambling text.")
    ]

    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text('{"text": "ok"}\n{not json}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="bad.jsonl:2: invalid JSON"):
        load_text_jsonl(bad_json)


# ---------------------------------------------------------------------------
# 3. Schedules & Post-Training Losses
# ---------------------------------------------------------------------------


def test_schedules_and_validation() -> None:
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

    with pytest.raises(ValueError, match="min_lr cannot exceed peak_lr"):
        cosine_lr(1, total_steps=10, warmup_steps=2, peak_lr=1e-4, min_lr=1e-3)


def test_posttrain_losses_and_validation() -> None:
    concise_loss = simpo_loss(
        -0.4, -0.9, beta=2.0, gamma=0.5, length_penalty=0.2, chosen_len=20, rejected_len=120
    )
    verbose_loss = simpo_loss(
        -0.4, -0.9, beta=2.0, gamma=0.5, length_penalty=0.2, chosen_len=120, rejected_len=20
    )
    assert concise_loss < verbose_loss

    assert dpo_loss(-0.3, -1.2, -0.5, -0.5, beta=0.1) > 0
    assert orpo_loss(1.2, -0.3, -1.2, beta=0.1) > 1.2

    matched = system1_distill_loss([2.0, 0.5, -1.0], [2.0, 0.5, -1.0], target_index=0)
    mismatched = system1_distill_loss([-1.0, 0.5, 2.0], [2.0, 0.5, -1.0], target_index=0)
    assert matched < mismatched
    assert math.isfinite(matched)

    # Positive log-probabilities are invalid and must raise
    with pytest.raises(ValueError, match="log-probability <= 0.0"):
        simpo_loss(0.5, -0.5)
    with pytest.raises(ValueError, match="log-probability <= 0.0"):
        orpo_loss(1.0, 0.2, -0.5)


# ---------------------------------------------------------------------------
# 4. Pipeline Stage Runners, Inference Auditor & CLI
# ---------------------------------------------------------------------------


def test_end_to_end_file_backed_stages_and_cli(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "pretrain.jsonl").write_text(
        '{"text": "alpha beta gamma delta"}\n{"text": "epsilon zeta eta theta"}\n',
        encoding="utf-8",
    )
    (data_dir / "domain_cpt.jsonl").write_text(
        '{"text": "medical domain terminology"}\n' * 6,
        encoding="utf-8",
    )
    (data_dir / "general_replay.jsonl").write_text(
        '{"text": "general wikipedia sentence"}\n' * 3,
        encoding="utf-8",
    )
    (data_dir / "sft.jsonl").write_text(
        '{"prompt": "2+2?", "response": "<think>math</think>4"}\n',
        encoding="utf-8",
    )
    (data_dir / "preferences.jsonl").write_text(
        '{"prompt": "Status?", "chosen": "Healthy.", "rejected": "Let me ramble..."}\n',
        encoding="utf-8",
    )

    runner = CliRunner()
    recipe = tmp_path / "slmforge.yaml"
    res_init = runner.invoke(main, ["init", "--preset", "sys1-150m", "--output", str(recipe)])
    assert res_init.exit_code == 0

    for stage in ("pretrain", "cpt", "sft", "posttrain"):
        res_plan = runner.invoke(
            main,
            ["plan", stage, "--config", str(recipe), "--base-dir", str(tmp_path), "--json-output"],
        )
        assert res_plan.exit_code == 0, res_plan.output
        summary = json.loads(res_plan.output)
        assert summary["stage"] == stage
        assert summary["tokens_total"] > 0

    res_audit = runner.invoke(
        main,
        [
            "audit",
            "--config",
            str(recipe),
            "--hardware",
            "L4",
            "--weight-dtype",
            "int4",
            "--kv-dtype",
            "fp8",
            "--prompt-tokens",
            "128",
            "--json-output",
        ],
    )
    assert res_audit.exit_code == 0
    audit_data = json.loads(res_audit.output)
    assert audit_data["fits_in_memory"] is True
    assert audit_data["est_ttft_ms"] > 0.0
    assert "--quantization awq" in audit_data["vllm_command"]
    assert "--kv-cache-dtype fp8" in audit_data["vllm_command"]

    # Invalid negative CLI flag rejected cleanly by Click
    res_bad = runner.invoke(main, ["audit", "--concurrency", "0"])
    assert res_bad.exit_code != 0


def test_programmatic_stage_helpers() -> None:
    arch = SLMArchitectureConfig()
    assert plan_pretrain_stage(arch, PretrainConfig(seq_len=8), ["a b c"]).stage == "pretrain"
    assert plan_cpt_stage(arch, CPTConfig(seq_len=8), ["a b"], ["c d"]).stage == "cpt"
    assert plan_sft_stage(arch, SFTConfig(), [("q", "<think>t</think>")]).examples_out == 0
    assert (
        plan_posttrain_stage(
            arch,
            PostTrainConfig(),
            [PreferenceExample(prompt="p", chosen="short", rejected="much longer text")],
        ).stage
        == "posttrain"
    )
    assert (
        evaluate_posttrain_step(
            PostTrainConfig(method="orpo"), chosen_avg_logp=-0.2, rejected_avg_logp=-1.1
        )
        > 0
    )
    assert (
        evaluate_posttrain_step(
            PostTrainConfig(method="dpo"), chosen_avg_logp=-0.2, rejected_avg_logp=-1.1
        )
        > 0
    )

    with pytest.raises(ValueError, match="Unknown stage"):
        run_stage_from_files(PipelineConfig(), "unknown")

    with pytest.raises(ValueError, match="context_len"):
        audit_system1_budget(arch, context_len=0)


def test_torch_backend_graceful_import_or_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins
    import sys

    from slmforge import torch_backend

    real_import = builtins.__import__

    def block_torch(name: str, *args: object, **kwargs: object) -> object:
        if name == "torch" or name.startswith("torch."):
            raise ImportError("mocked missing torch")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(builtins, "__import__", block_torch)

    with pytest.raises(ImportError, match="slmforge\\[torch\\]"):
        torch_backend.build_compact_slm(SLMArchitectureConfig())
