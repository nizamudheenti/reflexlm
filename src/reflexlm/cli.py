# SPDX-License-Identifier: Apache-2.0
"""CLI entrypoint for reflexlm."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import click
from pydantic import ValidationError

from reflexlm.config import PipelineConfig, SLMArchitectureConfig
from reflexlm.data import strip_system2_thinking
from reflexlm.inference import HARDWARE_PROFILES, KvDtype, WeightDtype, audit_system1_budget
from reflexlm.pipeline import run_stage_from_files

_PRESETS: dict[str, SLMArchitectureConfig] = {
    "sys1-150m": SLMArchitectureConfig(
        name="sys1-150m",
        vocab_size=32_000,
        hidden_size=768,
        intermediate_size=2048,
        num_layers=14,
        num_heads=12,
        num_kv_heads=4,
        max_seq_len=4096,
    ),
    "sys1-350m": SLMArchitectureConfig(
        name="sys1-350m",
        vocab_size=32_000,
        hidden_size=1024,
        intermediate_size=2816,
        num_layers=20,
        num_heads=16,
        num_kv_heads=4,
        max_seq_len=4096,
    ),
    "sys1-1b": SLMArchitectureConfig(
        name="sys1-1b",
        vocab_size=49_152,
        hidden_size=1792,
        intermediate_size=4864,
        num_layers=24,
        num_heads=14,
        num_kv_heads=2,
        max_seq_len=8192,
    ),
}


def _load_config_or_die(path: Path) -> PipelineConfig:
    try:
        return PipelineConfig.from_yaml(path)
    except (OSError, ValueError, ValidationError) as exc:
        raise click.ClickException(f"Invalid recipe {path}: {exc}") from exc


@click.group()
@click.version_option(package_name="reflexlm")
def main() -> None:
    """reflexlm: Pretraining, CPT, SFT & Post-Training for System-1 SLMs."""


@main.command("init")
@click.option(
    "--preset",
    type=click.Choice(sorted(_PRESETS)),
    default="sys1-350m",
    show_default=True,
    help="Built-in System-1 SLM architecture preset.",
)
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    default=Path("reflexlm.yaml"),
    show_default=True,
    help="Destination YAML recipe file.",
)
def init_recipe(preset: str, output: Path) -> None:
    """Generate a full Pretrain -> CPT -> SFT -> Post-Train YAML recipe."""
    cfg = PipelineConfig(architecture=_PRESETS[preset])
    cfg.to_yaml(output)
    params_m = cfg.architecture.estimate_parameters() / 1e6
    click.echo(f"Wrote {preset} (~{params_m:.1f}M params) recipe to {output}")


@main.command("audit")
@click.option(
    "--config",
    "config_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Path to reflexlm.yaml (uses sys1-350m preset if omitted).",
)
@click.option(
    "--hardware",
    type=click.Choice(sorted(HARDWARE_PROFILES)),
    default="L4",
    show_default=True,
)
@click.option(
    "--weight-dtype",
    type=click.Choice(["fp16", "bf16", "int8", "int4"]),
    default="bf16",
    show_default=True,
)
@click.option(
    "--kv-dtype",
    type=click.Choice(["fp16", "bf16", "fp8"]),
    default="fp8",
    show_default=True,
)
@click.option("--concurrency", type=click.IntRange(min=1), default=16, show_default=True)
@click.option("--prompt-tokens", type=click.IntRange(min=0), default=256, show_default=True)
@click.option("--target-tokens", type=click.IntRange(min=1), default=64, show_default=True)
@click.option(
    "--sla-ms",
    type=click.FloatRange(min=0.0, min_open=True),
    default=500.0,
    show_default=True,
)
@click.option("--json-output", is_flag=True, help="Emit machine-readable JSON.")
def audit_cmd(
    config_path: Path | None,
    hardware: str,
    weight_dtype: str,
    kv_dtype: str,
    concurrency: int,
    prompt_tokens: int,
    target_tokens: int,
    sla_ms: float,
    json_output: bool,
) -> None:
    """Audit System-1 VRAM, GQA KV-cache footprint, TTFT, and decode latency."""
    arch = _load_config_or_die(config_path).architecture if config_path else _PRESETS["sys1-350m"]
    report = audit_system1_budget(
        arch,
        hardware=hardware,
        weight_dtype=cast(WeightDtype, weight_dtype),
        kv_dtype=cast(KvDtype, kv_dtype),
        concurrency=concurrency,
        prompt_tokens=prompt_tokens,
        target_output_tokens=target_tokens,
        system1_sla_ms=sla_ms,
    )
    if json_output:
        click.echo(json.dumps(report.to_dict(), indent=2))
        return

    click.echo(f"Model:         {report.model_name} ({report.params_millions}M params)")
    click.echo(f"Hardware:      {report.hardware} | Fits: {report.fits_in_memory}")
    click.echo(
        f"Memory:        weights={report.weights_gb} GB | "
        f"KV/seq={report.kv_cache_per_seq_mb} MB | total={report.total_vram_gb} GB"
    )
    click.echo(
        f"System-1 Perf: TTFT={report.est_ttft_ms} ms | {report.est_decode_tok_s} tok/s | "
        f"total={report.est_response_latency_ms} ms "
        f"(SLA <= {sla_ms} ms: {report.meets_system1_sla})"
    )
    click.echo(f"vLLM launch:   {report.vllm_command}")


@main.command("plan")
@click.argument("stage", type=click.Choice(["pretrain", "cpt", "sft", "posttrain"]))
@click.option(
    "--config",
    "config_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=Path("reflexlm.yaml"),
    show_default=True,
)
@click.option(
    "--base-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=Path("."),
    show_default=True,
    help="Base directory for resolving relative dataset paths in the recipe.",
)
@click.option("--json-output", is_flag=True, help="Emit machine-readable JSON.")
def plan_cmd(stage: str, config_path: Path, base_dir: Path, json_output: bool) -> None:
    """Validate JSONL datasets and prepare packed/masked blocks for a pipeline stage."""
    cfg = _load_config_or_die(config_path)
    try:
        summary = run_stage_from_files(cfg, stage, base_dir=base_dir)
    except (FileNotFoundError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    if json_output:
        click.echo(json.dumps(summary.to_dict(), indent=2))
        return

    click.echo(
        f"[{summary.stage}] examples={summary.examples_in}->{summary.examples_out} | "
        f"tokens={summary.tokens_total} | "
        f"lr={summary.peak_lr}->{summary.final_lr} | {summary.notes}"
    )


@main.command("strip-thinking")
@click.argument("text")
def strip_thinking_cmd(text: str) -> None:
    """Strip System-2 thinking/planning traces into a clean System-1 target."""
    click.echo(strip_system2_thinking(text))
