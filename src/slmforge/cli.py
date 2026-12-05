# SPDX-License-Identifier: Apache-2.0
"""CLI entrypoint for slmforge."""

from __future__ import annotations

import json
from pathlib import Path

import click

from slmforge.config import PipelineConfig, SLMArchitectureConfig
from slmforge.data import strip_system2_thinking
from slmforge.inference import HARDWARE_PROFILES, audit_system1_budget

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


@click.group()
@click.version_option(package_name="slmforge")
def main() -> None:
    """slmforge: Pretraining, CPT, SFT & Post-Training for System-1 SLMs."""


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
    default=Path("slmforge.yaml"),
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
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="Path to slmforge.yaml (uses sys1-350m preset if omitted).",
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
@click.option("--concurrency", type=int, default=16, show_default=True)
@click.option("--target-tokens", type=int, default=64, show_default=True)
@click.option("--sla-ms", type=float, default=500.0, show_default=True)
@click.option("--json-output", is_flag=True, help="Emit machine-readable JSON.")
def audit_cmd(
    config_path: Path | None,
    hardware: str,
    weight_dtype: str,
    kv_dtype: str,
    concurrency: int,
    target_tokens: int,
    sla_ms: float,
    json_output: bool,
) -> None:
    """Audit System-1 VRAM, GQA KV-cache footprint, and decode latency."""
    arch = (
        PipelineConfig.from_yaml(config_path).architecture if config_path else _PRESETS["sys1-350m"]
    )
    report = audit_system1_budget(
        arch,
        hardware=hardware,
        weight_dtype=weight_dtype,  # type: ignore[arg-type]
        kv_dtype=kv_dtype,  # type: ignore[arg-type]
        concurrency=concurrency,
        target_output_tokens=target_tokens,
        system1_sla_ms=sla_ms,
    )
    if json_output:
        click.echo(
            json.dumps(
                {
                    "model_name": report.model_name,
                    "params_millions": report.params_millions,
                    "weights_gb": report.weights_gb,
                    "kv_cache_per_seq_mb": report.kv_cache_per_seq_mb,
                    "total_vram_gb": report.total_vram_gb,
                    "hardware": report.hardware,
                    "fits_in_memory": report.fits_in_memory,
                    "est_decode_tok_s": report.est_decode_tok_s,
                    "est_response_latency_ms": report.est_response_latency_ms,
                    "meets_system1_sla": report.meets_system1_sla,
                    "vllm_command": report.vllm_command,
                },
                indent=2,
            )
        )
        return

    click.echo(f"Model:        {report.model_name} ({report.params_millions}M params)")
    click.echo(f"Hardware:     {report.hardware} | Fits: {report.fits_in_memory}")
    click.echo(
        f"Memory:       weights={report.weights_gb} GB | "
        f"KV/seq={report.kv_cache_per_seq_mb} MB | total={report.total_vram_gb} GB"
    )
    click.echo(
        f"System-1 Perf:{report.est_decode_tok_s} tok/s | "
        f"est {target_tokens}-tok latency={report.est_response_latency_ms} ms "
        f"(SLA <= {sla_ms} ms: {report.meets_system1_sla})"
    )
    click.echo(f"vLLM launch:  {report.vllm_command}")


@main.command("strip-thinking")
@click.argument("text")
def strip_thinking_cmd(text: str) -> None:
    """Strip System-2 thinking/planning traces into a clean System-1 target."""
    click.echo(strip_system2_thinking(text))
