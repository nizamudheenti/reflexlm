# SPDX-License-Identifier: Apache-2.0
"""Optional PyTorch backend: Compact GQA+SwiGLU SLM, tensor losses, and training step runner.

Imported lazily so `reflexlm` works out-of-the-box without heavy GPU dependencies, while
providing real differentiable modules and training loops when `torch` is installed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from reflexlm.config import SLMArchitectureConfig
from reflexlm.data import IGNORE_INDEX
from reflexlm.schedules import wsd_lr


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for `reflexlm.torch_backend`. "
            "Install it with: pip install 'reflexlm[torch]'"
        ) from exc
    return torch


@dataclass(frozen=True, slots=True)
class TorchTrainReport:
    """Telemetry from a PyTorch SLM training run."""

    steps: int
    initial_loss: float
    final_loss: float
    final_lr: float


def build_compact_slm(arch: SLMArchitectureConfig) -> Any:
    """Build a real Llama-style GQA + RMSNorm + SwiGLU decoder-only SLM in PyTorch."""
    torch = _require_torch()
    import torch.nn as nn
    import torch.nn.functional as F

    base_module: Any = nn.Module

    class RMSNorm(base_module):  # type: ignore[misc]
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: Any) -> Any:
            norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return x * norm * self.weight

    class GQAAttention(base_module):  # type: ignore[misc]
        def __init__(self, cfg: SLMArchitectureConfig) -> None:
            super().__init__()
            self.num_heads = cfg.num_heads
            self.num_kv_heads = cfg.num_kv_heads
            self.num_groups = cfg.num_heads // cfg.num_kv_heads
            self.head_dim = cfg.head_dim
            kv_dim = cfg.num_kv_heads * cfg.head_dim

            self.q_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
            self.k_proj = nn.Linear(cfg.hidden_size, kv_dim, bias=False)
            self.v_proj = nn.Linear(cfg.hidden_size, kv_dim, bias=False)
            self.o_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)

        def forward(self, x: Any) -> Any:
            bsz, seqlen, _ = x.shape
            q = self.q_proj(x).view(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(bsz, seqlen, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(bsz, seqlen, self.num_kv_heads, self.head_dim).transpose(1, 2)

            if self.num_groups > 1:
                k = k.repeat_interleave(self.num_groups, dim=1)
                v = v.repeat_interleave(self.num_groups, dim=1)

            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            out = out.transpose(1, 2).contiguous().view(bsz, seqlen, -1)
            return self.o_proj(out)

    class SwiGLUMLP(base_module):  # type: ignore[misc]
        def __init__(self, cfg: SLMArchitectureConfig) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
            self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
            self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

        def forward(self, x: Any) -> Any:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class DecoderBlock(base_module):  # type: ignore[misc]
        def __init__(self, cfg: SLMArchitectureConfig) -> None:
            super().__init__()
            self.attn_norm = RMSNorm(cfg.hidden_size)
            self.attn = GQAAttention(cfg)
            self.mlp_norm = RMSNorm(cfg.hidden_size)
            self.mlp = SwiGLUMLP(cfg)

        def forward(self, x: Any) -> Any:
            x = x + self.attn(self.attn_norm(x))
            return x + self.mlp(self.mlp_norm(x))

    class CompactSLM(base_module):  # type: ignore[misc]
        def __init__(self, cfg: SLMArchitectureConfig) -> None:
            super().__init__()
            self.cfg = cfg
            self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
            self.layers = nn.ModuleList([DecoderBlock(cfg) for _ in range(cfg.num_layers)])
            self.norm = RMSNorm(cfg.hidden_size)
            self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
            if cfg.tie_embeddings:
                self.lm_head.weight = self.embed_tokens.weight

        def forward(self, input_ids: Any) -> Any:
            h = self.embed_tokens(input_ids)
            for layer in self.layers:
                h = layer(h)
            return self.lm_head(self.norm(h))

    return CompactSLM(arch)


def torch_simpo_loss(
    chosen_avg_logps: Any,
    rejected_avg_logps: Any,
    *,
    beta: float = 2.0,
    gamma: float = 0.5,
    length_penalty: float = 0.0,
    chosen_lens: Any = None,
    rejected_lens: Any = None,
) -> Any:
    """Batch differentiable SimPO loss with optional System-1 length shaping."""
    torch = _require_torch()
    import torch.nn.functional as F

    margin = beta * (chosen_avg_logps - rejected_avg_logps) - gamma
    if length_penalty > 0.0 and chosen_lens is not None and rejected_lens is not None:
        margin = margin + length_penalty * torch.log(
            rejected_lens.float().clamp_min(1.0) / chosen_lens.float().clamp_min(1.0)
        )
    return -F.logsigmoid(margin).mean()


def run_torch_lm_steps(
    model: Any,
    batches: Sequence[tuple[Sequence[int], Sequence[int]]],
    *,
    steps: int,
    peak_lr: float = 3e-4,
    min_lr: float = 3e-5,
    warmup_steps: int = 2,
    decay_steps: int = 2,
    grad_clip: float = 1.0,
    device: str = "cpu",
) -> TorchTrainReport:
    """Run causal-LM training steps (Pretrain, CPT, or masked SFT) on `model`."""
    torch = _require_torch()
    import torch.nn.functional as F

    if not batches:
        raise ValueError("batches cannot be empty")
    if steps <= 0:
        raise ValueError("steps must be positive")

    model = model.to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=peak_lr, weight_decay=0.01)

    initial_loss = 0.0
    final_loss = 0.0
    lr = peak_lr

    for step in range(steps):
        lr = wsd_lr(
            step,
            total_steps=steps,
            warmup_steps=min(warmup_steps, steps),
            decay_steps=min(decay_steps, max(0, steps - min(warmup_steps, steps))),
            peak_lr=peak_lr,
            min_lr=min(min_lr, peak_lr),
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        inp_seq, lbl_seq = batches[step % len(batches)]
        if len(inp_seq) < 2:
            raise ValueError("Each sequence must have at least 2 tokens for causal-LM shifting")

        input_ids = torch.tensor([inp_seq[:-1]], dtype=torch.long, device=device)
        labels = torch.tensor([lbl_seq[1:]], dtype=torch.long, device=device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(input_ids)
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            labels.view(-1),
            ignore_index=IGNORE_INDEX,
        )
        loss.backward()
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        loss_val = float(loss.detach().cpu().item())
        if step == 0:
            initial_loss = loss_val
        final_loss = loss_val

    return TorchTrainReport(
        steps=steps,
        initial_loss=initial_loss,
        final_loss=final_loss,
        final_lr=lr,
    )
