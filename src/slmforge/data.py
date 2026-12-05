# SPDX-License-Identifier: Apache-2.0
"""System-1 SLM data utilities: thinking stripping, packing, CPT replay, and SFT masking."""

from __future__ import annotations

import random
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

_THINK_BLOCK_PATTERNS = (
    re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<\|channel>thought.*?<channel\|>", re.DOTALL | re.IGNORECASE),
    re.compile(
        r"/\*(?:PLANNING|REASONING|ACTION|REPLANNING)\*/.*?/\*FINAL_ANSWER\*/",
        re.DOTALL,
    ),
)

IGNORE_INDEX = -100


def strip_system2_thinking(text: str) -> str:
    """Remove System-2 chain-of-thought blocks to produce clean System-1 targets.

    Handles `<think>...</think>`, Gemma4 `<|channel>thought...<channel|>`,
    and Plan-Re-Act `/*PLANNING*/.../*FINAL_ANSWER*/` traces.
    """
    cleaned = text
    for pattern in _THINK_BLOCK_PATTERNS:
        cleaned = pattern.sub("", cleaned)
    return cleaned.strip()


def pack_token_sequences(
    sequences: Iterable[Sequence[int]],
    max_seq_len: int,
    eos_token_id: int,
) -> list[list[int]]:
    """Pack variable-length token sequences into fixed-length blocks separated by EOS.

    Eliminates padding waste during SLM pretraining and continual pretraining.
    Trailing partial buffers shorter than `max_seq_len` are kept if non-empty.
    """
    if max_seq_len <= 0:
        raise ValueError("max_seq_len must be positive")

    packed: list[list[int]] = []
    buf: list[int] = []

    for seq in sequences:
        if not seq:
            continue
        buf.extend(seq)
        if buf[-1] != eos_token_id:
            buf.append(eos_token_id)

        while len(buf) >= max_seq_len:
            packed.append(buf[:max_seq_len])
            buf = buf[max_seq_len:]

    if buf:
        packed.append(buf)
    return packed


def mix_cpt_replay_stream(
    domain_samples: Sequence[str],
    replay_samples: Sequence[str],
    *,
    replay_ratio: float = 0.15,
    seed: int = 42,
) -> list[str]:
    """Mix general replay data into domain CPT data to prevent catastrophic forgetting.

    All `domain_samples` are preserved; `replay_samples` are sampled (with cycling if
    needed) so the final stream contains approximately `replay_ratio` general data.
    """
    if not 0.0 <= replay_ratio < 1.0:
        raise ValueError("replay_ratio must be in [0.0, 1.0)")
    if not domain_samples:
        return []
    if replay_ratio == 0.0 or not replay_samples:
        return list(domain_samples)

    rng = random.Random(seed)
    n_domain = len(domain_samples)
    n_replay = round(n_domain * replay_ratio / (1.0 - replay_ratio))

    chosen_replay = [replay_samples[rng.randrange(len(replay_samples))] for _ in range(n_replay)]
    mixed = list(domain_samples) + chosen_replay
    rng.shuffle(mixed)
    return mixed


@dataclass(frozen=True, slots=True)
class MaskedSFTExample:
    """Tokenized SFT pair with assistant-only loss labels (`-100` on prompt tokens)."""

    input_ids: list[int]
    labels: list[int]
    truncated_target: bool


def build_sft_loss_mask(
    prompt_ids: Sequence[int],
    response_ids: Sequence[int],
    *,
    max_seq_len: int,
    max_target_tokens: int | None = None,
    eos_token_id: int | None = None,
    assistant_only: bool = True,
) -> MaskedSFTExample:
    """Build `input_ids` and `labels` for System-1 SFT with optional response cap."""
    if max_seq_len <= 0:
        raise ValueError("max_seq_len must be positive")

    target = list(response_ids)
    if eos_token_id is not None and (not target or target[-1] != eos_token_id):
        target.append(eos_token_id)

    truncated_target = False
    if max_target_tokens is not None and len(target) > max_target_tokens:
        target = target[:max_target_tokens]
        truncated_target = True

    prompt = list(prompt_ids)
    total = len(prompt) + len(target)
    if total > max_seq_len:
        # Preserve the full System-1 response first; left-trim prompt if possible.
        keep_prompt = max(0, max_seq_len - len(target))
        prompt = prompt[-keep_prompt:] if keep_prompt > 0 else []
        if len(target) > max_seq_len:
            target = target[:max_seq_len]
            truncated_target = True

    input_ids = prompt + target
    if assistant_only:
        labels = [IGNORE_INDEX] * len(prompt) + list(target)
    else:
        labels = list(input_ids)

    return MaskedSFTExample(
        input_ids=input_ids,
        labels=labels,
        truncated_target=truncated_target,
    )
