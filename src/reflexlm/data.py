# SPDX-License-Identifier: Apache-2.0
"""System-1 SLM data utilities: thinking stripping, packing, CPT replay, SFT masking, JSONL I/O."""

from __future__ import annotations

import json
import random
import re
import zlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

_CLOSED_THINK_PATTERNS = (
    re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<\|channel>thought.*?<channel\|>", re.DOTALL | re.IGNORECASE),
)

_ORPHAN_CLOSE_TAGS = ("</think>", "</THINK>", "<channel|>")

_UNCLOSED_OPEN_PATTERNS = (
    re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE),
    re.compile(r"<\|channel>thought.*$", re.DOTALL | re.IGNORECASE),
)

_REACT_FINAL_TAG = "/*FINAL_ANSWER*/"
_REACT_TAG_PATTERN = re.compile(r"/\*(?:PLANNING|REASONING|ACTION|REPLANNING)\*/")

IGNORE_INDEX = -100


def strip_system2_thinking(text: str) -> str:
    """Remove System-2 chain-of-thought blocks to produce clean System-1 targets.

    Handles:
    - Closed `<think>...</think>` and Gemma4 `<|channel>thought...<channel|>` spans.
    - Prompt-prefilled orphan closing tags (`reasoning...</think>Final answer`).
    - Truncated/unclosed `<think>...` spans cut off by `max_tokens`.
    - Plan-Re-Act `/*PLANNING*/.../*FINAL_ANSWER*/` traces (extracting after the last
      `/*FINAL_ANSWER*/`, or stripping raw markers if unfinalized).
    """
    cleaned = text
    for pattern in _CLOSED_THINK_PATTERNS:
        cleaned = pattern.sub("", cleaned)

    for close_tag in _ORPHAN_CLOSE_TAGS:
        idx = cleaned.rfind(close_tag)
        if idx != -1:
            cleaned = cleaned[idx + len(close_tag) :]

    for pattern in _UNCLOSED_OPEN_PATTERNS:
        cleaned = pattern.sub("", cleaned)

    if _REACT_FINAL_TAG in cleaned:
        final_idx = cleaned.rfind(_REACT_FINAL_TAG)
        cleaned = cleaned[final_idx + len(_REACT_FINAL_TAG) :]
    elif _REACT_TAG_PATTERN.search(cleaned):
        # Unfinalized ReAct trace without /*FINAL_ANSWER*/ has no System-1 answer.
        return ""

    return cleaned.strip()


class DeterministicTokenizer:
    """Reproducible, zero-dependency word/punctuation tokenizer using CRC32 hashing.

    Token IDs:
    - `0`: PAD
    - `1`: BOS
    - `2`: EOS (`vocab_size - 1` is also safe, but keeping fixed special IDs `0..2`
      avoids collisions regardless of `vocab_size >= 8`).
    - `3 .. vocab_size - 1`: deterministic CRC32 bucket per token.
    """

    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    _TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)

    def __init__(self, vocab_size: int = 32_000) -> None:
        if vocab_size < 8:
            raise ValueError("vocab_size must be at least 8")
        self.vocab_size = vocab_size
        self._buckets = vocab_size - 3

    def encode(self, text: str) -> list[int]:
        tokens = self._TOKEN_RE.findall(text)
        return [3 + (zlib.crc32(tok.encode("utf-8")) % self._buckets) for tok in tokens]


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
    if eos_token_id < 0:
        raise ValueError("eos_token_id must be non-negative")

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

    All `domain_samples` are preserved; `replay_samples` are sampled so the resulting
    stream contains approximately `replay_ratio` general data.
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
    """Build `input_ids` and `labels` for System-1 SFT with optional response cap.

    Note: When `response_ids` is truncated by `max_target_tokens` or `max_seq_len`,
    trailing EOS is intentionally NOT re-appended so the model does not learn to emit
    premature EOS mid-sentence.
    """
    if max_seq_len <= 0:
        raise ValueError("max_seq_len must be positive")
    if max_target_tokens is not None and max_target_tokens <= 0:
        raise ValueError("max_target_tokens must be positive when set")

    target = list(response_ids)
    if not target and eos_token_id is None:
        raise ValueError("response_ids cannot be empty when eos_token_id is None")
    if eos_token_id is not None and (not target or target[-1] != eos_token_id):
        target.append(eos_token_id)

    truncated_target = False
    if max_target_tokens is not None and len(target) > max_target_tokens:
        target = target[:max_target_tokens]
        truncated_target = True

    prompt = list(prompt_ids)
    total = len(prompt) + len(target)
    if total > max_seq_len:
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


@dataclass(frozen=True, slots=True)
class PreferenceExample:
    """Preference triple for SimPO, ORPO, or DPO post-training."""

    prompt: str
    chosen: str
    rejected: str


def _iter_jsonl_objects(path: str | Path) -> Iterable[tuple[int, dict[str, object]]]:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"JSONL dataset not found: {file_path}")

    with file_path.open(encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{file_path}:{line_no}: invalid JSON ({exc.msg})") from exc
            if not isinstance(obj, dict):
                raise ValueError(
                    f"{file_path}:{line_no}: expected JSON object, got {type(obj).__name__}"
                )
            yield line_no, obj


def load_text_jsonl(path: str | Path, *, text_key: str = "text") -> list[str]:
    """Load pretraining or CPT documents from a JSONL file."""
    docs: list[str] = []
    for line_no, obj in _iter_jsonl_objects(path):
        val = obj.get(text_key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{path}:{line_no}: missing non-empty string field {text_key!r}")
        docs.append(val)
    return docs


def load_sft_jsonl(path: str | Path) -> list[tuple[str, str]]:
    """Load SFT `(prompt, response)` pairs from JSONL (`prompt`/`response` or chat `messages`)."""
    pairs: list[tuple[str, str]] = []
    for line_no, obj in _iter_jsonl_objects(path):
        if "prompt" in obj and "response" in obj:
            prompt, response = obj["prompt"], obj["response"]
            if not isinstance(prompt, str) or not isinstance(response, str):
                raise ValueError(f"{path}:{line_no}: 'prompt' and 'response' must be strings")
            pairs.append((prompt, response))
            continue

        messages = obj.get("messages")
        if isinstance(messages, list) and len(messages) >= 2:
            last = messages[-1]
            prior = messages[:-1]
            if (
                isinstance(last, dict)
                and last.get("role") == "assistant"
                and isinstance(last.get("content"), str)
                and all(isinstance(m, dict) and isinstance(m.get("content"), str) for m in prior)
            ):
                prompt_str = "\n".join(f"{m.get('role', 'user')}: {m['content']}" for m in prior)
                pairs.append((prompt_str, str(last["content"])))
                continue

        raise ValueError(
            f"{path}:{line_no}: expected ('prompt', 'response') strings "
            "or chat 'messages' ending with assistant"
        )
    return pairs


def load_preference_jsonl(path: str | Path) -> list[PreferenceExample]:
    """Load preference triples (`prompt`, `chosen`, `rejected`) from a JSONL file."""
    items: list[PreferenceExample] = []
    for line_no, obj in _iter_jsonl_objects(path):
        prompt = obj.get("prompt")
        chosen = obj.get("chosen")
        rejected = obj.get("rejected")
        if (
            not isinstance(prompt, str)
            or not isinstance(chosen, str)
            or not isinstance(rejected, str)
            or not chosen.strip()
            or not rejected.strip()
        ):
            raise ValueError(
                f"{path}:{line_no}: expected string fields 'prompt', "
                "non-empty 'chosen', and non-empty 'rejected'"
            )
        items.append(PreferenceExample(prompt=prompt, chosen=chosen, rejected=rejected))
    return items
