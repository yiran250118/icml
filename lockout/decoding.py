"""Single-pass closing-bracket logit-bias decoding, Dev beta selection, SC5, and Beam-4."""
from __future__ import annotations

from collections import Counter
import inspect
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList
except ImportError:
    torch = None  # type: ignore
    LogitsProcessor = object  # type: ignore
    LogitsProcessorList = list  # type: ignore


def get_closing_bracket_token_ids(tokenizer: Any) -> List[int]:
    """Identify BPE tokens containing ']' (e.g., ']}', ']', '"]') for closing-bracket bias."""
    return [
        tid for tid in range(len(tokenizer))
        if "]" in tokenizer.decode([tid]) and len(tokenizer.decode([tid]).strip()) <= 3
    ]


class ClosingBracketBiasProcessor(LogitsProcessor):
    """Add scalar bias beta < 0 to closing-bracket tokens once >= 1 label has been emitted.

    Implements z'_stop = z_stop + beta (equivalently multiplicative EOS/stop scaling
    p'(stop) proportional to exp(beta) * p(stop) before renormalization).
    """

    def __init__(self, tokenizer: Any, beta: float, json_key: str, prompt_len: int):
        self.tokenizer = tokenizer
        self.beta = float(beta)
        self.json_key = json_key
        self.prompt_len = int(prompt_len)
        self.stop_token_ids = get_closing_bracket_token_ids(tokenizer)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.beta == 0.0:
            return scores
        key_with_first_label = f'"{self.json_key}":["'
        key_open = f'"{self.json_key}":['
        for bi in range(input_ids.shape[0]):
            gen_txt = self.tokenizer.decode(input_ids[bi, self.prompt_len:], skip_special_tokens=True)
            if key_with_first_label in gen_txt:
                tail = gen_txt.split(key_open, 1)[1]
                if "]" not in tail and len(tail) >= 3:
                    for tid in self.stop_token_ids:
                        scores[bi, tid] += self.beta
        return scores


def generate_batched(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    device: torch.device,
    json_key: str = "labels",
    beta: float = 0.0,
    batch_size: int = 64,
    max_new_tokens: int = 96,
    num_beams: int = 1,
    length_penalty: float = 1.0,
    do_sample: bool = False,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> List[str]:
    """Unified left-padded batched generation supporting greedy, closing-bracket bias, SC5, and Beam-4."""
    with torch.inference_mode():
        return _generate_batched_impl(
            model, tokenizer, prompts, device, json_key, beta, batch_size,
            max_new_tokens, num_beams, length_penalty, do_sample, temperature, top_p,
        )


def _generate_batched_impl(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    device: Any,
    json_key: str,
    beta: float,
    batch_size: int,
    max_new_tokens: int,
    num_beams: int,
    length_penalty: float,
    do_sample: bool,
    temperature: float,
    top_p: float,
) -> List[str]:
    tokenizer.padding_side = "left"
    supports_ltk = "logits_to_keep" in inspect.signature(model.forward).parameters
    indexed = sorted([(i, len(p), p) for i, p in enumerate(prompts)], key=lambda x: x[1], reverse=True)
    raws = [""] * len(prompts)

    for i in range(0, len(indexed), batch_size):
        chunk = indexed[i:i + batch_size]
        enc = tokenizer([x[2] for x in chunk], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        in_len = enc["input_ids"].shape[1]
        lp = (
            LogitsProcessorList([ClosingBracketBiasProcessor(tokenizer, beta, json_key, in_len)])
            if (beta != 0.0 and not do_sample)
            else None
        )
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "num_beams": num_beams,
            "length_penalty": length_penalty,
            "use_cache": True,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p
        else:
            gen_kwargs["temperature"] = None
            gen_kwargs["top_p"] = None
        if supports_ltk and num_beams == 1:
            gen_kwargs["logits_to_keep"] = 1
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            out = model.generate(**enc, logits_processor=lp, **gen_kwargs)
        for j, (orig_idx, _, _) in enumerate(chunk):
            raws[orig_idx] = tokenizer.decode(out[j, in_len:], skip_special_tokens=True)
    return raws


def select_dev_beta(
    dev_scores_by_beta: Dict[float, float],
    max_drop_pp: float = 0.2,
) -> float:
    """MixATIS Dev selection rule: pick strongest negative beta within max_drop_pp of greedy (beta=0)."""
    greedy = dev_scores_by_beta[0.0]
    eligible = [b for b, sc in dev_scores_by_beta.items() if sc >= greedy - max_drop_pp]
    return float(min(eligible)) if eligible else 0.0


def self_consistency_vote(
    sample_predictions: Sequence[Sequence[Sequence[str]]],
    min_votes: int = 2,
) -> List[List[str]]:
    """Aggregate K-pass self-consistency samples by retaining labels appearing >= min_votes times."""
    n = len(sample_predictions[0])
    voted: List[List[str]] = []
    for i in range(n):
        cnt: Counter[str] = Counter()
        for s_preds in sample_predictions:
            for lab in set(s_preds[i]):
                cnt[lab] += 1
        voted.append(sorted(lab for lab, c in cnt.items() if c >= min_votes))
    return voted
