"""Unified LoRA fine-tuning recipe for SemEval-2018 Task 1c and MixATIS SLU.

Reproduces Appendix A exactly:
  - Frozen base LLM + frozen output unembedding projection in bfloat16
  - Rank-16 (alpha=32, dropout=0.05) LoRA across all seven attention & MLP projections
  - Fused AdamW (LR 2e-4, weight decay 0.01, cosine schedule, 5% warmup, grad clip 1.0, global batch 32)
  - Epochs: 3 on SemEval-2018, 2 on MixATIS
  - Supports canonical, reverse, pi_rand1, pi_rand2 (prompt-shuffled), heldout_pi_rand1, balanced_k, random_order
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from peft import LoraConfig, get_peft_model
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup, set_seed

from lockout.data import (
    build_semeval_heldout_split,
    format_semeval_prompt,
    format_semeval_target_json,
    format_slu_prompt,
    format_slu_target_json,
    load_mixatis_splits,
    load_semeval_splits,
    order_labels,
    resample_balanced_k,
)

LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_model_and_tokenizer(model_name_or_path: str, device: torch.device) -> tuple[Any, Any]:
    tok = AutoTokenizer.from_pretrained(model_name_or_path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=torch.bfloat16,
        device_map={"": device.index if device.type == "cuda" else "cpu"},
        attn_implementation="sdpa",
    )
    base.config.use_cache = False
    return base, tok


def _encode_example(tok: Any, prompt: str, target: str) -> Dict[str, Any]:
    p_ids = tok.encode(prompt, add_special_tokens=False)
    a_ids = tok.encode(target + tok.eos_token, add_special_tokens=False)
    return {
        "input_ids": p_ids + a_ids,
        "labels": [-100] * len(p_ids) + a_ids,
    }


def _collate(batch: Sequence[Dict[str, Any]], pad_id: int) -> Dict[str, torch.Tensor]:
    max_len = ((max(len(x["input_ids"]) for x in batch) + 7) // 8) * 8
    bsz = len(batch)
    ii = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    am = torch.zeros((bsz, max_len), dtype=torch.long)
    lb = torch.full((bsz, max_len), -100, dtype=torch.long)
    for i, item in enumerate(batch):
        L = len(item["input_ids"])
        ii[i, :L] = torch.tensor(item["input_ids"], dtype=torch.long)
        am[i, :L] = 1
        lb[i, :L] = torch.tensor(item["labels"], dtype=torch.long)
    return {"input_ids": ii, "attention_mask": am, "labels": lb}


def train_set_parser(
    benchmark: str,
    ordering: str,
    model_name_or_path: str,
    output_dir: Path | str,
    datasets_dir: Optional[Path | str] = None,
    seed: int = 42,
    epochs: Optional[int] = None,
    lr: float = 2e-4,
    global_batch_size: int = 32,
    micro_batch_size: int = 8,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    heldout_zero_cooc: bool = False,
    balanced_k: bool = False,
    log_every: int = 50,
) -> Dict[str, Any]:
    """Train a LoRA adapter under the exact ICML 2026 fine-tuning recipe."""
    set_seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    base, tok = load_model_and_tokenizer(model_name_or_path, device)
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=LORA_TARGET_MODULES,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, lora_cfg)
    model.train()

    if benchmark == "semeval":
        splits = load_semeval_splits()
        train_rows = splits["train"]
        removed = 0
        if heldout_zero_cooc:
            train_rows, removed = build_semeval_heldout_split(train_rows)
        n_epochs = epochs if epochs is not None else 3
        vocab = None
        shuffle_prompt = (ordering == "pi_rand2")
    elif benchmark == "mixatis":
        if datasets_dir is None:
            raise ValueError("--datasets-dir is required for benchmark='mixatis'")
        splits, vocab = load_mixatis_splits(datasets_dir)
        train_rows = splits["train"]
        removed = 0
        if balanced_k:
            train_rows = resample_balanced_k(train_rows, seed=seed)
        n_epochs = epochs if epochs is not None else 2
        shuffle_prompt = False
    else:
        raise ValueError(f"Unsupported benchmark: {benchmark}")

    accum = max(1, global_batch_size // micro_batch_size)
    steps_per_epoch = math.ceil(len(train_rows) / global_batch_size)
    total_steps = steps_per_epoch * n_epochs

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01, fused=(device.type == "cuda"))
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, math.ceil(0.05 * total_steps)), total_steps)

    t0 = time.time()
    gstep = 0
    for ep in range(n_epochs):
        ep_rng = random.Random(seed * 1000 + ep)
        order_idx = list(range(len(train_rows)))
        ep_rng.shuffle(order_idx)

        encoded: List[Dict[str, Any]] = []
        for idx in order_idx:
            r = train_rows[idx]
            if benchmark == "semeval":
                p_str = format_semeval_prompt(tok, r["tweet"], tweet_id=r["id"], shuffle_prompt=shuffle_prompt)
                labs = order_labels(r["emotions"], ordering, rng=ep_rng)
                t_str = format_semeval_target_json(labs)
            else:
                p_str = format_slu_prompt(tok, r["tokens"])
                labs = order_labels(r["intents"], ordering, rng=ep_rng, vocab=vocab)
                t_str = format_slu_target_json(r["tokens"], r["bio_tags"], labs)
            encoded.append(_encode_example(tok, p_str, t_str))

        for start in range(0, len(encoded), global_batch_size):
            gstep += 1
            chunk = encoded[start:start + global_batch_size]
            mbs = [chunk[j:j + micro_batch_size] for j in range(0, len(chunk), micro_batch_size)]
            total_toks = max(1, sum(sum(1 for y in x["labels"] if y != -100) for x in chunk))

            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for mb in mbs:
                batch = {k: v.to(device) for k, v in _collate(mb, tok.pad_token_id).items()}
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
                    shift_logits = logits[:, :-1, :].contiguous()
                    shift_labels = batch["labels"][:, 1:].contiguous()
                    loss_sum = F.cross_entropy(
                        shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1),
                        ignore_index=-100,
                        reduction="sum",
                    )
                    loss = loss_sum / float(total_toks)
                loss.backward()
                step_loss += float(loss.detach().cpu().item())
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()

            if gstep == 1 or gstep % log_every == 0 or gstep == total_steps:
                vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
                print(
                    f"[{benchmark}/{ordering} | ep {ep+1}/{n_epochs} | step {gstep}/{total_steps} | "
                    f"{time.time()-t0:.1f}s | VRAM {vram:.2f} GiB] loss={step_loss:.4f}",
                    flush=True,
                )

    lora_dir = out_path / "lora"
    model.save_pretrained(str(lora_dir))
    manifest = {
        "benchmark": benchmark,
        "ordering": ordering,
        "model": model_name_or_path,
        "seed": seed,
        "epochs": n_epochs,
        "train_examples": len(train_rows),
        "heldout_removed": removed,
        "balanced_k": balanced_k,
        "shuffle_prompt": shuffle_prompt,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lr": lr,
        "global_batch_size": global_batch_size,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out_path / "train_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
