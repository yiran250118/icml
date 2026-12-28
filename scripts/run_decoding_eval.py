#!/usr/bin/env python3
"""Evaluate single-pass closing-bracket bias (z'_stop = z_stop + beta, beta < 0), SC5, and Beam-4 (Table 4)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from peft import PeftModel
import torch

from lockout.data import (
    format_semeval_prompt,
    format_slu_prompt,
    load_mixatis_splits,
    load_semeval_splits,
    parse_semeval_output,
    parse_slu_output,
    semeval_metrics,
    slu_intent_metrics,
)
from lockout.decoding import generate_batched, select_dev_beta, self_consistency_vote
from lockout.train_lora import load_model_and_tokenizer


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", required=True, choices=["semeval", "mixatis"])
    p.add_argument("--model", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--adapter-dir", type=Path, required=True)
    p.add_argument("--datasets-dir", type=Path, default=ROOT / "datasets")
    p.add_argument("--betas", type=str, default="0,-2,-4,-6,-8")
    p.add_argument("--run-sc5", action="store_true")
    p.add_argument("--output-json", type=Path, required=True)
    args = p.parse_args()

    betas = [float(x) for x in args.betas.split(",")]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    base, tok = load_model_and_tokenizer(args.model, device)
    model = PeftModel.from_pretrained(base, str(args.adapter_dir), is_trainable=False).to(device).eval()

    results = {"benchmark": args.benchmark, "model": args.model, "by_beta": {}}
    if args.benchmark == "semeval":
        splits = load_semeval_splits()
        test_rows = splits["test"]
        prompts = [format_semeval_prompt(tok, r["tweet"]) for r in test_rows]
        for b in betas:
            raws = generate_batched(model, tok, prompts, device, json_key="labels", beta=b, batch_size=64, max_new_tokens=64)
            preds = [parse_semeval_output(x)[0] for x in raws]
            results["by_beta"][str(b)] = semeval_metrics(test_rows, preds)
        if args.run_sc5:
            samples = []
            for _ in range(5):
                raws = generate_batched(model, tok, prompts, device, json_key="labels", do_sample=True, temperature=0.7, top_p=0.9, batch_size=64, max_new_tokens=64)
                samples.append([parse_semeval_output(x)[0] for x in raws])
            results["sc5_vote_ge2"] = semeval_metrics(test_rows, self_consistency_vote(samples, min_votes=2))
    else:
        splits, vocab = load_mixatis_splits(args.datasets_dir)
        dev_rows = splits["dev"]
        test_rows = splits["test"]
        blend_iv = [r for r in splits["blendatis"] if r["zero_overlap"] and r["in_vocab"]]
        dev_prompts = [format_slu_prompt(tok, r["tokens"]) for r in dev_rows]
        test_prompts = [format_slu_prompt(tok, r["tokens"]) for r in test_rows]
        blend_prompts = [format_slu_prompt(tok, r["tokens"]) for r in blend_iv]

        dev_ia_by_beta = {}
        for b in betas:
            dev_raw = generate_batched(model, tok, dev_prompts, device, json_key="intents", beta=b, batch_size=48, max_new_tokens=256)
            test_raw = generate_batched(model, tok, test_prompts, device, json_key="intents", beta=b, batch_size=48, max_new_tokens=256)
            bl_raw = generate_batched(model, tok, blend_prompts, device, json_key="intents", beta=b, batch_size=48, max_new_tokens=256)
            dev_m = slu_intent_metrics(dev_rows, [parse_slu_output(x, vocab)[0] for x in dev_raw])
            test_m = slu_intent_metrics(test_rows, [parse_slu_output(x, vocab)[0] for x in test_raw])
            bl_m = slu_intent_metrics(blend_iv, [parse_slu_output(x, vocab)[0] for x in bl_raw])
            dev_ia_by_beta[b] = dev_m["intent_acc"]
            results["by_beta"][str(b)] = {"dev": dev_m, "test": test_m, "blendatis_iv": bl_m}
        results["dev_selected_beta"] = select_dev_beta(dev_ia_by_beta, max_drop_pp=0.2)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
