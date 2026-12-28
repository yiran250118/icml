#!/usr/bin/env python3
"""Run causal localization suite (Table 2 & Table 8):
  - Multi-seed LoRA block & sublayer (Attn vs. MLP) swaps + Frobenius norms
  - Cross-order residual activation patching across layers 4..28 (all tokens vs. Site-B last token)
"""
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

from lockout.causal_interventions import (
    build_swapped_adapter_state,
    lora_block_frobenius_norms,
    residual_activation_patch_logits,
)
from lockout.data import (
    EMOTIONS,
    format_semeval_prompt,
    get_order_rank_map,
    load_semeval_splits,
    order_labels,
    parse_semeval_output,
)
from lockout.decoding import generate_batched
from lockout.diagnostics import (
    build_site_b_continuation_ids,
    compute_last_token_logits,
    get_first_label_token_ids,
    score_site_b_recovery,
)
from lockout.train_lora import load_model_and_tokenizer


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--canon-adapter", type=Path, required=True)
    p.add_argument("--donor-adapter", type=Path, required=True)
    p.add_argument("--output-json", type=Path, required=True)
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    base, tok = load_model_and_tokenizer(args.model, device)
    model = PeftModel.from_pretrained(base, str(args.canon_adapter), adapter_name="canon", is_trainable=False)
    model.load_adapter(str(args.donor_adapter), adapter_name="donor", is_trainable=False)
    model.load_adapter(str(args.canon_adapter), adapter_name="swapped", is_trainable=False)
    model.to(device).eval()

    n_layers = len(model.get_base_model().model.layers)
    early_end = 11 if n_layers >= 32 else 9
    mid_end = 23 if n_layers >= 32 else 19
    blocks = [(0, early_end), (early_end + 1, mid_end), (mid_end + 1, n_layers - 1)]

    # Identify canonical exact-(K-1) earlier-ranked stops (Site B cohort)
    splits = load_semeval_splits()
    test_rows = splits["test"]
    prompts = [format_semeval_prompt(tok, r["tweet"]) for r in test_rows]
    model.set_adapter("canon")
    raws = generate_batched(model, tok, prompts, device, json_key="labels", beta=0.0, batch_size=64, max_new_tokens=64)
    preds = [parse_semeval_output(x)[0] for x in raws]

    rank_map = get_order_rank_map("canonical", vocab=EMOTIONS)
    bef_items = []
    for r, pr_str, pred in zip(test_rows, prompts, preds):
        gset, pset = set(r["emotions"]), set(pred)
        if len(pred) >= 1 and pset < gset and len(gset - pset) == 1:
            pref = order_labels(pred, "canonical", vocab=EMOTIONS)
            miss = next(iter(gset - pset))
            if rank_map[miss] < max(rank_map[x] for x in pref):
                bef_items.append((pr_str, pref, miss))

    seqs = [build_site_b_continuation_ids(tok, pr, pref, json_key="labels") for pr, pref, _ in bef_items]
    sample_pref = format_semeval_prompt(tok, "test") + '{"labels":["joy","'
    label_tids = get_first_label_token_ids(tok, EMOTIONS, sample_pref)

    # 1. LoRA block & sublayer swaps
    swap_specs = [
        ("full_canon", [], "all", "canon", "donor"),
        ("late_swap", list(range(mid_end + 1, n_layers)), "all", "canon", "donor"),
        ("mid_swap", list(range(early_end + 1, mid_end + 1)), "all", "canon", "donor"),
        ("early_attn_only", list(range(0, early_end + 1)), "attn", "canon", "donor"),
        ("early_mlp_only", list(range(0, early_end + 1)), "mlp", "canon", "donor"),
        ("early_full", list(range(0, early_end + 1)), "all", "canon", "donor"),
        ("early_mid_full", list(range(0, mid_end + 1)), "all", "canon", "donor"),
        ("reverse_early", list(range(0, early_end + 1)), "all", "donor", "canon"),
        ("full_donor", list(range(0, n_layers)), "all", "canon", "donor"),
    ]
    swap_results = {}
    for name, layers, sub, b_ad, d_ad in swap_specs:
        build_swapped_adapter_state(model, b_ad, d_ad, layers, sublayer=sub, target_adapter="swapped")
        model.set_adapter("swapped")
        lg = compute_last_token_logits(model, tok, seqs, device, batch_size=32)
        swap_results[name] = score_site_b_recovery(lg, [x[1] for x in bef_items], [x[2] for x in bef_items], EMOTIONS, label_tids)

    # 2. Cross-order residual activation patching (all tokens vs Site-B last token)
    patch_layers = [l for l in (4, 8, 12, 16, 20, 24, 28) if l <= n_layers]
    patch_results = {"all_tokens": {}, "site_b_only": {}}
    for l in patch_layers:
        lg_all = residual_activation_patch_logits(model, tok, seqs, "canon", "donor", l, device, site_b_only=False)
        lg_sb = residual_activation_patch_logits(model, tok, seqs, "canon", "donor", l, device, site_b_only=True)
        patch_results["all_tokens"][f"L{l}"] = score_site_b_recovery(lg_all, [x[1] for x in bef_items], [x[2] for x in bef_items], EMOTIONS, label_tids)
        patch_results["site_b_only"][f"L{l}"] = score_site_b_recovery(lg_sb, [x[1] for x in bef_items], [x[2] for x in bef_items], EMOTIONS, label_tids)

    out = {
        "n_earlier_ranked_stops": len(bef_items),
        "canon_frobenius_norms": lora_block_frobenius_norms(model, "canon", blocks),
        "lora_swaps": swap_results,
        "residual_patching": patch_results,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
