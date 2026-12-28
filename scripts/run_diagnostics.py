#!/usr/bin/env python3
"""Run Site-A Stop-Gate AUROC (raw & rank-stratified) and Site-B Forced-Continuation Recovery (Table 1)."""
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
    EMOTIONS,
    format_semeval_prompt,
    get_order_rank_map,
    load_semeval_splits,
    order_labels,
    parse_semeval_output,
    semeval_metrics,
)
from lockout.decoding import generate_batched
from lockout.diagnostics import (
    build_site_b_continuation_ids,
    compute_last_token_logits,
    compute_stop_margins,
    get_first_label_token_ids,
    locate_site_a_bpe_boundary,
    rank_stratified_stop_auroc,
    score_site_b_recovery,
)
from lockout.train_lora import load_model_and_tokenizer


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--adapter-dir", type=Path, required=True, help="Path to trained LoRA directory (containing adapter_config.json).")
    p.add_argument("--ref-ordering", type=str, default="canonical", choices=["canonical", "reverse", "pi_rand1", "pi_rand2"])
    p.add_argument("--shuffle-prompt", action="store_true", help="Enable per-tweet emotion prompt shuffle (pi_rand2).")
    p.add_argument("--output-json", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    base, tok = load_model_and_tokenizer(args.model, device)
    model = PeftModel.from_pretrained(base, str(args.adapter_dir), is_trainable=False).to(device).eval()

    splits = load_semeval_splits()
    test_rows = splits["test"]
    prompts = [format_semeval_prompt(tok, r["tweet"], tweet_id=r["id"], shuffle_prompt=args.shuffle_prompt) for r in test_rows]
    raws = generate_batched(model, tok, prompts, device, json_key="labels", beta=0.0, batch_size=args.batch_size, max_new_tokens=64)
    preds = [parse_semeval_output(x)[0] for x in raws]
    task_m = semeval_metrics(test_rows, preds)

    rank_map = get_order_rank_map(args.ref_ordering, vocab=EMOTIONS)
    aft_items, bef_items, stop_seqs, stop_tids, cont_tids, is_comp, stop_prefs = [], [], [], [], [], [], []
    for r, pr_str, pred in zip(test_rows, prompts, preds):
        gset, pset = set(r["emotions"]), set(pred)
        if len(pred) >= 1 and pset <= gset:
            ordered_pref = order_labels(pred, args.ref_ordering, vocab=EMOTIONS)
            seq, stid, ctid = locate_site_a_bpe_boundary(tok, pr_str, ordered_pref, EMOTIONS[0], json_key="labels")
            stop_seqs.append(seq)
            stop_tids.append(stid)
            cont_tids.append(ctid)
            is_comp.append(int(pset == gset))
            stop_prefs.append(ordered_pref)
            if len(gset - pset) == 1:
                miss = next(iter(gset - pset))
                max_r = max(rank_map[x] for x in ordered_pref)
                target_bucket = aft_items if rank_map[miss] > max_r else bef_items
                target_bucket.append((pr_str, ordered_pref, miss))

    stop_logits = compute_last_token_logits(model, tok, stop_seqs, device, batch_size=32)
    stop_margins = compute_stop_margins(stop_logits, stop_tids, cont_tids)
    auroc_res = rank_stratified_stop_auroc(
        stop_margins, is_comp, stop_prefs, ordering=args.ref_ordering,
        vocab=EMOTIONS, strata_bins=[(1, 2), (3, 5), (6, 10)],
    )

    sample_pref = format_semeval_prompt(tok, "test") + '{"labels":["joy","'
    label_tids = get_first_label_token_ids(tok, EMOTIONS, sample_pref)
    rec_res = {}
    for name, items in [("later_ranked_aft", aft_items), ("earlier_ranked_bef", bef_items)]:
        if not items:
            continue
        seqs = [build_site_b_continuation_ids(tok, pr, pref, json_key="labels") for pr, pref, _ in items]
        lg = compute_last_token_logits(model, tok, seqs, device, batch_size=32)
        rec_res[name] = score_site_b_recovery(lg, [x[1] for x in items], [x[2] for x in items], EMOTIONS, label_tids)

    out = {"task_metrics": task_m, "stop_auroc": auroc_res, "natural_stop_recovery": rec_res}
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
