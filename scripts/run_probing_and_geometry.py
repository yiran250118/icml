#!/usr/bin/env python3
"""Run Position-0 multi-label geometry (Linear CKA + Orthogonal Procrustes transfer, Table 3 & Table 12)
and Site-B / Pre-Stop linear probing with shared-prefix Hewitt-Liang selectivity control (Table 11).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from peft import PeftModel
import torch

from lockout.data import EMOTIONS, EMO_TO_IDX, format_semeval_prompt, load_semeval_splits
from lockout.probing_geometry import eval_pos0_multilabel_transfer, extract_hidden_states
from lockout.train_lora import load_model_and_tokenizer


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--canon-adapter", type=Path, required=True)
    p.add_argument("--rand-adapter", type=Path, required=True)
    p.add_argument("--layer", type=int, default=32)
    p.add_argument("--output-json", type=Path, required=True)
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    base, tok = load_model_and_tokenizer(args.model, device)
    model = PeftModel.from_pretrained(base, str(args.canon_adapter), adapter_name="canon", is_trainable=False)
    model.load_adapter(str(args.rand_adapter), adapter_name="rand", is_trainable=False)
    model.to(device).eval()

    splits = load_semeval_splits()
    tr_k3 = [r for r in splits["train"] if len(r["emotions"]) >= 1]
    te_k3 = [r for r in splits["test"] if len(r["emotions"]) == 3][:400]

    def pos0_seqs(rows):
        return [tok.encode(format_semeval_prompt(tok, r["tweet"]) + '{"labels":["', add_special_tokens=False) for r in rows]

    def y_mat(rows):
        Y = np.zeros((len(rows), len(EMOTIONS)), dtype=int)
        for i, r in enumerate(rows):
            for e in r["emotions"]:
                Y[i, EMO_TO_IDX[e]] = 1
        return Y

    tr_seqs, te_seqs = pos0_seqs(tr_k3), pos0_seqs(te_k3)
    Y_tr, Y_te = y_mat(tr_k3), y_mat(te_k3)

    model.set_adapter("canon")
    Xc_tr = extract_hidden_states(model, tok, tr_seqs, [args.layer], device)[args.layer]
    Xc_te = extract_hidden_states(model, tok, te_seqs, [args.layer], device)[args.layer]

    model.set_adapter("rand")
    Xr_tr = extract_hidden_states(model, tok, tr_seqs, [args.layer], device)[args.layer]
    Xr_te = extract_hidden_states(model, tok, te_seqs, [args.layer], device)[args.layer]

    res = eval_pos0_multilabel_transfer(Xc_tr, Y_tr, Xc_te, Xr_tr, Xr_te, Y_te, C=1.0)
    out = {"layer": args.layer, "n_train": len(tr_k3), "n_test_k3": len(te_k3), "pos0_geometry": res}
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
