#!/usr/bin/env python3
"""Qwen2.5-7B-Instruct on MixATIS 0x + BlendATIS: Zero-Training CompPoE-Verify + Pre-Stop Logit Audit!

Reuses saved `qwen25_mixatis_0x/eval/*_cross_scores.json` and `qwen25_mixatis_0x/view_g`!
Proves BOTH our mechanistic Pre-Stop Latent Ranking discovery AND CompPoE-Verify generalize
across a completely distinct LLM backbone family (Qwen2.5-7B-Instruct).
"""
from __future__ import annotations

from collections import Counter
import inspect
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from peft import PeftModel
import torch
import torch.nn.functional as F
from transformers import LogitsProcessorList

REPO_ROOT = Path("/content/slu-acl")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from comppoe.constrained_decode import ExactKSourceLatticeState, ExactSourceLatticeProcessor, _ensure_prefix_tables
from comppoe.data import compute_slu_metrics, factorized_slots_first_target, format_slots_first_prompt, load_benchmark_splits, parse_factorized
from comppoe.poe_fusion import _view_g_intent_score, mcnemar_exact
from comppoe.view_d import load_base_causal_lm, load_tokenizer


class ExactKProcessor(ExactSourceLatticeProcessor):
    def __init__(self, tokenizer: Any, tokens: Sequence[str], schema: Dict[str, Any], prompt_len: int, exact_k: int):
        self.state = ExactKSourceLatticeState(tokens, schema, exact_k=exact_k)
        self.prompt_len = prompt_len
        self.eos_id = tokenizer.eos_token_id
        _ensure_prefix_tables(tokenizer)
        self.id_bytes = tokenizer._comppoe_id_bytes
        self.t1 = tokenizer._comppoe_t1
        self.t2 = tokenizer._comppoe_t2


@torch.inference_mode()
def decode_exact_k_one(
    model: Any,
    tokenizer: Any,
    tokens: Sequence[str],
    g_slots: Sequence[Sequence[Any]],
    exact_k: int,
    schema: Dict[str, Any],
    device: torch.device,
    supports_ltk: bool,
) -> Optional[List[str]]:
    prompt_str = format_slots_first_prompt(tokenizer, tokens)
    slots_canon = factorized_slots_first_target({"tokens": list(tokens), "slots": list(g_slots), "intents": []})
    slots_prefix_str = slots_canon[:-2]
    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    pref_full_ids = prompt_ids + tokenizer.encode(slots_prefix_str, add_special_tokens=False)
    in_ids = torch.tensor([pref_full_ids], dtype=torch.long, device=device)
    proc = ExactKProcessor(tokenizer, tokens, schema, prompt_len=len(prompt_ids), exact_k=exact_k)
    kw: Dict[str, Any] = {
        "input_ids": in_ids,
        "attention_mask": torch.ones_like(in_ids),
        "max_new_tokens": 64,
        "do_sample": False,
        "temperature": None,
        "top_p": None,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "logits_processor": LogitsProcessorList([proc]),
        "use_cache": True,
    }
    if supports_ltk:
        kw["logits_to_keep"] = 1
    gen = model.generate(**kw)
    new_toks = gen[0, len(prompt_ids):].detach().cpu().tolist()
    if tokenizer.eos_token_id in new_toks:
        new_toks = new_toks[:new_toks.index(tokenizer.eos_token_id)]
    raw = tokenizer.decode(new_toks, skip_special_tokens=True).strip()
    pred, err = parse_factorized(raw, tokens, schema, allow_empty_intents=(exact_k == 0))
    if err is not None or pred is None:
        return None
    return sorted(set(pred["intents"]))


def poe2_decide(rec: Dict[str, Any], intent_only: bool) -> Tuple[List[str], List[List[Any]]]:
    di = sorted(set(rec["d_intents"]))
    gi = sorted(set(rec["g_intents"]))
    ds = [list(x) for x in rec["d_slots"]]
    gs = [list(x) for x in rec["g_slots"]]

    if not rec["int_dispute"]:
        pred_i = di
    else:
        sc = rec["int_scores"]
        dd, dg = sc["d_lp_D"], sc["d_lp_G"]
        gd, gg = _view_g_intent_score(sc, "D"), _view_g_intent_score(sc, "G")
        pred_i = di if ((dd + gd) >= (dg + gg)) else gi

    if intent_only or (not rec["slot_dispute"]):
        pred_s = ds
    else:
        ws = rec["whole_slot_scores"]
        dd, dg, gd, gg = ws["d_lp_D"], ws["d_lp_G"], ws["g_lp_D"], ws["g_lp_G"]
        pred_s = ds if ((dd + gd) >= (dg + gg)) else gs
    return pred_i, pred_s


def main() -> None:
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")

    q_root = Path("/content/drive/MyDrive/thesis_work/a100_final_backups/acl_ablations_a100/qwen25_mixatis_0x")
    out_path = Path("/content/drive/MyDrive/thesis_work/a100_acl40_final/qwen25_mixatis_verify_and_prestop.json")

    manifest_g = json.loads((q_root / "view_g" / "train_manifest.json").read_text(encoding="utf-8"))
    model_name = manifest_g.get("model", "Qwen/Qwen2.5-7B-Instruct")
    print(f"Loading Qwen backbone: {model_name}", flush=True)

    train_rows, eval_splits, schema = load_benchmark_splits(REPO_ROOT / "datasets", "mixatis")
    tokenizer = load_tokenizer(model_name)
    base = load_base_causal_lm(model_name, gradient_checkpointing=False, dtype=torch.bfloat16)
    peft_m = PeftModel.from_pretrained(base, str(q_root / "view_g" / "lora_g"), is_trainable=False).to(device)
    peft_m.eval()
    base_m = peft_m.get_base_model()
    supports_ltk = "logits_to_keep" in inspect.signature(base_m.forward).parameters

    methods = ["ViewD", "ViewG", "CompPoE_2", "Direct_G_at_ID", "CompPoE_Verify"]
    split_out: Dict[str, Any] = {}
    blend_records_cache = None

    for sname in ("dev", "test", "unseen_2clause", "blendx_ood"):
        intent_only = sname == "blendx_ood"
        rows, _ = eval_splits[sname]
        row_meta = {r["id"]: r for r in rows}
        rec_raw = json.loads((q_root / "eval" / f"{sname}_cross_scores.json").read_text(encoding="utf-8"))
        records = rec_raw["records"] if isinstance(rec_raw, dict) and "records" in rec_raw else rec_raw
        if sname == "blendx_ood":
            blend_records_cache = records

        preds: Dict[str, Dict[str, Dict[str, Any]]] = {m: {} for m in methods}
        n_sub_trig, n_cons, n_cons_ok = 0, 0, 0
        for rec in records:
            uid = rec["id"]
            di = sorted(set(rec["d_intents"]))
            gi = sorted(set(rec["g_intents"]))
            ds = [list(x) for x in rec["d_slots"]]
            gs = [list(x) for x in rec["g_slots"]]
            poe_i, poe_s = poe2_decide(rec, intent_only)

            if len(di) != len(gi):
                gk = decode_exact_k_one(peft_m, tokenizer, rec["tokens"], gs, len(di), schema, device, supports_ltk)
                if gk is None:
                    gk = gi
            else:
                gk = gi

            if set(gi) < set(di):
                n_sub_trig += 1
                if gk == di:
                    n_cons += 1
                    ver_i = di
                    if set(di) == set(rec["gold_intents"]):
                        n_cons_ok += 1
                else:
                    ver_i = poe_i
            else:
                ver_i = poe_i

            for m, (ii, ss) in [
                ("ViewD", (di, ds)),
                ("ViewG", (gi, gs)),
                ("CompPoE_2", (poe_i, poe_s)),
                ("Direct_G_at_ID", (gk, poe_s)),
                ("CompPoE_Verify", (ver_i, poe_s)),
            ]:
                preds[m][uid] = {"id": uid, "intents": ii, "slots": ss}

        def hits(m: str, sub: Sequence[Dict[str, Any]]) -> List[int]:
            if intent_only:
                return [int(set(preds[m][r["id"]]["intents"]) == set(r["intents"])) for r in sub]
            return [
                int(
                    set(preds[m][r["id"]]["intents"]) == set(r["intents"])
                    and {(int(a), int(b), str(k)) for a, b, k in preds[m][r["id"]]["slots"]}
                    == {(int(a), int(b), str(k)) for a, b, k in r["slots"]}
                )
                for r in sub
            ]

        res: Dict[str, Any] = {
            "n": len(rows),
            "subset_triggers": n_sub_trig,
            "consensus_hits": n_cons,
            "consensus_precision_pct": round(100.0 * n_cons_ok / max(1, n_cons), 2),
            "metrics": (
                {m: {"IA": round(100.0 * sum(hits(m, rows)) / len(rows), 2)} for m in methods}
                if intent_only
                else {m: compute_slu_metrics(rows, preds[m]) for m in methods}
            ),
            "mcnemar": {
                "Verify_vs_PoE2": mcnemar_exact(hits("CompPoE_Verify", rows), hits("CompPoE_2", rows)),
                "Verify_vs_ViewD": mcnemar_exact(hits("CompPoE_Verify", rows), hits("ViewD", rows)),
                "Verify_vs_ViewG": mcnemar_exact(hits("CompPoE_Verify", rows), hits("ViewG", rows)),
                "Verify_vs_DirectGK": mcnemar_exact(hits("CompPoE_Verify", rows), hits("Direct_G_at_ID", rows)),
            },
        }
        if intent_only:
            for sub_name, fn in [
                ("zero_overlap", lambda r0: bool(r0.get("zero_overlap"))),
                ("iv_zo", lambda r0: bool(r0.get("zero_overlap")) and bool(r0.get("in_vocab", True))),
                ("iv_zo_k2", lambda r0: bool(r0.get("zero_overlap")) and bool(r0.get("in_vocab", True)) and len(set(r0["intents"])) == 2),
                ("iv_zo_k3", lambda r0: bool(r0.get("zero_overlap")) and bool(r0.get("in_vocab", True)) and len(set(r0["intents"])) == 3),
            ]:
                sub_rows = [r for r in rows if fn(r)]
                res[sub_name] = {"n": len(sub_rows), **{m: round(100.0 * sum(hits(m, sub_rows)) / len(sub_rows), 2) for m in methods}}
                if sub_name in ("iv_zo", "iv_zo_k3"):
                    res[f"mcnemar_{sub_name}"] = {
                        f"Verify_vs_{ref}": mcnemar_exact(hits("CompPoE_Verify", sub_rows), hits(ref, sub_rows))
                        for ref in ("CompPoE_2", "ViewD", "ViewG", "Direct_G_at_ID")
                    }
        split_out[sname] = res
        print(f"[Qwen2.5 {sname}] metrics={json.dumps(res['metrics'])}", flush=True)
        if intent_only:
            for k in ("zero_overlap", "iv_zo", "iv_zo_k2", "iv_zo_k3"):
                print(f"  [Qwen2.5 {k}] {res[k]}", flush=True)

    # Mechanistic Pre-Stop Logit Ranking + Oracle-K on Qwen2.5 BlendATIS IV-ZO K=3!
    blend_rows = eval_splits["blendx_ood"][0]
    iv_zo = [r for r in blend_rows if r.get("zero_overlap") and r.get("in_vocab", True)]
    rec_by_id = {rec["id"]: rec for rec in blend_records_cache}
    k2_rows = [r for r in iv_zo if len(set(r["intents"])) == 2]
    k3_rows = [r for r in iv_zo if len(set(r["intents"])) == 3]

    # Oracle-K on iv_zo
    oracle_preds: Dict[str, List[str]] = {}
    for r in iv_zo:
        uid = r["id"]
        rec = rec_by_id[uid]
        tk = len(set(r["intents"]))
        gi = sorted(set(rec["g_intents"]))
        if len(gi) == tk:
            oracle_preds[uid] = gi
        else:
            ok = decode_exact_k_one(peft_m, tokenizer, r["tokens"], rec["g_slots"], tk, schema, device, supports_ltk)
            oracle_preds[uid] = ok if ok is not None else gi

    k3_trans = {"w2r": 0, "r2w": 0, "r2r": 0, "w2w": 0}
    for r in k3_rows:
        g_ok = set(rec_by_id[r["id"]]["g_intents"]) == set(r["intents"])
        o_ok = set(oracle_preds[r["id"]]) == set(r["intents"])
        k3_trans["w2r" if (not g_ok and o_ok) else ("r2w" if (g_ok and not o_ok) else ("r2r" if g_ok else "w2w"))] += 1

    _ensure_prefix_tables(tokenizer)
    id_bytes = tokenizer._comppoe_id_bytes
    intents_vocab = sorted(schema["intents"])
    stop_tids = torch.tensor([tid for tid, b in enumerate(id_bytes) if b.startswith(b"]")], dtype=torch.long, device=device)
    cont_tids = torch.tensor([tid for tid, b in enumerate(id_bytes) if b.startswith(b",")], dtype=torch.long, device=device)

    tsets = [frozenset(r["intents"]) for r in train_rows]
    ec = Counter(tsets); uc = Counter(c for s in tsets for c in s)
    def cooc(pre: Set[str]) -> str:
        return max([c for c in intents_vocab if c not in pre], key=lambda c: (sum(cnt for s, cnt in ec.items() if (pre | {c}).issubset(s)), uc[c], c))

    prem = []
    for r in k3_rows:
        rec = rec_by_id[r["id"]]
        gold = set(r["intents"]); pr = set(rec["g_intents"])
        if len(pr) == 2 and pr.issubset(gold):
            canon = factorized_slots_first_target({"tokens": r["tokens"], "slots": rec["g_slots"], "intents": sorted(pr)})
            prem.append((r, pr, next(iter(gold - pr)), canon[:-2]))

    top1_h, top3_h, mrr_l, cooc_h, ora_h, pstop_rel_l, log_r_l, margin_l = [], [], [], [], [], [], [], []
    lex_after_h, lex_before_h = [], []
    pad_id = tokenizer.pad_token_id
    with torch.inference_mode():
        for r, pr, miss, prefix_str in prem:
            full_prefix = format_slots_first_prompt(tokenizer, r["tokens"]) + prefix_str
            pids = tokenizer.encode(full_prefix, add_special_tokens=False)
            in_t = torch.tensor([pids], dtype=torch.long, device=device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                h = base_m.model(input_ids=in_t, use_cache=False).last_hidden_state[:, -1, :]
                probs = F.softmax(base_m.lm_head(h).float()[0], dim=-1)
            ps = float(probs[stop_tids].sum().item())
            pc = float(probs[cont_tids].sum().item())
            pstop_rel_l.append(ps / max(ps + pc, 1e-12))
            log_r_l.append(math.log(max(ps, 1e-12)) - math.log(max(pc, 1e-12)))

            cands = [c for c in intents_vocab if c not in pr]
            seqs = [tokenizer.encode(full_prefix + "," + json.dumps(c, ensure_ascii=False), add_special_tokens=False) for c in cands]
            ml = max(len(s) for s in seqs)
            bi_t = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=device)
            ba_t = torch.zeros((len(seqs), ml), dtype=torch.long, device=device)
            for bi, s in enumerate(seqs):
                bi_t[bi, :len(s)] = torch.tensor(s, dtype=torch.long, device=device); ba_t[bi, :len(s)] = 1
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                bh = base_m.model(input_ids=bi_t, attention_mask=ba_t, use_cache=False).last_hidden_state
            sc = []
            for bi, s in enumerate(seqs):
                ah = bh[bi, len(pids) - 1:len(s) - 1, :]
                ay = torch.tensor(s[len(pids):], dtype=torch.long, device=device)
                lp = float((-F.cross_entropy(base_m.lm_head(ah).float(), ay, reduction="sum")).item())
                sc.append((lp, cands[bi]))
            sc.sort(reverse=True)
            rk = [c for _, c in sc].index(miss) + 1
            hit1 = int(rk == 1)
            top1_h.append(hit1); top3_h.append(int(rk <= 3)); mrr_l.append(1.0 / rk)
            (lex_after_h if miss > max(pr) else lex_before_h).append(hit1)
            cooc_h.append(int(cooc(pr) == miss))
            ora_h.append(int(set(oracle_preds[r["id"]]) == set(r["intents"])))
            glp = next(lp for lp, c in sc if c == miss)
            olp = next(lp for lp, c in sc if c != miss)
            margin_l.append(glp - olp)

    n_k3_err = sum(1 for r in k3_rows if set(rec_by_id[r["id"]]["g_intents"]) != set(r["intents"]))
    mech = {
        "greedy_iv_zo": round(100.0 * sum(int(set(rec_by_id[r["id"]]["g_intents"]) == set(r["intents"])) for r in iv_zo) / len(iv_zo), 2),
        "greedy_k2": round(100.0 * sum(int(set(rec_by_id[r["id"]]["g_intents"]) == set(r["intents"])) for r in k2_rows) / len(k2_rows), 2),
        "greedy_k3": round(100.0 * sum(int(set(rec_by_id[r["id"]]["g_intents"]) == set(r["intents"])) for r in k3_rows) / len(k3_rows), 2),
        "oracle_iv_zo": round(100.0 * sum(int(set(oracle_preds[r["id"]]) == set(r["intents"])) for r in iv_zo) / len(iv_zo), 2),
        "oracle_k2": round(100.0 * sum(int(set(oracle_preds[r["id"]]) == set(r["intents"])) for r in k2_rows) / len(k2_rows), 2),
        "oracle_k3": round(100.0 * sum(int(set(oracle_preds[r["id"]]) == set(r["intents"])) for r in k3_rows) / len(k3_rows), 2),
        "oracle_k3_transitions": k3_trans,
        "n_k3_errors": n_k3_err,
        "n_exact2_premature": len(prem),
        "premature_share_of_errors_pct": round(100.0 * len(prem) / max(1, n_k3_err), 2),
        "random_top1_pct": round(100.0 / (len(intents_vocab) - 2), 2),
        "coocc_top1_pct": round(100.0 * sum(cooc_h) / max(1, len(prem)), 2),
        "prestop_nonstop_top1_pct": round(100.0 * sum(top1_h) / max(1, len(prem)), 2),
        "prestop_top1_lex_after_pct": round(100.0 * sum(lex_after_h) / max(1, len(lex_after_h)), 2),
        "prestop_top1_lex_before_pct": round(100.0 * sum(lex_before_h) / max(1, len(lex_before_h)), 2),
        "prestop_nonstop_top3_pct": round(100.0 * sum(top3_h) / max(1, len(prem)), 2),
        "prestop_mrr": round(float(np.mean(mrr_l)), 4) if mrr_l else 0.0,
        "oracle_on_same_premature_pct": round(100.0 * sum(ora_h) / max(1, len(prem)), 2),
        "median_rel_p_stop": round(float(np.median(pstop_rel_l)), 4) if pstop_rel_l else 0.0,
        "frac_p_stop_gt_p_cont_pct": round(100.0 * sum(1 for x in log_r_l if x > 0) / max(1, len(log_r_l)), 2),
        "median_log_stop_over_cont": round(float(np.median(log_r_l)), 3) if log_r_l else 0.0,
        "median_gold_vs_runnerup_nats": round(float(np.median(margin_l)), 3) if margin_l else 0.0,
    }

    out = {"model": model_name, "splits": split_out, "mechanistic_iv_zo": mech, "elapsed_seconds": round(time.time() - t0, 1)}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n=== QWEN2.5 MECHANISTIC SUMMARY ===", flush=True)
    print(json.dumps(mech, indent=2), flush=True)


if __name__ == "__main__":
    main()
