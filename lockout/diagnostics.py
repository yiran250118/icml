"""Site-A stop-margin AUROC and Site-B forced-continuation recovery diagnostics."""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
import torch.nn.functional as F

from lockout.data import EMOTIONS, EMO_TO_IDX, get_order_rank_map


def locate_site_a_bpe_boundary(
    tokenizer: Any,
    prompt_prefix: str,
    emitted_labels: Sequence[str],
    dummy_next_label: str,
    json_key: str = "labels",
    slots_prefix: str = "",
) -> Tuple[List[int], int, int]:
    """Identify Site A via longest common prefix of closing (...,"y_m"]}) vs continuing (...,"y_m","y_c"]})."""
    if json_key == "labels":
        arr_closed = '{"labels":' + json.dumps(list(emitted_labels), ensure_ascii=False, separators=(",", ":")) + "}"
        arr_cont = '{"labels":' + json.dumps(list(emitted_labels) + [dummy_next_label], ensure_ascii=False, separators=(",", ":")) + "}"
    else:
        arr_closed = slots_prefix + json.dumps(list(emitted_labels), ensure_ascii=False, separators=(",", ":")) + "}"
        arr_cont = slots_prefix + json.dumps(list(emitted_labels) + [dummy_next_label], ensure_ascii=False, separators=(",", ":")) + "}"

    ids_close = tokenizer.encode(prompt_prefix + arr_closed, add_special_tokens=False)
    ids_cont = tokenizer.encode(prompt_prefix + arr_cont, add_special_tokens=False)
    lcp = 0
    while lcp < min(len(ids_close), len(ids_cont)) - 1 and ids_close[lcp] == ids_cont[lcp]:
        lcp += 1
    return ids_close[: max(1, lcp)], ids_close[lcp], ids_cont[lcp]


def build_site_b_continuation_ids(
    tokenizer: Any,
    prompt_prefix: str,
    emitted_labels: Sequence[str],
    json_key: str = "labels",
    slots_prefix: str = "",
) -> List[int]:
    """Build Site-B forced-continuation token prefix ending right after ',"'."""
    arr = json.dumps(list(emitted_labels), ensure_ascii=False, separators=(",", ":"))[:-1] + ',"'
    if json_key == "labels":
        full = prompt_prefix + '{"labels":' + arr
    else:
        full = prompt_prefix + slots_prefix + arr
    return tokenizer.encode(full, add_special_tokens=False)


def get_first_label_token_ids(tokenizer: Any, vocab: Sequence[str], sample_prefix: str) -> Dict[str, int]:
    """Map each label string to its first BPE token ID immediately following ',"'."""
    base_len = len(tokenizer.encode(sample_prefix, add_special_tokens=False))
    return {
        lab: tokenizer.encode(sample_prefix + lab + '"', add_special_tokens=False)[base_len]
        for lab in vocab
    }


@torch.inference_mode()
def compute_last_token_logits(
    model: Any,
    tokenizer: Any,
    token_id_seqs: Sequence[Sequence[int]],
    device: torch.device,
    batch_size: int = 32,
) -> torch.Tensor:
    """Compute final-position vocabulary logits in float32 on CPU for a batch of prefix token sequences."""
    base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    all_logits: List[torch.Tensor] = []
    for i in range(0, len(token_id_seqs), batch_size):
        chunk = token_id_seqs[i:i + batch_size]
        max_len = max(len(x) for x in chunk)
        ii = torch.full((len(chunk), max_len), tokenizer.pad_token_id, dtype=torch.long, device=device)
        am = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
        last_pos = []
        for bi, seq in enumerate(chunk):
            ii[bi, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            am[bi, :len(seq)] = 1
            last_pos.append(len(seq) - 1)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            hs = base_model.model(input_ids=ii, attention_mask=am, use_cache=False).last_hidden_state
            last_h = torch.stack([hs[bi, pos] for bi, pos in enumerate(last_pos)], dim=0)
            all_logits.append(base_model.lm_head(last_h).float().cpu())
    return torch.cat(all_logits, dim=0)


def compute_stop_margins(
    logits_cpu: torch.Tensor,
    stop_tids: Sequence[int],
    cont_tids: Sequence[int],
) -> np.ndarray:
    """Compute Delta_stop = log P(stop) - log P(continue) at Site A."""
    lps = F.log_softmax(logits_cpu, dim=-1)
    margins = [
        float(lps[i, stop_tids[i]] - lps[i, cont_tids[i]])
        for i in range(len(stop_tids))
    ]
    return np.asarray(margins, dtype=float)


def rank_stratified_stop_auroc(
    margins: Sequence[float],
    is_complete: Sequence[int],
    emitted_prefixes: Sequence[Sequence[str]],
    ordering: str = "canonical",
    vocab: Optional[Sequence[str]] = None,
    strata_bins: Optional[Sequence[Tuple[int, int]]] = None,
) -> Dict[str, Any]:
    """Compute raw and maximum-emitted-rank-stratified Stop AUROC (Table 1 & Table 7b)."""
    y = np.asarray(is_complete, dtype=int)
    s = np.asarray(margins, dtype=float)
    raw_auc = float(roc_auc_score(y, s)) if len(set(y.tolist())) == 2 else float("nan")

    rank_map = get_order_rank_map(ordering, vocab=vocab or EMOTIONS)
    vsize = len(rank_map)
    rem_counts = [vsize - 1 - max(rank_map[l] for l in pref) for pref in emitted_prefixes]

    if strata_bins is None:
        # Exact max-rank strata (used on BlendATIS)
        groups: Dict[int, List[int]] = {}
        for idx, rem in enumerate(rem_counts):
            if rem > 0:
                groups.setdefault(rem, []).append(idx)
        strata_indices = list(groups.values())
    else:
        # Grouped remaining-label strata (e.g. (1,2), (3,5), (6,10) on SemEval)
        strata_indices = []
        for lo, hi in strata_bins:
            idxs = [i for i, rem in enumerate(rem_counts) if lo <= rem <= hi]
            strata_indices.append(idxs)

    weighted_sum = 0.0
    weight_tot = 0
    per_stratum: List[Optional[float]] = []
    for idxs in strata_indices:
        if not idxs:
            per_stratum.append(None)
            continue
        ys, ss = y[idxs], s[idxs]
        if len(set(ys.tolist())) < 2:
            per_stratum.append(None)
            continue
        auc = float(roc_auc_score(ys, ss))
        per_stratum.append(round(auc, 3))
        weighted_sum += auc * len(idxs)
        weight_tot += len(idxs)

    strat_auc = weighted_sum / weight_tot if weight_tot > 0 else float("nan")
    return {
        "raw_auroc": round(raw_auc, 3),
        "rank_stratified_auroc": round(strat_auc, 3),
        "per_stratum": per_stratum,
    }


def score_site_b_recovery(
    logits_cpu: torch.Tensor,
    prefixes: Sequence[Sequence[str]],
    missing_targets: Sequence[str],
    vocab: Sequence[str],
    label_tids: Dict[str, int],
) -> Dict[str, Any]:
    """Score forced-continuation greedy Top-1, unseen-masked Top-1/Top-3, target probability, and margin."""
    lps = F.log_softmax(logits_cpu, dim=-1)
    v2i = {lab: idx for idx, lab in enumerate(vocab)}
    tids = [label_tids[lab] for lab in vocab]

    greedy_t1 = unseen_t1 = unseen_t3 = 0
    probs, margins, ranks = [], [], []
    for i, (pref, tgt) in enumerate(zip(prefixes, missing_targets)):
        ti = v2i[tgt]
        greedy_t1 += int(int(torch.argmax(logits_cpu[i]).item()) == label_tids[tgt])
        sub_lg = logits_cpu[i, tids].numpy()
        sub_p = torch.exp(lps[i, tids]).numpy()
        probs.append(float(sub_p[ti]))

        masked = sub_lg.copy()
        for emitted in pref:
            if emitted in v2i:
                masked[v2i[emitted]] = -1e9
        rk = int(np.where(np.argsort(-masked) == ti)[0][0]) + 1
        ranks.append(rk)
        unseen_t1 += int(rk == 1)
        unseen_t3 += int(rk <= 3)

        best_comp = float(np.max([masked[k] for k in range(len(vocab)) if k != ti]))
        margins.append(float(sub_lg[ti] - best_comp))

    n = max(1, len(missing_targets))
    return {
        "n": len(missing_targets),
        "greedy_top1": round(100.0 * greedy_t1 / n, 2),
        "unseen_top1": round(100.0 * unseen_t1 / n, 2),
        "unseen_top3": round(100.0 * unseen_t3 / n, 2),
        "mean_prob": round(100.0 * float(np.mean(probs)), 2),
        "mean_rank": round(float(np.mean(ranks)), 2),
        "mean_margin": round(float(np.mean(margins)), 2),
    }
