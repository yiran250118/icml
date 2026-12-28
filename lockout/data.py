"""Dataset loaders, verbatim prompts, fixed/random label orderings, and evaluation metrics."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest

# SemEval-2018 Task 1c 11 emotion labels (alphabetical canonical order)
EMOTIONS: List[str] = [
    "anger", "anticipation", "disgust", "fear", "joy",
    "love", "optimism", "pessimism", "sadness", "surprise", "trust",
]
EMO_SET = set(EMOTIONS)
EMO_TO_IDX = {e: i for i, e in enumerate(EMOTIONS)}

# Two arbitrary fixed permutations used in Table 1 & Figure 2a
PI_RAND1: List[str] = [
    "trust", "fear", "joy", "anger", "surprise", "sadness",
    "anticipation", "love", "disgust", "optimism", "pessimism",
]
PI_RAND2: List[str] = [
    "pessimism", "love", "anger", "optimism", "trust", "disgust",
    "anticipation", "fear", "surprise", "joy", "sadness",
]

# Six non-adjacent held-out pairs (A, C) with A <_pi_rand1 C for zero-co-occurrence transitivity
HELD_OUT_PAIRS_PI_RAND1: List[Tuple[str, str]] = [
    ("trust", "joy"),
    ("fear", "anger"),
    ("joy", "sadness"),
    ("anger", "anticipation"),
    ("sadness", "disgust"),
    ("anticipation", "optimism"),
]

SEMEVAL_SYSTEM_PROMPT = (
    "Classify all emotions expressed in the tweet. "
    "Allowed emotions: anger, anticipation, disgust, fear, joy, love, optimism, pessimism, sadness, surprise, trust. "
    'Respond ONLY with compact JSON: {"labels":[...]}.'
)

SLU_SYSTEM_PROMPT = (
    "Identify every intent and slot using the dataset's label names. "
    "Return only a JSON object with keys slots and intents, in that order. "
    "intents is a list of distinct intent labels. "
    "slots is a list of [text,occurrence,entity,role] records in left-to-right source order. "
    "Copy text exactly from the utterance. "
    "occurrence is the ONE-BASED index of that exact contiguous word sequence, "
    "counting all occurrences from left to right including unlabeled ones. "
    "Use 1 for unique text. No duplicate or overlapping slots. No explanations. "
    "entity is the final component of the slot label; role is its preceding prefix, without the final dot. "
    "Use an empty string for a label with no prefix. "
    "Only use entity and role pairs from the dataset labels."
)


# ---------------------------------------------------------------------------
# Label Orderings & Prompts
# ---------------------------------------------------------------------------

def get_order_rank_map(ordering: str, vocab: Optional[Sequence[str]] = None) -> Dict[str, int]:
    """Return rank map for a fixed total order (smaller rank appears earlier)."""
    if ordering == "canonical":
        items = sorted(vocab) if vocab is not None else list(EMOTIONS)
        return {lab: i for i, lab in enumerate(items)}
    if ordering == "reverse":
        items = sorted(vocab, reverse=True) if vocab is not None else list(reversed(EMOTIONS))
        return {lab: i for i, lab in enumerate(items)}
    if ordering == "pi_rand1":
        return {lab: i for i, lab in enumerate(PI_RAND1)}
    if ordering == "pi_rand2":
        return {lab: i for i, lab in enumerate(PI_RAND2)}
    raise ValueError(f"Unsupported fixed ordering: {ordering}")


def order_labels(
    labels: Sequence[str],
    ordering: str,
    rng: Optional[random.Random] = None,
    vocab: Optional[Sequence[str]] = None,
) -> List[str]:
    """Serialize an unordered label set under canonical, reverse, pi_rand1, pi_rand2, or random_order."""
    uniq = list(dict.fromkeys(labels))
    if ordering == "random_order":
        out = list(uniq)
        (rng or random).shuffle(out)
        return out
    rank = get_order_rank_map(ordering, vocab=vocab or uniq)
    return sorted(uniq, key=lambda x: rank.get(x, 10**9))


def format_semeval_prompt(tokenizer: Any, tweet: str, tweet_id: Optional[str] = None, shuffle_prompt: bool = False) -> str:
    """Format verbatim SemEval-2018 chat prompt; optionally shuffle allowed emotions per tweet ID (pi_rand2)."""
    if shuffle_prompt:
        seed_int = int(hashlib.sha256(str(tweet_id or tweet).encode("utf-8")).hexdigest()[:8], 16)
        emos = list(EMOTIONS)
        random.Random(seed_int).shuffle(emos)
        sys_msg = (
            "Classify all emotions expressed in the tweet. "
            f"Allowed emotions: {', '.join(emos)}. "
            'Respond ONLY with compact JSON: {"labels":[...]}.'
        )
    else:
        sys_msg = SEMEVAL_SYSTEM_PROMPT
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": str(tweet)}],
        tokenize=False,
        add_generation_prompt=True,
    )


def format_slu_prompt(tokenizer: Any, tokens: Sequence[str]) -> str:
    """Format verbatim Slots-First JSON SLU chat prompt."""
    utt = " ".join(tokens)
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": SLU_SYSTEM_PROMPT}, {"role": "user", "content": f"Utterance: {utt}"}],
        tokenize=False,
        add_generation_prompt=True,
    )


def bio_tags_to_slots_records(tokens: Sequence[str], bio_tags: Sequence[str]) -> List[List[Any]]:
    """Convert word-level BIO tags to canonical left-to-right [text, occ, entity, role] records."""
    spans: List[Tuple[int, int, str]] = []
    i = 0
    n = len(tokens)
    while i < n:
        tag = bio_tags[i]
        if tag.startswith("B-"):
            stype = tag[2:]
            j = i + 1
            while j < n and bio_tags[j] == f"I-{stype}":
                j += 1
            spans.append((i, j, stype))
            i = j
        else:
            i += 1

    records: List[List[Any]] = []
    for s, e, stype in spans:
        span_toks = list(tokens[s:e])
        span_len = e - s
        occ = 0
        for pos in range(0, s + 1):
            if list(tokens[pos:pos + span_len]) == span_toks:
                occ += 1
        if "." in stype:
            role, entity = stype.rsplit(".", 1)
        else:
            role, entity = "", stype
        records.append([" ".join(span_toks), occ, entity, role])
    return records


def format_slu_target_json(tokens: Sequence[str], bio_tags: Sequence[str], ordered_intents: Sequence[str]) -> str:
    """Serialize Slots-First compact JSON target with given intent ordering."""
    slots = bio_tags_to_slots_records(tokens, bio_tags)
    return json.dumps({"slots": slots, "intents": list(ordered_intents)}, ensure_ascii=False, separators=(",", ":"))


def format_semeval_target_json(ordered_emotions: Sequence[str]) -> str:
    return json.dumps({"labels": list(ordered_emotions)}, ensure_ascii=False, separators=(",", ":"))


# ---------------------------------------------------------------------------
# Dataset Loaders
# ---------------------------------------------------------------------------

def load_semeval_splits() -> Dict[str, List[Dict[str, Any]]]:
    """Load official SemEval-2018 Task 1c English splits via HuggingFace Parquet mirror."""
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    splits: Dict[str, List[Dict[str, Any]]] = {}
    for sp in ("train", "validation", "test"):
        fp = hf_hub_download(
            "SemEvalWorkshop/sem_eval_2018_task_1",
            f"subtask5.english/{sp}/0000.parquet",
            repo_type="dataset",
            revision="refs/convert/parquet",
        )
        rows = []
        for r in pq.read_table(fp).to_pylist():
            rows.append({
                "id": str(r["ID"]),
                "tweet": str(r["Tweet"]),
                "emotions": [e for e in EMOTIONS if bool(r[e])],
            })
        splits[sp] = rows
    return splits


def build_semeval_heldout_split(
    train_rows: Sequence[Dict[str, Any]],
    held_out_pairs: Sequence[Tuple[str, str]] = HELD_OUT_PAIRS_PI_RAND1,
) -> Tuple[List[Dict[str, Any]], int]:
    """Remove all training tweets containing any held-out pair (A, C), retaining bridging pairs."""
    kept: List[Dict[str, Any]] = []
    removed = 0
    for r in train_rows:
        eset = set(r["emotions"])
        if any(a in eset and c in eset for a, c in held_out_pairs):
            removed += 1
        else:
            kept.append(dict(r))
    return kept, removed


def load_mixatis_splits(datasets_dir: Path | str) -> Tuple[Dict[str, List[Dict[str, Any]]], List[str]]:
    """Load MixATIS train/dev/test and BlendATIS OOD splits from local datasets directory."""
    ds_root = Path(datasets_dir)
    splits: Dict[str, List[Dict[str, Any]]] = {}
    vocab_set = set()

    for sp in ("train", "dev", "test"):
        fp = ds_root / "MixATIS_clean" / f"{sp}.json.gz"
        with gzip.open(fp, "rt", encoding="utf-8") as f:
            raw = json.load(f)
        rows = []
        for idx, r in enumerate(raw):
            toks = str(r["utterance"]).strip().split()
            bio = str(r["slots"]).strip().split()
            intents = sorted(set(x.strip() for x in str(r["intent(s)"]).split("#") if x.strip()))
            if sp == "train":
                vocab_set.update(intents)
            rows.append({
                "id": f"mixatis_{sp}_{idx}",
                "tokens": toks,
                "bio_tags": bio,
                "intents": intents,
            })
        splits[sp] = rows

    blend_fp = ds_root / "blind_data" / "mixatis_blendx.jsonl"
    if blend_fp.exists():
        b_rows = []
        with blend_fp.open("r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                b_rows.append({
                    "id": str(obj["id"]),
                    "tokens": list(obj["tokens"]),
                    "bio_tags": ["O"] * len(obj["tokens"]),
                    "intents": sorted(set(obj["intents"])),
                    "zero_overlap": bool(obj.get("zero_overlap", False)),
                    "in_vocab": bool(obj.get("in_vocab", True)),
                })
        splits["blendatis"] = b_rows

    return splits, sorted(vocab_set)


def resample_balanced_k(train_rows: Sequence[Dict[str, Any]], seed: int = 42) -> List[Dict[str, Any]]:
    """Balanced-K resampling matching K=2 and K=3 intent-count frequencies on MixATIS."""
    rng = random.Random(seed)
    by_k: Dict[int, List[Dict[str, Any]]] = {}
    for r in train_rows:
        by_k.setdefault(len(set(r["intents"])), []).append(r)
    target = max(len(v) for v in by_k.values())
    out: List[Dict[str, Any]] = []
    for k in sorted(by_k):
        pool = by_k[k]
        if len(pool) >= target:
            out.extend(pool)
        else:
            out.extend(pool)
            out.extend(rng.choices(pool, k=target - len(pool)))
    rng.shuffle(out)
    return out


# ---------------------------------------------------------------------------
# Output Parsing & Metrics
# ---------------------------------------------------------------------------

def parse_semeval_output(raw: str) -> Tuple[List[str], bool]:
    """Parse SemEval JSON output -> (deduplicated valid emotions, is_valid_json)."""
    try:
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and isinstance(obj.get("labels"), list):
                return list(dict.fromkeys(x for x in obj["labels"] if x in EMO_SET)), True
    except Exception:
        pass
    m2 = re.search(r'"labels"\s*:\s*\[([^\]]*)\]', raw)
    if m2:
        return list(dict.fromkeys(x for x in re.findall(r'"([^"]+)"', m2.group(1)) if x in EMO_SET)), False
    return [], False


def parse_slu_output(raw: str, valid_intents: Optional[Sequence[str]] = None) -> Tuple[List[str], List[List[Any]], bool]:
    """Parse Slots-First JSON output -> (intents, slots, is_valid_json)."""
    vset = set(valid_intents) if valid_intents is not None else None
    try:
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and isinstance(obj.get("intents"), list):
                intents = [str(x) for x in obj["intents"] if vset is None or str(x) in vset]
                slots = obj.get("slots", []) if isinstance(obj.get("slots"), list) else []
                return list(dict.fromkeys(intents)), slots, True
    except Exception:
        pass
    return [], [], False


def semeval_metrics(rows: Sequence[Dict[str, Any]], preds: Sequence[Sequence[str]]) -> Dict[str, Any]:
    """Compute SemEval Jaccard, Exact EM, K>=3 EM, Macro-F1, Micro-F1, K<=2 over-prediction, mean K."""
    n = len(rows)
    yt = np.zeros((n, len(EMOTIONS)), dtype=int)
    yp = np.zeros((n, len(EMOTIONS)), dtype=int)
    jaccs, ems, k3_ems, k2_ovs, lens = [], [], [], [], []
    for i, (r, p) in enumerate(zip(rows, preds)):
        g, pr = set(r["emotions"]), set(p)
        for e in g:
            yt[i, EMO_TO_IDX[e]] = 1
        for e in pr:
            yp[i, EMO_TO_IDX[e]] = 1
        u = len(g | pr)
        jaccs.append(1.0 if u == 0 else len(g & pr) / u)
        em = float(g == pr)
        ems.append(em)
        lens.append(len(pr))
        if len(g) >= 3:
            k3_ems.append(em)
        if len(g) <= 2:
            k2_ovs.append(float(len(pr) > len(g)))
    # Pure-NumPy macro/micro precision, recall, F1 (identical to sklearn zero_division=0)
    tp = np.sum((yt == 1) & (yp == 1), axis=0).astype(float)
    fp = np.sum((yt == 0) & (yp == 1), axis=0).astype(float)
    fn = np.sum((yt == 1) & (yp == 0), axis=0).astype(float)
    prec_c = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    rec_c = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1_c = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp), where=(2 * tp + fp + fn) > 0)
    tp_all, fp_all, fn_all = float(tp.sum()), float(fp.sum()), float(fn.sum())
    micro_f1 = (2.0 * tp_all / (2.0 * tp_all + fp_all + fn_all)) if (2.0 * tp_all + fp_all + fn_all) > 0 else 0.0
    return {
        "n": n,
        "jaccard": round(100.0 * float(np.mean(jaccs)), 2),
        "exact_em": round(100.0 * float(np.mean(ems)), 2),
        "k3_em": round(100.0 * float(np.mean(k3_ems)), 2) if k3_ems else 0.0,
        "macro_f1": round(100.0 * float(np.mean(f1_c)), 2),
        "micro_f1": round(100.0 * micro_f1, 2),
        "macro_p": round(100.0 * float(np.mean(prec_c)), 2),
        "macro_r": round(100.0 * float(np.mean(rec_c)), 2),
        "k2_over_pred": round(100.0 * float(np.mean(k2_ovs)), 2) if k2_ovs else 0.0,
        "mean_k": round(float(np.mean(lens)), 3),
    }


def slu_intent_metrics(rows: Sequence[Dict[str, Any]], preds: Sequence[Sequence[str]]) -> Dict[str, Any]:
    """Compute multi-intent accuracy, K=2/K=3 accuracy, premature-stop share, and K<=2 over-prediction."""
    exact, k2_hits, k3_hits, k2_ovs = [], [], [], []
    k3_err = k3_prem = 0
    for r, p in zip(rows, preds):
        g, pr = set(r["intents"]), set(p)
        ok = int(g == pr)
        exact.append(ok)
        if len(g) == 2:
            k2_hits.append(ok)
        if len(g) <= 2:
            k2_ovs.append(int(len(pr) > len(g)))
        if len(g) == 3:
            k3_hits.append(ok)
            if not ok:
                k3_err += 1
                if len(pr) == 2 and pr < g:
                    k3_prem += 1
    return {
        "n": len(rows),
        "intent_acc": round(100.0 * float(np.mean(exact)), 2) if exact else 0.0,
        "k2_acc": round(100.0 * float(np.mean(k2_hits)), 2) if k2_hits else None,
        "k3_acc": round(100.0 * float(np.mean(k3_hits)), 2) if k3_hits else None,
        "k3_premature_share": round(100.0 * k3_prem / k3_err, 1) if k3_err else 0.0,
        "k2_over_pred": round(100.0 * float(np.mean(k2_ovs)), 2) if k2_ovs else 0.0,
    }


def exact_mcnemar(a_hits: Sequence[int], b_hits: Sequence[int]) -> Dict[str, Any]:
    a = np.asarray(a_hits, dtype=int)
    b = np.asarray(b_hits, dtype=int)
    w = int(np.sum((a == 1) & (b == 0)))
    l = int(np.sum((a == 0) & (b == 1)))
    p = float(binomtest(min(w, l), w + l, 0.5, alternative="two-sided").pvalue) if (w + l) > 0 else 1.0
    return {"win": w, "loss": l, "p_value": p}


def cluster_bootstrap_ci(group_scores: Sequence[float], n_boot: int = 1000, seed: int = 42) -> List[float]:
    """1,000-resample utterance-level cluster bootstrap 95% CI (percentages)."""
    arr = np.asarray(group_scores, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(arr)
    means = np.sort([float(np.mean(arr[rng.integers(0, n, n)])) for _ in range(n_boot)])
    return [round(100.0 * float(means[int(0.025 * n_boot)]), 1), round(100.0 * float(means[int(0.975 * n_boot)]), 1)]
