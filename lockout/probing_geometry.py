"""Linear probing, shared-prefix Hewitt-Liang selectivity controls, Linear CKA, and Orthogonal Procrustes."""
from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch


@torch.inference_mode()
def extract_hidden_states(
    model: Any,
    tokenizer: Any,
    token_id_seqs: Sequence[Sequence[int]],
    layers: Sequence[int],
    device: torch.device,
    batch_size: int = 32,
) -> Dict[int, np.ndarray]:
    """Extract final-position hidden states at requested layer indices (0 = embedding, L = block L)."""
    base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    out: Dict[int, List[np.ndarray]] = {l: [] for l in layers}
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
            hs = base_model.model(
                input_ids=ii, attention_mask=am, output_hidden_states=True, use_cache=False
            ).hidden_states
        for l in layers:
            vec = torch.stack([hs[l][bi, pos] for bi, pos in enumerate(last_pos)], dim=0)
            out[l].append(vec.float().cpu().numpy())
    return {l: np.concatenate(v, axis=0) for l, v in out.items()}


def fit_and_eval_masked_probe(
    X_train: np.ndarray,
    y_train: Sequence[int],
    X_test: np.ndarray,
    y_test: Sequence[int],
    test_emitted_indices: Sequence[Sequence[int]],
    num_classes: int,
    C: float = 0.1,
) -> Dict[str, float]:
    """Fit standardized multinomial L2 logistic probe and mask already-emitted prefix classes to -inf."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train)
    Xte = scaler.transform(X_test)
    clf = LogisticRegression(C=C, max_iter=500, random_state=42)
    clf.fit(Xtr, np.asarray(y_train, dtype=int))

    full_scores = np.full((len(Xte), num_classes), -1e9, dtype=float)
    raw_dec = clf.decision_function(Xte)
    if raw_dec.ndim == 1:
        raw_dec = np.stack([-raw_dec, raw_dec], axis=1)
    for col_idx, cls_id in enumerate(clf.classes_):
        full_scores[:, int(cls_id)] = raw_dec[:, col_idx]

    t1 = t3 = 0
    for i, (yt, emitted) in enumerate(zip(y_test, test_emitted_indices)):
        sc = full_scores[i].copy()
        for e in emitted:
            sc[int(e)] = -1e9
        order = np.argsort(-sc)
        t1 += int(order[0] == yt)
        t3 += int(yt in order[:3])
    n = max(1, len(y_test))
    return {"top1": round(100.0 * t1 / n, 2), "top3": round(100.0 * t3 / n, 2)}


def shared_prefix_selectivity_control(
    X_train: np.ndarray,
    train_prefixes: Sequence[Sequence[str]],
    X_test: np.ndarray,
    test_prefixes: Sequence[Sequence[str]],
    num_classes: int,
    C: float = 0.1,
    seed: int = 42,
) -> float:
    """Shared-prefix-pair Hewitt-Liang control: assign each ordered prefix pair a deterministic random class."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    def pair_to_rand_class(pref: Sequence[str]) -> int:
        key = f"{seed}|" + "|".join(pref)
        return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) % num_classes

    y_tr_ctrl = [pair_to_rand_class(p) for p in train_prefixes]
    y_te_ctrl = [pair_to_rand_class(p) for p in test_prefixes]
    scaler = StandardScaler()
    clf = LogisticRegression(C=C, max_iter=500, random_state=seed)
    clf.fit(scaler.fit_transform(X_train), np.asarray(y_tr_ctrl, dtype=int))
    preds = clf.predict(scaler.transform(X_test))
    return round(100.0 * float(np.mean(preds == np.asarray(y_te_ctrl, dtype=int))), 2)


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Compute unbiased-centered Linear CKA (Kornblith et al., 2019) between representation matrices X, Y."""
    Xc = np.asarray(X, dtype=np.float64) - np.mean(X, axis=0, keepdims=True)
    Yc = np.asarray(Y, dtype=np.float64) - np.mean(Y, axis=0, keepdims=True)
    num = np.linalg.norm(Xc.T @ Yc, ord="fro") ** 2
    den = np.linalg.norm(Xc.T @ Xc, ord="fro") * np.linalg.norm(Yc.T @ Yc, ord="fro")
    return float(num / max(den, 1e-12))


def fit_orthogonal_procrustes(X_source: np.ndarray, X_target: np.ndarray) -> np.ndarray:
    """Fit orthogonal map R* = argmin_{R in O(d)} ||X_source R - X_target||_F via SVD on training states."""
    A = np.asarray(X_source, dtype=np.float64)
    B = np.asarray(X_target, dtype=np.float64)
    U, _, Vt = np.linalg.svd(A.T @ B, full_matrices=False)
    return (U @ Vt).astype(np.float32)


def eval_pos0_multilabel_transfer(
    X_canon_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_canon_te: np.ndarray,
    X_rand_tr: np.ndarray,
    X_rand_te: np.ndarray,
    Y_te: np.ndarray,
    C: float = 1.0,
) -> Dict[str, float]:
    """Evaluate Pos-0 Exact-3 transfer: C->C, raw C->R, and train-fit Procrustes-aligned C->R + CKA."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.preprocessing import StandardScaler

    sc_c = StandardScaler().fit(X_canon_tr)
    sc_r = StandardScaler().fit(X_rand_tr)
    Hc_tr, Hc_te = sc_c.transform(X_canon_tr), sc_c.transform(X_canon_te)
    Hr_tr, Hr_te = sc_r.transform(X_rand_tr), sc_r.transform(X_rand_te)

    clf = OneVsRestClassifier(LogisticRegression(C=C, max_iter=500, random_state=42))
    clf.fit(Hc_tr, Y_tr)

    def exact3_acc(H: np.ndarray) -> float:
        scores = clf.decision_function(H)
        hits = [
            int(set(np.argsort(-scores[i])[:3].tolist()) == set(np.where(Y_te[i] == 1)[0].tolist()))
            for i in range(len(H))
        ]
        return round(100.0 * float(np.mean(hits)), 2)

    R_star = fit_orthogonal_procrustes(Hr_tr, Hc_tr)
    return {
        "linear_cka": round(linear_cka(X_canon_te, X_rand_te), 4),
        "c_to_c_exact3": exact3_acc(Hc_te),
        "c_to_r_raw_exact3": exact3_acc(Hr_te),
        "c_to_r_procrustes_exact3": exact3_acc(Hr_te @ R_star),
    }
