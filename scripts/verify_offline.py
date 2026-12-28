#!/usr/bin/env python3
"""Offline CPU smoke test verifying all core modules in lockout/ (no GPU or HF download required)."""
from __future__ import annotations

from pathlib import Path
import random
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lockout.causal_interventions import decompose_unembedding_subspace
from lockout.data import (
    EMOTIONS,
    PI_RAND1,
    PI_RAND2,
    build_semeval_heldout_split,
    exact_mcnemar,
    format_slu_target_json,
    load_mixatis_splits,
    order_labels,
    parse_semeval_output,
    parse_slu_output,
    semeval_metrics,
    slu_intent_metrics,
)
from lockout.decoding import select_dev_beta, self_consistency_vote
from lockout.probing_geometry import (
    eval_pos0_multilabel_transfer,
    fit_orthogonal_procrustes,
    linear_cka,
    shared_prefix_selectivity_control,
)


def main() -> None:
    # 1. Verify MixATIS + BlendATIS local loaders
    splits, vocab = load_mixatis_splits(ROOT / "datasets")
    assert len(splits["train"]) == 13162 and len(splits["dev"]) == 759 and len(splits["test"]) == 828
    assert len(vocab) == 17
    blend_iv_k3 = [r for r in splits["blendatis"] if r["zero_overlap"] and r["in_vocab"] and len(r["intents"]) == 3]
    assert len(blend_iv_k3) == 185, f"Expected 185 BlendATIS IV K=3, got {len(blend_iv_k3)}"
    r0 = splits["train"][0]
    js = format_slu_target_json(r0["tokens"], r0["bio_tags"], order_labels(r0["intents"], "canonical", vocab=vocab))
    p_int, _, ok = parse_slu_output(js, vocab)
    assert ok and set(p_int) == set(r0["intents"])

    # 2. Verify orderings & held-out zero-co-occurrence filter
    sample = ["optimism", "anger", "trust"]
    assert order_labels(sample, "canonical") == ["anger", "optimism", "trust"]
    assert order_labels(sample, "reverse") == ["trust", "optimism", "anger"]
    assert order_labels(sample, "pi_rand1") == ["trust", "anger", "optimism"]
    assert order_labels(sample, "pi_rand2") == ["anger", "optimism", "trust"]
    synth_rows = [{"id": "1", "emotions": ["trust", "joy"]}, {"id": "2", "emotions": ["trust", "fear"]}]
    kept, rem = build_semeval_heldout_split(synth_rows)
    assert rem == 1 and len(kept) == 1

    # 3. Verify unembedding subspace decomposition (orthogonality)
    rng = np.random.default_rng(42)
    U = rng.normal(size=(11, 64))
    v = rng.normal(size=(64,))
    proj, orth, frac = decompose_unembedding_subspace(v, U)
    assert 0.0 <= frac <= 1.0 and np.max(np.abs(U @ orth)) < 1e-5

    # 4. Verify Linear CKA, Orthogonal Procrustes, and shared-prefix selectivity control
    X = rng.normal(size=(80, 16))
    Q, _ = np.linalg.qr(rng.normal(size=(16, 16)))
    Y = X @ Q
    assert linear_cka(X, Y) > 0.9999
    R = fit_orthogonal_procrustes(X, Y)
    assert np.allclose(X @ R, Y, atol=1e-4)
    try:
        import sklearn  # noqa: F401
        Y_ml = (rng.uniform(size=(80, 6)) > 0.5).astype(int)
        res_p0 = eval_pos0_multilabel_transfer(X[:50], Y_ml[:50], X[50:], Y[:50], Y[50:], Y_ml[50:])
        assert res_p0["linear_cka"] > 0.999
        ctrl_acc = shared_prefix_selectivity_control(
            X[:50], [["a", "b"] if i % 2 == 0 else ["c", "d"] for i in range(50)],
            X[50:], [["a", "b"] if i % 2 == 0 else ["c", "d"] for i in range(30)],
            num_classes=5,
        )
        assert 0.0 <= ctrl_acc <= 100.0
    except ImportError:
        print("  (scikit-learn not installed locally; skipped LogisticRegression probe test)")

    # 5. Verify decoding helpers & stats
    assert select_dev_beta({0.0: 86.56, -2.0: 86.50, -6.0: 86.43, -8.0: 85.77}) == -6.0
    assert self_consistency_vote([[["joy", "love"]], [["joy"]], [["anger"]]], min_votes=2) == [["joy"]]
    assert exact_mcnemar([1, 1, 1, 0], [0, 0, 1, 1])["win"] == 2
    print("ALL OFFLINE VERIFICATION CHECKS PASSED (MixATIS=13162, BlendATIS IV K=3=185, lockout/* verified)!")


if __name__ == "__main__":
    main()
