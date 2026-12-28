#!/usr/bin/env python3
"""Train a LoRA set parser on SemEval-2018 Task 1c or MixATIS under any fixed/random label ordering.

Examples:
  python scripts/run_train.py --benchmark semeval --ordering canonical --model meta-llama/Llama-3.1-8B-Instruct --output-dir outputs/semeval_canonical_s42
  python scripts/run_train.py --benchmark semeval --ordering pi_rand2 --model meta-llama/Llama-3.1-8B-Instruct --output-dir outputs/semeval_pi_rand2_s42
  python scripts/run_train.py --benchmark semeval --ordering pi_rand1 --heldout-zero-cooc --output-dir outputs/semeval_heldout_pi_rand1
  python scripts/run_train.py --benchmark mixatis --ordering random_order --datasets-dir datasets --model Qwen/Qwen2.5-7B-Instruct --output-dir outputs/mixatis_qwen_random_s42
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lockout.train_lora import train_set_parser


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", required=True, choices=["semeval", "mixatis"])
    p.add_argument(
        "--ordering",
        required=True,
        choices=["canonical", "reverse", "pi_rand1", "pi_rand2", "random_order"],
    )
    p.add_argument("--model", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--datasets-dir", type=Path, default=ROOT / "datasets")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--global-batch-size", type=int, default=32)
    p.add_argument("--micro-batch-size", type=int, default=8)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--heldout-zero-cooc", action="store_true", help="Remove 6 held-out pairs from SemEval train.")
    p.add_argument("--balanced-k", action="store_true", help="Balanced-K resampling on MixATIS.")
    args = p.parse_args()

    manifest = train_set_parser(
        benchmark=args.benchmark,
        ordering=args.ordering,
        model_name_or_path=args.model,
        output_dir=args.output_dir,
        datasets_dir=args.datasets_dir,
        seed=args.seed,
        epochs=args.epochs,
        lr=args.lr,
        global_batch_size=args.global_batch_size,
        micro_batch_size=args.micro_batch_size,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        heldout_zero_cooc=args.heldout_zero_cooc,
        balanced_k=args.balanced_k,
    )
    print("Training complete:", manifest)


if __name__ == "__main__":
    main()
