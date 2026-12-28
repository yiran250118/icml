# When Generative Set Parsers Stop Too Early: Order-Coupled Recovery Lockout and Early-Adapter Localization in Fine-Tuned LLMs

Self-contained PyTorch implementation, causal localization suite, datasets, figure generators, and **ICML 2026** LaTeX sources for:
*When Generative Set Parsers Stop Too Early: Order-Coupled Recovery Lockout and Early-Adapter Localization in Fine-Tuned LLMs*.

## Overview

Autoregressive LLMs fine-tuned to emit unordered label sets as sorted JSON lists frequently omit valid labels and close the list prematurely. Separating **initial omission**, the **Site A stop boundary** (`]` vs. `,`), and **Site B forced continuation** (`,"` → next label) across structured SLU (`MixATIS → BlendATIS`) and natural emotion classification (`SemEval-2018 Task 1c`) on `Llama-3.1-8B-Instruct` and `Qwen2.5-7B-Instruct`, we establish:

1. **Order-Coupled Recovery Lockout (Table 1):** Alphabetical (`A→Z`), reverse (`Z→A`), and two arbitrary fixed permutations ($\pi_{\text{rand1}}$, prompt-shuffled $\pi_{\text{rand2}}$) selectively lock out forced continuation of earlier-ranked omissions (0–13% on SemEval vs. 70–83% for later-ranked omissions).
2. **Readout Misalignment & Early-MLP Localization (Table 2, Figure 2):** Final-layer linear probes decode 47.1% Top-1 (82.8% Top-3) of locked-out labels despite 0.0% frozen output-projection readout. Multi-seed LoRA swaps, sublayer splits, and residual activation patching localize isolated unlocking to early MLP adapters (layers 0–11: 36.7% MLP vs. 0.3% attention; 52.0% joint layers 0–11; 0.0% same-order cross-seed control), while shifting the ordering rule requires early-to-mid adapters (layers 0–23 on Llama; 0–19 on 28-layer Qwen2.5).
3. **Per-Epoch Randomization & Single-Pass Closing-Bracket Bias (Tables 3–4, Figures 3–4):** Uniformly randomizing target order per epoch removes lockout, sharpens rank-stratified stop-gate AUROC (+0.148 on BlendATIS), and enables single-pass closing-bracket bias ($z'_{\text{stop}} = z_{\text{stop}} + \beta$, $\beta < 0$), lifting BlendATIS $K{=}3$ by +10–14 points over Canonical's best $\beta$ at $<1.2\%$ over-prediction.

## Repository Structure

```text
.
├── lockout/                                # Standalone reproduction library (zero external repo deps)
│   ├── data.py                             # SemEval-2018 & MixATIS/BlendATIS loaders, prompts, orderings, metrics
│   ├── train_lora.py                       # Unified rank-16 LoRA SFT recipe (frozen base + output projection)
│   ├── diagnostics.py                      # Site-A BPE stop boundary, rank-stratified AUROC, Site-B recovery
│   ├── causal_interventions.py             # LoRA block/sublayer swaps, residual patching, Logit-Lens, 2x2 steering
│   ├── probing_geometry.py                 # Masked linear probes, shared-prefix Hewitt-Liang control, CKA & Procrustes
│   └── decoding.py                         # Single-pass closing-bracket bias processor, Dev beta selection, SC5, Beam-4
├── datasets/
│   ├── MixATIS_clean/                      # MixATIS train / dev / test splits (.json.gz)
│   └── blind_data/                         # BlendATIS phrasing-shift & unseen two-clause holdouts (.jsonl)
├── scripts/
│   ├── verify_offline.py                   # CPU-only smoke test verifying loaders, math, CKA/Procrustes, subspace controls
│   ├── run_train.py                        # CLI: train LoRA adapters for any benchmark x ordering x backbone x seed
│   ├── run_diagnostics.py                  # CLI: reproduce Table 1 (stop-gate AUROC + forced-continuation lockout)
│   ├── run_causal_suite.py                 # CLI: reproduce Table 2 (LoRA block/sublayer swaps + residual patching)
│   ├── run_probing_and_geometry.py         # CLI: reproduce Table 3 & 12 (Pos-0 Linear CKA & Orthogonal Procrustes)
│   └── run_decoding_eval.py                # CLI: reproduce Table 4 (closing-bracket bias beta sweeps + SC5)
├── results/
│   └── slu_premature_stopping_and_decoding.json
├── paper/
│   ├── main_icml.tex / appendix.tex / references.bib / icml2026.sty / build_icml.py
│   ├── icml-draft.pdf                      # Compiled 15-page PDF (8 main + Impact/Refs/App.)
│   ├── icml-draft-overleaf.zip             # Self-contained Overleaf upload archive
│   └── figures/                            # Vector PDFs + figure generation scripts
└── requirements.txt
```

## Quick Verification (CPU-only, ~2s)

```bash
pip install -r requirements.txt
python scripts/verify_offline.py
```

## Reproducing Paper Experiments (Single `bfloat16` GPU, e.g. `A100-40GB`)

```bash
# 1. Train Canonical vs. Random-Order (or Reverse / pi_rand1 / pi_rand2 / Held-Out) LoRA adapters
python scripts/run_train.py --benchmark semeval --ordering canonical --seed 42 --output-dir outputs/se_canon_s42
python scripts/run_train.py --benchmark semeval --ordering random_order --seed 42 --output-dir outputs/se_rand_s42
python scripts/run_train.py --benchmark semeval --ordering pi_rand2 --seed 42 --output-dir outputs/se_pirand2_s42
python scripts/run_train.py --benchmark semeval --ordering pi_rand1 --heldout-zero-cooc --output-dir outputs/se_heldout_s42

# MixATIS -> BlendATIS (Llama-3.1-8B or Qwen2.5-7B)
python scripts/run_train.py --benchmark mixatis --ordering canonical --model meta-llama/Llama-3.1-8B-Instruct --output-dir outputs/atis_canon_s42
python scripts/run_train.py --benchmark mixatis --ordering random_order --model meta-llama/Llama-3.1-8B-Instruct --output-dir outputs/atis_rand_s42

# 2. Reproduce Table 1 (Site-A Stop-Gate AUROC + Site-B Forced-Continuation Lockout)
python scripts/run_diagnostics.py --adapter-dir outputs/se_canon_s42/lora --ref-ordering canonical --output-json results/diag_se_canon.json

# 3. Reproduce Table 2 (LoRA Block/Sublayer Swaps + Cross-Order Residual Patching)
python scripts/run_causal_suite.py --canon-adapter outputs/se_canon_s42/lora --donor-adapter outputs/se_rand_s42/lora --output-json results/causal_se.json

# 4. Reproduce Table 3 & 12 (Position-0 Linear CKA + Orthogonal Procrustes Transfer)
python scripts/run_probing_and_geometry.py --canon-adapter outputs/se_canon_s42/lora --rand-adapter outputs/se_rand_s42/lora --output-json results/pos0_se.json

# 5. Reproduce Table 4 (Single-Pass Closing-Bracket Bias Sweeps + SC5)
python scripts/run_decoding_eval.py --benchmark mixatis --adapter-dir outputs/atis_rand_s42/lora --betas 0,-2,-4,-6,-8 --output-json results/decode_atis_rand.json
python scripts/run_decoding_eval.py --benchmark semeval --adapter-dir outputs/se_rand_s42/lora --betas 0,-0.5,-1.0,-1.5 --run-sc5 --output-json results/decode_se_rand.json
```

## Regenerating Figures & Compiling the Paper

```bash
python paper/figures/generate_fig1_mechanism.py
python paper/figures/generate_fig2_causal.py
python paper/figures/generate_fig34_dynamics_remedy.py
cd paper && python build_icml.py --offline
```
