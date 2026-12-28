# When Generative Set Parsers Stop Too Early: Order-Coupled Recovery Lockout and Early-Adapter Localization in Fine-Tuned LLMs

Code, diagnostic scripts, figure generators, and LaTeX sources for **ICML 2026** submission:
*When Generative Set Parsers Stop Too Early: Order-Coupled Recovery Lockout and Early-Adapter Localization in Fine-Tuned LLMs*.

## Overview

Autoregressive LLMs fine-tuned to emit unordered label sets as sorted JSON lists frequently omit valid labels and close the list prematurely. By separating three stages—**initial omission**, the **Site A stop boundary** (`]` vs. `,`), and **Site B forced continuation** (`,"` → next label)—across structured multi-intent SLU (`MixATIS → BlendATIS`) and natural multi-label emotion classification (`SemEval-2018 Task 1c`) on `Llama-3.1-8B-Instruct` and `Qwen2.5-7B-Instruct`, we establish:

1. **Order-Coupled Recovery Lockout:** Alphabetical (`A→Z`), reverse (`Z→A`), and two arbitrary fixed permutations ($\pi_{\text{rand1}}$ and prompt-shuffled $\pi_{\text{rand2}}$) selectively suppress forced continuation of labels ranking earlier than the emitted prefix (0–13% recovery on SemEval vs. 70–83% for later-ranked omissions).
2. **Readout Misalignment & Early-MLP Localization:** Final-layer linear probes still decode 47.1% Top-1 (82.8% Top-3) of locked-out labels despite 0.0% frozen output-projection readout. Multi-seed LoRA block swaps, sublayer splits, and cross-order residual patching show early MLP adapters (layers 0–11) produce the largest isolated unlocking effect (36.7% vs. 0.3% attention; 52.0% joint layers 0–11; 0.0% same-order cross-seed control), whereas transferring a new ordering rule requires early-to-mid adapters (layers 0–23 on Llama; layers 0–19 on 28-layer Qwen2.5).
3. **Randomization & Single-Pass Closing-Bracket Bias:** Per-epoch label-order randomization removes lockout, sharpens rank-stratified stop-gate AUROC (+0.148 on BlendATIS), and amplifies a single-pass closing-bracket bias ($z'_{\text{stop}} = z_{\text{stop}} + \beta$, $\beta < 0$), lifting BlendATIS $K{=}3$ by +10–14 points over Canonical's best $\beta$ at $<1.2\%$ over-prediction and expanding the single-pass SemEval Macro-F1 vs. Jaccard frontier.

## Repository Structure

```text
.
├── paper/
│   ├── main_icml.tex                      # ICML 2026 manuscript (8 main pages)
│   ├── appendix.tex                       # Full diagnostic, causal, probing, and SFT tables
│   ├── references.bib                     # BibTeX bibliography
│   ├── icml2026.sty / icml2026.bst        # ICML 2026 style files
│   ├── build_icml.py                      # Reproducible Tectonic build + 8-page verification
│   ├── icml-draft.pdf                     # Compiled 15-page PDF (8 main + Impact/Refs/App.)
│   ├── icml-draft-overleaf.zip            # Self-contained Overleaf upload package
│   └── figures/
│       ├── fig1_mechanism_overview.pdf
│       ├── fig2_causal_mechanisms.pdf
│       ├── fig3_sft_and_layers.pdf
│       ├── fig4_single_model_remedy.pdf
│       ├── generate_fig1_mechanism.py
│       ├── generate_fig2_causal.py
│       └── generate_fig34_dynamics_remedy.py
├── scripts/
│   ├── run_causal_localization_and_semeval.py   # LoRA swaps, sublayer splits, patching, steering, SemEval
│   ├── run_mechanistic_probing_and_decoding.py  # SLU probing, selectivity, stop-gate AUROC, beta sweeps
│   └── run_qwen_prestop_and_bias.py             # Cross-backbone Qwen2.5-7B replication
├── results/
│   └── slu_premature_stopping_and_decoding.json # Saved SLU diagnostic & decoding sweep metrics
└── requirements.txt
```

## Building the Paper & Regenerating Figures

```bash
# Regenerate all vector figures (CPU-only)
python paper/figures/generate_fig1_mechanism.py
python paper/figures/generate_fig2_causal.py
python paper/figures/generate_fig34_dynamics_remedy.py

# Compile ICML PDF and Overleaf ZIP (enforces <= 8 main pages, 0 overfull hboxes)
cd paper && python build_icml.py --offline
```

## Environment

```bash
pip install -r requirements.txt
```

Training and causal intervention scripts target a single `bfloat16`-capable CUDA GPU (tested on `1× NVIDIA A100-40GB`) with `meta-llama/Llama-3.1-8B-Instruct` and `Qwen/Qwen2.5-7B-Instruct`.
