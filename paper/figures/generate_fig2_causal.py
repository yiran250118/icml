"""Generate Figure 2 (Causal Mechanisms on SemEval-2018 & Qwen2.5-7B) for ICML 2026."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = Path(__file__).resolve().parent

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
})

fig, (ax1, ax2, ax3) = plt.subplots(
    1, 3, figsize=(10.5, 2.95), dpi=300, gridspec_kw={"width_ratios": [1.10, 1.15, 1.08]}
)

# --- Panel (a): Arbitrary Fixed-Order Lockout, Prompt-Shuffled pi_rand2, & Held-Out Transitivity ---
cats = [
    "Canon.\n(A\u2192Z)",
    "Rev.\n[A\u2192Z ref]",
    "Fixed\n$\\pi_{\\mathrm{rand1}}$",
    "$\\pi_{\\mathrm{rand2}}$\n(Shuff.)",
    "Held-Out\n(K=2)",
    "Random\nOrder",
]
aft_v = [70.5, 0.0, 83.3, 72.7, 37.1, 66.4]
bef_v = [0.0, 33.7, 4.4, 12.6, 11.3, 69.1]
x = np.arange(len(cats))
w = 0.37
b1 = ax1.bar(x - w / 2, aft_v, width=w, color="#2563EB", edgecolor="#1E3A8A", lw=0.65, label="Later-ranked (A\u2192C)")
b2 = ax1.bar(x + w / 2, bef_v, width=w, color="#E07A5F", edgecolor="#9A3412", lw=0.65, label="Earlier-ranked (C\u2192A)")
for i, bar in enumerate(b1):
    h = bar.get_height()
    dx = -0.10 if i == 5 else 0.0
    dy = 3.2 if i == 5 else 1.8
    ax1.text(bar.get_x() + bar.get_width() / 2 + dx, h + dy, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0, color="#1E293B")
for i, bar in enumerate(b2):
    h = bar.get_height()
    dx = 0.11 if i == 5 else (0.06 if i == 4 else 0.0)
    ax1.text(bar.get_x() + bar.get_width() / 2 + dx, h + 1.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0, color="#1E293B")
ax1.axvline(3.5, color="#94A3B8", ls="--", lw=0.8, alpha=0.85)
ax1.axvline(4.5, color="#94A3B8", ls="--", lw=0.8, alpha=0.85)
ax1.annotate(
    "3.3\u00d7\n(K=2)", xy=(4 - w / 2, 44.0), xytext=(4.0, 67.0), ha="center", fontsize=7.5, fontweight="bold", color="#7C2D12",
    arrowprops=dict(arrowstyle="->", color="#7C2D12", lw=0.9),
)
ax1.set_title("(a) Arbitrary Orders & Zero-Co-Occur.", fontsize=9.4, fontweight="bold", pad=6)
ax1.set_ylabel("Forced Top-1 Recovery (%)", fontsize=8.9)
ax1.set_xticks(x)
ax1.set_xticklabels(cats, fontsize=7.3)
ax1.set_ylim(0, 122)
ax1.tick_params(axis="y", labelsize=8.1)
ax1.grid(axis="y", ls=":", alpha=0.45)
ax1.legend(loc="upper right", fontsize=7.0, frameon=True, framealpha=0.95, handlelength=1.1, borderpad=0.25)

# --- Panel (b): Two-Stage Cross-Order Residual Activation Patching (Layers 4-28) ---
layers = np.array([4, 8, 12, 16, 20, 24, 28])
rand_all = [0.0, 1.0, 51.6, 57.5, 59.4, 60.4, 59.4]
rand_last = [0.0, 0.0, 9.4, 53.9, 56.5, 59.4, 59.1]
pi_diff_all = [74.4, 64.4, 22.8, 7.8, -3.6, -9.3, -11.7]
pi_diff_last = [72.2, 71.2, 49.5, 21.4, -1.8, -8.5, -13.2]

l1, = ax2.plot(layers, rand_all, "o-", color="#059669", lw=1.7, ms=4.2, label="Rand.\u2192Canon. (All tok.)")
l2, = ax2.plot(layers, rand_last, "s--", color="#10B981", lw=1.5, ms=4.0, label="Rand.\u2192Canon. (Site B)")
ax2.set_ylabel("Unlocked Earlier-Ranked (%)", fontsize=8.6, color="#047857")
ax2.set_ylim(-6, 86)
ax2.tick_params(axis="y", labelsize=8.1, colors="#047857")
ax2.set_xlabel("Patched Residual Layer", fontsize=8.8)
ax2.set_xticks(layers)
ax2.set_xticklabels([f"{l}" for l in layers], fontsize=7.9)
ax2.grid(True, ls=":", alpha=0.45)

ax2r = ax2.twinx()
l3, = ax2r.plot(layers, pi_diff_all, "^-", color="#7C3AED", lw=1.7, ms=4.4, label="$\\pi_{\\mathrm{rand1}}$ Conflict $\\Delta$ (All)")
l4, = ax2r.plot(layers, pi_diff_last, "d:", color="#C026D3", lw=1.5, ms=4.0, label="$\\pi_{\\mathrm{rand1}}$ Conflict $\\Delta$ (Site B)")
ax2r.axhline(0, color="#64748B", ls="--", lw=0.8, alpha=0.7)
ax2r.set_ylabel("Conflict $\\Delta$ (pp)", fontsize=8.7, color="#6D28D9")
ax2r.set_ylim(-25, 104)
ax2r.tick_params(axis="y", labelsize=8.1, colors="#6D28D9")
ax2.annotate(
    "Split at layer 12\n(51.6 vs 9.4%)", xy=(12, 51.6), xytext=(11.8, 70.5), ha="center", fontsize=7.2, color="#047857", fontweight="bold",
    arrowprops=dict(arrowstyle="->", color="#047857", lw=0.9),
)
ax2r.annotate(
    "Sign flips\n(layers 16\u219220)", xy=(19.2, 0.0), xytext=(22.4, 31), ha="center", fontsize=7.2, color="#6D28D9", fontweight="bold",
    arrowprops=dict(arrowstyle="->", color="#6D28D9", lw=0.9),
)
ax2.set_title("(b) Residual Activation Patching", fontsize=9.4, fontweight="bold", pad=6)
lines = [l1, l2, l3, l4]
ax2.legend(lines, [l.get_label() for l in lines], loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize=7.0, frameon=True, framealpha=0.95, handlelength=1.4, columnspacing=0.8)

# --- Panel (c): Causal LoRA Controls (Same-Order=0%, Attn vs MLP, Qwen2.5 Cross-Arch) ---
lbls = ["Same-Ord.\nSeeds", "Late\n24\u201331", "0\u201311\nAttn", "0\u201311\nMLP", "0\u201311\nFull", "0\u201323\nFull"]
vals = [0.0, 0.16, 0.32, 36.69, 51.95, 58.60]
errs = [0.0, 0.16, 0.0, 0.0, 0.0, 1.46]
cols = ["#94A3B8", "#94A3B8", "#60A5FA", "#F59E0B", "#059669", "#047857"]
x3 = np.arange(len(lbls))
bars3 = ax3.bar(x3, vals, yerr=errs, capsize=2.8, width=0.58, color=cols, edgecolor="#1E293B", lw=0.7, error_kw={"lw": 1.0})
for bar, v in zip(bars3, vals):
    ax3.text(bar.get_x() + bar.get_width() / 2, v + 2.3, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1E293B")
ax3.axhline(57.3, color="#047857", ls="--", lw=0.9, alpha=0.75)
ax3.text(0.05, 59.5, "Full Random (2-seed: 57.3%)", fontsize=7.3, color="#047857")
ax3.text(
    0.5, 0.95, "Qwen2.5 (28L): 20\u201327 (51.4%) \u2192 0\u201319 (90.2%)", transform=ax3.transAxes, ha="center", va="top",
    fontsize=6.9, bbox=dict(boxstyle="round,pad=0.22", fc="#EFF6FF", ec="#3B82F6", lw=0.65), color="#1E40AF",
)
ax3.set_title("(c) LoRA Controls: Seed, Attn/MLP, Qwen", fontsize=9.4, fontweight="bold", pad=6)
ax3.set_ylabel("SemEval Earlier-Ranked (%)", fontsize=8.6)
ax3.set_xticks(x3)
ax3.set_xticklabels(lbls, fontsize=7.3)
ax3.set_ylim(0, 79)
ax3.tick_params(axis="y", labelsize=8.1)
ax3.grid(axis="y", ls=":", alpha=0.45)

fig.tight_layout(pad=0.55)
out = OUT_DIR / "fig2_causal_mechanisms.pdf"
fig.savefig(out, bbox_inches="tight")
fig.savefig(OUT_DIR / "fig2_causal_mechanisms.png", dpi=260, bbox_inches="tight")
print("Saved clean ICML Figure 2:", out)
