"""Generate Figure 3 (Fixed-Cohort Two-Seed SFT Dynamics + STOP-vs-CONT Probing)
and Figure 4 (Single-Pass Stop-Penalty Pareto Frontiers) for Paper 1 (ACL).

Upgrades from Round-1 ACL review:
  - Fig 3c: cleaner spacing between Random (STOP) bar labels 79 / 78 (no crowding)
  - Fig 4b: non-overlapping red beta=0 / beta=-1.5 annotations, no unexplained '*' symbol
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

OUT_DIR = Path(__file__).resolve().parent

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.7,
    "xtick.color": "#1E1E1E",
    "ytick.color": "#1E1E1E",
    "text.color": "#111111",
    "axes.labelcolor": "#111111",
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
})

C_BLUE = "#3B6EA5"
C_CORAL = "#D95F4E"
C_TEAL = "#2F8F6B"
C_AMBER = "#D98A2B"
C_PURPLE = "#6F5BA3"
C_GRAY = "#7D8794"


def style_axes(ax, grid_axis="y"):
    ax.grid(True, axis=grid_axis, linestyle=":", linewidth=0.55, color="#CCCCCC", alpha=0.85)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#333333")
        sp.set_linewidth(0.7)


def make_fig3_sft_and_layers(
    l24_stop_cont=(38.8, 46.4, 56.6, 73.2, 79.4, 89.9),
    l32_stop_cont=(53.7, 54.3, 59.2, 79.0, 78.4, 93.5),
):
    """Full-width 3-panel Fixed-Cohort Two-Seed SFT Dynamics + Unified STOP-vs-CONT Probing."""
    fig = plt.figure(figsize=(8.8, 2.65), dpi=300)
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.02, 1.04, 1.15], wspace=0.58)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    ax3 = fig.add_subplot(gs[2])

    xp = [0, 1, 2, 3, 4, 5, 6]
    xlbl = ["0%", "10%", "15%", "20%", "25%", "50%", "100%"]
    c42_nat = [51.9, 44.4, 35.8, 33.3, 30.9, 29.6, 32.1]
    r42_nat = [51.9, 45.7, 72.8, 66.7, 65.4, 66.7, 61.7]
    c123_nat = [51.9, 28.4, 25.9, 25.9, 30.9]
    r123_nat = [51.9, 59.3, 54.3, 61.7, 60.5]

    ax1.axvspan(1, 4, color="#F3F4F6", zorder=0)
    ax1.axhline(51.9, color=C_GRAY, linestyle="--", lw=0.9, alpha=0.8, label="Untuned (51.9%)")
    ax1.plot(xp, r42_nat, "-s", color=C_TEAL, lw=1.7, ms=4.3, label="Rand ($s{=}42$)")
    ax1.plot(xp[:5], r123_nat, "--s", color=C_TEAL, lw=1.1, ms=3.6, mfc="white", alpha=0.88, label="Rand ($s{=}123$)")
    ax1.plot(xp, c42_nat, "-D", color=C_CORAL, lw=1.7, ms=4.1, label="Canon ($s{=}42$)")
    ax1.plot(xp[:5], c123_nat, "--D", color=C_CORAL, lw=1.1, ms=3.6, mfc="white", alpha=0.88, label="Canon ($s{=}123$)")

    ax1.set_title("(a) Fixed-Cohort Early-Stop L24 Probe", fontsize=9.2, pad=6)
    ax1.set_xlabel("MixATIS SFT Checkpoint (non-uniform)", fontsize=8.4)
    ax1.set_ylabel("L24 Pre-Stop Probe Top-1 (%)", fontsize=8.4)
    ax1.set_xticks(xp)
    ax1.set_xticklabels(xlbl, fontsize=7.5)
    ax1.set_ylim(18, 102)
    ax1.set_yticks([20, 40, 60, 80])
    ax1.tick_params(axis="y", labelsize=8.0)
    style_axes(ax1, "both")
    ax1.legend(loc="upper center", frameon=True, facecolor="white", edgecolor="#D0D0D0",
               framealpha=0.96, fontsize=6.7, borderpad=0.22, ncol=2, columnspacing=0.5, handlelength=1.2)

    xp1 = [1, 2, 3, 4, 5, 6]
    c42_lt = [50.3, 31.9, 31.4, 30.8, 63.8, 57.3]
    r42_lt = [90.8, 96.8, 95.7, 95.1, 97.8, 96.8]
    c123_lt = [23.2, 35.7, 22.2, 18.4]
    r123_lt = [98.4, 90.8, 93.0, 95.1]
    c42_auc = [0.879, 0.888, 0.892, 0.890, 0.893, 0.858, 0.881]
    r42_auc = [0.879, 0.982, 0.979, 0.967, 0.973, 0.967, 0.975]
    c123_auc = [0.879, 0.861, 0.753, 0.857, 0.849]
    r123_auc = [0.879, 0.977, 0.951, 0.962, 0.969]

    ax2.axvspan(1, 4, color="#F3F4F6", zorder=0)
    l1, = ax2.plot(xp1, r42_lt, "-s", color=C_TEAL, lw=1.65, ms=4.2, label="Rand $<\\min$ FC")
    ax2.plot(xp1[:4], r123_lt, "--s", color=C_TEAL, lw=1.0, ms=3.5, mfc="white", alpha=0.85)
    l2, = ax2.plot(xp1, c42_lt, "-D", color=C_CORAL, lw=1.65, ms=4.0, label="Canon $<\\min$ FC")
    ax2.plot(xp1[:4], c123_lt, "--D", color=C_CORAL, lw=1.0, ms=3.5, mfc="white", alpha=0.85)
    ax2.set_ylabel("$<\\min$ Forced Recovery (%)", fontsize=8.4)
    ax2.set_ylim(-14, 114)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.tick_params(axis="y", labelsize=8.0)

    ax2r = ax2.twinx()
    l3, = ax2r.plot(xp, r42_auc, ":^", color=C_BLUE, lw=1.45, ms=3.9, label="Rand LOO AUC")
    ax2r.plot(xp[:5], r123_auc, ":^", color=C_BLUE, lw=0.95, ms=3.2, mfc="white", alpha=0.75)
    l4, = ax2r.plot(xp, c42_auc, ":v", color=C_AMBER, lw=1.45, ms=3.9, label="Canon LOO AUC")
    ax2r.plot(xp[:5], c123_auc, ":v", color=C_AMBER, lw=0.95, ms=3.2, mfc="white", alpha=0.75)
    ax2r.set_ylabel("Fixed-LOO Stop AUROC", fontsize=8.2, color=C_BLUE, labelpad=4)
    ax2r.set_ylim(0.68, 1.03)
    ax2r.set_yticks([0.75, 0.85, 0.95])
    ax2r.tick_params(axis="y", labelsize=7.8, colors=C_BLUE)
    ax2r.spines["right"].set_color("#333333")
    ax2r.spines["right"].set_linewidth(0.7)
    ax2r.spines["top"].set_visible(False)

    ax2.set_title("(b) Lockout & Stop-Gate Divergence", fontsize=9.2, pad=6)
    ax2.set_xlabel("MixATIS SFT Checkpoint (non-uniform)", fontsize=8.4)
    ax2.set_xticks(xp)
    ax2.set_xticklabels(xlbl, fontsize=7.5)
    style_axes(ax2, "both")
    ax2.legend(handles=[l1, l2, l3, l4], loc="lower center", frameon=True,
               facecolor="white", edgecolor="#D0D0D0", framealpha=0.96, fontsize=6.4,
               borderpad=0.20, ncol=2, columnspacing=0.45, handlelength=1.15)

    groups = ["Untuned\n(STOP)", "Untuned\n(CONT)", "Canon.\n(STOP)", "Canon.\n(CONT)", "Random\n(STOP)", "Random\n(CONT)"]
    gx = np.arange(len(groups))
    gw = 0.37

    b_24 = ax3.bar(gx - gw / 2, l24_stop_cont, width=gw, color=C_BLUE, edgecolor="none", label="Layer 24 (Mid-Late)")
    b_32 = ax3.bar(gx + gw / 2, l32_stop_cont, width=gw, color=C_CORAL, edgecolor="none", label="Layer 32 (Final)")

    for idx_g, bar in enumerate(b_24):
        h = bar.get_height()
        dx = -0.05 if idx_g == 4 else 0.0
        dy = 2.8 if idx_g == 4 else 1.5
        ax3.text(bar.get_x() + bar.get_width() / 2 + dx, h + dy, f"{h:.0f}", ha="center", va="bottom", fontsize=7.1, color="#222222")
    for idx_g, bar in enumerate(b_32):
        h = bar.get_height()
        dx = 0.06 if idx_g == 4 else 0.0
        ax3.text(bar.get_x() + bar.get_width() / 2 + dx, h + 1.5, f"{h:.0f}", ha="center", va="bottom", fontsize=7.1, color="#222222")

    gain = l32_stop_cont[4] - l32_stop_cont[2]
    ax3.annotate(f"+{gain:.1f} pp\non STOP", xy=(4 + gw / 2, l32_stop_cont[4] + 9.0), xytext=(4.0, 105.0),
                 fontsize=7.2, fontweight="bold", color=C_TEAL, ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.8))
    ax3.axvline(1.5, color="#BBBBBB", linestyle="--", lw=0.7)
    ax3.axvline(3.5, color="#BBBBBB", linestyle="--", lw=0.7)

    ax3.set_title("(c) STOP vs. CONT Probing (555 LOO)", fontsize=9.2, pad=6)
    ax3.set_xticks(gx)
    ax3.set_xticklabels(groups, fontsize=7.1)
    ax3.set_ylabel("Pre-Stop Probe Top-1 (%)", fontsize=8.4, labelpad=3)
    ax3.set_ylim(0, 125)
    ax3.set_yticks([0, 25, 50, 75, 100])
    ax3.tick_params(axis="y", labelsize=8.0)
    style_axes(ax3, "y")
    ax3.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#D0D0D0",
               framealpha=0.96, fontsize=7.1, borderpad=0.22)

    fig.subplots_adjust(left=0.055, right=0.99, top=0.88, bottom=0.19)
    fig.savefig(OUT_DIR / "fig3_sft_and_layers.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT_DIR / "fig3_sft_and_layers.png", dpi=260, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def make_fig4_single_model_remedy(
    c_id=(57.13, 57.00, 56.64, 55.31),
    c_k3=(50.81, 58.92, 61.62, 61.62),
    r_id=(58.94, 58.70, 58.57, 58.21),
    r_k3=(47.03, 63.78, 71.35, 77.84),
    c_se_pts=None,
):
    """Single-column stacked 2-panel Pareto frontier figure with zero overlapping labels."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(3.55, 3.60), dpi=300,
        gridspec_kw={"hspace": 0.45}
    )

    ax1.plot(c_id, c_k3, "--o", color=C_CORAL, lw=1.6, ms=4.5, label="Canonical + $\\beta$ ($1\\times$)")
    ax1.plot(r_id, r_k3, "-s", color=C_TEAL, lw=1.8, ms=4.8, label="Random Order + $\\beta$ ($1\\times$)")

    ax1.text(r_id[0] + 0.04, r_k3[0] - 2.3, "$\\beta{=}0$", fontsize=7.0, color=C_TEAL)
    ax1.text(r_id[2] + 0.07, r_k3[2] + 0.5, "$\\beta{=}{-}6$", fontsize=7.2, fontweight="bold", color=C_TEAL)
    ax1.text(r_id[3], r_k3[3] + 2.3, "$\\beta{=}{-}8$", fontsize=7.2, fontweight="bold", color=C_TEAL, ha="center")
    ax1.text(c_id[0] + 0.07, c_k3[0] - 1.2, "$\\beta{=}0$", fontsize=7.0, color=C_CORAL)
    ax1.text(c_id[2] - 0.06, c_k3[2] + 2.1, "$\\beta{=}{-}6$", fontsize=7.0, color=C_CORAL, ha="right")
    ax1.text(c_id[3] + 0.05, c_k3[3] - 4.2, "$\\beta{=}{-}8$", fontsize=7.0, color=C_CORAL)

    ax1.set_title("(a) Structured SLU: MixATIS $\\to$ BlendATIS", fontsize=8.6, pad=5)
    ax1.set_xlabel("In-Distribution MixATIS Test OA (%)", fontsize=7.9)
    ax1.set_ylabel("BlendATIS $K{=}3$ IA (%)", fontsize=7.9)
    xmin = min(min(c_id), min(r_id)) - 0.35
    xmax = max(max(c_id), max(r_id)) + 0.48
    ax1.set_xlim(xmin, xmax)
    ax1.set_ylim(42, 85.5)
    ax1.tick_params(labelsize=7.4)
    style_axes(ax1, "both")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#D0D0D0",
               fontsize=6.8, borderpad=0.25)

    # SemEval-2018 points (exact single-source incl. Canon beta=-0.5!)
    if c_se_pts is None:
        se_c_j = [64.59, 63.88, 62.47, 60.26]
        se_c_f = [58.76, 59.52, 60.22, 60.11]
    else:
        se_c_j, se_c_f = c_se_pts
    se_r_j = [63.32, 63.65, 62.40]
    se_r_f = [56.52, 60.87, 61.51]

    ax2.plot(se_c_j, se_c_f, "--o", color=C_CORAL, lw=1.6, ms=4.5, label="Canonical + $\\beta$ ($1\\times$)")
    ax2.plot(se_r_j, se_r_f, "-s", color=C_TEAL, lw=1.8, ms=4.8, label="Random Order + $\\beta$ ($1\\times$)")

    ax2.scatter([62.84], [61.25], marker="X", s=46, color=C_PURPLE, zorder=5, label="Canon. SC5 \u22652/5 ($5\\times$)")
    ax2.scatter([63.69], [60.54], marker="D", s=34, color=C_BLUE, zorder=5, label="Rand. SC5 \u22652/5 ($5\\times$)")

    # Clean, non-overlapping label positions (clearly separated from dashed coral line!)
    ax2.text(62.40, 61.82, "$\\beta{=}{-}1.5$ (val-F1)", fontsize=6.7, fontweight="bold", color=C_TEAL, ha="center")
    ax2.text(63.84, 61.02, "$\\beta{=}{-}1.0$", fontsize=6.9, color=C_TEAL, ha="left")
    ax2.text(63.48, 56.34, "$\\beta{=}0$", fontsize=6.9, color=C_TEAL, ha="left")
    ax2.text(64.68, 59.10, "$\\beta{=}0$", fontsize=6.9, color=C_CORAL, ha="left")
    ax2.text(60.26, 60.45, "$\\beta{=}{-}1.5$", fontsize=6.8, color=C_CORAL, ha="center")
    ax2.text(62.78, 60.96, "SC5", fontsize=6.5, color=C_PURPLE, ha="right", va="top")
    ax2.text(63.85, 60.34, "SC5", fontsize=6.5, color=C_BLUE, ha="left")

    ax2.set_title("(b) Natural Multi-Label: SemEval-2018 Task 1c", fontsize=8.6, pad=5)
    ax2.set_xlabel("Test Jaccard Accuracy (%)", fontsize=7.9)
    ax2.set_ylabel("Test Macro-F1 (%)", fontsize=7.9)
    ax2.set_xlim(59.6, 65.55)
    ax2.set_ylim(55.8, 62.65)
    ax2.tick_params(labelsize=7.4)
    style_axes(ax2, "both")
    ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#D0D0D0",
               fontsize=6.3, borderpad=0.24)

    fig.subplots_adjust(left=0.16, right=0.98, top=0.94, bottom=0.09)
    fig.savefig(OUT_DIR / "fig4_single_model_remedy.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT_DIR / "fig4_single_model_remedy.png", dpi=260, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


if __name__ == "__main__":
    make_fig3_sft_and_layers()
    make_fig4_single_model_remedy()
    print("Regenerated clean fig3_sft_and_layers and fig4_single_model_remedy")
