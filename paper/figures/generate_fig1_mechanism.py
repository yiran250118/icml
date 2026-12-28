"""Generate Figure 1 (Conceptual Mechanism & Token-Site Overview) for Paper 1 (ACL).

Clean, uncluttered ACL publication-style vector diagram:
  - Pure white canvas, generous 8.5-9.5pt serif typography (no tiny 6pt labels!)
  - Focused conceptual mechanism (low text density, zero overloaded numbers)
  - Aligns cleanly with the three-stage distinction:
      (1) initial omission -> (2) Site A stop gate vs. Site B forced continuation
      -> (3) Fixed-order early-LoRA lockout vs. Per-epoch randomization + single-pass beta.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = Path(__file__).resolve().parent

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "text.color": "#1A1A1A",
})

INK = "#1E242B"
MUTED = "#4E5966"
BORDER = "#3A424C"
BG_NEUTRAL = "#F7F8FA"
BG_BLUE = "#EFF4FA"
BD_BLUE = "#3B6EA5"
BG_CORAL = "#FDF2F0"
BD_CORAL = "#C85545"
BG_TEAL = "#EEF7F3"
BD_TEAL = "#2C8564"
BG_SAND = "#FBF6EC"
BD_SAND = "#B87D28"


def box(ax, x, y, w, h, fc=BG_NEUTRAL, ec=BORDER, lw=0.9, ls="-", r=0.07, zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def arrow(ax, x0, y0, x1, y1, color=INK, lw=1.1, rad=0.0, ls="-", zorder=4):
    a = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=5.0,head_width=2.8",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(a)


def make_fig1_mechanism():
    fig, ax = plt.subplots(figsize=(8.8, 2.95), dpi=300)
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 3.45)
    ax.axis("off")

    # ---- Column 1: Input & Omission Prefix ----
    box(ax, 0.06, 1.94, 2.38, 1.38, fc=BG_NEUTRAL, ec=BORDER, lw=0.9)
    ax.text(1.25, 3.20, "1. Unordered Target Set", ha="center", va="top",
            fontsize=9.6, fontweight="bold", color=INK)
    ax.text(1.25, 2.86, "Input $x$: \"Can't wait for Friday!\nSo happy and hopeful\"",
            ha="center", va="top", fontsize=8.4, color=INK, linespacing=1.24)
    ax.text(1.25, 2.24, "Gold $Y$ = {anticipation, joy, optimism}",
            ha="center", va="top", fontsize=7.9, color=MUTED)

    box(ax, 0.06, 0.24, 2.38, 1.38, fc=BG_SAND, ec=BD_SAND, lw=0.95)
    ax.text(1.25, 1.50, "2. Partial Prefix $P \\subsetneq Y$", ha="center", va="top",
            fontsize=9.6, fontweight="bold", color="#7A4F10")
    ax.text(1.25, 1.15, '{"labels":["joy","optimism"',
            ha="center", va="top", fontsize=7.9, family="monospace", color=INK)
    ax.text(1.25, 0.81, "Omitted $y^\\star$ = anticipation",
            ha="center", va="top", fontsize=8.5, fontweight="bold", color=BD_CORAL)
    ax.text(1.25, 0.49, "Pre-prefix under $\\pi$:  $y^\\star \\prec_\\pi \\max_\\pi P$",
            ha="center", va="top", fontsize=8.1, color=MUTED)

    arrow(ax, 1.25, 1.92, 1.25, 1.65, color=INK, lw=1.1)

    # ---- Column 2: Two Diagnostic Token Sites ----
    box(ax, 2.84, 1.94, 3.26, 1.38, fc=BG_BLUE, ec=BD_BLUE, lw=0.95)
    ax.text(4.47, 3.20, "Site A: Stop Boundary  ( ] vs. , )",
            ha="center", va="top", fontsize=9.6, fontweight="bold", color="#234B75")
    ax.text(2.96, 2.86, "• Stop margin: $\\Delta_{\\mathrm{stop}} = \\log P(\\mathtt{]}) - \\log P(\\mathtt{,})$",
            ha="left", va="top", fontsize=8.3, color=INK)
    ax.text(2.96, 2.54, "• Pre-stop residual probes (L24 / L32)",
            ha="left", va="top", fontsize=8.3, color=INK)
    ax.text(2.96, 2.22, "• Site-selective stop steering (96% flip, 0% unlock)",
            ha="left", va="top", fontsize=8.1, fontweight="bold", color="#234B75")

    box(ax, 2.84, 0.24, 3.26, 1.38, fc=BG_CORAL, ec=BD_CORAL, lw=0.95)
    ax.text(4.47, 1.50, "Site B: Forced Continuation  ( ,\" $\\to$ next )",
            ha="center", va="top", fontsize=9.6, fontweight="bold", color="#8F2A1E")
    ax.text(2.96, 1.16, "• Tests post-omission recovery of $y^\\star$",
            ha="left", va="top", fontsize=8.3, color=INK)
    ax.text(2.96, 0.84, "• Cross-order LoRA block swaps & patching",
            ha="left", va="top", fontsize=8.3, color=INK)
    ax.text(2.96, 0.52, "• Label steering shifts Site B (41%, 2% stop flip)",
            ha="left", va="top", fontsize=8.1, fontweight="bold", color="#8F2A1E")

    arrow(ax, 2.46, 1.10, 2.82, 2.58, color=BD_BLUE, lw=1.1, rad=-0.09)
    arrow(ax, 2.46, 0.90, 2.82, 0.90, color=BD_CORAL, lw=1.1)

    ax.annotate("", xy=(3.14, 1.92), xytext=(3.14, 1.64),
                arrowprops=dict(arrowstyle="<->", color=INK, lw=1.0, ls="--"))
    ax.text(3.25, 1.78, "Site-selective 2$\\times$2 intervention dissociation",
            ha="left", va="center", fontsize=8.2, style="italic", color=INK)

    # ---- Spine to Column 3 ----
    sx = 6.32
    ax.plot([6.10, sx], [2.63, 2.63], color=BORDER, lw=0.95, zorder=3)
    ax.plot([6.10, sx], [0.93, 0.93], color=BORDER, lw=0.95, zorder=3)
    ax.plot([sx, sx], [0.93, 2.63], color=BORDER, lw=0.95, zorder=3)
    arrow(ax, sx, 2.63, 6.58, 2.63, color=BD_CORAL, lw=1.1)
    arrow(ax, sx, 0.93, 6.58, 0.93, color=BD_TEAL, lw=1.1)

    # ---- Column 3: Fixed-Order Lockout vs. Randomized Controllability ----
    box(ax, 6.60, 1.94, 3.54, 1.38, fc=BG_CORAL, ec=BD_CORAL, lw=0.95)
    ax.text(8.37, 3.20, "Fixed Order $\\pi$ (A$\\to$Z, Z$\\to$A, $\\pi_{\\mathrm{rand}}$)",
            ha="center", va="top", fontsize=9.4, fontweight="bold", color="#8F2A1E")
    ax.text(6.72, 2.86, "• Early MLP LoRA (0–11) drives unlocking",
            ha="left", va="top", fontsize=8.3, color=INK)
    ax.text(6.72, 2.54, "• Early-to-mid LoRA (0–23) shifts order $\\pi$",
            ha="left", va="top", fontsize=8.3, color=INK)
    ax.text(6.72, 2.22, "• Final-layer probes decode $y^\\star$ (47%), output 0%",
            ha="left", va="top", fontsize=8.1, fontweight="bold", color="#8F2A1E")

    box(ax, 6.60, 0.24, 3.54, 1.38, fc=BG_TEAL, ec=BD_TEAL, lw=0.95)
    ax.text(8.37, 1.50, "Per-Epoch Random Order + Single-Pass $\\beta$",
            ha="center", va="top", fontsize=9.4, fontweight="bold", color="#1A5C43")
    ax.text(6.72, 1.16, "• Removes directional lockout across orders",
            ha="left", va="top", fontsize=8.3, color=INK)
    ax.text(6.72, 0.84, "• Sharpens stop-gate AUROC & Pos-0 alignment",
            ha="left", va="top", fontsize=8.3, color=INK)
    ax.text(6.72, 0.52, "• Closing bias $z'_{\\mathrm{stop}} = z_{\\mathrm{stop}} + \\beta$ recovers $y^\\star$",
            ha="left", va="top", fontsize=8.1, fontweight="bold", color="#1A5C43")

    ax.text(5.10, 0.02,
            "Base LLM weights and output projection remain frozen; only LoRA target serialization or test-time activations vary.",
            ha="center", va="bottom", fontsize=7.9, style="italic", color=MUTED)

    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    fig.savefig(OUT_DIR / "fig1_mechanism_overview.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT_DIR / "fig1_mechanism_overview.png", dpi=260, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Regenerated upgraded fig1_mechanism_overview.pdf/.png")


if __name__ == "__main__":
    make_fig1_mechanism()
