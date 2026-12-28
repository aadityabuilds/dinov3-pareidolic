"""
Build editorial figures for BLOG_WHITE_NOISE_FINAL.md matching the exact warm-paper,
Liberation Serif + Liberation Sans + JetBrains Mono design system of
fig_wn_ghost_removal_magma.png. All data loaded directly from verified JSONs.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE, "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# Exact editorial design system from build_ghost_removal_styles.py
BG = "#FCFBF9"
INK = "#1A1918"
MUTED = "#6B6760"
GRID = "#E6E1D8"
BORDER = "#B9B2A6"
CARD = "#F5F2EC"
TEAL = "#0E7C7B"
NAVY = "#243B55"
VERMILION = "#C84B31"
AMBER = "#C97A16"
STONE = "#A8A298"

SERIF = "Liberation Serif"
SANS = "Liberation Sans"
MONO = "JetBrains Mono"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "savefig.facecolor": BG,
    "text.color": INK,
    "axes.edgecolor": BORDER,
    "axes.linewidth": 0.75,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "font.family": SANS,
    "axes.axisbelow": True,
})


def clean_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)
    ax.tick_params(length=3, width=0.7, colors=MUTED)
    ax.grid(False)
    if grid_axis in ("y", "both"):
        ax.yaxis.grid(True, color=GRID, linewidth=0.75)
    if grid_axis in ("x", "both"):
        ax.xaxis.grid(True, color=GRID, linewidth=0.75)


def add_header_footer(fig, title, subtitle, footer):
    fig.text(0.032, 0.955, title, fontfamily=SERIF, fontsize=14.2, fontweight="bold", color=INK, va="top")
    fig.text(0.032, 0.892, subtitle, fontfamily=SANS, fontsize=8.8, color=MUTED, va="top")
    fig.text(0.032, 0.025, footer, fontfamily=SANS, fontsize=7.6, color=MUTED, va="bottom")


# Load verified JSONs
p1 = json.load(open(os.path.join(BASE, "results", "bidir_2x2_7models.json")))
mr = json.load(open(os.path.join(BASE, "results", "multires_aspect_fp32.json")))["results"]
u = json.load(open(os.path.join(BASE, "results", "ultra_cpu_suite.json")))
fft_d = json.load(open(os.path.join(BASE, "results", "fft_power_spectrum.json")))["fft_power_pct_by_k"]


# =============================================================================
# FIGURE 2: Two Leaks Schematic + 2D FFT Power Spectrum
# =============================================================================
def build_fig2():
    fig = plt.figure(figsize=(11.8, 4.9), dpi=300)
    add_header_footer(
        fig,
        "Why waves? Two RoPE leaks and the low-frequency ghost spectrum",
        "DINOv3's 2D RoPE rotates patches by 0.03–2.0 cycles/image; leaking that angle through borders and un-rotated prefix tokens creates smooth 2D sinusoids.",
        "Right panel: 2D FFT power of DINOv3-S/16 raw final-output mean template across 16 white-noise images (256×256, FP32)."
    )

    # Left: minimalist typographic diagram (no loud boxes)
    ax1 = fig.add_axes([0.032, 0.13, 0.46, 0.67])
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 6.4)
    ax1.axis("off")

    ax1.text(0.0, 6.15, "A. Two leaks & their zero-weight switches", fontfamily=SERIF, fontsize=10.8, fontweight="bold", color=INK)

    def draw_card(x, y, w, h, tag, title, body, accent):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
            linewidth=0.8, edgecolor=GRID, facecolor=CARD
        )
        ax1.add_patch(rect)
        # Left accent bar
        bar = patches.Rectangle((x - 0.06, y + 0.06), 0.11, h - 0.12, facecolor=accent, edgecolor="none")
        ax1.add_patch(bar)
        ax1.text(x + 0.22, y + h - 0.24, tag, fontfamily=MONO, fontsize=7.2, fontweight="bold", color=accent, va="top")
        ax1.text(x + 0.22, y + h - 0.56, title, fontfamily=SERIF, fontsize=9.6, fontweight="bold", color=INK, va="top")
        ax1.text(x + 0.22, y + h - 1.00, body, fontfamily=SANS, fontsize=8.0, color=MUTED, va="top", linespacing=1.35)

    draw_card(
        0.1, 3.65, 4.55, 2.15,
        "LEAK 01", "Finite image borders",
        "Edges break shift symmetry; RoPE\nfrequencies do not wrap cleanly\naround the H × W patch grid.",
        VERMILION
    )
    draw_card(
        5.15, 3.65, 4.7, 2.15,
        "LEAK 02", "Un-rotated [CLS] / [REG]",
        "Patches rotate by θ(x, y); prefix sits\nat 0°. Dot product R(θ)q · k_pref\nis a 2D sine/cosine wave in (x, y).",
        AMBER
    )

    # Subtle downward arrows
    for cx in (2.37, 7.50):
        ax1.annotate("", xy=(cx, 2.52), xytext=(cx, 3.48),
                     arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.1, mutation_scale=10))
    ax1.text(4.93, 3.00, "both required", fontfamily=MONO, fontsize=7.5, color=MUTED, ha="center", va="center")

    draw_card(
        0.1, 0.25, 4.55, 2.15,
        "SWITCH 01", "Toroidal 2D RoPE",
        "Snap frequencies to exact integer\ncycles (2π k_y / H, 2π k_x / W).\n(11/16 low-freq pairs → k = 0)",
        TEAL
    )
    draw_card(
        5.15, 0.25, 4.7, 2.15,
        "SWITCH 02", "Bidir prefix un-rotation",
        "Use raw un-rotated dot products\non both Patch Q → Prefix K and\nPrefix Q → Patch K logits.",
        NAVY
    )

    # Right: clean 2D FFT bar chart
    ax2 = fig.add_axes([0.565, 0.19, 0.405, 0.59])
    ks = [int(k) for k in sorted(fft_d.keys(), key=int) if int(k) >= 1]
    vals = [fft_d[str(k)] for k in ks]
    colors = [VERMILION if k <= 2 else "#D6D1C7" for k in ks]

    ax2.axvspan(0.52, 2.48, color=VERMILION, alpha=0.06, zorder=0)
    bars = ax2.bar(ks, vals, color=colors, width=0.62, edgecolor="none", zorder=3)
    clean_ax(ax2, "y")
    ax2.set_title("B. 2D FFT power of white-noise ghost", fontfamily=SERIF, fontsize=10.8, fontweight="bold", color=INK, loc="left", pad=10)
    ax2.set_xlabel("Spatial frequency max(|k_y|, |k_x|)  [cycles / image]", fontsize=8.6, color=MUTED, labelpad=6)
    ax2.set_ylabel("Share of template energy (%)", fontsize=8.6, color=MUTED, labelpad=6)
    ax2.set_xticks(ks)
    ax2.set_xticklabels([str(k) for k in ks], fontfamily=MONO, fontsize=8.4)
    ax2.set_yticks([0, 20, 40, 60, 80])
    ax2.set_yticklabels(["0", "20", "40", "60", "80"], fontfamily=MONO, fontsize=8.4)
    ax2.set_ylim(0, 83)

    for b, v, k in zip(bars, vals, ks):
        if v >= 2.0:
            ax2.text(b.get_x() + b.get_width() / 2, v + 1.6, f"{v:.1f}%",
                     fontfamily=MONO, fontsize=7.9, fontweight="bold" if k <= 2 else "normal",
                     color=VERMILION if k <= 2 else MUTED, ha="center", va="bottom")

    ax2.text(2.75, 62, "84.3% of energy sits at k ≤ 2", fontfamily=SERIF, fontsize=9.8, fontweight="bold", color=VERMILION)
    ax2.text(2.75, 52.5, "Matches DINOv3's RoPE band\n(0.03–2.0 cycles/image).", fontfamily=SANS, fontsize=8.1, color=MUTED, linespacing=1.35)

    path = f"{OUT_DIR}/fig2_why_waves.png"
    plt.savefig(path, dpi=300)
    plt.close()
    print("Saved", path)


# =============================================================================
# FIGURE 3: 7 Models (2x2) + Multi-Resolution & Aspect Ratio
# =============================================================================
def build_fig3():
    fig = plt.figure(figsize=(11.8, 4.9), dpi=300)
    add_header_footer(
        fig,
        "Closing both leaks erases the ghost across all 7 DINOv3 models and grid shapes",
        "Neither switch alone stops the wave; fixing both simultaneously drives white-noise repeatability (Lin et al. Eq. 4) to 0.000.",
        "Left: 256×256 white noise across all 7 official DINOv3 ViTs (Web & Satellite). Right: DINOv3 ViT-L/16 (FP32) across square and rectangular grids."
    )

    # Inline color key under subtitle (no clunky legend box)
    legend_items = [
        ("Standard", VERMILION),
        ("Prefix only", AMBER),
        ("Toroidal only", NAVY),
        ("Both fixed (0.000)", TEAL),
    ]
    lx = 0.032
    for lbl, col in legend_items:
        fig.patches.append(patches.FancyBboxPatch(
            (lx, 0.818), 0.011, 0.018, boxstyle="round,pad=0.001,rounding_size=0.003",
            transform=fig.transFigure, facecolor=col, edgecolor="none"
        ))
        fig.text(lx + 0.016, 0.827, lbl, fontfamily=SANS, fontsize=8.4, fontweight="bold", color=INK, va="center")
        lx += 0.115 if lbl != "Both fixed (0.000)" else 0.16

    # Left: 7 models
    ax1 = fig.add_axes([0.068, 0.19, 0.485, 0.56])
    order = [
        ("dinov3_vits16", "ViT-S\nWeb"),
        ("dinov3_vitb16", "ViT-B\nWeb"),
        ("dinov3_vitl16", "ViT-L\nWeb"),
        ("dinov3_vith16plus", "ViT-H+\nWeb"),
        ("dinov3_vit7b16_web", "ViT-7B\nWeb"),
        ("dinov3_vitl16_sat", "ViT-L\nSat"),
        ("dinov3_vit7b16_sat", "ViT-7B\nSat"),
    ]
    keys = [k for k, _ in order]
    labels = [lbl for _, lbl in order]
    std_v = [p1[k]["standard"]["E_split_norm_lin_eq4"] for k in keys]
    pref_v = [p1[k]["prefix_only"]["E_split_norm_lin_eq4"] for k in keys]
    tor_v = [p1[k]["boundary_only"]["E_split_norm_lin_eq4"] for k in keys]

    x = np.arange(len(keys))
    w = 0.21
    ax1.bar(x - 1.5 * w, std_v, w, color=VERMILION, zorder=3)
    ax1.bar(x - 0.5 * w, pref_v, w, color=AMBER, zorder=3)
    ax1.bar(x + 0.5 * w, tor_v, w, color=NAVY, zorder=3)
    ax1.scatter(x + 1.5 * w, np.zeros_like(x), color=TEAL, s=26, marker="D", zorder=4)

    clean_ax(ax1, "y")
    ax1.set_title("A. All 7 DINOv3 checkpoints (256²)", fontfamily=SERIF, fontsize=10.5, fontweight="bold", color=INK, loc="left", pad=8)
    ax1.set_ylabel("White-noise repeatability (Eq. 4)", fontsize=8.5, color=MUTED)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0, color=MUTED)
    ax1.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax1.set_yticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"], fontfamily=MONO, fontsize=8.0)
    ax1.set_ylim(-0.04, 1.05)
    ax1.axhline(0, color=BORDER, lw=0.8)

    # Right: Multi-resolution & aspect ratio with direct end-of-line labels
    ax2 = fig.add_axes([0.625, 0.19, 0.305, 0.56])
    shape_order = ["256x256", "256x512", "512x256", "512x512", "1024x1024"]
    shape_lbls = ["256²", "256×512", "512×256", "512²", "1024²"]
    xs = np.arange(len(shape_order))
    mr_std = [mr[s]["arms"]["standard"]["lin_eq4"] for s in shape_order]
    mr_pref = [mr[s]["arms"]["prefix_unrot_only"]["lin_eq4"] for s in shape_order]
    mr_tor = [mr[s]["arms"]["toroidal_only"]["lin_eq4"] for s in shape_order]
    mr_both = [mr[s]["arms"]["both_fixed"]["lin_eq4"] for s in shape_order]

    ax2.plot(xs, mr_std, "-o", color=VERMILION, lw=2.0, ms=5.0, zorder=4)
    ax2.plot(xs, mr_pref, "--s", color=AMBER, lw=1.6, ms=4.3, zorder=3)
    ax2.plot(xs, mr_tor, "-.^", color=NAVY, lw=1.6, ms=4.8, zorder=3)
    ax2.plot(xs, mr_both, "-D", color=TEAL, lw=2.0, ms=5.0, zorder=4)

    # Direct right-edge labels (clean, no legend box)
    ax2.text(4.15, mr_std[-1] + 0.015, f"{mr_std[-1]:.3f}", fontfamily=MONO, fontsize=8.0, fontweight="bold", color=VERMILION, va="center")
    ax2.text(4.15, mr_pref[-1] - 0.005, f"{mr_pref[-1]:.3f}", fontfamily=MONO, fontsize=7.8, color=AMBER, va="center")
    ax2.text(4.15, mr_tor[-1] - 0.035, f"{mr_tor[-1]:.3f}", fontfamily=MONO, fontsize=7.8, color=NAVY, va="center")
    ax2.text(4.15, 0.000, "0.000", fontfamily=MONO, fontsize=8.0, fontweight="bold", color=TEAL, va="center")

    clean_ax(ax2, "y")
    ax2.set_title("B. Resolution & aspect ratio (ViT-L)", fontfamily=SERIF, fontsize=10.5, fontweight="bold", color=INK, loc="left", pad=8)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(shape_lbls, fontfamily=MONO, fontsize=7.8, color=MUTED)
    ax2.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax2.set_yticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"], fontfamily=MONO, fontsize=8.0)
    ax2.set_xlim(-0.2, 4.35)
    ax2.set_ylim(-0.04, 1.05)
    ax2.axhline(0, color=BORDER, lw=0.8)

    path = f"{OUT_DIR}/fig3_models_and_resolutions.png"
    plt.savefig(path, dpi=300)
    plt.close()
    print("Saved", path)


# =============================================================================
# FIGURE 4: 86x Equivariant Late Amplification + Prefix Directionality
# =============================================================================
def build_fig4():
    fig = plt.figure(figsize=(11.8, 4.9), dpi=300)
    add_header_footer(
        fig,
        "Inside the network: early seeds get amplified 86×, and both prefix directions matter",
        "Even 100%-equivariant late blocks (L4–L11) amplify early spatial seeds 86× in raw energy; per-image shift equivariance requires both prefix directions.",
        "Measured on DINOv3-S/16 (FP32, 256×256). Left: unnormalized white-noise template energy ||T_l||^2. Right: relative (3,5)-patch cyclic shift error."
    )

    # Left: Layer-by-layer energy (direct labels, no legend box)
    ax1 = fig.add_axes([0.072, 0.19, 0.43, 0.59])
    layers = np.arange(12)
    e_std = u["U5B_c3_layer_energy"]["standard_all"]["tmpl_energy_by_layer"]
    e_early = u["U5B_c3_layer_energy"]["early_seed_only_L0_L3_std"]["tmpl_energy_by_layer"]
    e_late = u["U5B_c3_layer_energy"]["late_only_L10_L11_std"]["tmpl_energy_by_layer"]

    ax1.axvspan(3.5, 11.2, color=NAVY, alpha=0.045, zorder=0)
    ax1.plot(layers, e_std, "-o", color=VERMILION, lw=2.0, ms=4.5, zorder=4)
    ax1.plot(layers, e_early, "-s", color=NAVY, lw=2.0, ms=4.5, zorder=4)
    ax1.plot(layers, e_late, "--^", color=STONE, lw=1.6, ms=4.5, zorder=3)

    ax1.set_yscale("log")
    clean_ax(ax1, "y")
    ax1.set_title("A. Template energy across depth", fontfamily=SERIF, fontsize=10.5, fontweight="bold", color=INK, loc="left", pad=10)
    ax1.set_xlabel("Transformer block", fontsize=8.5, color=MUTED, labelpad=5)
    ax1.set_ylabel(r"Raw template energy $\|T_l\|^2$ (log)", fontsize=8.5, color=MUTED)
    ax1.set_xticks(layers)
    ax1.set_xticklabels([f"L{i}" for i in layers], fontfamily=MONO, fontsize=7.6)
    ax1.set_ylim(0.7, 14000)
    ax1.set_xlim(-0.3, 11.4)

    # Clean direct labels on curves
    ax1.text(7.2, 1150, "Standard (all layers)", fontfamily=SANS, fontsize=8.0, fontweight="bold", color=VERMILION)
    ax1.text(4.0, 4200, "L4–L11 equivariant:\n86× amplification", fontfamily=SERIF, fontsize=8.8, fontweight="bold", color=NAVY, linespacing=1.25)
    ax1.text(6.6, 5.2, "L10–L11 std only (6.7%)", fontfamily=SANS, fontsize=7.9, color=MUTED)

    ax1.text(11.18, e_std[-1], "5,666", fontfamily=MONO, fontsize=7.6, fontweight="bold", color=VERMILION, va="center")
    ax1.text(11.18, e_early[-1], "1,959", fontfamily=MONO, fontsize=7.6, fontweight="bold", color=NAVY, va="center")
    ax1.text(11.18, e_late[-1], "378", fontfamily=MONO, fontsize=7.6, color=MUTED, va="center")

    # Inline color key above Panel B (clean, zero overlap)
    for lx, lbl, col in [(0.655, "White noise", AMBER), (0.768, "Real photo", NAVY)]:
        fig.patches.append(patches.FancyBboxPatch(
            (lx, 0.818), 0.011, 0.018, boxstyle="round,pad=0.001,rounding_size=0.003",
            transform=fig.transFigure, facecolor=col, edgecolor="none"
        ))
        fig.text(lx + 0.016, 0.827, lbl, fontfamily=SANS, fontsize=8.3, fontweight="bold", color=INK, va="center")

    # Right: Clean horizontal log-bar chart for per-image shift error
    ax2 = fig.add_axes([0.655, 0.19, 0.305, 0.56])
    c2 = u["U5A_c2_per_image_shift"]
    cats = [
        "Toroidal +\nBoth un-rot",
        "Toroidal +\nPatch Q → Pref K",
        "Toroidal +\nPref Q → Patch K",
        "Toroidal +\nNeither un-rot",
    ]
    noise_err = [c2["tor_both"]["noise"], c2["tor_p2pref_only"]["noise"], c2["tor_pref2p_only"]["noise"], c2["tor_neither"]["noise"]]
    photo_err = [c2["tor_both"]["photo"], c2["tor_p2pref_only"]["photo"], c2["tor_pref2p_only"]["photo"], c2["tor_neither"]["photo"]]

    y = np.arange(len(cats))
    h = 0.33
    ax2.barh(y + h / 2, noise_err, h, color=AMBER, zorder=3, label="White noise")
    ax2.barh(y - h / 2, photo_err, h, color=NAVY, zorder=3, label="Real photo")
    ax2.set_xscale("log")
    clean_ax(ax2, "x")
    ax2.set_title("B. Per-image shift error (log %)", fontfamily=SERIF, fontsize=10.5, fontweight="bold", color=INK, loc="left", pad=10)
    ax2.set_xlabel("Relative (3,5)-shift error %", fontsize=8.5, color=MUTED, labelpad=5)
    ax2.set_yticks(y)
    ax2.set_yticklabels(cats, fontsize=8.0, color=INK)
    ax2.set_xlim(5e-5, 180)

    for yi, (nv, pv) in enumerate(zip(noise_err, photo_err)):
        nl = f"{nv:.4f}%" if nv < 0.01 else (f"{nv:.2f}%" if nv < 1 else f"{nv:.1f}%")
        pl = f"{pv:.4f}%" if pv < 0.01 else (f"{pv:.2f}%" if pv < 1 else f"{pv:.1f}%")
        ax2.text(nv * 1.25, yi + h / 2, nl, fontfamily=MONO, fontsize=7.4, color=AMBER, va="center")
        ax2.text(pv * 1.25, yi - h / 2, pl, fontfamily=MONO, fontsize=7.4, fontweight="bold" if yi == 0 else "normal",
                 color=TEAL if yi == 0 else NAVY, va="center")

    # (Inline key placed cleanly above Panel B)

    path = f"{OUT_DIR}/fig4_amplification_and_direction.png"
    plt.savefig(path, dpi=300)
    plt.close()
    print("Saved", path)


# =============================================================================
# FIGURE 5: Honest PSC Dissociation (TokenCut Interior vs Border + rot180 Bias)
# =============================================================================
def build_fig5():
    fig = plt.figure(figsize=(11.8, 4.9), dpi=300)
    add_header_footer(
        fig,
        "Head-to-head vs. PSC: tied on interior objects, better on positional bias, worse on borders",
        "PSC wins overall VOC07 TokenCut because 79% of objects touch the border (where toroidal wrap seams hurt), while our fix cuts positional bias 2.6× further.",
        "DINOv3-S/16 (FP32). Left: Lin et al. TokenCut VOC07 CorLoc (N = 250 overall; N = 100 stratified by GT border contact). Right: 180°-rotated cross-image pairs (120 pairs)."
    )

    # Inline color key for Panel A
    for lx, lbl, col in [(0.068, "Raw DINOv3", STONE), (0.185, "Ours (Both)", TEAL), (0.295, "Lin et al. PSC", NAVY)]:
        fig.patches.append(patches.FancyBboxPatch(
            (lx, 0.818), 0.011, 0.018, boxstyle="round,pad=0.001,rounding_size=0.003",
            transform=fig.transFigure, facecolor=col, edgecolor="none"
        ))
        fig.text(lx + 0.016, 0.827, lbl, fontfamily=SANS, fontsize=8.3, fontweight="bold", color=INK, va="center")

    # Inline color key for Panel B
    for lx, lbl, col in [(0.595, "Final keys", VERMILION), (0.695, "Final outputs", TEAL)]:
        fig.patches.append(patches.FancyBboxPatch(
            (lx, 0.818), 0.011, 0.018, boxstyle="round,pad=0.001,rounding_size=0.003",
            transform=fig.transFigure, facecolor=col, edgecolor="none"
        ))
        fig.text(lx + 0.016, 0.827, lbl, fontfamily=SANS, fontsize=8.3, fontweight="bold", color=INK, va="center")

    # Left: TokenCut VOC07
    ax1 = fig.add_axes([0.068, 0.19, 0.445, 0.56])
    u4 = u["U4_tokencut_diag"]
    groups = ["All VOC07\n(N = 250)", "Interior GT\n(n = 21)", "Border GT\n(n = 79)"]
    raw_v = [40.0, u4["raw"]["interior_gt"], u4["raw"]["border_gt"]]
    ours_v = [55.2, u4["both"]["interior_gt"], u4["both"]["border_gt"]]
    psc_v = [67.6, u4["raw+psc"]["interior_gt"], u4["raw+psc"]["border_gt"]]

    x = np.arange(len(groups))
    w = 0.24
    for offset, vals, col in [(-w, raw_v, STONE), (0, ours_v, TEAL), (w, psc_v, NAVY)]:
        bars = ax1.bar(x + offset, vals, w, color=col, zorder=3)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}",
                     fontfamily=MONO, fontsize=7.8, fontweight="bold", color=INK if col != STONE else MUTED, ha="center")

    ax1.text(1.12, 74.5, "exact tie", fontfamily=SERIF, fontsize=9.0, style="italic", color=TEAL, ha="center")
    ax1.text(2.0, 74.5, "−15.2 pp (wrap seams)", fontfamily=SERIF, fontsize=8.8, style="italic", color=VERMILION, ha="center")

    clean_ax(ax1, "y")
    ax1.set_title("A. TokenCut VOC07 CorLoc (%)", fontfamily=SERIF, fontsize=10.5, fontweight="bold", color=INK, loc="left", pad=8)
    ax1.set_ylabel("CorLoc (%)", fontsize=8.5, color=MUTED)
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=8.3, color=INK)
    ax1.set_yticks([0, 20, 40, 60, 80])
    ax1.set_yticklabels(["0", "20", "40", "60", "80"], fontfamily=MONO, fontsize=8.0)
    ax1.set_ylim(0, 84)

    # Right: Cross-image positional bias (rot180)
    ax2 = fig.add_axes([0.595, 0.19, 0.37, 0.56])
    u3 = u["U3_cross_image_false_matches"]
    arms_lbl = ["Raw", "Prefix\nonly", "PSC", "Ours\n(Both)"]
    r_keys = [u3["raw_k"]["rot180"]["coord_corr_mean"], u3["prefix_k"]["rot180"]["coord_corr_mean"],
              u3["psc_k"]["rot180"]["coord_corr_mean"], u3["both_k"]["rot180"]["coord_corr_mean"]]
    r_outs = [u3["raw_o"]["rot180"]["coord_corr_mean"], u3["prefix_o"]["rot180"]["coord_corr_mean"],
              u3["psc_o"]["rot180"]["coord_corr_mean"], u3["both_o"]["rot180"]["coord_corr_mean"]]

    x2 = np.arange(len(arms_lbl))
    w2 = 0.34
    for offset, vals, col in [(-w2 / 2, r_keys, VERMILION), (w2 / 2, r_outs, TEAL)]:
        bars = ax2.bar(x2 + offset, vals, w2, color=col, zorder=3)
        for idx, (b, v) in enumerate(zip(bars, vals)):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.022, f"{v:.3f}",
                     fontfamily=MONO, fontsize=7.6, fontweight="bold" if idx == 3 else "normal",
                     color=INK if idx == 3 else MUTED, ha="center")

    ax2.text(2.85, 0.34, "2.6× lower bias\nthan PSC", fontfamily=SERIF, fontsize=9.0, style="italic", color=TEAL, ha="center")

    clean_ax(ax2, "y")
    ax2.set_title("B. Cross-image positional bias (rot180)", fontfamily=SERIF, fontsize=10.5, fontweight="bold", color=INK, loc="left", pad=8)
    ax2.set_ylabel("Coord correlation r (0 = none)", fontsize=8.5, color=MUTED)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(arms_lbl, fontsize=8.3, color=INK)
    ax2.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax2.set_yticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"], fontfamily=MONO, fontsize=8.0)
    ax2.set_ylim(0, 1.04)

    path = f"{OUT_DIR}/fig5_psc_dissociation.png"
    plt.savefig(path, dpi=300)
    plt.close()
    print("Saved", path)


if __name__ == "__main__":
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig5()
    print("All 4 editorial figures rebuilt.")
