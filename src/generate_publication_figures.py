#!/usr/bin/env python3
"""Generate Elsevier Information Sciences publication-grade figures directly from results/*.json.

Standards enforced:
  - Exact Elsevier widths: 190 mm (double-column Fig1-Fig4), 140 mm (1.5-column FigS1)
  - Single sans-serif family (Arial / Helvetica / DejaVu Sans), TrueType embedded (pdf.fonttype=42)
  - Body/tick text 7.5-8.5 pt, panel labels (a), (b) 9.5 pt bold top-left; zero internal titles
  - Unified Okabe-Ito color-blind-safe palette + distinct markers/linestyles across all figures
  - Outward ticks, clean spines, no gridline clutter, 95% CIs on every plotted mean
  - Outputs: vector PDF (.pdf), 600 dpi TIFF (.tif), and 600 dpi PNG (.png) in figures/
  - Writes figures_alt_text.md
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
OUT_DIR = REPO_ROOT
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

MM_TO_IN = 1.0 / 25.4

# Unified Okabe-Ito color-blind-safe & grayscale-distinct palette across the entire paper
PALETTE = {
    "CMCH (β = 1)": "#0072B2",        # Blue
    "CMCH (B)": "#56B4E9",            # Sky blue
    "EpsContam PA": "#009E73",        # Bluish green
    "SoftGate": "#E69F00",            # Orange
    "Stage-1 Minimax": "#333333",     # Dark charcoal
    "GradedGate": "#999999",          # Medium gray
    "LearnedGate": "#CC79A7",         # Reddish purple
    "Cattaneo-2011": "#D55E00",       # Vermilion
    "DS (Cluster)": "#009E73",        # Bluish green
    "SL (Cluster)": "#56B4E9",        # Sky blue
    "Two-Level": "#888888",           # Gray
    "LogReg (CF)": "#CC79A7",         # Reddish purple
    "Naive (mean)": "#B0B0B0",        # Light gray
    "Naive (sum)": "#AA3377",         # Wine / dark magenta
    "Oracle Bayes": "#000000",        # Black
}

MARKERS = {
    "CMCH (β = 1)": "o",
    "EpsContam PA": "s",
    "SoftGate": "^",
    "Stage-1 Minimax": "D",
    "Cattaneo-2011": "v",
    "DS (Cluster)": "P",
    "GradedGate": "X",
}

LINESTYLES = {
    "CMCH (β = 1)": "-",
    "EpsContam PA": "--",
    "SoftGate": "-.",
    "Stage-1 Minimax": ":",
    "Cattaneo-2011": (0, (3, 1, 1, 1)),
    "DS (Cluster)": (0, (5, 2)),
    "GradedGate": (0, (1, 1)),
}


def configure_rc():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.0,
        "axes.labelsize": 8.5,
        "axes.titlesize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.2,
        "axes.linewidth": 0.7,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    })


def find_json(rel_a: str, rel_b: str | None = None) -> dict:
    for c in [REPO_ROOT / "results" / rel_a, REPO_ROOT / rel_a] + ([REPO_ROOT / "results" / rel_b, REPO_ROOT / rel_b] if rel_b else []):
        if c.exists():
            return json.loads(c.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Missing JSON: {rel_a}")


def save_all_formats(fig: plt.Figure, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.pdf", dpi=600)
    fig.savefig(FIG_DIR / f"{stem}.tif", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=600)
    plt.close(fig)
    print(f"Saved {stem}.pdf, {stem}.tif (600 dpi), {stem}.png")


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def panel_label(ax, txt: str):
    ax.text(-0.14, 1.04, txt, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")


def build_fig1():
    d_all = find_json("original_canonical/all_results.json", "all_results.json")
    ctrl = d_all["table4_controlled_binary"]["methods"]
    nonor = d_all["table5_non_oracle_binary"]["methods"]

    order = [
        ("Oracle Bayes", "Oracle Bayes"),
        ("Cattaneo-2011 (Cluster)", "Cattaneo-2011"),
        ("CMCH (beta=1)", "CMCH (β = 1)"),
        ("GradedGate", "GradedGate"),
        ("Minimax (lambda=0)", "Stage-1 Minimax"),
        ("DS (Cluster)", "DS (Cluster)"),
        ("Naive (sum z/sigma^2)", "Naive (sum)"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(190 * MM_TO_IN, 74 * MM_TO_IN), gridspec_kw={"wspace": 0.42})
    for ax, src, plbl, xl in [
        (axes[0], ctrl, "(a)", "Mean AURC (0–1 loss, 50 seeds)"),
        (axes[1], nonor, "(b)", "Mean AURC (non-oracle, 50 seeds)"),
    ]:
        items = [(disp, src[jk]["mean"], src[jk]["ci95"]) for jk, disp in order if jk in src]
        y_pos = np.arange(len(items))
        means = [x[1] for x in items]
        cis = [x[2] for x in items]
        labels = [x[0] for x in items]
        colors = [PALETTE.get(lb, "#666666") for lb in labels]

        ax.barh(y_pos, means, xerr=cis, height=0.62, color=colors, edgecolor="#222222", linewidth=0.45,
                error_kw={"elinewidth": 0.8, "capsize": 2.0, "ecolor": "#111111"})
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlabel(xl)
        ax.set_xlim(0, max(m + c for m, c in zip(means, cis)) * 1.24)
        for yp, m, c in zip(y_pos, means, cis):
            ax.text(m + c + max(means) * 0.025, yp, f"{m:.4f}", va="center", ha="left", fontsize=7.0)
        style_ax(ax)
        panel_label(ax, plbl)

    save_all_formats(fig, "Fig1")


def build_fig2():
    p6 = find_json("phase6_asymmetric_sweep.json")
    p6_df = find_json("phase6_detector_free.json")
    t5_2d = find_json("task2d_table5_cis.json")

    cost_keys = ["C1_Symmetric_01", "C2_Mild_2_1", "C3_Clinical_5_2", "C4_SafetyCrit_10_3"]
    x_lbls = ["C1 (1:1)", "C2 (2:1)", "C3 (5:2)", "C4 (10:3)"]
    x = np.arange(4)

    series = [
        ("EpsContam PA", lambda ck: (t5_2d[ck]["EpsContam PA (9-pt)"]["mean"], t5_2d[ck]["EpsContam PA (9-pt)"]["ci95"])),
        ("SoftGate", lambda ck: (t5_2d[ck]["SoftGate (9-pt)"]["mean"], t5_2d[ck]["SoftGate (9-pt)"]["ci95"])),
        ("CMCH (β = 1)", lambda ck: (p6[ck]["methods"]["CMCH (beta=1)"]["mean"], p6[ck]["methods"]["CMCH (beta=1)"]["ci95"])),
        ("Stage-1 Minimax", lambda ck: (p6[ck]["methods"]["Minimax (lambda=0)"]["mean"], p6[ck]["methods"]["Minimax (lambda=0)"]["ci95"])),
        ("DS (Cluster)", lambda ck: (p6[ck]["methods"]["DS (Cluster)"]["mean"], p6[ck]["methods"]["DS (Cluster)"]["ci95"])),
        ("Cattaneo-2011", lambda ck: (p6[ck]["methods"]["MinConflict-BBA (Cattaneo)"]["mean"], p6[ck]["methods"]["MinConflict-BBA (Cattaneo)"]["ci95"])),
        ("GradedGate", lambda ck: (p6[ck]["methods"]["GradedGate"]["mean"], p6[ck]["methods"]["GradedGate"]["ci95"])),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(190 * MM_TO_IN, 78 * MM_TO_IN), gridspec_kw={"wspace": 0.30})

    # Panel (a): External 5%-error signal
    ax = axes[0]
    for name, fn in series:
        ys = [fn(ck)[0] for ck in cost_keys]
        es = [fn(ck)[1] for ck in cost_keys]
        ax.errorbar(x, ys, yerr=es, label=name, color=PALETTE[name], marker=MARKERS[name],
                    linestyle=LINESTYLES[name], linewidth=1.2, markersize=4.2, capsize=2.0, elinewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(x_lbls)
    ax.set_ylabel("Mean AURC (K = 4, 20 seeds)")
    ax.set_xlabel("Cost-asymmetry regime (external 5%-error signal)")
    ax.legend(frameon=False, loc="upper left", ncol=1, handlelength=2.0)
    style_ax(ax)
    panel_label(ax, "(a)")

    # Panel (b): Detector-free paired deltas (CMCH - comparator)
    ax = axes[1]
    comps = [
        ("MinConflict-BBA (Cattaneo)", "Cattaneo-2011"),
        ("GradedGate", "GradedGate"),
        ("DS (Cluster)", "DS (Cluster)"),
        ("Minimax (lambda=0)", "Stage-1 Minimax"),
    ]
    width = 0.18
    for ci, (jk, disp) in enumerate(comps):
        deltas = [p6_df[ck]["pairwise_vs_key_comparators"][jk]["delta_cmch_minus_comp"] for ck in cost_keys]
        ax.bar(x + (ci - 1.5) * width, deltas, width=width, label=f"vs. {disp}",
               color=PALETTE[disp], edgecolor="#222222", linewidth=0.4)
    ax.axhline(0.0, color="#111111", linewidth=0.7, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(x_lbls)
    ax.set_ylabel("Δ AURC (CMCH − comparator)")
    ax.set_xlabel("Cost-asymmetry regime (detector-free TV)")
    ax.legend(frameon=False, loc="lower left", ncol=1)
    style_ax(ax)
    panel_label(ax, "(b)")

    save_all_formats(fig, "Fig2")


def build_fig3():
    b2 = find_json("phaseB2_soft_gate_64cell.json")
    v3 = find_json("original_canonical/v3_revision_results.json", "v3_revision_results.json")

    eps_vals = ["0.0", "0.05", "0.1", "0.2"]
    x_e = np.arange(4)

    fig, axes = plt.subplots(1, 2, figsize=(190 * MM_TO_IN, 76 * MM_TO_IN), gridspec_kw={"wspace": 0.34})

    # Panel (a): 64-cell Holm wins by epsilon across GradedGate, SoftGate, LearnedGate
    ax = axes[0]
    w = 0.24
    cmch_vs_gg = [b2["summary"]["vs_graded_gate"]["by_eps"][e]["cmch_holm_wins"] for e in eps_vals]
    cmch_vs_sg = [b2["summary"]["vs_soft_gate"]["by_eps"][e]["cmch_holm_wins"] for e in eps_vals]
    sg_wins = [b2["summary"]["vs_soft_gate"]["by_eps"][e]["base_holm_wins"] for e in eps_vals]
    lg_wins = [b2["summary"]["vs_learned_gate"]["by_eps"][e]["base_holm_wins"] for e in eps_vals]

    ax.bar(x_e - w, cmch_vs_gg, width=w, label="CMCH > GradedGate (27/64)", color=PALETTE["CMCH (β = 1)"], edgecolor="#222222", linewidth=0.4)
    ax.bar(x_e, cmch_vs_sg, width=w, label="CMCH > SoftGate (6/64)", color=PALETTE["CMCH (B)"], edgecolor="#222222", linewidth=0.4)
    ax.bar(x_e + w, sg_wins, width=w, label="SoftGate > CMCH (15/64)", color=PALETTE["SoftGate"], edgecolor="#222222", linewidth=0.4)
    ax.plot(x_e, lg_wins, color=PALETTE["LearnedGate"], marker="s", linestyle="--", linewidth=1.2, markersize=4.2, label="LearnedGate > CMCH (64/64)")
    ax.set_xticks(x_e)
    ax.set_xticklabels([f"ε = {e}" for e in eps_vals])
    ax.set_ylim(0, 24.5)
    ax.set_ylabel("Holm-significant cells (out of 16)")
    ax.set_xlabel("External detector flip rate ε")
    ax.legend(frameon=False, loc="upper left", ncol=1, fontsize=6.6)
    style_ax(ax)
    panel_label(ax, "(a)")

    # Panel (b): Detector-free vs external across 4 synthetic regimes
    ax = axes[1]
    syn = v3["synthetic_v3"]
    reg_keys = ["R1_Bin01_Controlled", "R2_BinAsym_cFP4", "R4_K4_Asym", "G1_GradedConflict"]
    reg_lbls = ["Bin 0–1", "Bin cFP=4", "K=4 Asym", "Graded"]
    xr = np.arange(len(reg_keys))
    wb = 0.24
    for bi, (mk, disp, col) in enumerate([
        ("Minimax (lambda=0)", "Stage-1 Minimax", PALETTE["Stage-1 Minimax"]),
        ("CMCH (Detector-Free)", "CMCH (Detector-Free)", PALETTE["SoftGate"]),
        ("CMCH (beta=1)", "CMCH (External)", PALETTE["CMCH (β = 1)"]),
    ]):
        ys = [syn[rk]["methods"][mk]["mean"] if "methods" in syn[rk] else syn[rk][mk]["mean"] for rk in reg_keys]
        es = [syn[rk]["methods"][mk]["ci95"] if "methods" in syn[rk] else syn[rk][mk]["ci95"] for rk in reg_keys]
        ax.bar(xr + (bi - 1) * wb, ys, yerr=es, width=wb, label=disp, color=col, edgecolor="#222222", linewidth=0.4,
               error_kw={"elinewidth": 0.7, "capsize": 1.8, "ecolor": "#111111"})
    ax.set_xticks(xr)
    ax.set_xticklabels(reg_lbls)
    ax.set_ylabel("Mean AURC (30 seeds)")
    ax.set_ylim(0, 0.145)
    ax.set_xlabel("Synthetic benchmark regime")
    ax.legend(frameon=False, loc="upper left")
    style_ax(ax)
    panel_label(ax, "(b)")

    save_all_formats(fig, "Fig3")


def build_fig4():
    p5 = find_json("phase5_real_vitaminc_revisions.json")
    sat = find_json("task2d_satimage_drift_v3.json")["new_full_cluster_drift"]

    vit_asym = p5["modes"]["asymmetric_cFP4"]
    vit_order = [
        ("LogReg (ClusterFeat)", "LogReg (CF)"),
        ("DS (Cluster)", "DS (Cluster)"),
        ("CMCH (B={0.85,1.15})", "CMCH (B)"),
        ("Naive (mean)", "Naive (mean)"),
        ("CMCH (beta=1)", "CMCH (β = 1)"),
        ("Minimax (lambda=0)", "Stage-1 Minimax"),
        ("GradedGate", "GradedGate"),
        ("Naive (sum z/sigma^2)", "Naive (sum)"),
    ]
    sat_order = [
        ("LogReg (ClusterFeat)", "LogReg (CF)"),
        ("CMCH (B={0.85,1.15})", "CMCH (B)"),
        ("Two-Level (Cautious->DS)", "Two-Level"),
        ("CMCH (beta=1)", "CMCH (β = 1)"),
        ("Minimax (lambda=0)", "Stage-1 Minimax"),
        ("GradedGate", "GradedGate"),
        ("DS (Cluster)", "DS (Cluster)"),
        ("Naive (mean)", "Naive (mean)"),
        ("Cattaneo-2011 (Cluster)", "Cattaneo-2011"),
        ("Naive (sum z/sigma^2)", "Naive (sum)"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(190 * MM_TO_IN, 82 * MM_TO_IN), gridspec_kw={"wspace": 0.44})
    for ax, src, ord_list, plbl, xl, fmt in [
        (axes[0], vit_asym, vit_order, "(a)", "Mean asymmetric AURC (cFP = 4, 20 splits)", "{:.3f}"),
        (axes[1], sat, sat_order, "(b)", "Mean asymmetric AURC (cFP = 4, 30 splits)", "{:.4f}"),
    ]:
        items = [(disp, src[jk]["mean"], src[jk]["ci95"]) for jk, disp in ord_list if jk in src]
        y_pos = np.arange(len(items))
        means = [x[1] for x in items]
        cis = [x[2] for x in items]
        labels = [x[0] for x in items]
        colors = [PALETTE.get(lb, "#777777") for lb in labels]
        ax.barh(y_pos, means, xerr=cis, height=0.64, color=colors, edgecolor="#222222", linewidth=0.45,
                error_kw={"elinewidth": 0.75, "capsize": 1.8, "ecolor": "#111111"})
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlabel(xl)
        xmax = max(m + c for m, c in zip(means, cis))
        ax.set_xlim(0, xmax * 1.25)
        for yp, m, c in zip(y_pos, means, cis):
            ax.text(m + c + xmax * 0.02, yp, fmt.format(m), va="center", ha="left", fontsize=6.8)
        style_ax(ax)
        panel_label(ax, plbl)

    save_all_formats(fig, "Fig4")


def build_fig_s1():
    d2c = find_json("task2c_part1.json")
    t1c = d2c["item4_task1c_binary_flip_no_jitter"]
    settings = t1c["settings"]
    summ = t1c["summary"]

    pred = np.array([s["pred_eps_star"] for s in settings])
    obs = np.array([s["obs_crossing"] for s in settings])
    lo = np.array([s["ci95_lo"] for s in settings])
    hi = np.array([s["ci95_hi"] for s in settings])
    yerr = np.vstack([np.maximum(0.0, obs - lo), np.maximum(0.0, hi - obs)])

    fig, ax = plt.subplots(1, 1, figsize=(140 * MM_TO_IN, 74 * MM_TO_IN))
    lim_max = max(float(np.max(pred)), float(np.max(hi))) * 1.16
    ax.plot([0, lim_max], [0, lim_max], color="#555555", linestyle="--", linewidth=0.9, label="Identity (y = x)")
    ax.errorbar(pred, obs, yerr=yerr, fmt="o", color=PALETTE["CMCH (β = 1)"], ecolor="#222222",
                markersize=4.5, capsize=2.2, elinewidth=0.8, label=f"12 settings (R² = {summ['r2']:.4f}, MAE = {summ['mae']:.4f})")
    ax.set_xlim(0, lim_max)
    ax.set_ylim(0, lim_max)
    ax.set_xlabel(r"Predicted population crossing $\varepsilon^*_{\mathrm{pop}}$")
    ax.set_ylabel("Observed crossing (95% CI)")
    ax.legend(frameon=False, loc="upper left")
    style_ax(ax)
    save_all_formats(fig, "FigS1")


def write_alt_text():
    alt = """# Alternative Text for Publication Figures

- **Fig1 (`Fig1.pdf` / `Fig1.tif`)**: Two-panel horizontal bar chart comparing mean AURC with 95% t-intervals over 50 seeds for seven evidence-fusion methods under binary 0–1 loss. Panel (a) shows controlled binary results where Stage-1 Minimax reduces mean AURC from 0.1636 (Naive sum) to 0.0397 (96.1% of the gain to CMCH at 0.0346), while Cattaneo-2011 achieves 0.0246 and Oracle Bayes achieves 0.0166. Panel (b) shows non-oracle binary results where Stage-1 Minimax and CMCH closely track each other well below naive summation.
- **Fig2 (`Fig2.pdf` / `Fig2.tif`)**: Two-panel plot of the Phase VI K = 4 asymmetric cost sweep across 20 seeds (C1 1:1, C2 2:1, C3 5:2, C4 10:3). Panel (a) plots mean AURC with 95% CIs under a 5%-error external conflict indicator, showing CMCH (β = 1) below Cattaneo-2011, DS, Stage-1 Minimax, and GradedGate at C3 and C4, while equal-budget EpsContam PA significantly beats CMCH at C3 (0.2924 vs. 0.2960, Holm p = 0.0096) and edges below at C4 (0.3768 vs. 0.3789, p = 0.4110), and SoftGate (0.2943; 0.3778) matches CMCH (p >= 0.319). Panel (b) shows paired AURC differences under the detector-free TV proxy, where gains over Cattaneo-2011, DS, and Stage-1 vanish near zero.
- **Fig3 (`Fig3.pdf` / `Fig3.tif`)**: Two-panel chart of conflict-signal noise stratification and detector-free behavior. Panel (a) plots Holm-significant wins out of 16 cells per external detector flip rate (ε = 0.00, 0.05, 0.10, 0.20), showing CMCH wins 27/64 against fixed GradedGate but only 6/64 against SoftGate (SoftGate wins 15/64) and 0/64 against LearnedGate (LearnedGate wins 64/64). Panel (b) compares Stage-1 Minimax, detector-free CMCH, and external-signal CMCH across four synthetic regimes over 30 seeds.
- **Fig4 (`Fig4.pdf` / `Fig4.tif`)**: Two-panel horizontal bar chart of real-world asymmetric-loss (cFP = 4) benchmarks with 95% CIs. Panel (a) shows real VitaminC Wikipedia revision bundles (20 page-disjoint splits), where Stage-1 dependence correction prevents naive-sum collapse (1.402 to 0.652) and supervised LogReg (0.552) and DS (0.559) lead. Panel (b) shows corrected full-cluster drifted Satimage (K = 6, 30 splits), where LogReg (0.0201) leads significantly while CMCH (β = 1, 0.0313), Stage-1 Minimax (0.0314), GradedGate (0.0317), and DS (0.0319) cluster closely well below Cattaneo-2011 (0.0886) and Naive sum (0.1006).
- **FigS1 (`FigS1.pdf` / `FigS1.tif`)**: Scatter plot with 95% bootstrap error bars comparing prospectively predicted population phase-boundary crossings ε*_pop against observed empirical crossings across 12 held-out (π, cFP) settings (200 seeds each, binary-flip indicator), aligning closely with the identity line (R² = 0.9879, MAE = 0.0041, 10/12 inside 95% CI).
"""
    (OUT_DIR / "figures_alt_text.md").write_text(alt, encoding="utf-8")
    print("Wrote figures_alt_text.md")


def main():
    configure_rc()
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig_s1()
    write_alt_text()


if __name__ == "__main__":
    main()
