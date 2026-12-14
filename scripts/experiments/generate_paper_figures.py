"""Generate publication-grade vector PDF + 300-DPI PNG figures for InterProMet Flagship AAAI-27 Paper.

Upgraded to address every visual & scientific audit item:
  - figure2_biophysics_specificity.{pdf,png}:
      (a) Biophysical Coordination Gradient (distal sensitivity vs backbone carbonyl fraction)
      (b) Intermediate Log-Odds Synergy (n=128 strong pool, L29 -> L33)
      (c) Cross-Task Transfer (Head r>=0.76): highlights Cys sharing (83%/66%) vs Salt separation (0%)
  - figure3_microcircuit_scaling.{pdf,png}:
      (a) Masked Probing vs. Causal Write-In (n=128 identical masked targets)
      (b) Held-Out 8-Head Circuit (n=28, Option B — NO inset! Full curve + 95% bootstrap CIs + head callouts)
      (c) Scaling Emergence & ESM-C 600M (5 ESM-2 scales + independent ESM-C)
      (d) L30 Partner Chemistry (n=230 held-out partners, stat box moved to 100% empty bottom-right quadrant!)
  - figure4_sae_steering.{pdf,png}:
      (a) Desaturated Upstream SAE Audit (log-odds bars vs distinct log-p denoise/noise markers)
      (b) L33 Feature Fragmentation (explicitly labeled Clipped native log-p recovery)
      (c) BioLiP2 Conf. Trade-Off (n=210, non-redundant Coverage vs Unit-Dose Harmonic scatter!)
      (d) Same-Protocol L30 Partner Steering (100% apples-to-apples L30 comparison with collateral KL!)
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

ROOT = Path("/data/liubk/mb_projects2/InterProMet")
RUNS = ROOT / "output/runs"
FINAL = RUNS / "aaai27_final"
FLAG = RUNS / "flagship"
OUT = ROOT / "figures/flagship"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.8,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.85,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "lines.linewidth": 1.55,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})

# Cohesive Figure-1-harmonized scientific palette
NAVY = "#1B4965"
TEAL = "#21897E"
CORAL = "#C84B31"
AMBER = "#D9822B"
PURPLE = "#6C4AB6"
SLATE = "#52606D"
GRAY = "#94A3B8"
LIGHT_BG = "#F1F5F9"
LIGHT_TEAL = "#E6F4F1"
LIGHT_AMBER = "#FEF3C7"


def style_ax(ax, grid="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(axis=grid, linestyle="--", linewidth=0.45, alpha=0.45, color="#CBD5E1")
        ax.set_axisbelow(True)


def save_fig(fig, stem: str):
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"Saved {stem}.pdf and .png", flush=True)


# =============================================================================
# FIGURE 2 (1x3): Biophysical Gradient, Intermediate Synergy, Cross-Task Transfer
# =============================================================================
def make_figure2():
    f04_mp = pd.read_csv(FLAG / "f04_biophysical_boundary/metalpdb_nr30_biophysical_by_metal.tsv", sep="\t", keep_default_na=False)
    f04_j = pd.read_csv(FLAG / "f04_biophysical_boundary/joint932_with_biophysical_annotations.tsv", sep="\t", keep_default_na=False)
    f03_syn = pd.read_csv(FLAG / "f03_head_circuit_synergy/synergy_sublayer_summary.tsv", sep="\t", keep_default_na=False)
    f05_tr = pd.read_csv(FLAG / "f05_disulfide_salt_specificity/cross_task_l33_causal_transfer.tsv", sep="\t", keep_default_na=False)

    fig = plt.figure(figsize=(7.0, 2.38))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.05, 1.15, 1.05], wspace=0.40, left=0.075, right=0.985, top=0.88, bottom=0.19)

    # --- (a) Biophysical Coordination Gradient ---
    ax = fig.add_subplot(gs[0, 0])
    style_ax(ax, grid="both")
    rng = np.random.default_rng(20261214)
    metals = ["ZN", "CU", "FE", "MG", "MN", "CA"]
    m_colors = {"ZN": NAVY, "CU": TEAL, "FE": PURPLE, "MN": AMBER, "MG": SLATE, "CA": CORAL}
    mp_bb = dict(zip(f04_mp["metal"], f04_mp["frac_any_backbone"] * 100.0))
    offsets = {
        "ZN": (6, -3), "CU": (6, 2), "FE": (6, -2),
        "MN": (6, -9), "MG": (6, -3), "CA": (-44, -2),
    }
    for m in metals:
        vals = f04_j.loc[f04_j["metal"] == m, "delta_spec"].astype(float).to_numpy()
        mean_v = float(vals.mean())
        idx = rng.integers(0, len(vals), size=(5000, len(vals)))
        bmeans = vals[idx].mean(axis=1)
        lo, hi = float(np.quantile(bmeans, 0.025)), float(np.quantile(bmeans, 0.975))
        x_bb = mp_bb[m]
        ax.errorbar(x_bb, mean_v, yerr=[[mean_v - lo], [hi - mean_v]], fmt="o", ms=5.6,
                    color=m_colors[m], ecolor=m_colors[m], elinewidth=1.1, capsize=2.2, zorder=4)
        dx, dy = offsets[m]
        lbl = f"{m.title()}" + (" (n.s.)" if m == "CA" else "")
        ax.annotate(lbl, (x_bb, mean_v), xytext=(dx, dy), textcoords="offset points",
                    fontsize=6.9, fontweight="bold", color=m_colors[m])
    ax.axhline(0.0, color="#94A3B8", lw=0.7, ls=":")
    ax.axvspan(-2, 22, color=LIGHT_TEAL, alpha=0.45, zorder=0)
    ax.text(-1.5, 0.43, "Sidechain-\ndominated", ha="left", va="top", fontsize=6.0, color=TEAL, fontweight="bold")
    ax.text(60, 0.43, "Backbone &\nwater-rich", ha="center", va="top", fontsize=6.0, color=CORAL, fontweight="bold")
    ax.set_xlim(-3, 84)
    ax.set_ylim(-0.04, 0.44)
    ax.set_xlabel("NR30 sites w/ backbone O (%)")
    ax.set_ylabel(r"Distal $\Delta_{\mathrm{spec}}$ (nats)")
    ax.set_title("(a) Coordination Gradient")

    # --- (b) Intermediate Log-Odds Synergy (n=128) ---
    ax = fig.add_subplot(gs[0, 1])
    style_ax(ax, grid="y")
    ckpts = ["L29_out", "L30_attn", "L30_out", "L31_attn", "L31_out", "L32_attn", "L32_out", "L33_attn", "L33_out"]
    short_lbls = ["L29", "30a", "30", "31a", "31", "32a", "32", "33a", "33"]
    sub_s = f03_syn.set_index("checkpoint").loc[ckpts].reset_index()
    xs = np.arange(len(ckpts))
    j_v = sub_s["joint_nat_lo_mean"].to_numpy()
    s_v = sub_s["sum_single_nat_lo_mean"].to_numpy()

    ax.fill_between(xs, s_v, j_v, color=CORAL, alpha=0.18, label="Super-add. gap")
    ax.plot(xs, j_v, marker="o", ms=3.5, color=NAVY, label="Joint partners")
    ax.plot(xs, s_v, marker="s", ms=3.2, color=TEAL, ls="--", label=r"$\sum$ Singles")
    ax.annotate("L32: +0.41 (1.33×)\n71% super-add.", xy=(6, j_v[6]), xytext=(0.45, 2.38),
                fontsize=6.2, fontweight="bold", color=CORAL,
                arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.9, connectionstyle="arc3,rad=-0.16"),
                bbox=dict(boxstyle="round,pad=0.18", fc="#FFF5F3", ec=CORAL, lw=0.6))
    ax.set_xticks(xs)
    ax.set_xticklabels(short_lbls, fontsize=6.8)
    ax.set_ylim(0, 4.85)
    ax.set_xlabel("Sublayer readout (n=128 strong)")
    ax.set_ylabel("Native log-odds loss")
    ax.set_title("(b) Intermediate Synergy")
    ax.legend(frameon=False, loc="upper left", fontsize=6.3, handlelength=1.2, labelspacing=0.2)

    # --- (c) Cross-Task L33 Causal Transfer Matrix (5x5 Heatmap, k=1 log-odds) ---
    ax = fig.add_subplot(gs[0, 2])
    order = ["metal_all", "metal_cys", "metal_hde", "disulfide", "salt_bridge"]
    lbls = ["Metal\nAll", "Metal\nCys", "Metal\nH/D/E", "Disulf.\nC–C", "Salt\nD/E–K/R"]
    piv = f05_tr[f05_tr["k"] == 1].pivot(index="source_basis", columns="target_task", values="nat_lo_median").loc[order, order]
    mat = piv.to_numpy()
    ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=0.90, aspect="auto")
    for i in range(5):
        for j in range(5):
            val = mat[i, j]
            pct = 0.0 if abs(val * 100.0) < 0.5 else val * 100.0
            txt_col = "white" if val >= 0.48 else "#1E293B"
            ax.text(j, i, f"{pct:.0f}", ha="center", va="center", fontsize=6.6,
                    fontweight="bold" if (i == j or val >= 0.45) else "normal", color=txt_col)
    ax.set_xticks(range(5))
    ax.set_xticklabels(lbls, fontsize=6.3)
    ax.set_yticks(range(5))
    ax.set_yticklabels(["M-All", "M-Cys", "M-HDE", "Disulf.", "Salt"], fontsize=6.6)
    ax.set_xlabel("Target task (1D log-odds %)")
    ax.set_ylabel("Source SV1 basis")
    ax.set_title("(c) Cross-Task Transfer (r≥.76)")

    save_fig(fig, "figure2_biophysics_specificity")


# =============================================================================
# FIGURE 3 (2x2): Probing Dissociation, Promoted 8-Head Curve (Option B), Scaling, L30 Protocol
# =============================================================================
def make_figure3():
    f02 = pd.read_csv(FLAG / "f02_probing_dissociation/probing_masked_vs_unmasked_l0_l33.tsv", sep="\t", keep_default_na=False)
    f01l = pd.read_csv(FLAG / "f01_desaturation_variance/layers33_desaturated_summary.tsv", sep="\t", keep_default_na=False)
    f11h = pd.read_csv(FLAG / "f11_audit_completions/cumulative_topk_heads_te28_ci.tsv", sep="\t", keep_default_na=False)
    f03ld = pd.read_csv(FLAG / "f03_head_circuit_synergy/l30_sv1_sv4_partner_loadings.tsv", sep="\t", keep_default_na=False)

    fig = plt.figure(figsize=(7.0, 4.45))
    gs = GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.28, left=0.08, right=0.985, top=0.94, bottom=0.09)

    # --- (a) Masked Probing vs Desaturated Causal Write-In (n=128) ---
    ax = fig.add_subplot(gs[0, 0])
    style_ax(ax, grid="y")
    pr_msk = f02[(f02["cohort"] == "causal128_target") & (f02["condition"] == "masked") & (f02["layer"] >= 1)].sort_values("layer")
    t_den = f01l[(f01l["scope"] == "target") & (f01l["direction"] == "denoising")].sort_values("layer")
    t_noi = f01l[(f01l["scope"] == "target") & (f01l["direction"] == "noising")].sort_values("layer")
    p_den = f01l[(f01l["scope"] == "partners") & (f01l["direction"] == "denoising")].sort_values("layer")

    ax.axvspan(29.5, 33.4, color=LIGHT_AMBER, alpha=0.65, zorder=0)
    ax.plot(pr_msk["layer"], pr_msk["paired_acc"], color=TEAL, lw=1.7, ls="--", label="Masked probe acc.")
    ax.plot(p_den["layer"], p_den["nat_logodds_clip_mean"], color=AMBER, lw=1.4, label="Partner denoise (LO)")
    ax.plot(t_den["layer"], t_den["nat_logodds_clip_mean"], color=NAVY, lw=1.75, label="Target denoise (LO)")
    ax.plot(t_noi["layer"], t_noi["nat_logodds_clip_mean"], color=CORAL, lw=1.2, ls=":", marker="o", ms=2.1, markevery=3, label="Target noise (LO)")
    ax.text(31.4, 1.03, "L30–33", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=AMBER)
    ax.annotate("Probe saturates\n(90% by L28)", xy=(28, 0.898), xytext=(13.0, 0.57),
                fontsize=6.2, fontweight="bold", color=TEAL,
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.85))
    ax.set_xlim(1, 33.5)
    ax.set_ylim(-0.03, 1.14)
    ax.set_xticks([1, 6, 12, 18, 24, 29, 33])
    ax.set_xlabel("ESM-2-650M layer")
    ax.set_ylabel("Probe acc. / Log-odds frac.")
    ax.set_title("(a) Masked Probing vs. Causal Write-In")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.01, 0.34), fontsize=6.0, handlelength=1.3, labelspacing=0.18)

    # --- (b) OPTION B (NO INSET!): Held-Out Top-k Head Circuit with 95% CIs (n=28) ---
    ax = fig.add_subplot(gs[0, 1])
    style_ax(ax, grid="both")
    ks_h = [1, 2, 4, 8, 12, 20, 32]
    cd = f11h[(f11h["direction"] == "denoising") & (f11h["metric"] == "nat_logodds_frac") & (f11h["k_heads"].isin(ks_h))].sort_values("k_heads")
    cn = f11h[(f11h["direction"] == "noising") & (f11h["metric"] == "nat_logodds_frac") & (f11h["k_heads"].isin(ks_h))].sort_values("k_heads")

    ax.fill_between(cd["k_heads"], cd["ci_low"], cd["ci_high"], color=NAVY, alpha=0.15)
    ax.fill_between(cn["k_heads"], cn["ci_low"], cn["ci_high"], color=CORAL, alpha=0.13)
    ax.plot(cd["k_heads"], cd["mean"], marker="o", ms=4.2, color=NAVY, lw=1.7, label="Denoising (95% CI)")
    ax.plot(cn["k_heads"], cn["mean"], marker="s", ms=3.8, color=CORAL, ls="--", lw=1.45, label="Noising (95% CI)")

    # Vertical milestone at k=8 (1.2% of 660 heads)
    ax.axvline(8, color=TEAL, lw=1.0, ls=":")
    ax.scatter([8], [0.807], s=55, color=TEAL, zorder=6, edgecolors="white", lw=0.8)

    # Crisp, non-overlapping annotations highlighting hybrid contact + zero-contact heads
    ax.annotate("k=1: L33.H13\n(40%, contact w=6.4)", xy=(1, 0.399), xytext=(1.55, 0.25),
                fontsize=6.0, fontweight="bold", color=NAVY,
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.8))
    ax.annotate("k=4: +L32.H17, L33.H8 (0 wt),\nL33.H18 (68% / 65%)", xy=(4, 0.681), xytext=(4.8, 0.44),
                fontsize=5.9, color=SLATE,
                arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.8))
    ax.annotate("8 heads (1.2%):\n80.7% / 80.4%", xy=(8, 0.807), xytext=(11.2, 0.67),
                fontsize=6.2, fontweight="bold", color=TEAL,
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.9),
                bbox=dict(boxstyle="round,pad=0.18", fc=LIGHT_TEAL, ec=TEAL, lw=0.6))

    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32])
    ax.set_xticklabels(["1", "2", "4", "8", "16", "32"])
    ax.set_xlim(0.85, 38)
    ax.set_ylim(0.18, 1.07)
    ax.set_xlabel("Top-k heads (ranked train-100, eval held-out n=28)")
    ax.set_ylabel("Cumulative log-odds frac.")
    ax.set_title("(b) Held-Out 8-Head Circuit (n=28)")
    ax.legend(frameon=False, loc="upper left", fontsize=6.1, handlelength=1.4, labelspacing=0.18)

    # --- (c) 5-Point ESM-2 Scaling Emergence + Independent ESM-C 600M ---
    ax = fig.add_subplot(gs[1, 0])
    style_ax(ax, grid="y")
    models = ["esm2_8m", "esm2_35m", "esm2_150m", "esm2_650m", "esm2_3b", "esmc_600m"]
    m_lbls = ["8M", "35M", "150M", "650M", "3B", "ESM-C\n600M"]
    k1_lp, k1_lo, loro_mean, loro_min, loro_max = [], [], [], [], []
    for m in models:
        dfg = pd.read_csv(FLAG / f"f06_scaling_esmc/{m}/postln_geometry_and_loro.tsv", sep="\t")
        ho = dfg[(dfg["split"] == "heldout_split") & (dfg["k"] == 1)].iloc[0]
        k1_lp.append(float(ho["nat_lp_median"]))
        k1_lo.append(float(ho["nat_logodds_median"]))
        loro_vals = dfg[(dfg["split"].str.startswith("loro_")) & (dfg["k"] == 1)]["donor_lp_median"].to_numpy()
        loro_mean.append(float(loro_vals.mean()))
        loro_min.append(float(loro_vals.min()))
        loro_max.append(float(loro_vals.max()))

    xs = np.array([0, 1, 2, 3, 4, 5.4])
    ax.axvline(4.7, color="#CBD5E1", lw=0.9, ls="--")
    ax.plot(xs[:5], k1_lp[:5], marker="o", ms=4.5, color=NAVY, label="1D SVD (nat. log-p)")
    ax.plot(xs[:5], loro_mean[:5], marker="s", ms=4.2, color=TEAL, ls="--", label="1D LORO unseen AA")
    ax.plot(xs[:5], k1_lo[:5], marker="^", ms=4.2, color=PURPLE, ls=":", label="1D SVD (log-odds)")
    ax.scatter([xs[5]], [k1_lp[5]], marker="D", s=34, color=NAVY, zorder=5)
    ax.scatter([xs[5]], [loro_mean[5]], marker="D", s=32, color=TEAL, zorder=5)
    ax.scatter([xs[5]], [k1_lo[5]], marker="D", s=32, color=PURPLE, zorder=5)
    for xi, lm, lmn, lmx in zip(xs, loro_mean, loro_min, loro_max):
        ax.plot([xi, xi], [lmn, lmx], color=TEAL, lw=1.0, alpha=0.65)
    ax.text(5.4, 1.00, "96%", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=NAVY)
    ax.set_xticks(xs)
    ax.set_xticklabels(m_lbls, fontsize=6.9)
    ax.set_ylim(-0.02, 1.12)
    ax.set_ylabel("1D median recovery")
    ax.set_title("(c) Scaling Emergence & ESM-C")
    ax.legend(frameon=False, loc="upper left", fontsize=6.0, handlelength=1.25, labelspacing=0.18)

    # --- (d) L30 Partner Chemistry (n=230 held-out partners; stat box in EMPTY bottom-right!) ---
    ax = fig.add_subplot(gs[1, 1])
    style_ax(ax, grid="both")
    te_ld = f03ld[f03ld["split"] == "test"].copy()
    aa_col = {"C": NAVY, "H": TEAL, "D": CORAL, "E": AMBER}
    aa_mk = {"C": "o", "H": "^", "D": "s", "E": "D"}
    for aa in ("C", "H", "D", "E"):
        sub = te_ld[te_ld["partner_residue"] == aa]
        ax.scatter(sub["sv1"], sub["sv2"], s=14, alpha=0.45, color=aa_col[aa], marker=aa_mk[aa], edgecolors="none")
        mx, my = float(sub["sv1"].mean()), float(sub["sv2"].mean())
        ax.scatter([mx], [my], s=62, color=aa_col[aa], marker=aa_mk[aa], edgecolors="white", lw=1.0, zorder=6, label=f"{aa} (n={len(sub)})")
    ax.axhline(0, color="#CBD5E1", lw=0.75, ls=":")
    ax.axvline(0, color="#CBD5E1", lw=0.75, ls=":")
    # Placed in 100% EMPTY bottom-right quadrant (x=-55..+5, y=-54..-12)! Zero dots underneath!
    ax.text(5.0, -52.0, "SV1–4: 92–94% Value energy\n2.1–2.5× in top-12 $W_V$\nL31–33 V-only: 90% med LO",
            ha="right", va="bottom", fontsize=5.85, color=NAVY,
            bbox=dict(boxstyle="round,pad=0.22", fc=LIGHT_BG, ec="#CBD5E1", lw=0.6))
    ax.set_xlim(-175, 10)
    ax.set_ylim(-60, 105)
    ax.set_xlabel("L30 partner SV1 loading (Cys / universal)")
    ax.set_ylabel("L30 partner SV2 (D/E/H axis)")
    ax.set_title("(d) L30 Partner Chemistry (n=230)")
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=6.0, columnspacing=0.6, handletextpad=0.2)

    save_fig(fig, "figure3_microcircuit_scaling")


# =============================================================================
# FIGURE 4 (2x2): Desaturation Audit, Fragmentation (log-p), BioLiP2 Trade-Off, Same-Protocol L30
# =============================================================================
def make_figure4():
    f01s = pd.read_csv(FLAG / "f01_desaturation_variance/sae_desaturated_summary.tsv", sep="\t", keep_default_na=False)
    f10a = pd.read_csv(FLAG / "f10_modern_topk_sae/topk_sae_accounting_summary.tsv", sep="\t", keep_default_na=False)
    f10b = pd.read_csv(FLAG / "f10_modern_topk_sae/topk_sae_l33_budget_curve.tsv", sep="\t", keep_default_na=False)
    f11t2 = pd.read_csv(FLAG / "f11_audit_completions/table2_complete_dev94_conf210.tsv", sep="\t", keep_default_na=False)
    f08 = pd.read_csv(FLAG / "f08_single_seq_steering/single_seq_steering_summary.tsv", sep="\t", keep_default_na=False)
    f11l30 = pd.read_csv(FLAG / "f11_audit_completions/l30_sae_same_protocol_summary.tsv", sep="\t", keep_default_na=False)
    exp1_st = pd.read_csv(FINAL / "exp01_l33_postln_align/stable_postln_summary.tsv", sep="\t", keep_default_na=False)
    exp3_uns = pd.read_csv(FINAL / "exp03_b3m_recalibrate_fairness/unsupervised_pca_budget_curve_dev100.tsv", sep="\t", keep_default_na=False)
    sae_l33_cur = pd.read_csv(RUNS / "b2_sae_feature_complexity_analysis_layer33/energy_behavior_100train_100test_v1/feature_complexity_curve.tsv", sep="\t", keep_default_na=False)

    fig = plt.figure(figsize=(7.0, 4.48))
    gs_top = GridSpec(1, 2, figure=fig, left=0.08, right=0.985, top=0.94, bottom=0.56, wspace=0.28)
    gs_bot = GridSpec(1, 2, figure=fig, left=0.08, right=0.985, top=0.41, bottom=0.09, wspace=0.52)

    # --- (a) Desaturation Audit: Log-Odds Bars vs Log-P Markers (Clear Shift Visualization!) ---
    ax = fig.add_subplot(gs_top[0, 0])
    style_ax(ax, grid="y")

    def _get_f01(lyr, sc, d, m, col):
        return float(f01s[(f01s["layer"] == lyr) & (f01s["scope"] == sc) & (f01s["direction"] == d) & (f01s["method"] == m)][col].iloc[0])

    def _get_f10(lyr, sc, d, m, col):
        return float(f10a[(f10a["layer"] == lyr) & (f10a["scope"] == sc) & (f10a["direction"] == d) & (f10a["method"] == m)][col].iloc[0])

    labels_a = ["0.5×\nRaw", "ReLU\nSAE", "ReLU\nRes. ε", "TopK\nSAE", "TopK\nRes. ε"]
    den_lo = [
        _get_f01(30, "partners", "denoising", "half_raw_0.5x", "nat_logodds_clip_mean"),
        _get_f01(30, "partners", "denoising", "sae_recon", "nat_logodds_clip_mean"),
        _get_f01(30, "partners", "denoising", "residual_eps", "nat_logodds_clip_mean"),
        _get_f10(28, "partners", "denoising", "topk_sae_recon", "nat_lo_clip"),
        _get_f10(28, "partners", "denoising", "topk_residual_eps", "nat_lo_clip"),
    ]
    noi_lo = [
        _get_f01(30, "partners", "noising", "half_raw_0.5x", "nat_logodds_clip_mean"),
        _get_f01(30, "partners", "noising", "sae_recon", "nat_logodds_clip_mean"),
        _get_f01(30, "partners", "noising", "residual_eps", "nat_logodds_clip_mean"),
        _get_f10(28, "partners", "noising", "topk_sae_recon", "nat_lo_clip"),
        _get_f10(28, "partners", "noising", "topk_residual_eps", "nat_lo_clip"),
    ]
    den_lp = [
        _get_f01(30, "partners", "denoising", "half_raw_0.5x", "nat_lp_clip_mean"),
        _get_f01(30, "partners", "denoising", "sae_recon", "nat_lp_clip_mean"),
        _get_f01(30, "partners", "denoising", "residual_eps", "nat_lp_clip_mean"),
        _get_f10(28, "partners", "denoising", "topk_sae_recon", "nat_lp_clip"),
        _get_f10(28, "partners", "denoising", "topk_residual_eps", "nat_lp_clip"),
    ]
    noi_lp = [
        _get_f01(30, "partners", "noising", "half_raw_0.5x", "nat_lp_clip_mean"),
        _get_f01(30, "partners", "noising", "sae_recon", "nat_lp_clip_mean"),
        _get_f01(30, "partners", "noising", "residual_eps", "nat_lp_clip_mean"),
        _get_f10(28, "partners", "noising", "topk_sae_recon", "nat_lp_clip"),
        _get_f10(28, "partners", "noising", "topk_residual_eps", "nat_lp_clip"),
    ]
    xs = np.arange(len(labels_a))
    w = 0.34
    ax.bar(xs - w/2, den_lo, width=w, color=TEAL, alpha=0.88, label="Denoise (LO)")
    ax.bar(xs + w/2, noi_lo, width=w, color=CORAL, alpha=0.88, label="Noise (LO)")
    # Subtle vertical stems connecting log-odds bar top to saturated log-p marker
    for i in range(len(xs)):
        ax.plot([xs[i] - w/2, xs[i] - w/2], [den_lo[i], den_lp[i]], color=NAVY, lw=0.8, alpha=0.65, zorder=4)
        ax.plot([xs[i] + w/2, xs[i] + w/2], [noi_lo[i], noi_lp[i]], color="#7F1D1D", lw=0.8, alpha=0.65, zorder=4)
    ax.scatter(xs - w/2, den_lp, marker="D", s=17, facecolors="white", edgecolors=NAVY, lw=1.0, zorder=5, label=r"$\log p$ (den.)")
    ax.scatter(xs + w/2, noi_lp, marker="o", s=18, facecolors="white", edgecolors="#7F1D1D", lw=1.0, zorder=5, label=r"$\log p$ (noi.)")
    ax.axvline(2.5, color="#CBD5E1", lw=0.85, ls="--")
    ax.text(1.0, 0.92, "L30 ReLU (Partners)", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=NAVY)
    ax.text(3.5, 0.92, "L28 TopK (Partners)", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=PURPLE)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels_a, fontsize=6.6)
    ax.set_ylim(0, 1.24)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Clipped causal fraction")
    ax.set_title("(a) Upstream Desaturation Audit")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2, fontsize=5.6, handlelength=1.0, columnspacing=0.6, labelspacing=0.14)

    # --- (b) L33 Feature Fragmentation (Explicitly Clipped Native log-p Recovery) ---
    ax = fig.add_subplot(gs_top[0, 1])
    style_ax(ax, grid="y")
    ks = [1, 2, 4, 8, 16, 32, 64]
    svd_y = exp1_st[(exp1_st["method"] == "shared_svd") & (exp1_st["dimension"].isin(ks))].sort_values("dimension")["native_clipped_mean"].to_numpy()
    uns_y = exp3_uns[exp3_uns["method"] == "unsupervised_pca_variance_order"].sort_values("dimension")["native_clipped_mean"].to_numpy()
    relu_nat = sae_l33_cur[(sae_l33_cur["behavior_metric"] == "native_log_probability") & (sae_l33_cur["method"] == "sae_energy_delta") & (sae_l33_cur["dimension"].isin(ks))].sort_values("dimension")["mean"].to_numpy()
    relu_rnd = sae_l33_cur[(sae_l33_cur["behavior_metric"] == "native_log_probability") & (sae_l33_cur["method"] == "sae_random_decoder_span") & (sae_l33_cur["dimension"].isin(ks))].sort_values("dimension")["mean"].to_numpy()
    topk_nat = f10b[f10b["method"] == "TopK_SAE_natural_delta"].sort_values("k")["nat_lp_clip"].to_numpy()
    topk_spn = f10b[f10b["method"] == "TopK_SAE_decoder_span"].sort_values("k")["nat_lp_clip"].to_numpy()
    topk_rnd = f10b[f10b["method"] == "TopK_SAE_random_atoms_span"].sort_values("k")["nat_lp_clip"].to_numpy()

    ax.plot(ks, svd_y, marker="o", ms=3.4, color=NAVY, label="Raw Shared SVD")
    ax.plot(ks, uns_y, marker="s", ms=3.3, color=PURPLE, label="Unsup. Protein PCA")
    ax.plot(ks, topk_spn, marker="^", ms=3.4, color=TEAL, ls="--", label="TopK SAE span")
    ax.plot(ks, topk_nat, marker="^", ms=3.4, color=TEAL, label="TopK SAE natural")
    ax.plot(ks, relu_nat, marker="v", ms=3.4, color=CORAL, label="ReLU SAE natural")
    ax.plot(ks, relu_rnd, marker="D", ms=2.8, color=AMBER, ls=":", label="Rand. ReLU span (58%)")
    ax.plot(ks, topk_rnd, color=GRAY, ls=":", lw=1.2, label="Rand. TopK span (27%)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_ylim(-0.02, 1.32)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Dimension / feature budget k")
    ax.set_ylabel(r"Clipped native $\log p$ recovery")
    ax.set_title(r"(b) L33 Fragmentation ($\log p$)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.50, 1.02), ncol=2, fontsize=5.7, handlelength=1.15, columnspacing=0.65, labelspacing=0.14)

    # --- (c) NON-REDUNDANT BioLiP2 Conf Trade-Off (Coverage vs Unit-Dose Harmonic, n=210, LO) ---
    ax = fig.add_subplot(gs_bot[0, 0])
    style_ax(ax, grid="both")
    cf = f11t2[f11t2["split"] == "Conf210"].set_index("method")
    # Crisp leader-line fan-out into open left space (x=69..83) -> ZERO overlap!
    pts_c = [
        ("C4_Raw_SVD_r8",       "Raw SVD (r=8)",       NAVY,      "*", 105, (79.5, 0.825)),
        ("ReLU_C2_ContrastPCA", "ReLU Contrast PCA",   TEAL,      "s",  36, (71.0, 0.778)),
        ("ReLU_UnsupPCA",       "ReLU Unsup. PCA",     PURPLE,    "o",  40, (71.0, 0.735)),
        ("TopK_UnsupPCA",       "TopK Unsup. PCA",     "#8B6FC9", "o",  38, (71.0, 0.692)),
        ("ReLU_C1_SAE",         "ReLU C1 SAE",         CORAL,     "v",  38, (71.0, 0.648)),
        ("TopK_C1_SAE",         "TopK C1 SAE",         AMBER,     "^",  40, (71.0, 0.605)),
        ("TopK_Natural",        "Natural TopK (93%)",  "#2A9D8F", "D",  38, (79.0, 0.545)),
        ("Static_DiffMean_1D",  "1D DiffMean",         SLATE,     "P",  38, (74.0, 0.495)),
        ("ReLU_Natural",        "Natural ReLU",        "#E08E79", "v",  36, (73.5, 0.435)),
    ]
    for key, lbl, col, mk, sz, (tx, ty) in pts_c:
        r = cf.loc[key]
        x, y = float(r["cov_lo"]), float(r["harm_lo"])
        ax.scatter([x], [y], s=sz, marker=mk, color=col, edgecolors="white", lw=0.6, zorder=5)
        ax.annotate(lbl, xy=(x, y), xytext=(tx, ty), textcoords="data",
                    ha="left", va="center", fontsize=5.7,
                    fontweight="bold" if key in ("C4_Raw_SVD_r8", "TopK_Natural") else "normal",
                    color=col,
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.55, alpha=0.7, shrinkA=1, shrinkB=4))
    ax.set_xlim(69, 95.5)
    ax.set_ylim(0.40, 0.865)
    ax.set_xlabel("Dose-swept bidir. coverage (LO %)")
    ax.set_ylabel("Unit-dose harm. prog. (LO)")
    ax.set_title("(c) BioLiP2 Trade-Off (n=210)")

    # --- (d) 100% APPLES-TO-APPLES Same-Protocol L30 Partner Steering (test_100, LO + Collateral KL) ---
    ax = fig.add_subplot(gs_bot[0, 1])
    style_ax(ax, grid="x")
    f08m = f08.set_index("method")
    f11m = f11l30.set_index("method")
    l30_specs = [
        ("Full Raw L30 (upper)",      float(f11m.loc["L30_full_raw", "nat_logodds_harm_mean"]),           float(f11m.loc["L30_full_raw", "bg_kl_mean"]), SLATE),
        ("DonorCond 4D (no ref)",     float(f08m.loc["L30_zeroRef_DonorCond_4D", "nat_logodds_harm_mean"]), float(f08m.loc["L30_zeroRef_DonorCond_4D", "bg_kl_mean"]), TEAL),
        ("Paired SVD-8",              float(f08m.loc["L30_pairedRef_SVD8", "nat_logodds_harm_mean"]),       float(f08m.loc["L30_pairedRef_SVD8", "bg_kl_mean"]), NAVY),
        ("Single-Seq Ridge-8",        float(f08m.loc["L30_zeroRef_SingleSeq_Ridge8", "nat_logodds_harm_mean"]), float(f08m.loc["L30_zeroRef_SingleSeq_Ridge8", "bg_kl_mean"]), "#3B82A6"),
        ("Residual ε (paired)",       float(f11m.loc["L30_residual_eps", "nat_logodds_harm_mean"]),       float(f11m.loc["L30_residual_eps", "bg_kl_mean"]), PURPLE),
        ("DiffMean 1D (no ref)",      float(f08m.loc["L30_zeroRef_DiffMean_1D", "nat_logodds_harm_mean"]), float(f08m.loc["L30_zeroRef_DiffMean_1D", "bg_kl_mean"]), GRAY),
        ("Full ReLU SAE (paired)",    float(f11m.loc["L30_full_ReLU_SAE", "nat_logodds_harm_mean"]),      float(f11m.loc["L30_full_ReLU_SAE", "bg_kl_mean"]), CORAL),
        ("Natural SAE (k=32)",        float(f11m.loc["L30_natural_SAE_k32", "nat_logodds_harm_mean"]),    float(f11m.loc["L30_natural_SAE_k32", "bg_kl_mean"]), "#E08E79"),
    ]
    ys = np.arange(len(l30_specs))[::-1]
    ax.barh(ys, [b[1] for b in l30_specs], height=0.66, color=[b[3] for b in l30_specs], alpha=0.92)
    for y, (nm, hm, kl, _) in zip(ys, l30_specs):
        ax.text(hm + 0.015, y, f"{hm:.2f} (KL {kl:.4f})", va="center", ha="left", fontsize=5.7,
                fontweight="bold" if "DonorCond" in nm else "normal", color="#1E293B")
    ax.set_yticks(ys)
    ax.set_yticklabels([b[0] for b in l30_specs], fontsize=6.2)
    ax.set_xlim(0, 1.16)
    ax.set_xlabel("L30 bidir. log-odds harm. (collateral KL)")
    ax.set_title("(d) Same-Protocol L30 Steering")

    save_fig(fig, "figure4_sae_steering")


if __name__ == "__main__":
    make_figure2()
    make_figure3()
    make_figure4()
    print("ALL UPGRADED FLAGSHIP FIGURES GENERATED OK!", flush=True)
