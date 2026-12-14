"""Verify Table 2, Table S6 paired bootstrap CIs, and Table S7 Layer-30 steering on CPU (stdlib only)."""

from __future__ import annotations

import csv
import json
from pathlib import Path


TABLE2_ORDER = [
    ("C4: Raw SVD (rank-8 reference)", "C4_Raw_SVD_r8", 8),
    ("C2: Contrast PCA -> ReLU span", "ReLU_C2_ContrastPCA", 32),
    ("Unsup. Protein PCA -> ReLU span", "ReLU_UnsupPCA", 32),
    ("10 Random Sketches -> ReLU span", "ReLU_Random10", 32),
    ("C1: Selected ReLU SAE -> ReLU span", "ReLU_C1_SAE", 32),
    ("Natural ReLU SAE (eps intact)", "ReLU_Natural", 32),
    ("TopK C2: Contrast PCA -> TopK span", "TopK_C2_ContrastPCA", 32),
    ("TopK Unsup. PCA -> TopK span", "TopK_UnsupPCA", 32),
    ("TopK C1: Selected TopK -> TopK span", "TopK_C1_SAE", 32),
    ("TopK 10 Random Sketches -> TopK span", "TopK_Random10", 32),
    ("Natural TopK SAE (eps intact)", "TopK_Natural", 32),
    ("1D Static DiffMean (zero input)", "Static_DiffMean_1D", 1),
]


def _read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def main() -> None:
    data_dir = Path(__file__).resolve().parents[1] / "data"
    t2 = _read_tsv(data_dir / "table2_complete_dev94_conf210.tsv")
    cis = _read_tsv(data_dir / "table2_paired_bootstrap_cis.tsv")
    meta = json.loads((data_dir / "biolip2_conf_family_components.json").read_text(encoding="utf-8"))
    l30_sae = _read_tsv(data_dir / "l30_sae_same_protocol_summary.tsv")
    l30_steer = _read_tsv(data_dir / "single_seq_steering_summary.tsv")

    assert meta["n_cases"] == 210 and meta["n_interpro_pfam_components"] == 169

    t2_map = {(r["split"], r["method"]): r for r in t2}
    print("=== Table 2: Calibrated Layer-33 Bidirectional Control (r = 8, k = 32) ===")
    print(f"BioLiP2 Confirmation: {meta['n_cases']} cases / {meta['n_interpro_pfam_components']} InterPro/Pfam components\n")
    header = (
        f"{'Method (Input -> Output Span)':38s} {'k':>2s} | "
        f"{'Dev Cov (lp/LO)':>15s} {'Dev Harm (lp/LO)':>16s} | "
        f"{'Conf Cov lp':>11s} {'Conf Cov LO':>11s} {'Conf Harm (lp/LO)':>17s} {'TV':>6s}"
    )
    print(header)
    print("-" * len(header))

    for label, key, k in TABLE2_ORDER:
        d = t2_map[("Dev94", key)]
        c = t2_map[("Conf210", key)]
        print(
            f"{label:38s} {k:2d} | "
            f"{float(d['cov_lp']):6.1f} / {float(d['cov_lo']):5.1f}  "
            f"{float(d['harm_lp']):6.3f} / {float(d['harm_lo']):6.3f}  | "
            f"{float(c['cov_lp']):11.1f} {float(c['cov_lo']):11.1f} "
            f"{float(c['harm_lp']):7.3f} / {float(c['harm_lo']):6.3f}  {float(c['tv']):6.3f}"
        )

    print("\n=== Table S6: Paired 10,000-Bootstrap 95% CIs (Desaturated Log-Odds) ===")
    ci_map = {(r["split"], r["contrast"], r["metric"]): r for r in cis}
    for sp in ("Dev94", "Conf210"):
        print(f"-- {sp} --")
        seen: list[str] = []
        for r in cis:
            if r["split"] == sp and r["contrast"] not in seen:
                seen.append(r["contrast"])
        for contrast in seen:
            rc = ci_map[(sp, contrast, "cov_lo")]
            rh = ci_map[(sp, contrast, "harm_lo")]
            print(
                f"  {contrast:26s} | "
                f"dCov = {float(rc['diff_mean']):+5.1f} pp [{float(rc['ci_low']):+5.1f}, {float(rc['ci_high']):+5.1f}] | "
                f"dHarm = {float(rh['diff_mean']):+.3f} [{float(rh['ci_low']):+.3f}, {float(rh['ci_high']):+.3f}]"
            )

    print("\n=== Table S7: Same-Protocol Layer-30 Partner Steering (n = 100, Log-Odds) ===")
    comb = list(l30_sae) + [r for r in l30_steer if r["method"].startswith("L30_")]
    comb.sort(key=lambda r: float(r["nat_logodds_harm_mean"]), reverse=True)
    for r in comb:
        print(
            f"  {r['method']:28s} | Fwd={float(r['nat_logodds_fwd_mean']):.3f} "
            f"Rev={float(r['nat_logodds_rev_mean']):.3f} "
            f"Harm={float(r['nat_logodds_harm_mean']):.3f} "
            f"(Med {float(r['nat_logodds_harm_median']):.3f}) | KL={float(r['bg_kl_mean']):.4f}"
        )

    c4_conf = t2_map[("Conf210", "C4_Raw_SVD_r8")]
    tk_nat_conf = t2_map[("Conf210", "TopK_Natural")]
    l30_map = {r["method"]: r for r in comb}
    assert abs(float(tk_nat_conf["cov_lo"]) - 92.85714285714286) < 1e-4
    assert abs(float(c4_conf["harm_lo"]) - 0.815) < 0.002
    assert abs(
        float(l30_map["L30_zeroRef_DonorCond_4D"]["nat_logodds_harm_mean"])
        / float(l30_map["L30_full_raw"]["nat_logodds_harm_mean"])
        - 0.9184
    ) < 0.005
    print("\nAll Table 2, Table S6, and Table S7 numerical checks: PASSED.")


if __name__ == "__main__":
    main()
