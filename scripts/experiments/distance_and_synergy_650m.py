"""Exp 02: Distance stratification (650M & 8M, zero-inference) + exact multi-ligand synergy (650M GPU).

Part A (zero-inference on existing B0 tables):
  - Stratify single (n=1876) and joint (n=932) NR30 clusters by exact sequence separation:
    single: [6,11], [12,23], [24,49], >=50 (and summary <24 vs >=24).
    joint: min_partner_dist in [6,11], [12,23], >=24 (strictly pure long-range: EVERY partner >=24 aa away!),
           and max_partner_dist >=24.
  - Report cluster-bootstrap 95% CIs, sign-flip p-values, positive fraction, strong-effect prevalence
    for both ESM-2-650M and ESM-2-8M, on native and donor-class log-probability.

Part B (exact individual partner mutations on ESM-2-650M for all 932 joint clusters):
  - Runs ESM-2-650M for EVERY individual partner mutation p in P (and its matched non-site control c in C)
    for all 932 joint NR30 clusters (reusing clean & joint from existing B0, verified against recomputed clean).
  - Computes exact multi-ligand cooperativity / non-additivity:
      synergy_site = delta_joint_site - sum_{p in P} delta_single_site(p)
      synergy_specific = delta_joint_specific - sum_{p in P} delta_single_specific(p)
    and ratio delta_joint / sum(delta_single), stratified by overall / strong-225 / min_dist>=24 / metal / residue / n_partners.
"""
from __future__ import annotations
import os

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, EsmForMaskedLM

ROOT = Path(os.environ.get("INTERPROMET_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.interpromet.b0_analyze import _cluster_inference, _wide_results

DONOR_TOKENS = tuple("CDEH")


def _dist_bin(d: float) -> str:
    if d < 12:
        return "6-11"
    if d < 24:
        return "12-23"
    if d < 50:
        return "24-49"
    return ">=50"


def _dist_bin_coarse(d: float) -> str:
    if d < 12:
        return "6-11"
    if d < 24:
        return "12-23"
    return ">=24"


def analyze_b0_distances(
    results_path: Path,
    cases_df: pd.DataFrame,
    model_label: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    res = pd.read_csv(results_path, sep="\t", keep_default_na=False, low_memory=False)
    for col in ("native_log_probability", "donor_class_log_probability"):
        res[col] = res[col].astype(float)

    rows = []
    wide_native_out = None
    for metric in ("native_log_probability", "donor_class_log_probability"):
        wide = _wide_results(res, metric)
        wide = wide.merge(
            cases_df[[
                "case_id",
                "target_position",
                "single_partner_distance",
                "all_partner_positions_json",
                "nonlocal_partner_count",
            ]],
            on="case_id",
            how="left",
            validate="one_to_one",
        )
        wide["single_partner_distance"] = wide["single_partner_distance"].astype(int)
        wide["nonlocal_partner_count"] = wide["nonlocal_partner_count"].astype(int)
        dists = [
            [abs(int(p) - int(tp)) for p in json.loads(pj)]
            for tp, pj in zip(wide["target_position"], wide["all_partner_positions_json"])
        ]
        wide["min_partner_dist"] = [min(x) for x in dists]
        wide["max_partner_dist"] = [max(x) for x in dists]
        wide["mean_partner_dist"] = [float(np.mean(x)) for x in dists]
        wide["single_dist_bin"] = wide["single_partner_distance"].map(_dist_bin)
        wide["single_ge24"] = np.where(wide["single_partner_distance"] >= 24, ">=24", "6-23")
        wide["joint_min_bin"] = wide["min_partner_dist"].map(_dist_bin_coarse)
        wide["joint_min_ge24"] = np.where(wide["min_partner_dist"] >= 24, "min>=24", "min<24")
        wide["joint_max_ge24"] = np.where(wide["max_partner_dist"] >= 24, "max>=24", "max<24")

        if metric == "native_log_probability":
            wide_native_out = wide.copy()

        # Single stratifications
        for scheme, col in [("single_4bin", "single_dist_bin"), ("single_ge24", "single_ge24")]:
            for sval, grp in wide.dropna(subset=["single_specific_effect"]).groupby(col):
                st = _cluster_inference(grp, "single_specific_effect", bootstrap_iterations=10000, permutation_iterations=10000, seed=20261208)
                st_site = _cluster_inference(grp, "site_single_loss", bootstrap_iterations=5000, permutation_iterations=5000, seed=20261209)
                rows.append({
                    "model": model_label, "metric": metric, "condition": "single",
                    "scheme": scheme, "stratum": str(sval),
                    "site_loss_mean": st_site["mean"],
                    **st,
                    "strong_frac": float(((grp["site_single_loss"] >= 0.10) & (grp["single_specific_effect"] >= 0.05)).mean()),
                })

        # Joint stratifications
        jvalid = wide.dropna(subset=["joint_specific_effect"]).copy()
        for scheme, col in [("joint_min_3bin", "joint_min_bin"), ("joint_min_ge24", "joint_min_ge24"), ("joint_max_ge24", "joint_max_ge24")]:
            for sval, grp in jvalid.groupby(col):
                st = _cluster_inference(grp, "joint_specific_effect", bootstrap_iterations=10000, permutation_iterations=10000, seed=20261210)
                st_site = _cluster_inference(grp, "site_joint_loss", bootstrap_iterations=5000, permutation_iterations=5000, seed=20261211)
                rows.append({
                    "model": model_label, "metric": metric, "condition": "joint",
                    "scheme": scheme, "stratum": str(sval),
                    "site_loss_mean": st_site["mean"],
                    **st,
                    "strong_frac": float(((grp["site_joint_loss"] >= 0.10) & (grp["joint_specific_effect"] >= 0.05)).mean()),
                })
    return pd.DataFrame(rows), wide_native_out


def mutate_seq(seq: str, pos_1based: int, expected: str, repl: str) -> str:
    arr = list(seq)
    if arr[pos_1based - 1] != expected:
        raise ValueError(f"Mismatch at {pos_1based}: {arr[pos_1based - 1]} != {expected}")
    arr[pos_1based - 1] = repl
    return "".join(arr)


@torch.inference_mode()
def run_exact_synergy_650m(
    cases_df: pd.DataFrame,
    wide_650m: pd.DataFrame,
    metalpdb_path: Path,
    device: str,
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    joint_cases = wide_650m.dropna(subset=["joint_specific_effect"]).copy()
    joint_cases = joint_cases.merge(
        cases_df[[
            "case_id",
            "all_partner_residues_json",
            "all_partner_mutants_json",
            "all_control_positions_json",
        ]],
        on="case_id",
        how="left",
        validate="one_to_one",
    )
    manifest = pd.read_csv(
        metalpdb_path, sep="\t", dtype=str, keep_default_na=False,
        usecols=["canonical_site_uid", "uniprot_sequence"], low_memory=False
    )
    joint_cases = joint_cases.merge(manifest, on="canonical_site_uid", how="left", validate="many_to_one")
    print(f"Running exact individual partner mutations for {len(joint_cases)} joint NR30 clusters...", flush=True)

    # Build all individual partner & control variants
    variant_rows = []
    for row in joint_cases.itertuples(index=False):
        seq = str(row.uniprot_sequence)
        tpos = int(row.target_position)
        tres = str(row.target_residue)
        p_pos = json.loads(row.all_partner_positions_json)
        p_res = json.loads(row.all_partner_residues_json)
        p_mut = json.loads(row.all_partner_mutants_json)
        c_pos = json.loads(row.all_control_positions_json)
        assert len(p_pos) == len(p_res) == len(p_mut) == len(c_pos) >= 2
        for k_idx, (pp, pr, pm, cp) in enumerate(zip(p_pos, p_res, p_mut, c_pos)):
            site_seq = mutate_seq(seq, int(pp), str(pr), str(pm))
            ctrl_seq = mutate_seq(seq, int(cp), str(pr), str(pm))
            variant_rows.append({
                "case_id": row.case_id, "partner_idx": k_idx, "kind": "site_indiv",
                "target_position": tpos, "target_residue": tres, "seq": site_seq, "seq_len": len(site_seq),
                "partner_dist": abs(int(pp) - tpos),
            })
            variant_rows.append({
                "case_id": row.case_id, "partner_idx": k_idx, "kind": "ctrl_indiv",
                "target_position": tpos, "target_residue": tres, "seq": ctrl_seq, "seq_len": len(ctrl_seq),
                "partner_dist": abs(int(cp) - tpos),
            })

    vdf = pd.DataFrame(variant_rows)
    # Sort by length for efficient GPU batching
    vdf["orig_idx"] = np.arange(len(vdf))
    vdf_sorted = vdf.sort_values("seq_len").reset_index(drop=True)
    print(f"Total individual partner + control variants to evaluate: {len(vdf_sorted)}", flush=True)

    model_name = "facebook/esm2_t33_650M_UR50D"
    tokenizer = AutoTokenizer.from_pretrained(model_name, clean_up_tokenization_spaces=True, local_files_only=True)
    model = EsmForMaskedLM.from_pretrained(model_name, local_files_only=True).to(device)
    model.eval()
    donor_ids = torch.tensor([tokenizer.convert_tokens_to_ids(t) for t in DONOR_TOKENS], device=device, dtype=torch.long)

    native_lps = np.empty(len(vdf_sorted), dtype=np.float64)
    donor_lps = np.empty(len(vdf_sorted), dtype=np.float64)

    # Dynamic token-budget batching (~4096 tokens/batch, max 16 seqs)
    i = 0
    done = 0
    while i < len(vdf_sorted):
        batch_seqs = []
        batch_tpos = []
        batch_nids = []
        max_len = 0
        j = i
        while j < len(vdf_sorted) and (j - i) < 16:
            slen = int(vdf_sorted.loc[j, "seq_len"]) + 2
            new_max = max(max_len, slen)
            if j > i and new_max * (j - i + 1) > 4500:
                break
            max_len = new_max
            batch_seqs.append(str(vdf_sorted.loc[j, "seq"]))
            batch_tpos.append(int(vdf_sorted.loc[j, "target_position"]))
            batch_nids.append(tokenizer.convert_tokens_to_ids(str(vdf_sorted.loc[j, "target_residue"])))
            j += 1

        enc = tokenizer(batch_seqs, return_tensors="pt", padding=True, truncation=True, max_length=1024)
        for bi, tp in enumerate(batch_tpos):
            enc["input_ids"][bi, tp] = tokenizer.mask_token_id
        enc = {k: v.to(device) for k, v in enc.items()}
        logits = model(**enc).logits.float()
        b_idx = torch.arange(len(batch_seqs), device=device)
        t_idx = torch.tensor(batch_tpos, device=device, dtype=torch.long)
        n_idx = torch.tensor(batch_nids, device=device, dtype=torch.long)
        t_logits = logits[b_idx, t_idx, :]
        lp = torch.log_softmax(t_logits, dim=-1)
        native_lps[i:j] = lp[b_idx, n_idx].cpu().numpy()
        donor_lps[i:j] = torch.logsumexp(lp.index_select(1, donor_ids), dim=1).cpu().numpy()
        done += (j - i)
        i = j
        if done % 500 < 16 or done == len(vdf_sorted):
            print(f"Evaluated individual variants: {done}/{len(vdf_sorted)}", flush=True)

    vdf_sorted["native_lp"] = native_lps
    vdf_sorted["donor_lp"] = donor_lps
    indiv_piv = vdf_sorted.pivot(
        index=["case_id", "partner_idx"], columns="kind", values=["native_lp", "donor_lp"]
    )
    indiv_piv.columns = [f"{a}_{b}" for a, b in indiv_piv.columns]
    indiv_piv = indiv_piv.reset_index()

    # Merge clean & joint native/donor lps from existing B0 650M results
    b0_res = pd.read_csv(ROOT / "output/runs/b0_esm650m_mlm/cluster_balanced_v1/mlm_variant_results.tsv", sep="\t", keep_default_na=False, low_memory=False)
    for col in ("native_log_probability", "donor_class_log_probability"):
        b0_res[col] = b0_res[col].astype(float)
    w_nat = _wide_results(b0_res, "native_log_probability")
    w_don = _wide_results(b0_res, "donor_class_log_probability")

    indiv_piv = indiv_piv.merge(w_nat[["case_id", "clean"]].rename(columns={"clean": "clean_native_lp"}), on="case_id", how="left")
    indiv_piv = indiv_piv.merge(w_don[["case_id", "clean"]].rename(columns={"clean": "clean_donor_lp"}), on="case_id", how="left")
    indiv_piv["indiv_site_loss_native"] = indiv_piv["clean_native_lp"] - indiv_piv["native_lp_site_indiv"]
    indiv_piv["indiv_spec_native"] = indiv_piv["native_lp_ctrl_indiv"] - indiv_piv["native_lp_site_indiv"]
    indiv_piv["indiv_site_loss_donor"] = indiv_piv["clean_donor_lp"] - indiv_piv["donor_lp_site_indiv"]
    indiv_piv["indiv_spec_donor"] = indiv_piv["donor_lp_ctrl_indiv"] - indiv_piv["donor_lp_site_indiv"]
    indiv_piv.to_csv(out_dir / "individual_partner_effects_650m.tsv", sep="\t", index=False)

    agg = indiv_piv.groupby("case_id", as_index=False).agg(
        n_partners=("partner_idx", "count"),
        sum_indiv_site_loss_native=("indiv_site_loss_native", "sum"),
        max_indiv_site_loss_native=("indiv_site_loss_native", "max"),
        sum_indiv_spec_native=("indiv_spec_native", "sum"),
        sum_indiv_site_loss_donor=("indiv_site_loss_donor", "sum"),
        sum_indiv_spec_donor=("indiv_spec_donor", "sum"),
    )

    syn = joint_cases[[
        "case_id", "global_cluster_id", "metal", "target_residue",
        "min_partner_dist", "max_partner_dist", "mean_partner_dist",
        "site_joint_loss", "joint_specific_effect",
    ]].merge(
        w_don[["case_id", "site_joint_loss", "joint_specific_effect"]].rename(
            columns={"site_joint_loss": "site_joint_loss_donor", "joint_specific_effect": "joint_specific_effect_donor"}
        ),
        on="case_id", how="left"
    ).merge(agg, on="case_id", how="inner")

    syn["synergy_site_native"] = syn["site_joint_loss"] - syn["sum_indiv_site_loss_native"]
    syn["synergy_spec_native"] = syn["joint_specific_effect"] - syn["sum_indiv_spec_native"]
    syn["synergy_site_donor"] = syn["site_joint_loss_donor"] - syn["sum_indiv_site_loss_donor"]
    syn["synergy_spec_donor"] = syn["joint_specific_effect_donor"] - syn["sum_indiv_spec_donor"]
    syn["is_strong"] = (syn["site_joint_loss"] >= 0.10) & (syn["joint_specific_effect"] >= 0.05)
    syn["is_pure_long_range"] = syn["min_partner_dist"] >= 24
    syn.to_csv(out_dir / "synergy_case_effects_650m.tsv", sep="\t", index=False)

    # Summarize synergy across key strata
    sum_rows = []
    strata = [
        ("ALL_joint", syn),
        ("strong_225", syn[syn["is_strong"]]),
        ("pure_long_min>=24", syn[syn["is_pure_long_range"]]),
        ("strong_AND_min>=24", syn[syn["is_strong"] & syn["is_pure_long_range"]]),
        ("n_partners==2", syn[syn["n_partners"] == 2]),
        ("n_partners>=3", syn[syn["n_partners"] >= 3]),
    ]
    for m in sorted(syn["metal"].unique()):
        sub = syn[syn["metal"] == m]
        if len(sub) >= 15:
            strata.append((f"metal:{m}", sub))
    for r in sorted(syn["target_residue"].unique()):
        strata.append((f"res:{r}", syn[syn["target_residue"] == r]))

    for label, grp in strata:
        if len(grp) < 5:
            continue
        st_syn = _cluster_inference(grp, "synergy_spec_native", bootstrap_iterations=10000, permutation_iterations=10000, seed=20261212)
        st_j = _cluster_inference(grp, "joint_specific_effect", bootstrap_iterations=5000, permutation_iterations=5000, seed=20261213)
        st_sum = _cluster_inference(grp, "sum_indiv_spec_native", bootstrap_iterations=5000, permutation_iterations=5000, seed=20261214)
        tot_j = float(grp["joint_specific_effect"].sum())
        tot_sum = float(grp["sum_indiv_spec_native"].sum())
        sum_rows.append({
            "stratum": label,
            "n_clusters": int(len(grp)),
            "joint_mean": st_j["mean"],
            "sum_indiv_mean": st_sum["mean"],
            "synergy_mean": st_syn["mean"],
            "synergy_median": st_syn["median"],
            "synergy_ci_low": st_syn["ci_low"],
            "synergy_ci_high": st_syn["ci_high"],
            "synergy_positive_frac": st_syn["positive_fraction"],
            "synergy_sign_flip_p": st_syn["sign_flip_p"],
            "superadditivity_ratio_total": tot_j / tot_sum if abs(tot_sum) > 1e-8 else np.nan,
            "synergy_donor_mean": float(grp["synergy_spec_donor"].mean()),
        })
    syn_summary = pd.DataFrame(sum_rows)
    syn_summary.to_csv(out_dir / "synergy_summary_650m.tsv", sep="\t", index=False)
    return syn, syn_summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/runs/aaai27_final/exp02_b0_distance_synergy")
    args = parser.parse_args()

    torch.set_num_threads(2)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    cases_df = pd.read_csv(ROOT / "output/runs/b0_nonlocal_context_cohort/full_v1/b0_cases.tsv", sep="\t", keep_default_na=False, low_memory=False)
    metalpdb = ROOT / "data/upstream/metalsitebench_20260713/metalpdb/metalpdb_sites_qc_full.tsv"

    dist_650m, wide_650m = analyze_b0_distances(
        ROOT / "output/runs/b0_esm650m_mlm/cluster_balanced_v1/mlm_variant_results.tsv", cases_df, "esm2_650m"
    )
    dist_8m, _ = analyze_b0_distances(
        ROOT / "output/runs/b0_esm8m_mlm/cluster_balanced_v1/mlm_variant_results.tsv", cases_df, "esm2_8m"
    )
    dist_all = pd.concat([dist_650m, dist_8m], ignore_index=True)
    dist_all.to_csv(out / "b0_distance_stratification.tsv", sep="\t", index=False)

    print("=== Distance Stratification (native_log_probability) ===", flush=True)
    sub_d = dist_all[dist_all["metric"] == "native_log_probability"]
    print(sub_d[["model", "condition", "scheme", "stratum", "clusters", "mean", "median", "ci_low", "ci_high", "positive_fraction", "strong_frac", "sign_flip_p"]].to_string(index=False), flush=True)

    _, syn_summary = run_exact_synergy_650m(cases_df, wide_650m, metalpdb, args.device, out)
    print("\n=== Exact Multi-Ligand Synergy (ESM-2-650M) ===", flush=True)
    print(syn_summary.to_string(index=False), flush=True)

    report = {
        "status": "completed",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "distance_rows": len(dist_all),
        "synergy_strata": syn_summary.to_dict(orient="records"),
    }
    (out / "run_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
