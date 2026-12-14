"""Exp 01: Align L33 raw subspace & LORO curves strictly to Post-LN (emb_layer_norm_after).

Fixes the Pre-LN vs Post-LN hook mismatch between b2_raw_subspace.py (encoder.layer[32])
and b2_sae_accounting / b2_sae_feature_complexity (emb_layer_norm_after).
Computes:
  1. Exact Post-LN clean & corrupt L33 hidden states for all 225 strong-effect NR30 clusters.
  2. Stable 100-train / 100-test curves (shared_svd, raw_neuron_axes, random_subspace, DiffMean)
     using exact EsmLMHead (verified against full model output).
  3. Paired AUC contrasts directly against existing Post-LN b2_sae_feature_complexity_layer33.
  4. 4-fold Leave-One-Residue-Out (LORO) across all 225 strong-effect clusters (C, D, E, H).
  5. Both native log-probability, donor-class log-probability, and logit-difference recovery.
"""
from __future__ import annotations
import os

import argparse
import hashlib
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

from models.interplm.b1_raw_hidden_patching import _masked_inputs, _mutate, _select_cases
from models.interplm.b2_sae_accounting import _sae_hook_module

DONOR_TOKENS = tuple("CDEH")
MUTANT_TOKENS = tuple("SNQ")
STANDARD_AA = tuple("ACDEFGHIKLMNPQRSTVWY")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def bootstrap_ci(values: np.ndarray, n_boot: int = 10000, seed: int = 20261208) -> dict[str, float]:
    vals = np.asarray(values, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return {"mean": float("nan"), "median": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    return {
        "n": int(len(vals)),
        "mean": float(vals.mean()),
        "median": float(np.median(vals)),
        "ci_low": float(np.quantile(means, 0.025)),
        "ci_high": float(np.quantile(means, 0.975)),
    }


def _project(delta: np.ndarray, basis: np.ndarray, k: int) -> np.ndarray:
    sel = basis[:, :k]
    return sel @ (sel.T @ delta)


def _auc_log2_k(ks: np.ndarray, ys: np.ndarray) -> float:
    x = np.log2(ks.astype(np.float64))
    span = float(x[-1] - x[0])
    return float(np.trapezoid(ys, x) / span) if span > 0 else float(np.mean(ys))


@torch.inference_mode()
def evaluate_head(
    head: torch.nn.Module,
    states: np.ndarray,
    native_ids: np.ndarray,
    donor_ids: list[int],
    non_donor_aa_ids: list[int],
    device: str,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (native_lp, donor_lp, donor_logit_diff) for each row of states."""
    n = len(states)
    native_lp = np.empty(n, dtype=np.float64)
    donor_lp = np.empty(n, dtype=np.float64)
    donor_logit_diff = np.empty(n, dtype=np.float64)
    donor_idx = torch.tensor(donor_ids, device=device, dtype=torch.long)
    non_donor_idx = torch.tensor(non_donor_aa_ids, device=device, dtype=torch.long)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        x = torch.from_numpy(states[start:end].astype(np.float32)).to(device)
        logits = head(x).float()
        lp = torch.log_softmax(logits, dim=-1)
        nid = torch.from_numpy(native_ids[start:end]).to(device=device, dtype=torch.long)
        native_lp[start:end] = lp.gather(1, nid[:, None]).squeeze(1).cpu().numpy()
        donor_lp[start:end] = torch.logsumexp(lp.index_select(1, donor_idx), dim=1).cpu().numpy()
        d_mean = logits.index_select(1, donor_idx).mean(dim=1)
        nd_mean = logits.index_select(1, non_donor_idx).mean(dim=1)
        donor_logit_diff[start:end] = (d_mean - nd_mean).cpu().numpy()
    return native_lp, donor_lp, donor_logit_diff


def run_split_eval(
    *,
    clean_mat: np.ndarray,
    corrupt_mat: np.ndarray,
    cases: pd.DataFrame,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    head: torch.nn.Module,
    native_ids: np.ndarray,
    donor_ids: list[int],
    non_donor_aa_ids: list[int],
    dimensions: list[int],
    device: str,
    seed: int,
    split_label: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    diff = clean_mat - corrupt_mat
    train_diff = diff[train_mask]
    _, svals, vt = np.linalg.svd(train_diff.astype(np.float64), full_matrices=False)
    svd_basis = vt.T.astype(np.float32)
    mean_abs = np.mean(np.abs(train_diff), axis=0)
    neuron_order = np.argsort(-mean_abs, kind="stable")
    neuron_basis = np.eye(diff.shape[1], dtype=np.float32)[:, neuron_order]

    # DiffMean (1D unit vector + raw mean vector)
    mean_vec = train_diff.mean(axis=0).astype(np.float32)
    mean_unit = (mean_vec / max(float(np.linalg.norm(mean_vec)), 1e-8))[:, None]

    random_bases: list[np.ndarray] = []
    max_k = min(max(dimensions), diff.shape[1])
    for r_idx in range(3):
        rng = np.random.default_rng(seed + 1000 + r_idx)
        q, _ = np.linalg.qr(rng.normal(size=(diff.shape[1], max_k)), mode="reduced")
        random_bases.append(q.astype(np.float32))

    test_idx = np.flatnonzero(test_mask)
    c_nlp, c_dlp, c_ld = evaluate_head(
        head, clean_mat[test_idx], native_ids[test_idx], donor_ids, non_donor_aa_ids, device
    )
    x_nlp, x_dlp, x_ld = evaluate_head(
        head, corrupt_mat[test_idx], native_ids[test_idx], donor_ids, non_donor_aa_ids, device
    )
    denom_n = c_nlp - x_nlp
    denom_d = c_dlp - x_dlp
    denom_l = c_ld - x_ld

    # Batch all patched states for fast exact evaluation
    meta_specs: list[tuple[str, int, int]] = []
    state_chunks: list[np.ndarray] = []
    n_test = len(test_idx)
    corrupt_test = corrupt_mat[test_idx]
    diff_test = diff[test_idx]

    for k in dimensions:
        if k > svd_basis.shape[1]:
            continue
        proj_svd = (diff_test @ svd_basis[:, :k]) @ svd_basis[:, :k].T
        meta_specs.append(("shared_svd", k, -1))
        state_chunks.append(corrupt_test + proj_svd)

        proj_neu = (diff_test @ neuron_basis[:, :k]) @ neuron_basis[:, :k].T
        meta_specs.append(("raw_neuron_axes", k, -1))
        state_chunks.append(corrupt_test + proj_neu)

        for r_idx, rb in enumerate(random_bases):
            proj_rnd = (diff_test @ rb[:, :k]) @ rb[:, :k].T
            meta_specs.append(("random_subspace", k, r_idx))
            state_chunks.append(corrupt_test + proj_rnd)

    # Also evaluate 1D DiffMean projection & fixed static DiffMean vector
    proj_dm = (diff_test @ mean_unit) @ mean_unit.T
    meta_specs.append(("diffmean_direction_proj", 1, -1))
    state_chunks.append(corrupt_test + proj_dm)

    meta_specs.append(("diffmean_static_add", 1, -1))
    state_chunks.append(corrupt_test + mean_vec[None, :])

    all_states = np.concatenate(state_chunks, axis=0)
    all_nids = np.tile(native_ids[test_idx], len(meta_specs))
    p_nlp, p_dlp, p_ld = evaluate_head(
        head, all_states, all_nids, donor_ids, non_donor_aa_ids, device
    )

    rows: list[dict[str, Any]] = []
    test_cases = cases.iloc[test_idx].reset_index(drop=True)
    for m_idx, (method, k, r_seed) in enumerate(meta_specs):
        sl = slice(m_idx * n_test, (m_idx + 1) * n_test)
        rn = np.where(np.abs(denom_n) >= 1e-6, (p_nlp[sl] - x_nlp) / denom_n, np.nan)
        rd = np.where(np.abs(denom_d) >= 0.05, (p_dlp[sl] - x_dlp) / denom_d, np.nan)
        rl = np.where(np.abs(denom_l) >= 1e-6, (p_ld[sl] - x_ld) / denom_l, np.nan)
        for i in range(n_test):
            rows.append({
                "split_label": split_label,
                "case_id": str(test_cases.loc[i, "case_id"]),
                "global_cluster_id": str(test_cases.loc[i, "global_cluster_id"]),
                "target_residue": str(test_cases.loc[i, "target_residue"]),
                "metal": str(test_cases.loc[i, "metal"]),
                "method": method,
                "dimension": int(k),
                "random_seed": int(r_seed),
                "native_gap": float(denom_n[i]),
                "donor_gap": float(denom_d[i]),
                "logit_diff_gap": float(denom_l[i]),
                "native_recovery": float(rn[i]),
                "native_recovery_clipped": float(np.clip(rn[i], 0.0, 1.0)) if np.isfinite(rn[i]) else np.nan,
                "donor_recovery": float(rd[i]),
                "donor_recovery_clipped": float(np.clip(rd[i], 0.0, 1.0)) if np.isfinite(rd[i]) else np.nan,
                "logit_diff_recovery": float(rl[i]),
                "logit_diff_recovery_clipped": float(np.clip(rl[i], 0.0, 1.0)) if np.isfinite(rl[i]) else np.nan,
            })

    case_df = pd.DataFrame(rows)
    # Average over random_seeds per case first so each cluster counts once
    collapsed = (
        case_df.groupby(
            ["split_label", "case_id", "global_cluster_id", "target_residue", "metal", "method", "dimension"],
            as_index=False,
        )
        .agg({
            "native_recovery": "mean",
            "native_recovery_clipped": "mean",
            "donor_recovery": "mean",
            "donor_recovery_clipped": "mean",
            "logit_diff_recovery": "mean",
            "logit_diff_recovery_clipped": "mean",
        })
    )
    summary_rows = []
    for (method, k), grp in collapsed.groupby(["method", "dimension"]):
        n_stat = bootstrap_ci(grp["native_recovery"].to_numpy(), seed=seed + k)
        nc_stat = bootstrap_ci(grp["native_recovery_clipped"].to_numpy(), seed=seed + 100 + k)
        d_stat = bootstrap_ci(grp["donor_recovery"].to_numpy(), seed=seed + 200 + k)
        dc_stat = bootstrap_ci(grp["donor_recovery_clipped"].to_numpy(), seed=seed + 300 + k)
        lc_stat = bootstrap_ci(grp["logit_diff_recovery_clipped"].to_numpy(), seed=seed + 400 + k)
        summary_rows.append({
            "split_label": split_label,
            "method": method,
            "dimension": int(k),
            "n_cases": int(len(grp)),
            "native_median": n_stat["median"],
            "native_mean_unclipped": n_stat["mean"],
            "native_clipped_mean": nc_stat["mean"],
            "native_clipped_ci_low": nc_stat["ci_low"],
            "native_clipped_ci_high": nc_stat["ci_high"],
            "donor_n_valid": d_stat["n"],
            "donor_median": d_stat["median"],
            "donor_clipped_mean": dc_stat["mean"],
            "donor_clipped_ci_low": dc_stat["ci_low"],
            "donor_clipped_ci_high": dc_stat["ci_high"],
            "logit_diff_clipped_mean": lc_stat["mean"],
        })
    return collapsed, pd.DataFrame(summary_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/runs/aaai27_final/exp01_l33_postln_align")
    args = parser.parse_args()

    torch.set_num_threads(2)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    b0_results = ROOT / "output/runs/b0_esm650m_mlm/cluster_balanced_v1/mlm_variant_results.tsv"
    variants = ROOT / "output/runs/b0_esm650m_mlm/cluster_balanced_v1/variant_manifest.tsv"
    metalpdb = ROOT / "data/upstream/metalsitebench_20260713/metalpdb/metalpdb_sites_qc_full.tsv"
    model_name = "facebook/esm2_t33_650M_UR50D"

    # Select ALL 225 strong-effect clusters (matching b2_raw_subspace & LORO exact order)
    cases_all = _select_cases(
        b0_results, variants, metalpdb,
        corruption_condition="site_joint",
        min_site_loss=0.10,
        min_specific_effect=0.05,
        max_cases=0,
    ).reset_index(drop=True)
    print(f"Selected total strong-effect clusters: {len(cases_all)}", flush=True)
    assert len(cases_all) == 225, f"Expected 225 strong clusters, got {len(cases_all)}"

    tokenizer = AutoTokenizer.from_pretrained(model_name, clean_up_tokenization_spaces=True, local_files_only=True)
    model = EsmForMaskedLM.from_pretrained(model_name, local_files_only=True).to(args.device)
    model.eval()
    hook_module, hook_name = _sae_hook_module(model, 33)
    assert hook_name == "post_final_layer_norm", hook_name

    donor_ids = [tokenizer.convert_tokens_to_ids(t) for t in DONOR_TOKENS]
    non_donor_aa_ids = [tokenizer.convert_tokens_to_ids(t) for t in STANDARD_AA if t not in DONOR_TOKENS]
    native_ids = np.array([tokenizer.convert_tokens_to_ids(str(r)) for r in cases_all["target_residue"]], dtype=np.int64)

    clean_rows, corrupt_rows = [], []
    max_head_err = 0.0
    for idx, case in enumerate(cases_all.itertuples(index=False), start=1):
        clean_seq = str(case.uniprot_sequence)
        corrupt_seq = _mutate(clean_seq, json.loads(case.mutations_json))
        tpos = int(case.target_position)
        captured: dict[str, torch.Tensor] = {}

        def grab(_m, _i, output, key="v"):
            captured[key] = output.detach().clone()

        h = hook_module.register_forward_hook(lambda m, i, o: grab(m, i, o, "clean"))
        try:
            with torch.inference_mode():
                c_out = model(**_masked_inputs(tokenizer, clean_seq, tpos, args.device))
        finally:
            h.remove()

        h = hook_module.register_forward_hook(lambda m, i, o: grab(m, i, o, "corrupt"))
        try:
            with torch.inference_mode():
                x_out = model(**_masked_inputs(tokenizer, corrupt_seq, tpos, args.device))
        finally:
            h.remove()

        c_h = captured["clean"][0, tpos].float()
        x_h = captured["corrupt"][0, tpos].float()
        clean_rows.append(c_h.cpu().numpy())
        corrupt_rows.append(x_h.cpu().numpy())

        # Verify standalone lm_head reproduces full model logits at Post-LN
        with torch.inference_mode():
            c_lp_full = torch.log_softmax(c_out.logits[0, tpos].float(), dim=-1)[native_ids[idx - 1]].item()
            c_lp_head = torch.log_softmax(model.lm_head(c_h[None, :])[0].float(), dim=-1)[native_ids[idx - 1]].item()
            max_head_err = max(max_head_err, abs(c_lp_full - c_lp_head))
        if idx % 25 == 0 or idx == len(cases_all):
            print(f"Extracted Post-LN L33 hidden: {idx}/{len(cases_all)} (max_head_err={max_head_err:.2e})", flush=True)

    clean_mat = np.stack(clean_rows).astype(np.float32)
    corrupt_mat = np.stack(corrupt_rows).astype(np.float32)

    # Cross-check against existing b3a Post-LN checkpoint on first 200 cases
    b3a_ckpt = np.load(ROOT / "output/runs/b3_contrastive_dictionary_pursuit_layer33/rank1_100train_100test_v1/feature_delta_checkpoint.npz")
    max_delta_diff = float(np.abs((clean_mat[:200] - corrupt_mat[:200]) - b3a_ckpt["raw_delta"]).max())
    print(f"Cross-check vs b3a Post-LN raw_delta (200 cases): max abs diff = {max_delta_diff:.3e}", flush=True)

    np.savez_compressed(
        out / "postln_225cases_cache.npz",
        case_id=cases_all["case_id"].astype(str).to_numpy(),
        global_cluster_id=cases_all["global_cluster_id"].astype(str).to_numpy(),
        target_residue=cases_all["target_residue"].astype(str).to_numpy(),
        metal=cases_all["metal"].astype(str).to_numpy(),
        clean_hidden=clean_mat,
        corrupt_hidden=corrupt_mat,
    )

    dims = [1, 2, 4, 8, 16, 32, 64]
    # 1. Stable 100 train / 100 test split (exact match to b2_raw_subspace & b2_sae_feature_complexity)
    train_200 = np.zeros(200, dtype=bool)
    train_200[:100] = True
    test_200 = ~train_200
    stable_cases, stable_summary = run_split_eval(
        clean_mat=clean_mat[:200],
        corrupt_mat=corrupt_mat[:200],
        cases=cases_all.iloc[:200].reset_index(drop=True),
        train_mask=train_200,
        test_mask=test_200,
        head=model.lm_head,
        native_ids=native_ids[:200],
        donor_ids=donor_ids,
        non_donor_aa_ids=non_donor_aa_ids,
        dimensions=dims,
        device=args.device,
        seed=20260721,
        split_label="stable_100train_100test",
    )
    stable_cases.to_csv(out / "stable_postln_case_metrics.tsv", sep="\t", index=False)
    stable_summary.to_csv(out / "stable_postln_summary.tsv", sep="\t", index=False)

    # 2. Paired AUC comparison directly against existing Post-LN b2_sae_feature_complexity_layer33
    sae_path = ROOT / "output/runs/b2_sae_feature_complexity_layer33/energy_behavior_100train_100test_v1/feature_set_patching.tsv"
    sae_df = pd.read_csv(sae_path, sep="\t", keep_default_na=False)
    sae_df["recovery_clipped"] = np.clip(sae_df["recovery_fraction"].astype(float), 0.0, 1.0)
    sae_collapsed = (
        sae_df[sae_df["dimension"].isin(dims)]
        .groupby(["case_id", "method", "dimension"], as_index=False)["recovery_clipped"]
        .mean()
    )
    raw_for_auc = stable_cases[stable_cases["method"].isin(["shared_svd", "raw_neuron_axes", "random_subspace"])][
        ["case_id", "method", "dimension", "native_recovery_clipped"]
    ].rename(columns={"native_recovery_clipped": "recovery_clipped"})
    combined_auc_src = pd.concat([sae_collapsed, raw_for_auc], ignore_index=True)

    # Compute per-case log2-k AUC for every method
    case_aucs = []
    for (cid, method), grp in combined_auc_src.groupby(["case_id", "method"]):
        grp = grp.sort_values("dimension")
        if len(grp) == len(dims):
            case_aucs.append({
                "case_id": cid,
                "method": method,
                "auc_log2k": _auc_log2_k(grp["dimension"].to_numpy(), grp["recovery_clipped"].to_numpy()),
            })
    auc_df = pd.DataFrame(case_aucs)
    auc_piv = auc_df.pivot(index="case_id", columns="method", values="auc_log2k").reset_index()

    contrast_pairs = [
        ("sae_energy_delta", "shared_svd"),
        ("sae_behavior_corr_delta", "shared_svd"),
        ("sae_case_oracle_delta", "shared_svd"),
        ("sae_energy_decoder_span", "shared_svd"),
        ("sae_energy_delta", "raw_neuron_axes"),
        ("sae_behavior_corr_delta", "raw_neuron_axes"),
        ("sae_energy_decoder_span", "sae_energy_delta"),
        ("sae_random_decoder_span", "random_subspace"),
        ("shared_svd", "raw_neuron_axes"),
    ]
    auc_contrasts = []
    for a, b in contrast_pairs:
        if a in auc_piv.columns and b in auc_piv.columns:
            diff_vals = (auc_piv[a] - auc_piv[b]).to_numpy()
            st = bootstrap_ci(diff_vals, seed=20261208)
            auc_contrasts.append({
                "method_a": a,
                "method_b": b,
                "mean_a": float(auc_piv[a].mean()),
                "mean_b": float(auc_piv[b].mean()),
                "diff_mean": st["mean"],
                "diff_ci_low": st["ci_low"],
                "diff_ci_high": st["ci_high"],
                "n_cases": st["n"],
            })
    pd.DataFrame(auc_contrasts).to_csv(out / "postln_auc_contrasts_vs_sae.tsv", sep="\t", index=False)

    # 3. 4-fold Leave-One-Residue-Out (LORO) across ALL 225 strong-effect clusters
    loro_cases_list, loro_sum_list = [], []
    for held in DONOR_TOKENS:
        tmask = cases_all["target_residue"].eq(held).to_numpy()
        trmask = ~tmask
        lc, ls = run_split_eval(
            clean_mat=clean_mat,
            corrupt_mat=corrupt_mat,
            cases=cases_all,
            train_mask=trmask,
            test_mask=tmask,
            head=model.lm_head,
            native_ids=native_ids,
            donor_ids=donor_ids,
            non_donor_aa_ids=non_donor_aa_ids,
            dimensions=dims,
            device=args.device,
            seed=20260721,
            split_label=f"loro_heldout_{held}",
        )
        loro_cases_list.append(lc)
        loro_sum_list.append(ls)
    pd.concat(loro_cases_list, ignore_index=True).to_csv(out / "loro_postln_case_metrics.tsv", sep="\t", index=False)
    loro_summary = pd.concat(loro_sum_list, ignore_index=True)
    loro_summary.to_csv(out / "loro_postln_summary.tsv", sep="\t", index=False)

    report = {
        "status": "completed",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "hook_point": hook_name,
        "max_head_vs_full_error": max_head_err,
        "max_delta_diff_vs_b3a_postln": max_delta_diff,
        "n_strong_clusters": len(cases_all),
        "stable_svd_k1_summary": stable_summary[(stable_summary["method"] == "shared_svd") & (stable_summary["dimension"].isin([1, 2, 4, 8, 16]))].to_dict(orient="records"),
        "auc_contrasts": auc_contrasts,
    }
    (out / "run_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("=== EXP01 DONE ===", flush=True)
    print(stable_summary[stable_summary["method"].isin(["shared_svd", "raw_neuron_axes", "random_subspace", "diffmean_static_add"]) & stable_summary["dimension"].isin([1, 2, 4, 8, 16, 64])].to_string(index=False))
    print("\n=== LORO Post-LN shared_svd k=1,2,4,8,16 ===")
    print(loro_summary[(loro_summary["method"] == "shared_svd") & (loro_summary["dimension"].isin([1, 2, 4, 8, 16]))][["split_label", "dimension", "n_cases", "native_median", "native_clipped_mean", "donor_median", "donor_clipped_mean"]].to_string(index=False))
    print("\n=== Post-LN AUC Contrasts vs SAE ===")
    print(pd.DataFrame(auc_contrasts).to_string(index=False))


if __name__ == "__main__":
    main()
