"""Exp 03: B3M metric recalibration + Dual Fairness Baselines + EsmLMHead readout geometry.

Covers ALL items from Exp 3:
  1. Extracts Post-LN L33 hidden states for the 27 primary confirmation cases (verified vs b3f raw_delta)
     AND extracts 10,000 general unmasked clean residue Post-LN L33 vectors from the 100 training clean
     proteins (ZERO overlap with dev 94 / conf 27; ZERO exposure to metal-site mutations or masking)
     to fit an UNSUPERVISED general-protein PCA basis (U_unsup).
  2. Re-evaluates ALL B3M controllers + NEW baselines on Dev (n=94) and Family-Disjoint Conf (n=27)
     at k in {16, 32}, r=8 with exact EsmLMHead (validated against saved b3m patching to <1e-4):
       - C1 (selected_sae -> sae_span)
       - C2 (raw_pca -> sae_span)
       - C3 (selected_sae -> raw_svd)
       - C4_raw_svd_upper_bound (raw_pca -> raw_svd, alpha=0)
       - C2_random_sketch_to_sae_span (NEW: 10 random orthonormal projections -> IDENTICAL SAE span!)
       - C2_unsupervised_pca_to_sae_span (NEW: top-k general-protein unsupervised PCA -> SAE span!)
       - C3_unsupervised_pca_to_raw_svd (NEW: top-k general-protein unsupervised PCA -> raw_svd!)
       - raw_top_neurons -> raw_svd
       - raw_random_sketch -> raw_svd (10 seeds)
       - DiffMean (1D zero-input static mean_raw_direction)
       - natural_sae_decoder (exact natural SAE activation delta, preserving eps)
       - shuffled_sae_to_sae_span
     Metrics (calibrated, zero survivor bias, zero overshoot bias):
       - forward_coverage, reverse_necessity_coverage, bidirectional_coverage (grid [0,2])
       - symmetric_dose_bidirectional_coverage (SAME single dose s in [0,2] passes >=0.6 in BOTH directions!)
       - clipped_fixed_harmonic_s1 (both directional progresses clipped strictly to [0,1] before harmonic mean)
       - unclipped_fixed_harmonic_s1 (for reconciliation with original b3m)
       - full_cohort_fixed_s1_tv_fwd / rev (averaged over ALL 94/27 cases, zero survivor bias)
       - logit_diff_fixed_harmonic_s1 (donor {C,D,E,H} vs non-donor 16-AA logit difference)
       - Selected CV alpha + paired bootstrap 95% CIs for key contrasts!
  3. Unsupervised PCA Top-k direct projection budget curve (k=1..64) on the 100 dev cases
     for direct comparison against natural SAE (sae_energy_delta) & shared_svd!
  4. L33 Rank-1 (SV1 & DiffMean) vs EsmLMHead readout geometry:
     - Exact local Jacobian of EsmLMHead at 100 training points (donor class log-prob gradient, 4-donor
       subspace, 20-AA subspace) AND decoder weight matrix alignment.
     - Residual recovery when projecting SV1 / Delta_h orthogonal to the 1D donor readout gradient or 4D donor subspace.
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

from models.interplm.b1_raw_hidden_patching import _masked_inputs, _mutate
from models.interplm.b2_sae_accounting import _sae_hook_module
from src.interpromet.b3b_reencoder_screen import _target_basis
from src.interpromet.behavior_aware_group_reencoder import coordinate_to_hidden, fit_group_reencoder
from src.interpromet.b3m_matched_controller_analyze import _bootstrap_mean
from src.interpromet.contrastive_dictionary_pursuit import residual_expanded_composite_basis

DONOR_TOKENS = tuple("CDEH")
STANDARD_AA = tuple("ACDEFGHIKLMNPQRSTVWY")


def _random_orthonormal(dim: int, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(dim, k)), mode="reduced")
    return q[:, :k].astype(np.float32)


def _top_variance_neurons(values: np.ndarray, budget: int) -> np.ndarray:
    sm = np.mean(np.square(values, dtype=np.float64), axis=0)
    return np.argsort(-sm, kind="stable")[:budget].astype(np.int64)


def _stratified_perm(labels: np.ndarray, seed: int) -> np.ndarray:
    out = np.arange(len(labels), dtype=np.int64)
    rng = np.random.default_rng(seed)
    for lab in np.unique(labels):
        idx = np.flatnonzero(labels == lab)
        out[idx] = rng.permutation(idx)
    return out


@torch.inference_mode()
def predict_head_all(
    head: torch.nn.Module,
    states: np.ndarray,
    donor_ids: list[int],
    aa_ids: list[int],
    non_donor_ids: list[int],
    device: str,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (donor_lp, aa_probs[N,20], donor_logit_diff)."""
    n = len(states)
    donor_lp = np.empty(n, dtype=np.float64)
    aa_probs = np.empty((n, len(aa_ids)), dtype=np.float32)
    logit_diff = np.empty(n, dtype=np.float64)
    d_idx = torch.tensor(donor_ids, device=device, dtype=torch.long)
    a_idx = torch.tensor(aa_ids, device=device, dtype=torch.long)
    nd_idx = torch.tensor(non_donor_ids, device=device, dtype=torch.long)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        x = torch.from_numpy(states[start:end].astype(np.float32)).to(device)
        logits = head(x).float()
        lp = torch.log_softmax(logits, dim=-1)
        donor_lp[start:end] = torch.logsumexp(lp.index_select(1, d_idx), dim=1).cpu().numpy()
        aa_probs[start:end] = torch.softmax(logits.index_select(1, a_idx), dim=-1).cpu().numpy()
        logit_diff[start:end] = (
            logits.index_select(1, d_idx).mean(dim=1) - logits.index_select(1, nd_idx).mean(dim=1)
        ).cpu().numpy()
    return donor_lp, aa_probs, logit_diff


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/runs/aaai27_final/exp03_b3m_recalibrate_fairness")
    args = parser.parse_args()

    torch.set_num_threads(2)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    RUNS = ROOT / "output/runs"
    B3A = RUNS / "b3_contrastive_dictionary_pursuit_layer33/rank1_100train_100test_v1"
    B3M_DEV = RUNS / "b3m_matched_controllers_layer33/development_k16_32_rank8_v1"
    JAC = RUNS / "b3g2_output_jacobian_layer33/200cases_20aa_v2"
    GROUP = RUNS / "b3j_feature_budget_groups_layer33/maximin_random_8_16_32_64_v1/group_evaluation.tsv"
    CONF_TABLE = RUNS / "b3f_family_heldout_cohort_layer33/interpro_pfam_disjoint_v1/confirmation_cases.tsv"
    CONF_CKPT = RUNS / "b3f_family_heldout_patching_layer33/39cases_36components_v1/family_heldout_feature_checkpoint.npz"
    METALPDB = ROOT / "data/upstream/metalsitebench_20260713/metalpdb/metalpdb_sites_qc_full.tsv"
    SAE_PATH = Path(os.environ.get("INTERPROMET_HOME", "."))
    MODEL_NAME = "facebook/esm2_t33_650M_UR50D"

    # Load model on GPU 2 for quick extraction of (a) conf27 hidden states, (b) 100 clean unmasked proteins for unsupervised PCA
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, clean_up_tokenization_spaces=True, local_files_only=True)
    model = EsmForMaskedLM.from_pretrained(MODEL_NAME, local_files_only=True).to(args.device)
    model.eval()
    hook_module, hook_name = _sae_hook_module(model, 33)
    assert hook_name == "post_final_layer_norm"

    donor_ids = [tokenizer.convert_tokens_to_ids(a) for a in DONOR_TOKENS]
    aa_ids = [tokenizer.convert_tokens_to_ids(a) for a in STANDARD_AA]
    non_donor_ids = [tokenizer.convert_tokens_to_ids(a) for a in STANDARD_AA if a not in DONOR_TOKENS]

    # Load dev / train L33 Post-LN caches
    cases_200 = pd.read_csv(B3A / "selected_cases.tsv", sep="\t", keep_default_na=False)
    group_table = pd.read_csv(GROUP, sep="\t", keep_default_na=False)
    b3a_npz = np.load(B3A / "feature_delta_checkpoint.npz")
    jac_npz = np.load(JAC / "output_jacobian_checkpoint.npz")
    assert np.array_equal(jac_npz["case_id"].astype(str), cases_200["case_id"].astype(str))

    raw_200 = b3a_npz["raw_delta"].astype(np.float32)
    z_200 = b3a_npz["feature_delta"].astype(np.float32)
    train_mask = b3a_npz["split"].astype(str) == "train"
    assert int(train_mask.sum()) == 100

    # Identify exact 94 dev cases evaluated in b3m
    saved_dev = pd.read_csv(B3M_DEV / "matched_controller_patching.tsv", sep="\t", keep_default_na=False, usecols=["case_id", "scale", "controller", "intervention_direction", "patched_donor_log_probability", "feature_budget"])
    saved_dev["scale"] = saved_dev["scale"].astype(float)
    saved_dev["patched_donor_log_probability"] = saved_dev["patched_donor_log_probability"].astype(float)
    saved_dev["feature_budget"] = saved_dev["feature_budget"].astype(int)
    dev_ids = set(saved_dev["case_id"].unique())
    dev_mask = cases_200["case_id"].isin(dev_ids).to_numpy()
    assert int(dev_mask.sum()) == 94 and not (train_mask & dev_mask).any()
    scales = np.sort(saved_dev["scale"].astype(float).unique())
    unit_idx = int(np.flatnonzero(np.isclose(scales, 1.0))[0])

    # Load manifest sequences
    manifest = pd.read_csv(METALPDB, sep="\t", dtype=str, keep_default_na=False, usecols=["canonical_site_uid", "uniprot_sequence"])
    seq_map = dict(zip(manifest["canonical_site_uid"], manifest["uniprot_sequence"]))

    # 1A. Extract Post-LN L33 hidden states for 27 primary confirmation cases
    conf_df = pd.read_csv(CONF_TABLE, sep="\t", keep_default_na=False)
    conf_27 = conf_df[conf_df["is_primary_confirmation"].astype(str).str.lower() == "true"].reset_index(drop=True)
    assert len(conf_27) == 27
    conf_ckpt = np.load(CONF_CKPT, allow_pickle=True)
    ckpt_idx_map = {str(cid): i for i, cid in enumerate(conf_ckpt["case_id"].astype(str))}

    conf_clean_list, conf_corrupt_list, conf_raw_list, conf_z_list = [], [], [], []
    max_conf_diff = 0.0
    for row in conf_27.itertuples(index=False):
        seq = seq_map[str(row.canonical_site_uid)]
        muts = json.loads(row.site_mutations_json)
        corrupt_seq = _mutate(seq, muts)
        tpos = int(row.target_position)
        cap = {}

        h = hook_module.register_forward_hook(lambda m, i, o: cap.__setitem__("clean", o.detach().clone()))
        try:
            with torch.inference_mode():
                model(**_masked_inputs(tokenizer, seq, tpos, args.device))
        finally:
            h.remove()

        h = hook_module.register_forward_hook(lambda m, i, o: cap.__setitem__("corrupt", o.detach().clone()))
        try:
            with torch.inference_mode():
                model(**_masked_inputs(tokenizer, corrupt_seq, tpos, args.device))
        finally:
            h.remove()

        ch = cap["clean"][0, tpos].float().cpu().numpy()
        xh = cap["corrupt"][0, tpos].float().cpu().numpy()
        ci = ckpt_idx_map[str(row.case_id)]
        max_conf_diff = max(max_conf_diff, float(np.abs((ch - xh) - conf_ckpt["raw_delta"][ci]).max()))
        conf_clean_list.append(ch)
        conf_corrupt_list.append(xh)
        conf_raw_list.append(conf_ckpt["raw_delta"][ci].astype(np.float32))
        conf_z_list.append(conf_ckpt["feature_delta"][ci].astype(np.float32))

    print(f"Extracted 27 confirmation Post-LN states; max diff vs b3f raw_delta = {max_conf_diff:.3e}", flush=True)
    assert max_conf_diff < 1e-4, max_conf_diff
    conf_corrupt = np.stack(conf_corrupt_list).astype(np.float32)
    conf_raw = np.stack(conf_raw_list).astype(np.float32)
    conf_clean = conf_corrupt + conf_raw
    conf_z = np.stack(conf_z_list).astype(np.float32)

    # 1B. Extract UNSUPERVISED general-protein Post-LN L33 hidden states from 100 training CLEAN UNMASKED proteins
    #     (zero overlap with dev/conf NR30 clusters, zero masking, zero metal-site mutations)
    rng_unsup = np.random.default_rng(20261208)
    train_cases = cases_200.loc[train_mask].reset_index(drop=True)
    unsup_vecs = []
    for row in train_cases.itertuples(index=False):
        seq = seq_map[str(row.canonical_site_uid)]
        cap = {}
        enc = tokenizer([seq], return_tensors="pt", padding=False, truncation=True, max_length=1024)
        enc = {k: v.to(args.device) for k, v in enc.items()}
        h = hook_module.register_forward_hook(lambda m, i, o: cap.__setitem__("h", o.detach().clone()))
        try:
            with torch.inference_mode():
                model(**enc)
        finally:
            h.remove()
        toks = cap["h"][0, 1 : len(seq) + 1].float().cpu().numpy()
        n_pick = min(100, len(toks))
        pick = rng_unsup.choice(len(toks), size=n_pick, replace=False)
        unsup_vecs.append(toks[pick])
    unsup_mat = np.concatenate(unsup_vecs, axis=0).astype(np.float64)
    unsup_centered = unsup_mat - unsup_mat.mean(axis=0, keepdims=True)
    _, unsup_svals, unsup_vt = np.linalg.svd(unsup_centered, full_matrices=False)
    unsup_pca_full = unsup_vt.T.astype(np.float32)
    print(f"Fitted UNSUPERVISED general-protein L33 PCA on {len(unsup_mat)} unmasked clean residues from 100 train proteins.", flush=True)

    # 2. Direct Top-k projection curve of UNSUPERVISED PCA on the 100 dev cases (for comparison against SAE & shared_svd!)
    dev100_mask = ~train_mask
    dev100_corrupt = jac_npz["corrupt_hidden"][dev100_mask].astype(np.float32)
    dev100_raw = raw_200[dev100_mask]
    dev100_clean = dev100_corrupt + dev100_raw
    dev100_cases = cases_200.loc[dev100_mask].reset_index(drop=True)
    dev100_nids = np.array([tokenizer.convert_tokens_to_ids(str(r)) for r in dev100_cases["target_residue"]], dtype=np.int64)

    # Also rank unsupervised PCA axes by training contrast energy (no new basis, just choosing which unsupervised PCs!)
    # AND by pure unsupervised variance order (PC 1..k, 100% blind to metal contrasts!)
    train_unsup_proj = raw_200[train_mask] @ unsup_pca_full
    unsup_energy_order = np.argsort(-np.mean(np.square(train_unsup_proj, dtype=np.float64), axis=0), kind="stable")
    unsup_pca_energy_ordered = unsup_pca_full[:, unsup_energy_order]

    @torch.inference_mode()
    def eval_native_lp(states: np.ndarray, nids: np.ndarray) -> np.ndarray:
        out_lp = np.empty(len(states), dtype=np.float64)
        for st in range(0, len(states), 512):
            ed = min(len(states), st + 512)
            x = torch.from_numpy(states[st:ed].astype(np.float32)).to(args.device)
            lp = torch.log_softmax(model.lm_head(x).float(), dim=-1)
            ni = torch.from_numpy(nids[st:ed]).to(device=args.device, dtype=torch.long)
            out_lp[st:ed] = lp.gather(1, ni[:, None]).squeeze(1).cpu().numpy()
        return out_lp

    c100_nlp = eval_native_lp(dev100_clean, dev100_nids)
    x100_nlp = eval_native_lp(dev100_corrupt, dev100_nids)
    gap100 = c100_nlp - x100_nlp
    unsup_curve_rows = []
    for basis_name, B in [("unsupervised_pca_variance_order", unsup_pca_full), ("unsupervised_pca_energy_order", unsup_pca_energy_ordered)]:
        for k in [1, 2, 4, 8, 16, 32, 64]:
            proj = (dev100_raw @ B[:, :k]) @ B[:, :k].T
            p_nlp = eval_native_lp(dev100_corrupt + proj, dev100_nids)
            rec = (p_nlp - x100_nlp) / gap100
            rec_c = np.clip(rec, 0.0, 1.0)
            unsup_curve_rows.append({
                "method": basis_name, "dimension": k, "n_cases": 100,
                "native_median": float(np.median(rec)),
                "native_clipped_mean": float(np.mean(rec_c)),
            })
    unsup_curve_df = pd.DataFrame(unsup_curve_rows)
    unsup_curve_df.to_csv(out / "unsupervised_pca_budget_curve_dev100.tsv", sep="\t", index=False)

    # 3. Complete calibrated B3M evaluation + Dual Fairness Baselines on Dev (n=94) and Conf (n=27)
    decoder = torch.load(SAE_PATH, map_location="cpu", weights_only=True)["decoder.weight"].numpy().astype(np.float32)
    train_raw = raw_200[train_mask]
    train_z = z_200[train_mask]
    weights = np.ones(100, dtype=np.float64)
    group_ids = cases_200.loc[train_mask, "global_cluster_id"].astype(str).to_numpy()
    target_1d = _target_basis(train_raw, 1, weights)
    raw_svd_8 = _target_basis(train_raw, 8, weights)
    diffmean_vec = train_raw.mean(axis=0).astype(np.float32)

    dev_corrupt = jac_npz["corrupt_hidden"][dev_mask].astype(np.float32)
    dev_raw = raw_200[dev_mask]
    dev_clean = dev_corrupt + dev_raw
    dev_z = z_200[dev_mask]
    dev_meta = cases_200.loc[dev_mask, ["case_id", "global_cluster_id"]].reset_index(drop=True)
    dev_meta["bootstrap_cluster_id"] = dev_meta["global_cluster_id"]

    conf_meta = conf_27[["case_id", "global_cluster_id", "semantic_component_id"]].copy().reset_index(drop=True)
    conf_meta["bootstrap_cluster_id"] = conf_meta["global_cluster_id"]

    cohorts = {
        "development": (dev_meta, dev_clean, dev_corrupt, dev_raw, dev_z),
        "confirmation": (conf_meta, conf_clean, conf_corrupt, conf_raw, conf_z),
    }

    # Precompute endpoints per cohort
    endpoints = {}
    for cname, (meta, cln, cor, _, _) in cohorts.items():
        c_lp, c_aa, c_ld = predict_head_all(model.lm_head, cln, donor_ids, aa_ids, non_donor_ids, args.device)
        x_lp, x_aa, x_ld = predict_head_all(model.lm_head, cor, donor_ids, aa_ids, non_donor_ids, args.device)
        endpoints[cname] = (c_lp, c_aa, c_ld, x_lp, x_aa, x_ld)

    random_seeds = tuple(range(101, 111))
    all_case_rows = []
    model_info_rows = []
    dev_validation_errs = {}

    def eval_controller_on_cohort(
        cname: str,
        ctrl_name: str,
        input_family: str,
        output_family: str,
        budget: int,
        vec: np.ndarray,
        alpha_val: float,
        r_seed: int = -1,
    ) -> pd.DataFrame:
        meta, cln, cor, _, _ = cohorts[cname]
        c_lp, c_aa, c_ld, x_lp, x_aa, x_ld = endpoints[cname]
        n = len(meta)
        n_s = len(scales)

        # Forward sufficiency: corrupt + s * vec
        fwd_states = (cor[:, None, :] + scales.astype(np.float32)[None, :, None] * vec[:, None, :]).reshape(-1, 1280)
        f_lp, f_aa, f_ld = predict_head_all(model.lm_head, fwd_states, donor_ids, aa_ids, non_donor_ids, args.device)
        f_lp = f_lp.reshape(n, n_s)
        f_aa = f_aa.reshape(n, n_s, 20)
        f_ld = f_ld.reshape(n, n_s)

        # Reverse necessity: clean - s * vec
        rev_states = (cln[:, None, :] - scales.astype(np.float32)[None, :, None] * vec[:, None, :]).reshape(-1, 1280)
        r_lp, r_aa, r_ld = predict_head_all(model.lm_head, rev_states, donor_ids, aa_ids, non_donor_ids, args.device)
        r_lp = r_lp.reshape(n, n_s)
        r_aa = r_aa.reshape(n, n_s, 20)
        r_ld = r_ld.reshape(n, n_s)

        # Validate exact reproducibility on C1/C2 dev vs saved b3m
        if cname == "development" and ctrl_name in ("C1_sae_to_sae_span", "C2_raw_pca_to_sae_span"):
            orig_name = "selected_sae_to_sae_decoder_span" if ctrl_name.startswith("C1") else "raw_pca_to_sae_decoder_span"
            ref = saved_dev[(saved_dev["controller"] == orig_name) & (saved_dev["feature_budget"] == budget)]
            ref_fwd = ref[ref["intervention_direction"] == "sufficiency"].pivot(index="case_id", columns="scale", values="patched_donor_log_probability").loc[meta["case_id"], scales].to_numpy()
            err = float(np.abs(f_lp - ref_fwd).max())
            dev_validation_errs[f"{ctrl_name}_k{budget}"] = err

        gap_lp = c_lp - x_lp
        gap_ld = c_ld - x_ld
        f_prog = (f_lp - x_lp[:, None]) / gap_lp[:, None]
        r_prog = (c_lp[:, None] - r_lp) / gap_lp[:, None]

        f_ld_prog = (f_ld - x_ld[:, None]) / gap_ld[:, None]
        r_ld_prog = (c_ld[:, None] - r_ld) / gap_ld[:, None]

        fwd_cov = (f_prog.max(axis=1) >= 0.6).astype(float)
        rev_cov = (r_prog.max(axis=1) >= 0.6).astype(float)
        bidir_cov = ((f_prog.max(axis=1) >= 0.6) & (r_prog.max(axis=1) >= 0.6)).astype(float)
        sym_bidir_cov = ((f_prog >= 0.6) & (r_prog >= 0.6)).any(axis=1).astype(float)

        # Fixed dose s=1.0 clipped [0,1] and unclipped [0, inf)
        a_clip = np.clip(f_prog[:, unit_idx], 0.0, 1.0)
        b_clip = np.clip(r_prog[:, unit_idx], 0.0, 1.0)
        harm_clip = np.divide(2 * a_clip * b_clip, a_clip + b_clip, out=np.zeros_like(a_clip), where=(a_clip + b_clip) > 0)

        a_un = np.clip(f_prog[:, unit_idx], 0.0, None)
        b_un = np.clip(r_prog[:, unit_idx], 0.0, None)
        harm_un = np.divide(2 * a_un * b_un, a_un + b_un, out=np.zeros_like(a_un), where=(a_un + b_un) > 0)

        # Logit-diff clipped harmonic at s=1.0
        al = np.clip(f_ld_prog[:, unit_idx], 0.0, 1.0)
        bl = np.clip(r_ld_prog[:, unit_idx], 0.0, 1.0)
        harm_ld = np.divide(2 * al * bl, al + bl, out=np.zeros_like(al), where=(al + bl) > 0)

        # Full-cohort fixed-dose TV at s=1.0 (zero survivor bias!)
        tv_fwd_s1 = 0.5 * np.abs(f_aa[:, unit_idx, :] - c_aa).sum(axis=-1)
        tv_rev_s1 = 0.5 * np.abs(r_aa[:, unit_idx, :] - x_aa).sum(axis=-1)

        return meta.assign(
            cohort=cname,
            controller=ctrl_name,
            input_family=input_family,
            output_family=output_family,
            feature_budget=budget,
            alpha=alpha_val,
            random_seed=r_seed,
            forward_coverage=fwd_cov,
            reverse_necessity_coverage=rev_cov,
            bidirectional_coverage=bidir_cov,
            symmetric_bidirectional_coverage=sym_bidir_cov,
            clipped_fixed_harmonic=harm_clip,
            unclipped_fixed_harmonic=harm_un,
            logit_diff_clipped_harmonic=harm_ld,
            fixed_s1_tv_fwd=tv_fwd_s1,
            fixed_s1_tv_rev=tv_rev_s1,
        )

    # Zero-budget / static baseline: DiffMean
    for cname, (meta, _, _, _, _) in cohorts.items():
        v = np.repeat(diffmean_vec[None, :], len(meta), axis=0)
        all_case_rows.append(eval_controller_on_cohort(cname, "DiffMean_1D_static", "diffmean", "raw_1d", 1, v, np.nan))

    for budget in (16, 32):
        sae_idx = np.array(json.loads(group_table.loc[group_table["group_name"].eq(f"maximin_top{budget}"), "features_json"].iloc[0]), dtype=np.int64)
        sae_span_8, _, _ = residual_expanded_composite_basis(decoder, sae_idx, target_1d, train_raw, weights, 8)
        _, _, vt_tr = np.linalg.svd(train_raw.astype(np.float64), full_matrices=False)
        raw_pca_k = vt_tr[:budget].T.astype(np.float32)
        top_neu_k = _top_variance_neurons(train_raw, budget)
        unsup_k_var = unsup_pca_full[:, :budget]
        unsup_k_eng = unsup_pca_energy_ordered[:, :budget]
        shuf_perm = _stratified_perm(cases_200.loc[train_mask, "target_residue"].astype(str).to_numpy(), seed=20260729 + budget)

        specs = [
            ("C1_sae_to_sae_span", "selected_sae", "sae_decoder_span", lambda h, z, g=sae_idx: z[:, g], sae_span_8, False),
            ("C2_raw_pca_to_sae_span", "raw_pca", "sae_decoder_span", lambda h, z, b=raw_pca_k: h @ b, sae_span_8, False),
            ("C3_sae_to_raw_svd", "selected_sae", "raw_svd", lambda h, z, g=sae_idx: z[:, g], raw_svd_8, False),
            ("C4_raw_svd_upper_bound", "raw_pca", "raw_svd", lambda h, z, b=raw_pca_k: h @ b, raw_svd_8, False),
            ("C2_unsup_pca_var_to_sae_span", "unsupervised_pca_var", "sae_decoder_span", lambda h, z, b=unsup_k_var: h @ b, sae_span_8, False),
            ("C2_unsup_pca_eng_to_sae_span", "unsupervised_pca_eng", "sae_decoder_span", lambda h, z, b=unsup_k_eng: h @ b, sae_span_8, False),
            ("C3_unsup_pca_var_to_raw_svd", "unsupervised_pca_var", "raw_svd", lambda h, z, b=unsup_k_var: h @ b, raw_svd_8, False),
            ("C3_unsup_pca_eng_to_raw_svd", "unsupervised_pca_eng", "raw_svd", lambda h, z, b=unsup_k_eng: h @ b, raw_svd_8, False),
            ("raw_top_neurons_to_raw_svd", "raw_top_neurons", "raw_svd", lambda h, z, n=top_neu_k: h[:, n], raw_svd_8, False),
            ("shuffled_sae_to_sae_span", "shuffled_sae", "sae_decoder_span", lambda h, z, g=sae_idx: z[:, g], sae_span_8, True),
        ]

        for name, ifam, ofam, xfn, obasis, is_shuf in specs:
            x_tr = xfn(train_raw, train_z)
            y_tr = train_raw @ obasis
            if is_shuf:
                y_tr = y_tr[shuf_perm]
            fit = fit_group_reencoder(x_tr, y_tr, weights, group_ids)
            model_info_rows.append({
                "controller": name, "feature_budget": budget, "alpha": float(fit.alpha),
                "cv_normalized_mse": float(fit.cv_normalized_mse),
            })
            for cname, (_, _, _, r_ev, z_ev) in cohorts.items():
                vec = coordinate_to_hidden(fit.predict(xfn(r_ev, z_ev)), obasis)
                all_case_rows.append(eval_controller_on_cohort(cname, name, ifam, ofam, budget, vec, float(fit.alpha)))

        # Natural SAE decoder (exact delta sum, preserves eps)
        for cname, (_, _, _, _, z_ev) in cohorts.items():
            vec = (z_ev[:, sae_idx] @ decoder[:, sae_idx].T).astype(np.float32)
            all_case_rows.append(eval_controller_on_cohort(cname, "natural_sae_decoder", "selected_sae", "natural_sae_decoder", budget, vec, np.nan))

        # 10 random orthonormal sketches -> BOTH raw_svd AND identical sae_decoder_span!
        for target_label, ofam, obasis in [
            ("C2_random_sketch_to_sae_span", "sae_decoder_span", sae_span_8),
            ("raw_random_sketch_to_raw_svd", "raw_svd", raw_svd_8),
        ]:
            alphas_r = []
            for rs in random_seeds:
                rb = _random_orthonormal(1280, budget, seed=rs + budget * 1000)
                fit = fit_group_reencoder(train_raw @ rb, train_raw @ obasis, weights, group_ids)
                alphas_r.append(float(fit.alpha))
                for cname, (_, _, _, r_ev, _) in cohorts.items():
                    vec = coordinate_to_hidden(fit.predict(r_ev @ rb), obasis)
                    all_case_rows.append(eval_controller_on_cohort(cname, target_label, "raw_random_sketch", ofam, budget, vec, float(fit.alpha), r_seed=rs))
            model_info_rows.append({
                "controller": target_label, "feature_budget": budget,
                "alpha": float(np.median(alphas_r)), "cv_normalized_mse": float("nan"),
            })

    case_df = pd.concat(all_case_rows, ignore_index=True)
    # Collapse across random seeds per case first (so each case/cluster has weight 1)
    case_collapsed = (
        case_df.groupby(
            ["cohort", "controller", "input_family", "output_family", "feature_budget", "case_id", "bootstrap_cluster_id"],
            as_index=False,
        )
        .agg({
            "alpha": "median",
            "forward_coverage": "mean",
            "reverse_necessity_coverage": "mean",
            "bidirectional_coverage": "mean",
            "symmetric_bidirectional_coverage": "mean",
            "clipped_fixed_harmonic": "mean",
            "unclipped_fixed_harmonic": "mean",
            "logit_diff_clipped_harmonic": "mean",
            "fixed_s1_tv_fwd": "mean",
            "fixed_s1_tv_rev": "mean",
        })
    )
    case_collapsed.to_csv(out / "b3m_recalibrated_case_metrics.tsv", sep="\t", index=False)
    pd.DataFrame(model_info_rows).to_csv(out / "b3m_recalibrated_fit_models.tsv", sep="\t", index=False)

    # Summary table
    sum_rows = []
    for (cname, ctrl, budget), grp in case_collapsed.groupby(["cohort", "controller", "feature_budget"]):
        bi = _bootstrap_mean(grp, "bidirectional_coverage", iterations=10000, seed=20261208)
        sym = _bootstrap_mean(grp, "symmetric_bidirectional_coverage", iterations=10000, seed=20261209)
        hc = _bootstrap_mean(grp, "clipped_fixed_harmonic", iterations=10000, seed=20261210)
        sum_rows.append({
            "cohort": cname, "controller": ctrl, "feature_budget": int(budget), "n_cases": int(len(grp)),
            "alpha": float(grp["alpha"].median()),
            "fwd_cov": float(grp["forward_coverage"].mean()),
            "rev_cov": float(grp["reverse_necessity_coverage"].mean()),
            "bidir_cov": bi["mean"], "bidir_ci_low": bi["ci_low"], "bidir_ci_high": bi["ci_high"],
            "sym_bidir_cov": sym["mean"],
            "clipped_harm_s1": hc["mean"], "clipped_harm_ci_low": hc["ci_low"], "clipped_harm_ci_high": hc["ci_high"],
            "unclipped_harm_s1": float(grp["unclipped_fixed_harmonic"].mean()),
            "logit_diff_harm_s1": float(grp["logit_diff_clipped_harmonic"].mean()),
            "full_tv_fwd_s1": float(grp["fixed_s1_tv_fwd"].mean()),
            "full_tv_rev_s1": float(grp["fixed_s1_tv_rev"].mean()),
        })
    summary_df = pd.DataFrame(sum_rows)
    summary_df.to_csv(out / "b3m_recalibrated_summary.tsv", sep="\t", index=False)

    # Key paired contrasts (especially C2_random_sketch_to_sae_span vs C1, C2_unsup_pca vs C1, C2 vs C1)
    pair_specs = [
        ("C2_raw_pca_to_sae_span", "C1_sae_to_sae_span"),
        ("C2_random_sketch_to_sae_span", "C1_sae_to_sae_span"),
        ("C2_unsup_pca_var_to_sae_span", "C1_sae_to_sae_span"),
        ("C2_unsup_pca_eng_to_sae_span", "C1_sae_to_sae_span"),
        ("raw_random_sketch_to_raw_svd", "C3_sae_to_raw_svd"),
        ("C3_unsup_pca_eng_to_raw_svd", "C3_sae_to_raw_svd"),
        ("C1_sae_to_sae_span", "shuffled_sae_to_sae_span"),
        ("C1_sae_to_sae_span", "natural_sae_decoder"),
    ]
    paired_rows = []
    for cname in ("development", "confirmation"):
        for budget in (16, 32):
            sub = case_collapsed[(case_collapsed["cohort"] == cname) & (case_collapsed["feature_budget"] == budget)]
            for a, b in pair_specs:
                fa = sub[sub["controller"] == a][["case_id", "bootstrap_cluster_id", "bidirectional_coverage", "symmetric_bidirectional_coverage", "clipped_fixed_harmonic"]]
                fb = sub[sub["controller"] == b][["case_id", "bidirectional_coverage", "symmetric_bidirectional_coverage", "clipped_fixed_harmonic"]]
                m = fa.merge(fb, on="case_id", suffixes=("_a", "_b"), validate="one_to_one")
                for col in ("bidirectional_coverage", "symmetric_bidirectional_coverage", "clipped_fixed_harmonic"):
                    m["diff"] = m[f"{col}_a"] - m[f"{col}_b"]
                    st = _bootstrap_mean(m, "diff", iterations=10000, seed=20261215)
                    paired_rows.append({
                        "cohort": cname, "feature_budget": budget, "metric": col,
                        "ctrl_a": a, "ctrl_b": b,
                        "mean_a": float(m[f"{col}_a"].mean()), "mean_b": float(m[f"{col}_b"].mean()),
                        "diff_mean": st["mean"], "ci_low": st["ci_low"], "ci_high": st["ci_high"],
                    })
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(out / "b3m_fairness_paired_contrasts.tsv", sep="\t", index=False)

    # 4. EsmLMHead readout geometry vs SV1 & DiffMean!
    #    Compute exact local Jacobian of EsmLMHead wrt Post-LN L33 hidden state at the 100 training points (midpoints)
    model.lm_head.zero_grad(set_to_none=True)
    train_corrupt = jac_npz["corrupt_hidden"][train_mask].astype(np.float32)
    train_mid = train_corrupt + 0.5 * train_raw

    d_idx = torch.tensor(donor_ids, device=args.device, dtype=torch.long)
    a_idx = torch.tensor(aa_ids, device=args.device, dtype=torch.long)
    nd_idx = torch.tensor(non_donor_ids, device=args.device, dtype=torch.long)
    mut_ids = torch.tensor([tokenizer.convert_tokens_to_ids(t) for t in ("S", "N", "Q")], device=args.device, dtype=torch.long)

    grad_donor_lp_list = []
    grad_donor_vs_snq_list = []
    grad_4donor_list = []
    for i in range(100):
        x = torch.tensor(train_mid[i : i + 1], device=args.device, dtype=torch.float32, requires_grad=True)
        logits = model.lm_head(x)[0]
        lp = torch.log_softmax(logits, dim=-1)
        dlp = torch.logsumexp(lp.index_select(0, d_idx), dim=0)
        g1 = torch.autograd.grad(dlp, x, retain_graph=True)[0][0].detach().cpu().numpy()
        grad_donor_lp_list.append(g1)

        dsnq = logits.index_select(0, d_idx).mean() - logits.index_select(0, mut_ids).mean()
        g2 = torch.autograd.grad(dsnq, x, retain_graph=True)[0][0].detach().cpu().numpy()
        grad_donor_vs_snq_list.append(g2)

        g4 = []
        for j, tid in enumerate(donor_ids):
            gj = torch.autograd.grad(lp[tid], x, retain_graph=(j < 3))[0][0].detach().cpu().numpy()
            g4.append(gj)
        grad_4donor_list.append(np.stack(g4, axis=0))

    mean_grad_donor_lp = np.mean(grad_donor_lp_list, axis=0)
    mean_grad_donor_lp /= np.linalg.norm(mean_grad_donor_lp)
    mean_grad_dsnq = np.mean(grad_donor_vs_snq_list, axis=0)
    mean_grad_dsnq /= np.linalg.norm(mean_grad_dsnq)

    # 4D donor readout subspace & 20D AA readout subspace from exact Jacobian at mean training point
    g4_mean = np.mean(grad_4donor_list, axis=0)  # (4, 1280)
    q_4donor, _ = np.linalg.qr(g4_mean.T, mode="reduced")  # (1280, 4)

    # 20-AA Jacobian from cached output_jacobian_checkpoint (already computed!)
    mean_jac_20 = jac_npz["jacobian"][train_mask].mean(axis=0)  # (20, 1280)
    u20, _, _ = np.linalg.svd(mean_jac_20.T.astype(np.float64), full_matrices=False)
    q_20aa = u20[:, :19].astype(np.float32)  # rank <= 19 since probabilities sum to 1

    sv1 = target_1d[:, 0].astype(np.float64)
    sv1 /= np.linalg.norm(sv1)
    dm_u = diffmean_vec.astype(np.float64)
    dm_u /= np.linalg.norm(dm_u)

    # Project dev100 delta orthogonal to 1D donor grad / 4D donor readout / 20AA readout & measure residual recovery!
    def eval_orth_residual(proj_basis: np.ndarray, label: str) -> dict[str, Any]:
        # Remove component in proj_basis (D, r) from dev100_raw
        B = proj_basis.astype(np.float32)
        in_sub = (dev100_raw @ B) @ B.T
        orth_sub = dev100_raw - in_sub
        p_in = eval_native_lp(dev100_corrupt + in_sub, dev100_nids)
        p_orth = eval_native_lp(dev100_corrupt + orth_sub, dev100_nids)
        rec_in = np.clip((p_in - x100_nlp) / gap100, 0.0, 1.0)
        rec_orth = np.clip((p_orth - x100_nlp) / gap100, 0.0, 1.0)
        # Also test SV1 projected in vs orthogonal
        sv1_in_frac = float(np.sum((B.T @ sv1) ** 2))
        dm_in_frac = float(np.sum((B.T @ dm_u) ** 2))
        norm_in_frac = float(np.mean(np.sum(in_sub ** 2, axis=1) / np.maximum(np.sum(dev100_raw ** 2, axis=1), 1e-12)))
        return {
            "subspace": label,
            "subspace_dim": int(B.shape[1]),
            "sv1_variance_in_subspace": sv1_in_frac,
            "sv1_cosine_to_subspace": float(np.sqrt(sv1_in_frac)),
            "diffmean_cosine_to_subspace": float(np.sqrt(dm_in_frac)),
            "dev_delta_energy_in_subspace": norm_in_frac,
            "in_subspace_native_recovery_clipped_mean": float(rec_in.mean()),
            "in_subspace_native_recovery_median": float(np.median((p_in - x100_nlp) / gap100)),
            "orthogonal_residual_native_recovery_clipped_mean": float(rec_orth.mean()),
            "orthogonal_residual_native_recovery_median": float(np.median((p_orth - x100_nlp) / gap100)),
        }

    head_geom_rows = [
        eval_orth_residual(mean_grad_donor_lp[:, None], "lm_head_1D_donor_logprob_grad"),
        eval_orth_residual(mean_grad_dsnq[:, None], "lm_head_1D_CDEH_vs_SNQ_grad"),
        eval_orth_residual(q_4donor, "lm_head_4D_CDEH_readout_subspace"),
        eval_orth_residual(q_20aa, "lm_head_19D_20AA_readout_subspace"),
        eval_orth_residual(sv1[:, None], "train_SVD_rank1_reference"),
    ]
    head_geom_df = pd.DataFrame(head_geom_rows)
    head_geom_df.to_csv(out / "l33_lm_head_readout_geometry.tsv", sep="\t", index=False)

    report = {
        "status": "completed",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "dev_validation_max_logprob_errors": dev_validation_errs,
        "conf27_max_raw_delta_diff": max_conf_diff,
        "unsupervised_pca_n_residues": int(len(unsup_mat)),
        "head_geometry": head_geom_rows,
    }
    (out / "run_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== Validation vs saved b3m ===", dev_validation_errs, flush=True)
    print("\n=== Unsupervised PCA Budget Curve (Dev 100) ===", flush=True)
    print(unsup_curve_df.to_string(index=False), flush=True)
    print("\n=== B3M Recalibrated Summary ===", flush=True)
    print(summary_df[["cohort", "controller", "feature_budget", "alpha", "fwd_cov", "rev_cov", "bidir_cov", "sym_bidir_cov", "clipped_harm_s1", "logit_diff_harm_s1", "full_tv_fwd_s1"]].to_string(index=False), flush=True)
    print("\n=== Key Fairness Paired Contrasts (bidirectional_coverage) ===", flush=True)
    print(paired_df[paired_df["metric"] == "bidirectional_coverage"][["cohort", "feature_budget", "ctrl_a", "ctrl_b", "mean_a", "mean_b", "diff_mean", "ci_low", "ci_high"]].to_string(index=False), flush=True)
    print("\n=== L33 Readout Head Geometry ===", flush=True)
    print(head_geom_df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
