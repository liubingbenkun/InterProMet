"""Flagship F11: Audit Completions (~30s total):
  1. Complete Dev94 (n=94) & Conf210 (n=210) Table 2 metrics in BOTH log-p and desaturated log-odds
     for BOTH InterPLM ReLU SAE and InterProt TopK SAE (ZERO missing dashes!), plus paired 10,000-bootstrap
     95% CIs for key method contrasts.
  2. Exact InterPro/Pfam connected-component count and >=24 aa count inside BioLiP2 Conf (n=210).
  3. Held-out n=28 cumulative top-k head 95% bootstrap CIs (for upgraded Figure 3b).
  4. Same-protocol L30 upstream partner steering comparison (including L30 ReLU SAE, Residual eps,
     and Natural L30 SAE k=32 alongside Zero-Ref DonorCond 4D, Ridge-8, DiffMean 1D, Paired SVD-8)
     for 100% apples-to-apples Figure 4d!
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, EsmForMaskedLM

ROOT = Path("/data/liubk/mb_projects2/InterProMet")
METALPDB = ROOT / "data/upstream/metalsitebench_20260713/metalpdb/metalpdb_sites_qc_full.tsv"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/flagship"))

from models.interplm.b1_raw_hidden_patching import _masked_inputs, _mutate, _select_cases
from models.interplm.b2_sae_accounting import _load_relu_sae, _sae_hook_module
from f10_modern_topk_sae import load_interprot_sae, AA20, DONOR_TOKENS, _unwrap, _rewrap


def paired_boot_ci(diff: np.ndarray, n_boot: int = 10000, seed: int = 20261215) -> tuple[float, float, float]:
    d = np.asarray(diff, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main() -> None:
    torch.set_num_threads(2)
    device = torch.device("cuda:0")
    out = ROOT / "output/runs/flagship/f11_audit_completions"
    out.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # PART 1: BioLiP2 Conf (n=210) InterPro/Pfam connected components & >=24 aa count
    # ------------------------------------------------------------------
    conf_df = pd.read_csv(ROOT / "output/runs/flagship/f09_expanded_biolip2_conf/expanded_conf_cases.tsv", sep="\t", keep_default_na=False)
    # Union-Find over cases sharing any InterPro/Pfam ID
    n_cf = len(conf_df)
    parent = list(range(n_cf))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    fam_to_cases: dict[str, list[int]] = defaultdict(list)
    n_lr24 = 0
    for i, r in enumerate(conf_df.itertuples(index=False)):
        fams = json.loads(r.families_json)
        for f in fams:
            fam_to_cases[f].append(i)
        muts = json.loads(r.mutations_json)
        tpos = int(r.target_position)
        if min(abs(int(m[0]) - tpos) for m in muts) >= 24:
            n_lr24 += 1
    for idxs in fam_to_cases.values():
        for j in range(1, len(idxs)):
            union(idxs[0], idxs[j])
    n_comp = len({find(i) for i in range(n_cf)})
    n_uniq_fams = len(fam_to_cases)
    conf_meta = {
        "n_cases": n_cf,
        "n_interpro_pfam_components": n_comp,
        "n_unique_family_ids": n_uniq_fams,
        "n_strict_lr24": n_lr24,
    }
    print("[F11-1] BioLiP2 Conf210 family structure:", json.dumps(conf_meta), flush=True)
    with open(out / "biolip2_conf_family_components.json", "w") as f:
        json.dump(conf_meta, f, indent=2)

    # ------------------------------------------------------------------
    # PART 2: Held-out n=28 cumulative top-k head 95% CIs
    # ------------------------------------------------------------------
    cum_df = pd.read_csv(ROOT / "output/runs/flagship/f03_head_circuit_synergy/cumulative_topk_heads_te28_cases.tsv", sep="\t", keep_default_na=False)
    head_ci_rows = []
    for (d, k), g in cum_df.groupby(["direction", "k_heads"]):
        for col in ("nat_logodds_frac", "nat_lp_frac"):
            vals = g[col].astype(float).to_numpy()
            vals = vals[np.isfinite(vals)]
            m, lo, hi = paired_boot_ci(vals)
            head_ci_rows.append({
                "direction": d, "k_heads": int(k), "metric": col, "n": len(vals),
                "mean": m, "median": float(np.median(vals)), "ci_low": lo, "ci_high": hi,
            })
    df_hci = pd.DataFrame(head_ci_rows)
    df_hci.to_csv(out / "cumulative_topk_heads_te28_ci.tsv", sep="\t", index=False)
    print("[F11-2] Held-out n=28 cumulative top-k CIs saved.", flush=True)

    # ------------------------------------------------------------------
    # PART 3: Complete Dev94 & Conf210 Table 2 (ReLU + TopK, log-p & log-odds) + Paired Bootstrap CIs
    # ------------------------------------------------------------------
    model_name = "facebook/esm2_t33_650M_UR50D"
    tokenizer = AutoTokenizer.from_pretrained(model_name, clean_up_tokenization_spaces=True, local_files_only=True)
    model = EsmForMaskedLM.from_pretrained(model_name, local_files_only=True).to(device).eval()
    aa20_ids = torch.tensor([tokenizer.convert_tokens_to_ids(a) for a in AA20], device=device, dtype=torch.long)
    donor_ids = torch.tensor([tokenizer.convert_tokens_to_ids(a) for a in DONOR_TOKENS], device=device, dtype=torch.long)
    nondonor_ids = torch.tensor([tokenizer.convert_tokens_to_ids(a) for a in AA20 if a not in DONOR_TOKENS], device=device, dtype=torch.long)
    hook_l30, _ = _sae_hook_module(model, 30)
    hook_l33 = model.esm.encoder.emb_layer_norm_after

    b0_results = ROOT / "output/runs/b0_esm650m_mlm/cluster_balanced_v1/mlm_variant_results.tsv"
    variants = ROOT / "output/runs/b0_esm650m_mlm/cluster_balanced_v1/variant_manifest.tsv"
    cases_200 = _select_cases(b0_results, variants, METALPDB, corruption_condition="site_joint", min_site_loss=0.10, min_specific_effect=0.05, max_cases=200).reset_index(drop=True)
    train_100 = cases_200.iloc[:100].reset_index(drop=True)
    test_100 = cases_200.iloc[100:].reset_index(drop=True)

    l33_cache = np.load(ROOT / "output/runs/aaai27_final/exp01_l33_postln_align/postln_225cases_cache.npz", allow_pickle=True)
    cid_to_idx = {str(c): i for i, c in enumerate(l33_cache["case_id"])}
    tr_idx = [cid_to_idx[str(c)] for c in train_100["case_id"]]
    te_idx = [cid_to_idx[str(c)] for c in test_100["case_id"]]
    C_tr, X_tr = l33_cache["clean_hidden"][tr_idx].astype(np.float32), l33_cache["corrupt_hidden"][tr_idx].astype(np.float32)
    C_te, X_te = l33_cache["clean_hidden"][te_idx].astype(np.float32), l33_cache["corrupt_hidden"][te_idx].astype(np.float32)
    D_tr, D_te = C_tr - X_tr, C_te - X_te

    with torch.inference_mode():
        dlpc_te = torch.logsumexp(torch.log_softmax(model.lm_head(torch.from_numpy(C_te).to(device)).float(), dim=-1)[:, donor_ids], dim=-1).cpu().numpy()
        dlpx_te = torch.logsumexp(torch.log_softmax(model.lm_head(torch.from_numpy(X_te).to(device)).float(), dim=-1)[:, donor_ids], dim=-1).cpu().numpy()
    dm = (dlpc_te - dlpx_te) >= 0.05
    C_dev, X_dev, D_dev = C_te[dm], X_te[dm], D_te[dm]

    # Extract Conf210 L33 states
    c_cf, x_cf = [], []
    for r in conf_df.itertuples(index=False):
        seq = str(r.sequence)
        s_seq = _mutate(seq, json.loads(r.mutations_json))
        tpos = int(r.target_position)
        ci = _masked_inputs(tokenizer, seq, tpos, device)
        xi = _masked_inputs(tokenizer, s_seq, tpos, device)
        b2 = {k: torch.cat([ci[k], xi[k]], dim=0) for k in ci}
        cap = {}
        hk = hook_l33.register_forward_hook(lambda m, i, o: cap.__setitem__("h", _unwrap(o).detach().clone()))
        try:
            with torch.inference_mode():
                _ = model(**b2)
        finally:
            hk.remove()
        c_cf.append(cap["h"][0, tpos].float().cpu().numpy())
        x_cf.append(cap["h"][1, tpos].float().cpu().numpy())
    C_conf, X_conf = np.stack(c_cf).astype(np.float32), np.stack(x_cf).astype(np.float32)
    D_conf = C_conf - X_conf

    # Unsupervised protein PCA on train_100 clean unmasked proteins
    uniq_seqs = list(dict.fromkeys(str(s) for s in train_100["uniprot_sequence"]))
    chunks = []
    for seq in uniq_seqs:
        inp = {k: v.to(device) for k, v in tokenizer(seq, return_tensors="pt", add_special_tokens=True).items()}
        cap = {}
        hk = hook_l33.register_forward_hook(lambda m, i, o: cap.__setitem__("h", _unwrap(o).detach().clone()))
        try:
            with torch.inference_mode():
                _ = model(**inp)
        finally:
            hk.remove()
        chunks.append(cap["h"][0, 1 : len(seq) + 1].float().cpu().numpy())
    H_u = np.concatenate(chunks, axis=0).astype(np.float64)
    H_u -= H_u.mean(axis=0, keepdims=True)
    _, _, vt_u = np.linalg.svd(H_u, full_matrices=False)
    U_unsup = vt_u.T.astype(np.float32)
    _, _, vt_tr = np.linalg.svd(D_tr.astype(np.float64), full_matrices=False)
    U_svd = vt_tr.T.astype(np.float32)
    dm_tr = D_tr.mean(axis=0).astype(np.float32)

    def _fit_ridge(Q_tr, Y_tr, alphas=(0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)):
        n = len(Q_tr)
        best_a, best_mse = alphas[0], float("inf")
        for a in alphas:
            mses = []
            for f in range(5):
                va = np.arange(f, n, 5)
                tr = np.setdiff1d(np.arange(n), va)
                W = np.linalg.solve(Q_tr[tr].T @ Q_tr[tr] + a * np.eye(Q_tr.shape[1]), Q_tr[tr].T @ Y_tr[tr])
                mses.append(float(np.mean((Q_tr[va] @ W - Y_tr[va]) ** 2)))
            if np.mean(mses) < best_mse:
                best_mse, best_a = float(np.mean(mses)), a
        W = np.linalg.solve(Q_tr.T @ Q_tr + best_a * np.eye(Q_tr.shape[1]), Q_tr.T @ Y_tr)
        return W.astype(np.float32), float(best_a)

    def _eval_vec(C_ev, X_ev, dH_pred):
        with torch.inference_mode():
            zc = model.lm_head(torch.from_numpy(C_ev).to(device)).float()
            zx = model.lm_head(torch.from_numpy(X_ev).to(device)).float()
            dlpc = torch.logsumexp(torch.log_softmax(zc, dim=-1)[:, donor_ids], dim=-1).cpu().numpy()
            dlpx = torch.logsumexp(torch.log_softmax(zx, dim=-1)[:, donor_ids], dim=-1).cpu().numpy()
            dloc = (torch.logsumexp(zc[:, donor_ids], dim=-1) - torch.logsumexp(zc[:, nondonor_ids], dim=-1)).cpu().numpy()
            dlox = (torch.logsumexp(zx[:, donor_ids], dim=-1) - torch.logsumexp(zx[:, nondonor_ids], dim=-1)).cpu().numpy()
            pc20 = torch.softmax(zc[:, aa20_ids], dim=-1).cpu().numpy()
            zf1 = model.lm_head(torch.from_numpy((X_ev + dH_pred).astype(np.float32)).to(device)).float()
            zr1 = model.lm_head(torch.from_numpy((C_ev - dH_pred).astype(np.float32)).to(device)).float()
            tv = 0.5 * np.abs(torch.softmax(zf1[:, aa20_ids], dim=-1).cpu().numpy() - pc20).sum(axis=-1)
            rf_lp = np.clip((torch.logsumexp(torch.log_softmax(zf1, dim=-1)[:, donor_ids], dim=-1).cpu().numpy() - dlpx) / (dlpc - dlpx), 0, 1)
            rr_lp = np.clip((dlpc - torch.logsumexp(torch.log_softmax(zr1, dim=-1)[:, donor_ids], dim=-1).cpu().numpy()) / (dlpc - dlpx), 0, 1)
            hm_lp = np.where((rf_lp + rr_lp) > 1e-9, 2 * rf_lp * rr_lp / (rf_lp + rr_lp), 0.0)
            dlof1 = (torch.logsumexp(zf1[:, donor_ids], dim=-1) - torch.logsumexp(zf1[:, nondonor_ids], dim=-1)).cpu().numpy()
            dlor1 = (torch.logsumexp(zr1[:, donor_ids], dim=-1) - torch.logsumexp(zr1[:, nondonor_ids], dim=-1)).cpu().numpy()
            rf_lo = np.clip((dlof1 - dlox) / (dloc - dlox), 0, 1)
            rr_lo = np.clip((dloc - dlor1) / (dloc - dlox), 0, 1)
            hm_lo = np.where((rf_lo + rr_lo) > 1e-9, 2 * rf_lo * rr_lo / (rf_lo + rr_lo), 0.0)
            mf, mr, mfo, mro = np.zeros(len(C_ev)), np.zeros(len(C_ev)), np.zeros(len(C_ev)), np.zeros(len(C_ev))
            for lam in np.linspace(0.0, 2.0, 21):
                l32 = np.float32(lam)
                zf = model.lm_head(torch.from_numpy((X_ev + l32 * dH_pred).astype(np.float32)).to(device)).float()
                zr = model.lm_head(torch.from_numpy((C_ev - l32 * dH_pred).astype(np.float32)).to(device)).float()
                mf = np.maximum(mf, (torch.logsumexp(torch.log_softmax(zf, dim=-1)[:, donor_ids], dim=-1).cpu().numpy() - dlpx) / (dlpc - dlpx))
                mr = np.maximum(mr, (dlpc - torch.logsumexp(torch.log_softmax(zr, dim=-1)[:, donor_ids], dim=-1).cpu().numpy()) / (dlpc - dlpx))
                mfo = np.maximum(mfo, ((torch.logsumexp(zf[:, donor_ids], dim=-1) - torch.logsumexp(zf[:, nondonor_ids], dim=-1)).cpu().numpy() - dlox) / (dloc - dlox))
                mro = np.maximum(mro, (dloc - (torch.logsumexp(zr[:, donor_ids], dim=-1) - torch.logsumexp(zr[:, nondonor_ids], dim=-1)).cpu().numpy()) / (dloc - dlox))
        return {
            "cov_lp": ((mf >= 0.6) & (mr >= 0.6)).astype(np.float64) * 100.0,
            "harm_lp": hm_lp.astype(np.float64),
            "cov_lo": ((mfo >= 0.6) & (mro >= 0.6)).astype(np.float64) * 100.0,
            "harm_lo": hm_lo.astype(np.float64),
            "tv": tv.astype(np.float64),
        }

    # Load BOTH ReLU L33 SAE & TopK L33 SAE
    relu_p = Path(hf_hub_download(repo_id="Elana/InterPLM-esm2-650m", filename="layer_33/ae_normalized.pt", revision="5121c4c7f3ad0b5fbe0f3b9a457969192bb9912f", local_files_only=True))
    relu33 = _load_relu_sae(relu_p, device)
    W_relu = relu33.decoder.weight.detach().float().cpu().numpy()
    topk33 = load_interprot_sae(33, device)
    W_topk = topk33.w_dec.detach().float().cpu().numpy().T

    def _enc_relu(H):
        with torch.inference_mode():
            return relu33.encode(torch.from_numpy(H).to(device)).float().cpu().numpy()

    def _enc_topk(H):
        with torch.inference_mode():
            z, _, std = topk33.encode_latents(torch.from_numpy(H).to(device))
            return (z * std).float().cpu().numpy()

    dZ_tr_r, dZ_dev_r, dZ_cf_r = _enc_relu(C_tr) - _enc_relu(X_tr), _enc_relu(C_dev) - _enc_relu(X_dev), _enc_relu(C_conf) - _enc_relu(X_conf)
    dZ_tr_t, dZ_dev_t, dZ_cf_t = _enc_topk(C_tr) - _enc_topk(X_tr), _enc_topk(C_dev) - _enc_topk(X_dev), _enc_topk(C_conf) - _enc_topk(X_conf)

    # k=32 selected features
    b3j_32 = ROOT / "output/runs/b3j_group_construction_layer33/k32_maximin_v1/selected_features.json"
    if b3j_32.is_file():
        fidx_r = np.array(json.load(open(b3j_32))["feature_indices"], dtype=np.int64)
    else:
        fidx_r = np.argsort(-(np.sqrt(np.mean(dZ_tr_r.astype(np.float64)**2, axis=0)) * np.linalg.norm(W_relu.astype(np.float64), axis=0)), kind="stable")[:32]
    fidx_t = np.argsort(-(np.sqrt(np.mean(dZ_tr_t.astype(np.float64)**2, axis=0)) * np.linalg.norm(W_topk.astype(np.float64), axis=0)), kind="stable")[:32]

    def _make_span(W_dec, fidx):
        Q, _ = np.linalg.qr(W_dec[:, fidx].astype(np.float64), mode="reduced")
        v1 = Q @ (Q.T @ U_svd[:, 0].astype(np.float64))
        v1 /= max(1e-12, np.linalg.norm(v1))
        D_in = (D_tr.astype(np.float64) @ Q) @ Q.T
        D_rem = D_in - np.outer(D_in @ v1, v1)
        _, _, vt_rem = np.linalg.svd(D_rem, full_matrices=False)
        U_s, _ = np.linalg.qr(np.column_stack([v1] + [vt_rem[j] for j in range(7)]), mode="reduced")
        return U_s[:, :8].astype(np.float32)

    U_sae_r = _make_span(W_relu, fidx_r)
    U_sae_t = _make_span(W_topk, fidx_t)

    # Fit all k=32 controllers
    Y_r, Y_t = D_tr @ U_sae_r, D_tr @ U_sae_t
    W_r_c1, _ = _fit_ridge(dZ_tr_r[:, fidx_r], Y_r)
    W_r_c2, _ = _fit_ridge(D_tr @ U_svd[:, :32], Y_r)
    W_r_u, _  = _fit_ridge(D_tr @ U_unsup[:, :32], Y_r)
    W_t_c1, _ = _fit_ridge(dZ_tr_t[:, fidx_t], Y_t)
    W_t_c2, _ = _fit_ridge(D_tr @ U_svd[:, :32], Y_t)
    W_t_u, _  = _fit_ridge(D_tr @ U_unsup[:, :32], Y_t)

    rng = np.random.default_rng(20261214)
    rnd_r_list, rnd_t_list = [], []
    for _ in range(10):
        Qr, _ = np.linalg.qr(rng.normal(size=(1280, 32)), mode="reduced")
        Qr = Qr.astype(np.float32)
        Wr, _ = _fit_ridge(D_tr @ Qr, Y_r)
        Wt, _ = _fit_ridge(D_tr @ Qr, Y_t)
        rnd_r_list.append((Qr, Wr))
        rnd_t_list.append((Qr, Wt))

    table2_rows = []
    ci_rows = []
    for sp, C_e, X_e, D_e, dZr, dZt in (
        ("Dev94", C_dev, X_dev, D_dev, dZ_dev_r, dZ_dev_t),
        ("Conf210", C_conf, X_conf, D_conf, dZ_cf_r, dZ_cf_t),
    ):
        res_map = {}
        res_map["C4_Raw_SVD_r8"] = _eval_vec(C_e, X_e, (D_e @ U_svd[:, :8]) @ U_svd[:, :8].T)
        res_map["ReLU_C2_ContrastPCA"] = _eval_vec(C_e, X_e, ((D_e @ U_svd[:, :32]) @ W_r_c2) @ U_sae_r.T)
        res_map["ReLU_UnsupPCA"] = _eval_vec(C_e, X_e, ((D_e @ U_unsup[:, :32]) @ W_r_u) @ U_sae_r.T)
        res_map["ReLU_C1_SAE"] = _eval_vec(C_e, X_e, (dZr[:, fidx_r] @ W_r_c1) @ U_sae_r.T)
        res_map["ReLU_Natural"] = _eval_vec(C_e, X_e, (dZr[:, fidx_r] @ W_relu[:, fidx_r].T).astype(np.float32))

        rr_evals = [_eval_vec(C_e, X_e, ((D_e @ Qr) @ Wr) @ U_sae_r.T) for Qr, Wr in rnd_r_list]
        res_map["ReLU_Random10"] = {k: np.mean([e[k] for e in rr_evals], axis=0) for k in rr_evals[0]}

        res_map["TopK_C2_ContrastPCA"] = _eval_vec(C_e, X_e, ((D_e @ U_svd[:, :32]) @ W_t_c2) @ U_sae_t.T)
        res_map["TopK_UnsupPCA"] = _eval_vec(C_e, X_e, ((D_e @ U_unsup[:, :32]) @ W_t_u) @ U_sae_t.T)
        res_map["TopK_C1_SAE"] = _eval_vec(C_e, X_e, (dZt[:, fidx_t] @ W_t_c1) @ U_sae_t.T)
        res_map["TopK_Natural"] = _eval_vec(C_e, X_e, (dZt[:, fidx_t] @ W_topk[:, fidx_t].T).astype(np.float32))
        rt_evals = [_eval_vec(C_e, X_e, ((D_e @ Qr) @ Wt) @ U_sae_t.T) for Qr, Wt in rnd_t_list]
        res_map["TopK_Random10"] = {k: np.mean([e[k] for e in rt_evals], axis=0) for k in rt_evals[0]}

        res_map["Static_DiffMean_1D"] = _eval_vec(C_e, X_e, np.repeat(dm_tr[None, :], len(C_e), axis=0))

        for mname, d in res_map.items():
            table2_rows.append({
                "split": sp, "method": mname, "n": len(C_e),
                "cov_lp": float(d["cov_lp"].mean()), "harm_lp": float(d["harm_lp"].mean()),
                "cov_lo": float(d["cov_lo"].mean()), "harm_lo": float(d["harm_lo"].mean()),
                "tv": float(d["tv"].mean()),
            })
        # Paired bootstrap CIs for key contrasts!
        contrasts = [
            ("ReLU_UnsupPCA_minus_C1", "ReLU_UnsupPCA", "ReLU_C1_SAE"),
            ("ReLU_Random10_minus_C1", "ReLU_Random10", "ReLU_C1_SAE"),
            ("TopK_UnsupPCA_minus_C1", "TopK_UnsupPCA", "TopK_C1_SAE"),
            ("C4_minus_TopK_C1", "C4_Raw_SVD_r8", "TopK_C1_SAE"),
            ("C4_minus_ReLU_C2", "C4_Raw_SVD_r8", "ReLU_C2_ContrastPCA"),
            ("C4_minus_TopK_Natural", "C4_Raw_SVD_r8", "TopK_Natural"),
        ]
        for cname, a, b in contrasts:
            for met in ("cov_lo", "harm_lo", "cov_lp", "harm_lp"):
                m, lo, hi = paired_boot_ci(res_map[a][met] - res_map[b][met])
                ci_rows.append({"split": sp, "contrast": cname, "metric": met, "diff_mean": m, "ci_low": lo, "ci_high": hi})

    df_t2 = pd.DataFrame(table2_rows)
    df_ci = pd.DataFrame(ci_rows)
    df_t2.to_csv(out / "table2_complete_dev94_conf210.tsv", sep="\t", index=False)
    df_ci.to_csv(out / "table2_paired_bootstrap_cis.tsv", sep="\t", index=False)
    print("[F11-3] Complete Table 2:\n", df_t2.to_string(index=False), flush=True)
    print("[F11-3] Paired Bootstrap CIs:\n", df_ci[df_ci["metric"].isin(["cov_lo", "harm_lo"])].to_string(index=False), flush=True)

    # ------------------------------------------------------------------
    # PART 4: Same-protocol L30 upstream SAE baselines on test_100 (for apples-to-apples Fig 4d!)
    # ------------------------------------------------------------------
    sae30_p = Path(hf_hub_download(repo_id="Elana/InterPLM-esm2-650m", filename="layer_30/ae_normalized.pt", revision="5121c4c7f3ad0b5fbe0f3b9a457969192bb9912f", local_files_only=True))
    sae30 = _load_relu_sae(sae30_p, device)
    W30 = sae30.decoder.weight.detach().float().cpu().numpy()  # (1280, 10240)

    # Select top-32 L30 SAE features by train_100 partner RMS energy
    tr_dz30 = []
    for case in train_100.itertuples(index=False):
        seq = str(case.uniprot_sequence)
        muts = json.loads(case.mutations_json)
        s_seq = _mutate(seq, muts)
        tpos = int(case.target_position)
        ppos = [int(m[0]) for m in muts]
        c_in = _masked_inputs(tokenizer, seq, tpos, device)
        x_in = _masked_inputs(tokenizer, s_seq, tpos, device)
        b2 = {k: torch.cat([c_in[k], x_in[k]], dim=0) for k in c_in}
        cap = {}
        hk = hook_l30.register_forward_hook(lambda m, i, o: cap.__setitem__("h", _unwrap(o).detach().clone()))
        try:
            with torch.inference_mode():
                _ = model(**b2)
        finally:
            hk.remove()
        h30 = cap["h"]
        with torch.inference_mode():
            zc = sae30.encode(h30[0, ppos].float())
            zx = sae30.encode(h30[1, ppos].float())
        tr_dz30.append((zc - zx).cpu().numpy())
    tr_dz30_mat = np.concatenate(tr_dz30, axis=0).astype(np.float64)
    l30_top32 = np.argsort(-(np.sqrt(np.mean(tr_dz30_mat**2, axis=0)) * np.linalg.norm(W30.astype(np.float64), axis=0)), kind="stable")[:32]
    W30_top32 = torch.from_numpy(W30[:, l30_top32].astype(np.float32)).to(device)  # (1280, 32)

    # Evaluate L30_full_raw, L30_full_ReLU_SAE, L30_residual_eps, L30_natural_SAE_k32 on test_100 with exact same bg_kl!
    l30_rows = []
    for case in test_100.itertuples(index=False):
        seq = str(case.uniprot_sequence)
        muts = json.loads(case.mutations_json)
        s_seq = _mutate(seq, muts)
        tpos = int(case.target_position)
        ppos = [int(m[0]) for m in muts]
        nid = tokenizer.convert_tokens_to_ids(str(case.target_residue))
        site_set = set([tpos, *ppos])
        bg_pos = [p for p in range(1, len(seq) + 1) if p not in site_set]
        c_in = _masked_inputs(tokenizer, seq, tpos, device)
        x_in = _masked_inputs(tokenizer, s_seq, tpos, device)

        def _grab30(inp):
            cap = {}
            hk = hook_l30.register_forward_hook(lambda m, i, o: cap.__setitem__("h", _unwrap(o).detach().clone()))
            try:
                with torch.inference_mode():
                    logits = model(**inp).logits.float()[0]
            finally:
                hk.remove()
            lp = torch.log_softmax(logits, dim=-1)
            return logits, lp, lp.exp(), cap["h"][0].float()

        cz, clp, cp, ch30 = _grab30(c_in)
        xz, xlp, xp, xh30 = _grab30(x_in)
        other_mask = aa20_ids != nid
        c_lo = float((cz[tpos, nid] - torch.logsumexp(cz[tpos, aa20_ids][other_mask], dim=-1)).item())
        x_lo = float((xz[tpos, nid] - torch.logsumexp(xz[tpos, aa20_ids][other_mask], dim=-1)).item())
        denom = c_lo - x_lo

        with torch.inference_mode():
            hc_p, hx_p = ch30[ppos], xh30[ppos]
            dh_raw = hc_p - hx_p
            zc_p, zx_p = sae30.encode(hc_p), sae30.encode(hx_p)
            dh_sae = sae30.decode(zc_p) - sae30.decode(zx_p)
            dh_res = dh_raw - dh_sae
            dh_nat32 = (zc_p[:, l30_top32] - zx_p[:, l30_top32]) @ W30_top32.T

        deltas = {
            "L30_full_raw": dh_raw,
            "L30_full_ReLU_SAE": dh_sae,
            "L30_residual_eps": dh_res,
            "L30_natural_SAE_k32": dh_nat32,
        }
        mnames = list(deltas.keys())
        for direction, base_in, sign, base_lp, base_p in (
            ("denoising", x_in, 1.0, xlp, xp),
            ("noising", c_in, -1.0, clp, cp),
        ):
            rep = {k: v.repeat(len(mnames), 1) for k, v in base_in.items()}
            d_list = [deltas[m] * sign for m in mnames]
            def _h(_m, _i, o, d_list=d_list):
                t = _unwrap(o).clone()
                for bi, dv in enumerate(d_list):
                    t[bi, ppos, :] = t[bi, ppos, :] + dv.to(t.dtype)
                return _rewrap(o, t)
            hk = hook_l30.register_forward_hook(_h)
            try:
                with torch.inference_mode():
                    plog = model(**rep).logits.float()
            finally:
                hk.remove()
            for bi, mname in enumerate(mnames):
                p_lo = float((plog[bi, tpos, nid] - torch.logsumexp(plog[bi, tpos, aa20_ids][other_mask], dim=-1)).item())
                frac = ((p_lo - x_lo) / denom) if direction == "denoising" else ((c_lo - p_lo) / denom)
                plp = torch.log_softmax(plog[bi], dim=-1)
                bg_kl = float((base_p[bg_pos] * (base_lp[bg_pos] - plp[bg_pos])).sum(dim=-1).mean().item())
                l30_rows.append({"case_id": case.case_id, "method": mname, "direction": direction, "lo_clip": float(np.clip(frac, 0.0, 1.0)), "bg_kl": bg_kl})

    df_l30 = pd.DataFrame(l30_rows)
    s_l30 = []
    for mname, g in df_l30.groupby("method", sort=False):
        gd = g[g["direction"] == "denoising"].set_index("case_id")
        gn = g[g["direction"] == "noising"].set_index("case_id")
        common = gd.index.intersection(gn.index)
        fd, fn = gd.loc[common, "lo_clip"].to_numpy(), gn.loc[common, "lo_clip"].to_numpy()
        hm = np.where((fd + fn) > 1e-9, 2 * fd * fn / (fd + fn), 0.0)
        s_l30.append({
            "method": mname, "n": len(common),
            "nat_logodds_fwd_mean": float(fd.mean()), "nat_logodds_rev_mean": float(fn.mean()),
            "nat_logodds_harm_mean": float(hm.mean()), "nat_logodds_harm_median": float(np.median(hm)),
            "bg_kl_mean": float(g["bg_kl"].mean()),
        })
    df_sl30 = pd.DataFrame(s_l30)
    df_sl30.to_csv(out / "l30_sae_same_protocol_summary.tsv", sep="\t", index=False)
    print("[F11-4] L30 same-protocol SAE baselines:\n", df_sl30.to_string(index=False), flush=True)
    print("ALL F11 AUDIT COMPLETIONS DONE!", flush=True)


if __name__ == "__main__":
    main()
