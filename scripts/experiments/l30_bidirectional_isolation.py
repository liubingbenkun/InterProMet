"""Exp 06: True multi-layer Transformer bidirectional intervention & full-sequence RAVEL-Isolate at L30 partners.

Unlike L33 (single-token EsmLMHead), patching partner positions at Layer 30 propagates through
3 full Transformer layers (L31, L32, L33) with multi-head self-attention to the ENTIRE protein.
Tests 5 clean, parameter-free / standard MI methods at fixed dose s=1.0 on the 100 held-out test
clusters (using 100 train clusters to fit shared_svd / DiffMean / top-neurons / SAE energy order):
  - full_raw (upper bound)
  - shared_svd (rank 2, 4, 8)
  - DiffMean (1D static mean partner delta — zero test input)
  - raw_neuron_axes (k=8, 16, 32)
  - natural_sae_delta (InterPLM L30 SAE, top k=8, 16, 32, strictly preserving eps)
  - sae_decoder_span (same top k=8, 16, 32 L30 SAE decoder span projection)
  - sae_full_reconstruction & sae_residual_dark_matter
In BOTH Denoising (Sufficiency) and Noising (Necessity) directions, measuring simultaneously:
  1. Target masked residue native & donor recovery (forward, reverse, clipped harmonic mean)
  2. Full-sequence RAVEL-Isolate:
     - Mean KL divergence across all non-site background residues (excluding target & partners)
     - Mean |delta donor_log_prob| across all unmasked non-binding C/D/E/H residues in the same protein!
"""
from __future__ import annotations
import os

import argparse
import json
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, EsmForMaskedLM

ROOT = Path(os.environ.get("INTERPROMET_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from models.interplm.b1_raw_hidden_patching import _masked_inputs, _mutate, _select_cases
from models.interplm.b2_sae_accounting import _load_relu_sae, _sae_hook_module

DONOR_TOKENS = tuple("CDEH")
TOK_RE = re.compile(r"^([A-Z])(\d+)$")


def _unwrap(out: Any) -> torch.Tensor:
    return out[0] if isinstance(out, tuple) else out


def _rewrap(out: Any, tensor: torch.Tensor) -> Any:
    return (tensor,) + out[1:] if isinstance(out, tuple) else tensor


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


def _orth_span(decoder: np.ndarray, indices: np.ndarray) -> np.ndarray:
    u, s, _ = np.linalg.svd(decoder[:, indices].astype(np.float64), full_matrices=False)
    keep = s > s[0] * 1e-8
    return u[:, keep].astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:5")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/runs/aaai27_final/exp06_l30_bidirectional_isolation")
    args = parser.parse_args()

    torch.set_num_threads(2)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    b0_results = ROOT / "output/runs/b0_esm650m_mlm/cluster_balanced_v1/mlm_variant_results.tsv"
    variants = ROOT / "output/runs/b0_esm650m_mlm/cluster_balanced_v1/variant_manifest.tsv"
    metalpdb = ROOT / "data/upstream/metalsitebench_20260713/metalpdb/metalpdb_sites_qc_full.tsv"
    model_name = "facebook/esm2_t33_650M_UR50D"

    # Build exclusion set of bound residues per sequence md5
    manifest = pd.read_csv(
        metalpdb, sep="\t", dtype=str, keep_default_na=False,
        usecols=["canonical_site_uid", "uniprot_sequence_md5", "canonical_residue_set"]
    )
    md5_map = dict(zip(manifest["canonical_site_uid"], manifest["uniprot_sequence_md5"]))
    bound_by_md5: dict[str, set[int]] = defaultdict(set)
    for row in manifest.itertuples(index=False):
        md5 = str(row.uniprot_sequence_md5)
        for tok in str(row.canonical_residue_set).split():
            m = TOK_RE.fullmatch(tok)
            if m:
                bound_by_md5[md5].add(int(m.group(2)))

    cases_200 = _select_cases(
        b0_results, variants, metalpdb,
        corruption_condition="site_joint",
        min_site_loss=0.10,
        min_specific_effect=0.05,
        max_cases=200,
    ).reset_index(drop=True)
    assert len(cases_200) == 200
    test_100 = cases_200.iloc[100:].reset_index(drop=True)

    # Load cached L30 partner deltas (461 partner rows across 200 cases, case_offsets[0..100] = train!)
    l30_ckpt = np.load(ROOT / "output/runs/b3_contrastive_dictionary_pursuit_layer30/rank2_100train_100test_v1/partner_feature_delta_checkpoint.npz")
    offsets = l30_ckpt["case_offsets"]
    tr_end = int(offsets[100])
    train_raw_l30 = l30_ckpt["raw_delta"][:tr_end].astype(np.float32)
    train_z_l30 = l30_ckpt["feature_delta"][:tr_end].astype(np.float32)

    sae_path = Path(hf_hub_download(
        repo_id="Elana/InterPLM-esm2-650m",
        filename="layer_30/ae_normalized.pt",
        revision="5121c4c7f3ad0b5fbe0f3b9a457969192bb9912f",
        local_files_only=True,
    ))
    sae = _load_relu_sae(sae_path, args.device)
    decoder = sae.decoder.weight.detach().float().cpu().numpy()  # (1280, 10240)
    dec_norms = np.linalg.norm(decoder.astype(np.float64), axis=0)

    # Fit training bases (case-equal weighting matching b2_sae_partner_feature_complexity)
    case_weights = np.empty(tr_end, dtype=np.float64)
    for ci in range(100):
        s0, s1 = int(offsets[ci]), int(offsets[ci + 1])
        case_weights[s0:s1] = 1.0 / max(1, s1 - s0)
    case_weights /= case_weights.sum()

    w_raw = train_raw_l30.astype(np.float64) * np.sqrt(case_weights)[:, None]
    _, _, vt_l30 = np.linalg.svd(w_raw, full_matrices=False)
    svd_l30 = vt_l30.T.astype(np.float32)
    diffmean_l30 = np.average(train_raw_l30, axis=0, weights=case_weights).astype(np.float32)
    neu_order = np.argsort(-np.average(np.abs(train_raw_l30), axis=0, weights=case_weights), kind="stable")
    neu_basis = np.eye(1280, dtype=np.float32)[:, neu_order]

    # Top SAE features by case-weighted RMS energy on training set
    sae_rms = np.sqrt(np.average(np.square(train_z_l30, dtype=np.float64), axis=0, weights=case_weights)) * dec_norms
    sae_order = np.argsort(-sae_rms, kind="stable")
    span_bases = {k: _orth_span(decoder, sae_order[:k]) for k in (8, 16, 32)}

    tokenizer = AutoTokenizer.from_pretrained(model_name, clean_up_tokenization_spaces=True, local_files_only=True)
    model = EsmForMaskedLM.from_pretrained(model_name, local_files_only=True).to(args.device)
    model.eval()
    hook_l30, _ = _sae_hook_module(model, 30)
    donor_ids = torch.tensor([tokenizer.convert_tokens_to_ids(t) for t in DONOR_TOKENS], device=args.device, dtype=torch.long)

    method_names = [
        "full_raw",
        "shared_svd_k2", "shared_svd_k4", "shared_svd_k8",
        "DiffMean_1D_static",
        "raw_neuron_k8", "raw_neuron_k16", "raw_neuron_k32",
        "natural_sae_k8", "natural_sae_k16", "natural_sae_k32",
        "sae_span_k8", "sae_span_k16", "sae_span_k32",
        "sae_full_recon", "sae_residual_dark_matter",
    ]

    rows = []
    for t_i, case in enumerate(test_100.itertuples(index=False)):
        clean_seq = str(case.uniprot_sequence)
        muts = json.loads(case.mutations_json)
        corrupt_seq = _mutate(clean_seq, muts)
        tpos = int(case.target_position)
        ppos = sorted(set(int(m[0]) for m in muts))
        nid = tokenizer.convert_tokens_to_ids(str(case.target_residue))
        seq_len = len(clean_seq)
        bound = bound_by_md5[md5_map[str(case.canonical_site_uid)]]
        site_set = set([tpos, *ppos])
        bg_pos = [p for p in range(1, seq_len + 1) if p not in site_set]
        nb_cdeh_pos = [p for p, ch in enumerate(clean_seq, start=1) if ch in DONOR_TOKENS and p not in bound and p not in site_set]

        clean_in = _masked_inputs(tokenizer, clean_seq, tpos, args.device)
        corrupt_in = _masked_inputs(tokenizer, corrupt_seq, tpos, args.device)

        def grab_pass(inputs):
            cap = {}
            h = hook_l30.register_forward_hook(lambda m, i, o: cap.__setitem__("h", _unwrap(o).detach().clone()))
            try:
                with torch.inference_mode():
                    logits = model(**inputs).logits.float()
            finally:
                h.remove()
            lp_all = torch.log_softmax(logits[0], dim=-1)  # (L+2, V)
            p_all = lp_all.exp()
            return lp_all, p_all, cap["h"][0]

        c_lp_all, c_p_all, c_h30 = grab_pass(clean_in)
        x_lp_all, x_p_all, x_h30 = grab_pass(corrupt_in)

        c_nlp = float(c_lp_all[tpos, nid].item())
        x_nlp = float(x_lp_all[tpos, nid].item())
        c_dlp = float(torch.logsumexp(c_lp_all[tpos].index_select(0, donor_ids), dim=0).item())
        x_dlp = float(torch.logsumexp(x_lp_all[tpos].index_select(0, donor_ids), dim=0).item())
        gap_n = c_nlp - x_nlp
        gap_d = c_dlp - x_dlp

        p_idx_t = torch.tensor(ppos, device=args.device, dtype=torch.long)
        bg_idx_t = torch.tensor(bg_pos, device=args.device, dtype=torch.long)
        nb_idx_t = torch.tensor(nb_cdeh_pos, device=args.device, dtype=torch.long) if nb_cdeh_pos else None

        # Precompute partner deltas (P, 1280) for every method
        c_p = c_h30[p_idx_t].float()
        x_p = x_h30[p_idx_t].float()
        raw_d = (c_p - x_p).cpu().numpy()  # (P, 1280)
        with torch.inference_mode():
            c_z = sae.encode(c_p)
            x_z = sae.encode(x_p)
            c_rec = sae.decode(c_z)
            x_rec = sae.decode(x_z)
        dz = (c_z - x_z).cpu().numpy()  # (P, 10240)
        d_sae_full = (c_rec - x_rec).cpu().numpy()
        d_res_full = raw_d - d_sae_full

        deltas_by_method: dict[str, np.ndarray] = {
            "full_raw": raw_d,
            "shared_svd_k2": (raw_d @ svd_l30[:, :2]) @ svd_l30[:, :2].T,
            "shared_svd_k4": (raw_d @ svd_l30[:, :4]) @ svd_l30[:, :4].T,
            "shared_svd_k8": (raw_d @ svd_l30[:, :8]) @ svd_l30[:, :8].T,
            "DiffMean_1D_static": np.repeat(diffmean_l30[None, :], len(ppos), axis=0),
            "raw_neuron_k8": (raw_d @ neu_basis[:, :8]) @ neu_basis[:, :8].T,
            "raw_neuron_k16": (raw_d @ neu_basis[:, :16]) @ neu_basis[:, :16].T,
            "raw_neuron_k32": (raw_d @ neu_basis[:, :32]) @ neu_basis[:, :32].T,
            "natural_sae_k8": dz[:, sae_order[:8]] @ decoder[:, sae_order[:8]].T,
            "natural_sae_k16": dz[:, sae_order[:16]] @ decoder[:, sae_order[:16]].T,
            "natural_sae_k32": dz[:, sae_order[:32]] @ decoder[:, sae_order[:32]].T,
            "sae_span_k8": (raw_d @ span_bases[8]) @ span_bases[8].T,
            "sae_span_k16": (raw_d @ span_bases[16]) @ span_bases[16].T,
            "sae_span_k32": (raw_d @ span_bases[32]) @ span_bases[32].T,
            "sae_full_recon": d_sae_full,
            "sae_residual_dark_matter": d_res_full,
        }

        # Run in mini-batches of 4 methods for BOTH directions (denoising: corrupt+d, noising: clean-d)
        for direction, base_in, base_lp_all, base_p_all, sign in [
            ("denoising", corrupt_in, x_lp_all, x_p_all, 1.0),
            ("noising", clean_in, c_lp_all, c_p_all, -1.0),
        ]:
            ref_nb_dlp = torch.logsumexp(base_lp_all[nb_idx_t].index_select(1, donor_ids), dim=1) if nb_idx_t is not None else None
            for st in range(0, len(method_names), 4):
                chunk_names = method_names[st : st + 4]
                chunk_d = [torch.from_numpy((sign * deltas_by_method[m]).astype(np.float32)).to(args.device) for m in chunk_names]
                rep_in = {k: v.repeat(len(chunk_names), 1) for k, v in base_in.items()}

                def _phook(_m, _i, output, cd=chunk_d):
                    t = _unwrap(output).clone()
                    for bi, dm in enumerate(cd):
                        t[bi, p_idx_t] = t[bi, p_idx_t] + dm.to(t.dtype)
                    return _rewrap(output, t)

                h = hook_l30.register_forward_hook(_phook)
                try:
                    with torch.inference_mode():
                        logits = model(**rep_in).logits.float()
                finally:
                    h.remove()

                lp_b = torch.log_softmax(logits, dim=-1)  # (B, L+2, V)
                for bi, m_name in enumerate(chunk_names):
                    p_nlp = float(lp_b[bi, tpos, nid].item())
                    p_dlp = float(torch.logsumexp(lp_b[bi, tpos].index_select(0, donor_ids), dim=0).item())
                    n_rec = ((p_nlp - x_nlp) / gap_n) if direction == "denoising" else ((c_nlp - p_nlp) / gap_n)
                    d_rec = (((p_dlp - x_dlp) / gap_d) if direction == "denoising" else ((c_dlp - p_dlp) / gap_d)) if abs(gap_d) >= 0.05 else np.nan

                    # Background KL: KL(base || patched) across all non-site positions
                    kl_bg = float((base_p_all[bg_idx_t] * (base_lp_all[bg_idx_t] - lp_b[bi, bg_idx_t])).sum(dim=-1).mean().item())
                    # Non-binding C/D/E/H donor log-prob absolute drift
                    if nb_idx_t is not None:
                        p_nb_dlp = torch.logsumexp(lp_b[bi, nb_idx_t].index_select(1, donor_ids), dim=1)
                        nb_abs_drift = float(torch.abs(p_nb_dlp - ref_nb_dlp).mean().item())
                    else:
                        nb_abs_drift = np.nan

                    rows.append({
                        "case_id": case.case_id, "global_cluster_id": case.global_cluster_id,
                        "method": m_name, "direction": direction,
                        "native_recovery": n_rec,
                        "native_clipped": float(np.clip(n_rec, 0.0, 1.0)) if np.isfinite(n_rec) else np.nan,
                        "donor_recovery": d_rec,
                        "donor_clipped": float(np.clip(d_rec, 0.0, 1.0)) if np.isfinite(d_rec) else np.nan,
                        "bg_kl": kl_bg,
                        "nb_cdeh_abs_lp_drift": nb_abs_drift,
                    })

        if (t_i + 1) % 10 == 0 or (t_i + 1) == len(test_100):
            print(f"[Exp06 L30 bidir] processed {t_i + 1}/100 test clusters", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "l30_bidirectional_isolation_cases.tsv", sep="\t", index=False)

    # Compute per-case clipped bidirectional harmonic mean!
    piv = df.pivot(index=["case_id", "global_cluster_id", "method"], columns="direction", values=["native_clipped", "donor_clipped", "bg_kl", "nb_cdeh_abs_lp_drift"])
    piv.columns = [f"{a}_{b}" for a, b in piv.columns]
    piv = piv.reset_index()
    a = piv["native_clipped_denoising"].to_numpy()
    b = piv["native_clipped_noising"].to_numpy()
    piv["native_bidir_harmonic"] = np.divide(2 * a * b, a + b, out=np.zeros_like(a), where=(a + b) > 0)

    sum_rows = []
    for m_name in method_names:
        grp = piv[piv["method"] == m_name]
        fd = bootstrap_ci(grp["native_clipped_denoising"].to_numpy(), seed=20261208)
        rn = bootstrap_ci(grp["native_clipped_noising"].to_numpy(), seed=20261209)
        hm = bootstrap_ci(grp["native_bidir_harmonic"].to_numpy(), seed=20261210)
        sum_rows.append({
            "method": m_name, "n_cases": int(len(grp)),
            "fwd_native_clipped": fd["mean"], "fwd_ci_low": fd["ci_low"], "fwd_ci_high": fd["ci_high"],
            "rev_native_clipped": rn["mean"], "rev_ci_low": rn["ci_low"], "rev_ci_high": rn["ci_high"],
            "bidir_harmonic_native": hm["mean"], "harm_ci_low": hm["ci_low"], "harm_ci_high": hm["ci_high"],
            "bg_kl_fwd": float(grp["bg_kl_denoising"].mean()),
            "bg_kl_rev": float(grp["bg_kl_noising"].mean()),
            "nb_cdeh_drift_fwd": float(grp["nb_cdeh_abs_lp_drift_denoising"].mean()),
            "nb_cdeh_drift_rev": float(grp["nb_cdeh_abs_lp_drift_noising"].mean()),
        })
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(out / "l30_bidirectional_isolation_summary.tsv", sep="\t", index=False)
    (out / "run_report.json").write_text(json.dumps({"status": "completed", "completed_utc": datetime.now(timezone.utc).isoformat()}, indent=2) + "\n", encoding="utf-8")

    print("\n=== Exp 06: Layer-30 Partner Bidirectional Intervention & Full-Sequence Isolate ===", flush=True)
    print(sum_df[["method", "fwd_native_clipped", "rev_native_clipped", "bidir_harmonic_native", "bg_kl_fwd", "nb_cdeh_drift_fwd"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
