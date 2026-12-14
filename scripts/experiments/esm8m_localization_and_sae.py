"""Exp 07: ESM-2-8M full 6-layer bidirectional localization + cached Layer-4 InterPLM SAE replication.

Zero new weight downloads — uses cached facebook/esm2_t6_8M_UR50D and Elana/InterPLM-esm2-8m layer_4/ae_normalized.pt.
Part A: 6-layer (L1..L6) exact Denoising & Noising activation patching across scopes (target, partners, target_partners,
        all_tokens) on the 100 test strong-effect clusters of ESM-2-8M.
Part B: At Layer 4 (where official InterPLM 8M SAE is cached), tests BOTH target and partners scopes:
        - Bidirectional SAE channel accounting (raw vs sae_reconstruction_delta vs residual_delta)
        - Feature budget curves (k=1..64): shared_svd vs raw_neuron_axes vs random_subspace vs
          sae_energy_delta vs sae_energy_decoder_span vs sae_random_decoder_span.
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
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, EsmForMaskedLM

ROOT = Path(os.environ.get("INTERPROMET_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from models.interplm.b1_raw_hidden_patching import (
    SCOPES,
    _masked_inputs,
    _mutate,
    _native_log_probability,
    _select_cases,
)
from models.interplm.b2_sae_accounting import _load_relu_sae


def _unwrap(out: Any) -> torch.Tensor:
    return out[0] if isinstance(out, tuple) else out


def _rewrap(out: Any, tensor: torch.Tensor) -> Any:
    return (tensor,) + out[1:] if isinstance(out, tuple) else tensor


def _orth_span(decoder: np.ndarray, indices: np.ndarray) -> np.ndarray:
    u, s, _ = np.linalg.svd(decoder[:, indices].astype(np.float64), full_matrices=False)
    keep = s > s[0] * 1e-8
    return u[:, keep].astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:6")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/runs/aaai27_final/exp07_esm8m_l4_sae")
    args = parser.parse_args()

    torch.set_num_threads(2)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    b0_8m = ROOT / "output/runs/b0_esm8m_mlm/cluster_balanced_v1/mlm_variant_results.tsv"
    var_8m = ROOT / "output/runs/b0_esm8m_mlm/cluster_balanced_v1/variant_manifest.tsv"
    metalpdb = ROOT / "data/upstream/metalsitebench_20260713/metalpdb/metalpdb_sites_qc_full.tsv"
    model_name = "facebook/esm2_t6_8M_UR50D"

    cases_200 = _select_cases(
        b0_8m, var_8m, metalpdb,
        corruption_condition="site_joint",
        min_site_loss=0.10,
        min_specific_effect=0.05,
        max_cases=200,
    ).reset_index(drop=True)
    print(f"ESM-2-8M selected strong-effect clusters: {len(cases_200)}", flush=True)
    train_100 = cases_200.iloc[:100].reset_index(drop=True)
    test_100 = cases_200.iloc[100:].reset_index(drop=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name, clean_up_tokenization_spaces=True, local_files_only=True)
    model = EsmForMaskedLM.from_pretrained(model_name, local_files_only=True).to(args.device)
    model.eval()
    sae_path = Path(hf_hub_download(
        repo_id="Elana/InterPLM-esm2-8m",
        filename="layer_4/ae_normalized.pt",
        revision="81d2429cd9dae7175f1dcd8b4c649a20cdc06c8c",
        local_files_only=True,
    ))
    sae = _load_relu_sae(sae_path, args.device)
    decoder = sae.decoder.weight.detach().float().cpu().numpy()  # (320, 10240)
    dec_norms = np.linalg.norm(decoder.astype(np.float64), axis=0)

    # =========================================================================
    # PART A: 6-Layer Bidirectional Localization on 100 test cases
    # =========================================================================
    layers = [1, 2, 3, 4, 5, 6]
    loc_rows = []
    for ci, case in enumerate(test_100.itertuples(index=False), start=1):
        clean_seq = str(case.uniprot_sequence)
        muts = json.loads(case.mutations_json)
        corrupt_seq = _mutate(clean_seq, muts)
        tpos = int(case.target_position)
        ppos = sorted(set(int(m[0]) for m in muts))
        both = sorted(set([tpos, *ppos]))
        nid = tokenizer.convert_tokens_to_ids(str(case.target_residue))

        clean_in = _masked_inputs(tokenizer, clean_seq, tpos, args.device)
        corrupt_in = _masked_inputs(tokenizer, corrupt_seq, tpos, args.device)

        def grab_all(inputs):
            st = {}
            hs = [model.esm.encoder.layer[l - 1].register_forward_hook(lambda m, i, o, l=l: st.__setitem__(l, _unwrap(o).detach().clone())) for l in layers]
            try:
                with torch.inference_mode():
                    lp = float(_native_log_probability(model(**inputs).logits, tpos, nid)[0].cpu().item())
            finally:
                for h in hs:
                    h.remove()
            return lp, st

        c_lp, c_st = grab_all(clean_in)
        x_lp, x_st = grab_all(corrupt_in)
        denom = c_lp - x_lp

        for direction, base_in, donor_st in [("denoising", corrupt_in, c_st), ("noising", clean_in, x_st)]:
            rep = {k: v.repeat(len(SCOPES), 1) for k, v in base_in.items()}
            for lyr in layers:
                ds = donor_st[lyr][0]
                def _hk(_m, _i, output, ds=ds):
                    t = _unwrap(output).clone()
                    t[0, tpos, :] = ds[tpos, :]
                    t[1, ppos, :] = ds[ppos, :]
                    t[2, both, :] = ds[both, :]
                    t[3, 1 : len(clean_seq) + 1, :] = ds[1 : len(clean_seq) + 1, :]
                    return _rewrap(output, t)
                h = model.esm.encoder.layer[lyr - 1].register_forward_hook(_hk)
                try:
                    with torch.inference_mode():
                        plps = _native_log_probability(model(**rep).logits, tpos, nid).detach().cpu().numpy()
                finally:
                    h.remove()
                for sc, val in zip(SCOPES, plps):
                    frac = ((float(val) - x_lp) / denom) if direction == "denoising" else ((c_lp - float(val)) / denom)
                    loc_rows.append({
                        "case_id": case.case_id, "layer": lyr, "direction": direction, "scope": sc,
                        "fraction": frac, "clipped": float(np.clip(frac, 0.0, 1.0)) if np.isfinite(frac) else np.nan,
                    })

    loc_df = pd.DataFrame(loc_rows)
    loc_df.to_csv(out / "esm8m_6layer_localization_cases.tsv", sep="\t", index=False)
    loc_sum = loc_df.groupby(["layer", "direction", "scope"], as_index=False).agg(
        mean=("fraction", "mean"), median=("fraction", "median"), clipped_mean=("clipped", "mean")
    )
    loc_sum.to_csv(out / "esm8m_6layer_localization_summary.tsv", sep="\t", index=False)
    print("=== ESM-2-8M 6-Layer Localization (target & partners) ===", flush=True)
    print(loc_sum[loc_sum["scope"].isin(["target", "partners"])].to_string(index=False), flush=True)

    # =========================================================================
    # PART B: Layer-4 InterPLM 8M SAE Accounting + Coordinate-vs-Span (partners & target)
    # =========================================================================
    hook_l4 = model.esm.encoder.layer[3]  # Layer 4 (0-indexed 3)

    # Extract L4 training partner & target deltas on train_100
    tr_deltas = {"partners": [], "target": []}
    tr_w = {"partners": [], "target": []}
    tr_dz = {"partners": [], "target": []}
    for case in train_100.itertuples(index=False):
        clean_seq = str(case.uniprot_sequence)
        muts = json.loads(case.mutations_json)
        corrupt_seq = _mutate(clean_seq, muts)
        tpos = int(case.target_position)
        ppos = sorted(set(int(m[0]) for m in muts))

        def grab_l4(seq):
            cap = {}
            h = hook_l4.register_forward_hook(lambda m, i, o: cap.__setitem__("h", _unwrap(o).detach().clone()))
            try:
                with torch.inference_mode():
                    model(**_masked_inputs(tokenizer, seq, tpos, args.device))
            finally:
                h.remove()
            return cap["h"][0].float()

        ch = grab_l4(clean_seq)
        xh = grab_l4(corrupt_seq)
        for sc, idxs in [("partners", ppos), ("target", [tpos])]:
            it = torch.tensor(idxs, device=args.device, dtype=torch.long)
            with torch.inference_mode():
                cz = sae.encode(ch[it])
                xz = sae.encode(xh[it])
            tr_deltas[sc].append((ch[it] - xh[it]).cpu().numpy())
            tr_dz[sc].append((cz - xz).cpu().numpy())
            tr_w[sc].extend([1.0 / len(idxs)] * len(idxs))

    bases = {}
    for sc in ("partners", "target"):
        rd = np.concatenate(tr_deltas[sc], axis=0)
        dz = np.concatenate(tr_dz[sc], axis=0)
        w = np.asarray(tr_w[sc], dtype=np.float64)
        w /= w.sum()
        _, _, vt = np.linalg.svd(rd.astype(np.float64) * np.sqrt(w)[:, None], full_matrices=False)
        svd_b = vt.T.astype(np.float32)
        neu_ord = np.argsort(-np.average(np.abs(rd), axis=0, weights=w), kind="stable")
        neu_b = np.eye(320, dtype=np.float32)[:, neu_ord]
        sae_rms = np.sqrt(np.average(np.square(dz, dtype=np.float64), axis=0, weights=w)) * dec_norms
        sae_ord = np.argsort(-sae_rms, kind="stable")
        rng_r = np.random.default_rng(20261208)
        rnd_q, _ = np.linalg.qr(rng_r.normal(size=(320, 64)), mode="reduced")
        rnd_sae_ord = rng_r.choice(decoder.shape[1], size=64, replace=False)
        bases[sc] = (svd_b, neu_b, sae_ord, rnd_q.astype(np.float32), rnd_sae_ord)

    dims = [1, 2, 4, 8, 16, 32, 64]
    acc_rows, curve_rows = [], []
    for ci, case in enumerate(test_100.itertuples(index=False), start=1):
        clean_seq = str(case.uniprot_sequence)
        muts = json.loads(case.mutations_json)
        corrupt_seq = _mutate(clean_seq, muts)
        tpos = int(case.target_position)
        ppos = sorted(set(int(m[0]) for m in muts))
        nid = tokenizer.convert_tokens_to_ids(str(case.target_residue))
        clean_in = _masked_inputs(tokenizer, clean_seq, tpos, args.device)
        corrupt_in = _masked_inputs(tokenizer, corrupt_seq, tpos, args.device)

        def grab_l4_lp(inputs):
            cap = {}
            h = hook_l4.register_forward_hook(lambda m, i, o: cap.__setitem__("h", _unwrap(o).detach().clone()))
            try:
                with torch.inference_mode():
                    lp = float(_native_log_probability(model(**inputs).logits, tpos, nid)[0].cpu().item())
            finally:
                h.remove()
            return lp, cap["h"][0].float()

        c_lp, ch = grab_l4_lp(clean_in)
        x_lp, xh = grab_l4_lp(corrupt_in)
        denom = c_lp - x_lp

        for sc, idxs in [("partners", ppos), ("target", [tpos])]:
            it = torch.tensor(idxs, device=args.device, dtype=torch.long)
            raw_d = (ch[it] - xh[it]).cpu().numpy()
            with torch.inference_mode():
                cz = sae.encode(ch[it])
                xz = sae.encode(xh[it])
                c_rec = sae.decode(cz)
                x_rec = sae.decode(xz)
            dz = (cz - xz).cpu().numpy()
            d_sae = (c_rec - x_rec).cpu().numpy()
            d_res = raw_d - d_sae

            # Bidirectional SAE channel accounting
            for direction, base_in, sign in [("denoising", corrupt_in, 1.0), ("noising", clean_in, -1.0)]:
                ch_deltas = [
                    ("raw_full", raw_d),
                    ("sae_reconstruction_delta", d_sae),
                    ("residual_delta", d_res),
                ]
                rep = {k: v.repeat(len(ch_deltas), 1) for k, v in base_in.items()}
                t_ds = [torch.from_numpy((sign * d).astype(np.float32)).to(args.device) for _, d in ch_deltas]
                def _ah(_m, _i, output, it=it, tds=t_ds):
                    t = _unwrap(output).clone()
                    for bi, dm in enumerate(tds):
                        t[bi, it] = t[bi, it] + dm.to(t.dtype)
                    return _rewrap(output, t)
                h = hook_l4.register_forward_hook(_ah)
                try:
                    with torch.inference_mode():
                        plps = _native_log_probability(model(**rep).logits, tpos, nid).detach().cpu().numpy()
                finally:
                    h.remove()
                for (mname, _), val in zip(ch_deltas, plps):
                    frac = ((float(val) - x_lp) / denom) if direction == "denoising" else ((c_lp - float(val)) / denom)
                    acc_rows.append({
                        "case_id": case.case_id, "scope": sc, "direction": direction, "method": mname,
                        "fraction": frac, "clipped": float(np.clip(frac, 0.0, 1.0)) if np.isfinite(frac) else np.nan,
                    })

            # Feature budget curves (Denoising, matching 650M b2_sae_feature_complexity)
            svd_b, neu_b, sae_ord, rnd_q, rnd_sae_ord = bases[sc]
            specs = []
            for k in dims:
                specs.append(("shared_svd", k, (raw_d @ svd_b[:, :k]) @ svd_b[:, :k].T))
                specs.append(("raw_neuron_axes", k, (raw_d @ neu_b[:, :k]) @ neu_b[:, :k].T))
                specs.append(("random_subspace", k, (raw_d @ rnd_q[:, :k]) @ rnd_q[:, :k].T))
                specs.append(("sae_energy_delta", k, dz[:, sae_ord[:k]] @ decoder[:, sae_ord[:k]].T))
                sp = _orth_span(decoder, sae_ord[:k])
                specs.append(("sae_energy_decoder_span", k, (raw_d @ sp) @ sp.T))
                if k in (16, 64):
                    rsp = _orth_span(decoder, rnd_sae_ord[:k])
                    specs.append(("sae_random_decoder_span", k, (raw_d @ rsp) @ rsp.T))

            for st in range(0, len(specs), 16):
                chunk = specs[st : st + 16]
                rep = {k: v.repeat(len(chunk), 1) for k, v in corrupt_in.items()}
                t_ds = [torch.from_numpy(d.astype(np.float32)).to(args.device) for _, _, d in chunk]
                def _ch(_m, _i, output, it=it, tds=t_ds):
                    t = _unwrap(output).clone()
                    for bi, dm in enumerate(tds):
                        t[bi, it] = t[bi, it] + dm.to(t.dtype)
                    return _rewrap(output, t)
                h = hook_l4.register_forward_hook(_ch)
                try:
                    with torch.inference_mode():
                        plps = _native_log_probability(model(**rep).logits, tpos, nid).detach().cpu().numpy()
                finally:
                    h.remove()
                for (mname, k, _), val in zip(chunk, plps):
                    frac = (float(val) - x_lp) / denom
                    curve_rows.append({
                        "case_id": case.case_id, "scope": sc, "method": mname, "dimension": k,
                        "fraction": frac, "clipped": float(np.clip(frac, 0.0, 1.0)) if np.isfinite(frac) else np.nan,
                    })

    acc_df = pd.DataFrame(acc_rows)
    acc_df.to_csv(out / "esm8m_l4_sae_accounting_cases.tsv", sep="\t", index=False)
    acc_sum = acc_df.groupby(["scope", "direction", "method"], as_index=False).agg(
        mean=("fraction", "mean"), median=("fraction", "median"), clipped_mean=("clipped", "mean")
    )
    acc_sum.to_csv(out / "esm8m_l4_sae_accounting_summary.tsv", sep="\t", index=False)

    cur_df = pd.DataFrame(curve_rows)
    cur_df.to_csv(out / "esm8m_l4_sae_complexity_cases.tsv", sep="\t", index=False)
    cur_sum = cur_df.groupby(["scope", "method", "dimension"], as_index=False).agg(
        mean=("fraction", "mean"), median=("fraction", "median"), clipped_mean=("clipped", "mean")
    )
    cur_sum.to_csv(out / "esm8m_l4_sae_complexity_summary.tsv", sep="\t", index=False)

    print("\n=== ESM-2-8M L4 SAE Bidirectional Accounting ===", flush=True)
    print(acc_sum.to_string(index=False), flush=True)
    print("\n=== ESM-2-8M L4 Coordinate vs Span (k=1,4,16,64) ===", flush=True)
    print(cur_sum[cur_sum["dimension"].isin([1, 4, 16, 64])].to_string(index=False), flush=True)
    (out / "run_report.json").write_text(json.dumps({"status": "completed", "completed_utc": datetime.now(timezone.utc).isoformat()}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
