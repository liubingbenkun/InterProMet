"""Exp 04 (Sharded Multi-GPU): Bidirectional (Noising) activation patching for B1 & B2 SAE accounting + L28-L33 Attn vs MLP.

Supports --mode part_ab (with --shard-idx / --num-shards), --mode part_c, and --mode merge.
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
from models.interplm.b2_sae_accounting import _load_relu_sae, _sae_hook_module

DONOR_TOKENS = tuple("CDEH")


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


def run_part_ab(args: argparse.Namespace) -> None:
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    b0_results = ROOT / "output/runs/b0_esm650m_mlm/cluster_balanced_v1/mlm_variant_results.tsv"
    variants = ROOT / "output/runs/b0_esm650m_mlm/cluster_balanced_v1/variant_manifest.tsv"
    metalpdb = ROOT / "data/upstream/metalsitebench_20260713/metalpdb/metalpdb_sites_qc_full.tsv"
    model_name = "facebook/esm2_t33_650M_UR50D"

    cases_128 = _select_cases(
        b0_results, variants, metalpdb,
        corruption_condition="site_joint",
        min_site_loss=0.10,
        min_specific_effect=0.05,
        max_cases=128,
    ).reset_index(drop=True)
    shard_indices = list(range(args.shard_idx, len(cases_128), args.num_shards))
    shard_cases = cases_128.iloc[shard_indices].reset_index(drop=True)
    print(f"[Shard {args.shard_idx}/{args.num_shards} on {args.device}] running {len(shard_cases)} cases", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name, clean_up_tokenization_spaces=True, local_files_only=True)
    model = EsmForMaskedLM.from_pretrained(model_name, local_files_only=True).to(args.device)
    model.eval()

    layers_all = list(range(1, 34))
    sub_layers = [28, 29, 30, 31, 32, 33]
    b1_noise_rows, attn_mlp_rows = [], []

    for c_idx, case in enumerate(shard_cases.itertuples(index=False), start=1):
        clean_seq = str(case.uniprot_sequence)
        muts = json.loads(case.mutations_json)
        corrupt_seq = _mutate(clean_seq, muts)
        tpos = int(case.target_position)
        ppos = sorted(set(int(m[0]) for m in muts))
        both = sorted(set([tpos, *ppos]))
        nid = tokenizer.convert_tokens_to_ids(str(case.target_residue))

        clean_in = _masked_inputs(tokenizer, clean_seq, tpos, args.device)
        corrupt_in = _masked_inputs(tokenizer, corrupt_seq, tpos, args.device)

        def capture_pass(inputs):
            layer_out, sub_in, sub_attn_out = {}, {}, {}
            handles = []
            for lyr in layers_all:
                def _lhook(_m, inp, output, lyr=lyr):
                    t = _unwrap(output).detach().clone()
                    layer_out[lyr] = t
                    if lyr in sub_layers:
                        sub_in[lyr] = inp[0].detach().clone()
                handles.append(model.esm.encoder.layer[lyr - 1].register_forward_hook(_lhook))
            for lyr in sub_layers:
                handles.append(model.esm.encoder.layer[lyr - 1].attention.register_forward_hook(
                    lambda m, i, o, lyr=lyr: sub_attn_out.__setitem__(lyr, _unwrap(o).detach().clone())
                ))
            try:
                with torch.inference_mode():
                    logits = model(**inputs).logits
            finally:
                for h in handles:
                    h.remove()
            lp = float(_native_log_probability(logits, tpos, nid)[0].cpu().item())
            return lp, layer_out, sub_in, sub_attn_out

        clean_lp, clean_lout, clean_sin, clean_aout = capture_pass(clean_in)
        corrupt_lp, corrupt_lout, corrupt_sin, corrupt_aout = capture_pass(corrupt_in)
        denom = clean_lp - corrupt_lp

        # Part A: B1 Noising across all 33 layers
        rep_clean = {k: v.repeat(len(SCOPES), 1) for k, v in clean_in.items()}
        for lyr in layers_all:
            cstate = corrupt_lout[lyr][0]
            def _noise_hook(_m, _inp, output, cstate=cstate):
                t = _unwrap(output).clone()
                t[0, tpos, :] = cstate[tpos, :]
                t[1, ppos, :] = cstate[ppos, :]
                t[2, both, :] = cstate[both, :]
                t[3, 1 : len(clean_seq) + 1, :] = cstate[1 : len(clean_seq) + 1, :]
                return _rewrap(output, t)
            h = model.esm.encoder.layer[lyr - 1].register_forward_hook(_noise_hook)
            try:
                with torch.inference_mode():
                    p_logits = model(**rep_clean).logits
            finally:
                h.remove()
            p_lps = _native_log_probability(p_logits, tpos, nid).detach().cpu().numpy()
            for sc, val in zip(SCOPES, p_lps):
                destr = (clean_lp - float(val)) / denom if abs(denom) >= 1e-6 else np.nan
                b1_noise_rows.append({
                    "case_id": case.case_id, "global_cluster_id": case.global_cluster_id,
                    "layer": lyr, "scope": sc,
                    "clean_lp": clean_lp, "corrupt_lp": corrupt_lp, "patched_lp": float(val),
                    "noising_destruction_fraction": destr,
                    "noising_destruction_clipped": float(np.clip(destr, 0.0, 1.0)) if np.isfinite(destr) else np.nan,
                })

        # Part B: L28-L33 Attn vs MLP write-in (Denoising & Noising)
        for direction, base_in, sign in [("denoising", corrupt_in, 1.0), ("noising", clean_in, -1.0)]:
            rep_base = {k: v.repeat(2, 1) for k, v in base_in.items()}
            for lyr in sub_layers:
                attn_diff = ((clean_aout[lyr][0] - clean_sin[lyr][0]) - (corrupt_aout[lyr][0] - corrupt_sin[lyr][0])) * sign
                mlp_diff = ((clean_lout[lyr][0] - clean_aout[lyr][0]) - (corrupt_lout[lyr][0] - corrupt_aout[lyr][0])) * sign

                def _patch_attn(_m, _inp, output, ad=attn_diff):
                    t = _unwrap(output).clone()
                    t[0, tpos, :] = t[0, tpos, :] + ad[tpos, :]
                    t[1, ppos, :] = t[1, ppos, :] + ad[ppos, :]
                    return _rewrap(output, t)
                h = model.esm.encoder.layer[lyr - 1].attention.register_forward_hook(_patch_attn)
                try:
                    with torch.inference_mode():
                        out_a = _native_log_probability(model(**rep_base).logits, tpos, nid).detach().cpu().numpy()
                finally:
                    h.remove()

                def _patch_mlp(_m, _inp, output, md=mlp_diff):
                    t = _unwrap(output).clone()
                    t[0, tpos, :] = t[0, tpos, :] + md[tpos, :]
                    t[1, ppos, :] = t[1, ppos, :] + md[ppos, :]
                    return _rewrap(output, t)
                h = model.esm.encoder.layer[lyr - 1].register_forward_hook(_patch_mlp)
                try:
                    with torch.inference_mode():
                        out_m = _native_log_probability(model(**rep_base).logits, tpos, nid).detach().cpu().numpy()
                finally:
                    h.remove()

                for comp, vals in [("attn_delta", out_a), ("mlp_delta", out_m)]:
                    for sc, val in zip(("target", "partners"), vals):
                        frac = ((float(val) - corrupt_lp) / denom) if direction == "denoising" else ((clean_lp - float(val)) / denom)
                        attn_mlp_rows.append({
                            "case_id": case.case_id, "global_cluster_id": case.global_cluster_id,
                            "layer": lyr, "direction": direction, "component": comp, "scope": sc,
                            "effect_fraction": frac,
                            "effect_clipped": float(np.clip(frac, 0.0, 1.0)) if np.isfinite(frac) else np.nan,
                        })

        del clean_lout, corrupt_lout, clean_sin, corrupt_sin, clean_aout, corrupt_aout
        if c_idx % 8 == 0 or c_idx == len(shard_cases):
            print(f"[Shard {args.shard_idx}] done {c_idx}/{len(shard_cases)}", flush=True)

    pd.DataFrame(b1_noise_rows).to_csv(out / f"b1_noising_shard{args.shard_idx}.tsv", sep="\t", index=False)
    pd.DataFrame(attn_mlp_rows).to_csv(out / f"attn_mlp_shard{args.shard_idx}.tsv", sep="\t", index=False)
    print(f"[Shard {args.shard_idx}] SAVED OK", flush=True)


def run_part_c(args: argparse.Namespace) -> None:
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    b0_results = ROOT / "output/runs/b0_esm650m_mlm/cluster_balanced_v1/mlm_variant_results.tsv"
    variants = ROOT / "output/runs/b0_esm650m_mlm/cluster_balanced_v1/variant_manifest.tsv"
    metalpdb = ROOT / "data/upstream/metalsitebench_20260713/metalpdb/metalpdb_sites_qc_full.tsv"
    model_name = "facebook/esm2_t33_650M_UR50D"

    cases_200 = _select_cases(
        b0_results, variants, metalpdb,
        corruption_condition="site_joint",
        min_site_loss=0.10,
        min_specific_effect=0.05,
        max_cases=200,
    ).reset_index(drop=True)
    test_100 = cases_200.iloc[100:].reset_index(drop=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name, clean_up_tokenization_spaces=True, local_files_only=True)
    model = EsmForMaskedLM.from_pretrained(model_name, local_files_only=True).to(args.device)
    model.eval()
    donor_ids = torch.tensor([tokenizer.convert_tokens_to_ids(t) for t in DONOR_TOKENS], device=args.device, dtype=torch.long)

    sae_repo = "Elana/InterPLM-esm2-650m"
    sae_rev = "5121c4c7f3ad0b5fbe0f3b9a457969192bb9912f"
    saes, hook_mods = {}, {}
    for lyr in (30, 33):
        p = Path(hf_hub_download(repo_id=sae_repo, filename=f"layer_{lyr}/ae_normalized.pt", revision=sae_rev, local_files_only=True))
        saes[lyr] = _load_relu_sae(p, args.device)
        hook_mods[lyr], _ = _sae_hook_module(model, lyr)

    sae_noise_rows = []
    methods_c = ("raw_corrupt", "sae_reconstruction_delta", "residual_delta", "sae_plus_residual_delta")
    layer_scope_pairs = [(33, "target"), (30, "partners"), (30, "target")]

    for c_idx, case in enumerate(test_100.itertuples(index=False), start=1):
        clean_seq = str(case.uniprot_sequence)
        muts = json.loads(case.mutations_json)
        corrupt_seq = _mutate(clean_seq, muts)
        tpos = int(case.target_position)
        ppos = sorted(set(int(m[0]) for m in muts))
        nid = tokenizer.convert_tokens_to_ids(str(case.target_residue))
        clean_in = _masked_inputs(tokenizer, clean_seq, tpos, args.device)
        corrupt_in = _masked_inputs(tokenizer, corrupt_seq, tpos, args.device)

        def grab_l30_l33(inputs):
            st = {}
            hs = [hook_mods[lyr].register_forward_hook(lambda m, i, o, lyr=lyr: st.__setitem__(lyr, _unwrap(o).detach().clone())) for lyr in (30, 33)]
            try:
                with torch.inference_mode():
                    logits = model(**inputs).logits
            finally:
                for h in hs:
                    h.remove()
            lp = float(_native_log_probability(logits, tpos, nid)[0].cpu().item())
            dlp = float(torch.logsumexp(torch.log_softmax(logits[0, tpos].float(), dim=-1).index_select(0, donor_ids), dim=0).cpu().item())
            return lp, dlp, st

        c_lp, c_dlp, c_st = grab_l30_l33(clean_in)
        x_lp, x_dlp, x_st = grab_l30_l33(corrupt_in)
        denom, dd = c_lp - x_lp, c_dlp - x_dlp
        rep_clean = {k: v.repeat(len(methods_c), 1) for k, v in clean_in.items()}

        for lyr, sc in layer_scope_pairs:
            indices = [tpos] if sc == "target" else ppos
            idx_t = torch.tensor(indices, device=args.device, dtype=torch.long)
            cs, xs = c_st[lyr][0], x_st[lyr][0]
            with torch.inference_mode():
                c_rec = saes[lyr].decode(saes[lyr].encode(cs[idx_t]))
                x_rec = saes[lyr].decode(saes[lyr].encode(xs[idx_t]))
            d_sae = c_rec - x_rec
            d_res = (cs[idx_t] - c_rec) - (xs[idx_t] - x_rec)
            tb = [xs[idx_t], cs[idx_t] - d_sae, cs[idx_t] - d_res, cs[idx_t] - d_sae - d_res]

            def _sh(_m, _i, output, idx_t=idx_t, tb=tb):
                t = _unwrap(output).clone()
                for bi, val in enumerate(tb):
                    t[bi, idx_t] = val.to(t.dtype)
                return _rewrap(output, t)

            h = hook_mods[lyr].register_forward_hook(_sh)
            try:
                with torch.inference_mode():
                    p_logits = model(**rep_clean).logits
            finally:
                h.remove()
            p_lps = _native_log_probability(p_logits, tpos, nid).detach().cpu().numpy()
            p_dlps = torch.logsumexp(torch.log_softmax(p_logits[:, tpos, :].float(), dim=-1).index_select(1, donor_ids), dim=1).detach().cpu().numpy()
            for m_name, val, dval in zip(methods_c, p_lps, p_dlps):
                nf = (c_lp - float(val)) / denom if abs(denom) >= 1e-6 else np.nan
                df = (c_dlp - float(dval)) / dd if abs(dd) >= 0.05 else np.nan
                sae_noise_rows.append({
                    "case_id": case.case_id, "global_cluster_id": case.global_cluster_id,
                    "layer": lyr, "scope": sc, "method": m_name,
                    "noising_native_fraction": nf,
                    "noising_native_clipped": float(np.clip(nf, 0.0, 1.0)) if np.isfinite(nf) else np.nan,
                    "noising_donor_fraction": df,
                    "noising_donor_clipped": float(np.clip(df, 0.0, 1.0)) if np.isfinite(df) else np.nan,
                })
        if c_idx % 20 == 0 or c_idx == len(test_100):
            print(f"[Part C] done {c_idx}/100", flush=True)

    pd.DataFrame(sae_noise_rows).to_csv(out / "b2_sae_accounting_noising_cases.tsv", sep="\t", index=False)
    print("[Part C] SAVED OK", flush=True)


def run_merge(args: argparse.Namespace) -> None:
    out = args.output_dir
    b1_noise_df = pd.concat([pd.read_csv(out / f"b1_noising_shard{i}.tsv", sep="\t", keep_default_na=False) for i in range(args.num_shards)], ignore_index=True)
    am_df = pd.concat([pd.read_csv(out / f"attn_mlp_shard{i}.tsv", sep="\t", keep_default_na=False) for i in range(args.num_shards)], ignore_index=True)
    sae_n_df = pd.read_csv(out / "b2_sae_accounting_noising_cases.tsv", sep="\t", keep_default_na=False)

    assert b1_noise_df["case_id"].nunique() == 128, b1_noise_df["case_id"].nunique()
    b1_noise_df.to_csv(out / "b1_noising_results_128.tsv", sep="\t", index=False)
    am_df.to_csv(out / "attn_mlp_l28_l33_cases.tsv", sep="\t", index=False)

    b1_noise_sum = b1_noise_df.groupby(["layer", "scope"], as_index=False).agg(
        n_cases=("case_id", "nunique"),
        noising_mean=("noising_destruction_fraction", "mean"),
        noising_median=("noising_destruction_fraction", "median"),
        noising_clipped_mean=("noising_destruction_clipped", "mean"),
    )
    b1_den_sum = pd.read_csv(ROOT / "output/runs/b1_raw_hidden_patching/joint_128cases_v2/layer_scope_summary.tsv", sep="\t", keep_default_na=False)
    b1_bidir = b1_den_sum.merge(b1_noise_sum, on=["layer", "scope"], how="inner")
    b1_bidir.to_csv(out / "b1_bidirectional_layer_summary.tsv", sep="\t", index=False)

    am_sum_rows = []
    for (lyr, dirc, comp, sc), grp in am_df.groupby(["layer", "direction", "component", "scope"]):
        st = bootstrap_ci(grp["effect_fraction"].to_numpy(), seed=20261208 + int(lyr))
        stc = bootstrap_ci(grp["effect_clipped"].to_numpy(), seed=20261308 + int(lyr))
        am_sum_rows.append({
            "layer": int(lyr), "direction": dirc, "component": comp, "scope": sc,
            "mean": st["mean"], "median": st["median"], "ci_low": st["ci_low"], "ci_high": st["ci_high"],
            "clipped_mean": stc["mean"],
        })
    am_sum = pd.DataFrame(am_sum_rows)
    am_sum.to_csv(out / "attn_mlp_l28_l33_summary.tsv", sep="\t", index=False)

    sae_n_sum_rows = []
    for (lyr, sc, meth), grp in sae_n_df.groupby(["layer", "scope", "method"]):
        st = bootstrap_ci(grp["noising_native_fraction"].to_numpy(), seed=20261408 + int(lyr))
        stc = bootstrap_ci(grp["noising_native_clipped"].to_numpy(), seed=20261508 + int(lyr))
        sae_n_sum_rows.append({
            "layer": int(lyr), "scope": sc, "method": meth, "n_cases": int(len(grp)),
            "noising_median": st["median"], "noising_mean": st["mean"],
            "noising_clipped_mean": stc["mean"], "noising_clipped_ci_low": stc["ci_low"], "noising_clipped_ci_high": stc["ci_high"],
        })
    sae_n_sum = pd.DataFrame(sae_n_sum_rows)
    sae_n_sum.to_csv(out / "b2_sae_accounting_noising_summary.tsv", sep="\t", index=False)

    print("=== B1 Bidirectional (selected layers, target & partners) ===")
    print(b1_bidir[b1_bidir["layer"].isin([1, 10, 20, 25, 28, 29, 30, 31, 32, 33]) & b1_bidir["scope"].isin(["target", "partners"])][["layer", "scope", "mean_recovery_fraction", "median_recovery_fraction", "noising_mean", "noising_median"]].to_string(index=False))
    print("\n=== L28-L33 Attn vs MLP Incremental Write-In (target scope) ===")
    print(am_sum[am_sum["scope"] == "target"].to_string(index=False))
    print("\n=== B2 SAE Accounting NOISING (Necessity) Summary ===")
    print(sae_n_sum.to_string(index=False))
    (out / "run_report.json").write_text(json.dumps({"status": "completed", "completed_utc": datetime.now(timezone.utc).isoformat()}, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["part_ab", "part_c", "merge"], required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/runs/aaai27_final/exp04_b1_b2_bidirectional_attn_mlp")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.mode == "part_ab":
        run_part_ab(args)
    elif args.mode == "part_c":
        run_part_c(args)
    else:
        run_merge(args)


if __name__ == "__main__":
    main()
