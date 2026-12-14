#!/usr/bin/env python3
"""P2.1: Exact additive-logits null model & logit-margin synergy test on all 932 joint NR30 clusters (ESM-2-650M)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, EsmForMaskedLM

ROOT = Path(os.environ.get("INTERPROMET_ROOT", Path(__file__).resolve().parents[2]))
OUT = ROOT / "output/runs/aaai27_final/p2_checks"
OUT.mkdir(parents=True, exist_ok=True)


def mutate_seq(seq: str, pos_1based: int, expected: str, mutant: str) -> str:
    idx = pos_1based - 1
    assert seq[idx] == expected, f"Expected {expected} at {pos_1based}, got {seq[idx]}"
    return seq[:idx] + mutant + seq[idx + 1 :]


@torch.no_grad()
def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    syn = pd.read_csv(ROOT / "output/runs/aaai27_final/exp02_b0_distance_synergy/synergy_case_effects_650m.tsv", sep="\t", keep_default_na=False)
    cdf = pd.read_csv(ROOT / "output/runs/b0_nonlocal_context_cohort/full_v1/b0_cases.tsv", sep="\t", dtype=str, keep_default_na=False, low_memory=False)
    jc = syn.merge(
        cdf[["case_id", "canonical_site_uid", "target_position", "all_partner_positions_json", "all_partner_residues_json", "all_partner_mutants_json"]],
        on="case_id",
        how="left",
        validate="one_to_one",
    )
    metalpdb = pd.read_csv(
        ROOT / "data/upstream/metalsitebench_20260713/metalpdb/metalpdb_sites_qc_full.tsv",
        sep="\t",
        dtype=str,
        keep_default_na=False,
        usecols=["canonical_site_uid", "uniprot_sequence"],
        low_memory=False,
    )
    jc = jc.merge(metalpdb, on="canonical_site_uid", how="left", validate="many_to_one")
    print(f"Loaded {len(jc)} joint NR30 clusters", flush=True)

    rows = []
    for row in jc.itertuples(index=False):
        seq = str(row.uniprot_sequence)
        tpos = int(row.target_position)
        tres = str(row.target_residue)
        p_pos = json.loads(row.all_partner_positions_json)
        p_res = json.loads(row.all_partner_residues_json)
        p_mut = json.loads(row.all_partner_mutants_json)
        rows.append({"case_id": row.case_id, "kind": "clean", "p_idx": -1, "tpos": tpos, "tres": tres, "seq": seq, "slen": len(seq)})
        joint_seq = seq
        for k, (pp, pr, pm) in enumerate(zip(p_pos, p_res, p_mut)):
            s_seq = mutate_seq(seq, int(pp), str(pr), str(pm))
            rows.append({"case_id": row.case_id, "kind": "single", "p_idx": k, "tpos": tpos, "tres": tres, "seq": s_seq, "slen": len(s_seq)})
            joint_seq = mutate_seq(joint_seq, int(pp), str(pr), str(pm))
        rows.append({"case_id": row.case_id, "kind": "joint", "p_idx": -2, "tpos": tpos, "tres": tres, "seq": joint_seq, "slen": len(joint_seq)})

    vdf = pd.DataFrame(rows)
    vdf["orig_idx"] = np.arange(len(vdf))
    vdf_s = vdf.sort_values("slen").reset_index(drop=True)
    print(f"Total sequences to score (clean + joint + singles): {len(vdf_s)}", flush=True)

    model_name = "facebook/esm2_t33_650M_UR50D"
    tokenizer = AutoTokenizer.from_pretrained(model_name, clean_up_tokenization_spaces=True, local_files_only=True)
    model = EsmForMaskedLM.from_pretrained(model_name, local_files_only=True).to(device)
    model.eval()

    vocab_size = model.config.vocab_size
    all_logits = np.empty((len(vdf_s), vocab_size), dtype=np.float32)

    i = 0
    done = 0
    while i < len(vdf_s):
        b_seqs, b_tpos = [], []
        max_len = 0
        j = i
        while j < len(vdf_s) and (j - i) < 16:
            slen = int(vdf_s.loc[j, "slen"]) + 2
            nmax = max(max_len, slen)
            if j > i and nmax * (j - i + 1) > 4500:
                break
            max_len = nmax
            b_seqs.append(str(vdf_s.loc[j, "seq"]))
            b_tpos.append(int(vdf_s.loc[j, "tpos"]))
            j += 1
        enc = tokenizer(b_seqs, return_tensors="pt", padding=True, truncation=True, max_length=1024)
        for bi, tp in enumerate(b_tpos):
            enc["input_ids"][bi, tp] = tokenizer.mask_token_id
        enc = {k: v.to(device) for k, v in enc.items()}
        logits = model(**enc).logits.float()
        b_idx = torch.arange(len(b_seqs), device=device)
        t_idx = torch.tensor(b_tpos, device=device, dtype=torch.long)
        all_logits[i:j] = logits[b_idx, t_idx, :].cpu().numpy()
        done += (j - i)
        i = j
        if done % 800 < 16 or done == len(vdf_s):
            print(f"Scored {done}/{len(vdf_s)}", flush=True)

    # Map back to case_id
    by_case: dict[str, dict] = {}
    for idx_row, r in enumerate(vdf_s.itertuples(index=False)):
        d = by_case.setdefault(r.case_id, {"tres": r.tres, "singles": []})
        if r.kind == "clean":
            d["clean"] = all_logits[idx_row]
        elif r.kind == "joint":
            d["joint"] = all_logits[idx_row]
        else:
            d["singles"].append(all_logits[idx_row])

    aa_tokens = list("ACDEFGHIKLMNPQRSTVWY")
    aa_ids = np.array([tokenizer.convert_tokens_to_ids(a) for a in aa_tokens], dtype=int)

    def log_softmax_np(x: np.ndarray) -> np.ndarray:
        m = np.max(x)
        ex = np.exp(x - m)
        return (x - m) - np.log(np.sum(ex))

    def logit_margin(x: np.ndarray, tid: int) -> float:
        # Native logit minus logsumexp of all OTHER 19 standard AAs (exact log-odds!)
        others = [i for i in aa_ids if i != tid]
        o = x[others]
        m = np.max(o)
        lse = m + np.log(np.sum(np.exp(o - m)))
        return float(x[tid] - lse)

    case_rows = []
    for row in jc.itertuples(index=False):
        cid = row.case_id
        d = by_case[cid]
        tid = tokenizer.convert_tokens_to_ids(str(row.target_residue))
        l_clean = d["clean"].astype(np.float64)
        l_joint = d["joint"].astype(np.float64)
        l_singles = [s.astype(np.float64) for s in d["singles"]]

        # Additive full-vocab logit null model: l_add = l_clean + sum_p (l_p - l_clean)
        l_add = l_clean + sum((s - l_clean) for s in l_singles)

        lp_clean = log_softmax_np(l_clean)[tid]
        lp_joint = log_softmax_np(l_joint)[tid]
        lp_add = log_softmax_np(l_add)[tid]
        lp_singles = [log_softmax_np(s)[tid] for s in l_singles]

        obs_joint_loss = lp_clean - lp_joint
        sum_single_loss = sum(lp_clean - x for x in lp_singles)
        add_null_loss = lp_clean - lp_add

        # Exact log-odds (logit margin) loss — linear under independent evidence!
        m_clean = logit_margin(l_clean, tid)
        m_joint = logit_margin(l_joint, tid)
        m_singles = [logit_margin(s, tid) for s in l_singles]
        obs_margin_loss = m_clean - m_joint
        sum_single_margin_loss = sum(m_clean - x for x in m_singles)

        case_rows.append({
            "case_id": cid,
            "global_cluster_id": row.global_cluster_id,
            "is_strong": str(row.is_strong).lower() == "true",
            "is_pure_long_range": str(row.is_pure_long_range).lower() == "true",
            "n_partners": int(row.n_partners),
            "obs_joint_lp_loss": obs_joint_loss,
            "sum_single_lp_loss": sum_single_loss,
            "add_null_lp_loss": add_null_loss,
            "excess_over_add_null_lp": obs_joint_loss - add_null_loss,
            "obs_joint_margin_loss": obs_margin_loss,
            "sum_single_margin_loss": sum_single_margin_loss,
            "excess_margin_loss": obs_margin_loss - sum_single_margin_loss,
        })

    out_df = pd.DataFrame(case_rows)
    out_df.to_csv(OUT / "additive_logits_null_cases.tsv", sep="\t", index=False)

    summary = {}
    for label, sub in [
        ("all_932", out_df),
        ("strong_225", out_df[out_df["is_strong"]]),
        ("pure_long_591", out_df[out_df["is_pure_long_range"]]),
        ("ge3_partners_180", out_df[out_df["n_partners"] >= 3]),
    ]:
        oj = float(sub["obs_joint_lp_loss"].mean())
        ss = float(sub["sum_single_lp_loss"].mean())
        an = float(sub["add_null_lp_loss"].mean())
        ex = float(sub["excess_over_add_null_lp"].mean())
        om = float(sub["obs_joint_margin_loss"].mean())
        sm = float(sub["sum_single_margin_loss"].mean())
        em = float(sub["excess_margin_loss"].mean())
        # Bootstrap CI for excess_over_add_null_lp and excess_margin_loss
        rng = np.random.default_rng(42)
        n = len(sub)
        idx = rng.integers(0, n, size=(10000, n))
        ex_b = sub["excess_over_add_null_lp"].to_numpy()[idx].mean(axis=1)
        em_b = sub["excess_margin_loss"].to_numpy()[idx].mean(axis=1)
        summary[label] = {
            "n": n,
            "lp_obs_joint": round(oj, 4),
            "lp_sum_single": round(ss, 4),
            "lp_add_null": round(an, 4),
            "lp_ratio_obs_vs_sum": round(oj / ss, 3),
            "lp_ratio_add_null_vs_sum": round(an / ss, 3),
            "lp_ratio_obs_vs_add_null": round(oj / an, 3),
            "lp_excess_over_add_null": round(ex, 4),
            "lp_excess_ci95": [round(float(np.quantile(ex_b, 0.025)), 4), round(float(np.quantile(ex_b, 0.975)), 4)],
            "lp_frac_obs_gt_add_null": round(float((sub["excess_over_add_null_lp"] > 0).mean()), 4),
            "margin_obs_joint": round(om, 4),
            "margin_sum_single": round(sm, 4),
            "margin_ratio": round(om / sm, 3),
            "margin_excess": round(em, 4),
            "margin_excess_ci95": [round(float(np.quantile(em_b, 0.025)), 4), round(float(np.quantile(em_b, 0.975)), 4)],
            "margin_frac_superadditive": round(float((sub["excess_margin_loss"] > 0).mean()), 4),
        }

    with open(OUT / "additive_logits_null_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
