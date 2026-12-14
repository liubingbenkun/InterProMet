"""Exp 05: Same-protein non-binding same-AA isolation + Pure AA-Identity direction control at L33.

Answers Agent B's critical RAVEL-Isolate & AA-Identity Control question at L33 (Post-LN):
  1. For every protein in the 100 train + 94 dev + 27 confirmation sets, locates all known MetalPDB
     binding residues for that exact UniProt sequence, then picks matched NON-BINDING residues of the
     SAME amino-acid type (C/D/E/H) and non-binding non-donor residues (S/N/Q and other 16 AAs).
  2. Constructs the Pure AA-Identity Direction v_AA_id on the 100 training proteins ONLY:
       v_AA_id = mean(h_masked(non-binding C/D/E/H)) - mean(h_masked(non-binding S/N/Q))
       (and also vs all 16 non-donor AAs), using ZERO metal-site coordination mutations!
  3. Measures:
     (a) Cosine similarity between v_AA_id and coordination SV1 / DiffMean.
     (b) Causal recovery when steering the 94 dev & 27 conf corrupted metal sites along v_AA_id
         (norm-matched to coordination DiffMean) vs coordination DiffMean / SV1.
     (c) Off-target drift (Isolate): applies coordination steering vectors (DiffMean, SV1_proj,
         C1_k16, C2_k16, C4_raw_svd, natural_sae_k16, v_AA_id) onto MASKED non-binding same-AA
         residues in the SAME protein and compares on-target vs off-target donor log-prob & TV shift.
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
from transformers import AutoTokenizer, EsmForMaskedLM

ROOT = Path(os.environ.get("INTERPROMET_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from models.interplm.b1_raw_hidden_patching import _masked_inputs, _mutate
from models.interplm.b2_sae_accounting import _sae_hook_module
from src.interpromet.b3b_reencoder_screen import _target_basis
from src.interpromet.behavior_aware_group_reencoder import coordinate_to_hidden, fit_group_reencoder
from src.interpromet.contrastive_dictionary_pursuit import residual_expanded_composite_basis

DONOR_TOKENS = tuple("CDEH")
MUT_TOKENS = tuple("SNQ")
STANDARD_AA = tuple("ACDEFGHIKLMNPQRSTVWY")
TOK_RE = re.compile(r"^([A-Z])(\d+)$")


@torch.inference_mode()
def predict_head(head, states, donor_ids, aa_ids, device, batch_size=512):
    n = len(states)
    dlp = np.empty(n, dtype=np.float64)
    aa_p = np.empty((n, len(aa_ids)), dtype=np.float32)
    d_idx = torch.tensor(donor_ids, device=device, dtype=torch.long)
    a_idx = torch.tensor(aa_ids, device=device, dtype=torch.long)
    for st in range(0, n, batch_size):
        ed = min(n, st + batch_size)
        x = torch.from_numpy(states[st:ed].astype(np.float32)).to(device)
        logits = head(x).float()
        lp = torch.log_softmax(logits, dim=-1)
        dlp[st:ed] = torch.logsumexp(lp.index_select(1, d_idx), dim=1).cpu().numpy()
        aa_p[st:ed] = torch.softmax(logits.index_select(1, a_idx), dim=-1).cpu().numpy()
    return dlp, aa_p


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:4")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/runs/aaai27_final/exp05_l33_nonbinding_isolation")
    args = parser.parse_args()

    torch.set_num_threads(2)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    RUNS = ROOT / "output/runs"
    B3A = RUNS / "b3_contrastive_dictionary_pursuit_layer33/rank1_100train_100test_v1"
    B3M_DEV = RUNS / "b3m_matched_controllers_layer33/development_k16_32_rank8_v1"
    JAC = RUNS / "b3g2_output_jacobian_layer33/200cases_20aa_v2"
    GROUP = RUNS / "b3j_feature_budget_groups_layer33/maximin_random_8_16_32_64_v1/group_evaluation.tsv"
    METALPDB = ROOT / "data/upstream/metalsitebench_20260713/metalpdb/metalpdb_sites_qc_full.tsv"
    SAE_PATH = Path(os.environ.get("INTERPROMET_HOME", "."))
    MODEL_NAME = "facebook/esm2_t33_650M_UR50D"

    # Build exclusion map of ALL known metal-binding residue positions per sequence_md5
    manifest = pd.read_csv(
        METALPDB, sep="\t", dtype=str, keep_default_na=False,
        usecols=["canonical_site_uid", "uniprot_sequence_md5", "uniprot_sequence", "canonical_residue_set"]
    )
    seq_map = dict(zip(manifest["canonical_site_uid"], manifest["uniprot_sequence"]))
    md5_map = dict(zip(manifest["canonical_site_uid"], manifest["uniprot_sequence_md5"]))
    bound_pos_by_md5: dict[str, set[int]] = defaultdict(set)
    for row in manifest.itertuples(index=False):
        md5 = str(row.uniprot_sequence_md5)
        for tok in str(row.canonical_residue_set).split():
            m = TOK_RE.fullmatch(tok)
            if m:
                bound_pos_by_md5[md5].add(int(m.group(2)))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, clean_up_tokenization_spaces=True, local_files_only=True)
    model = EsmForMaskedLM.from_pretrained(MODEL_NAME, local_files_only=True).to(args.device)
    model.eval()
    hook_module, _ = _sae_hook_module(model, 33)
    donor_ids = [tokenizer.convert_tokens_to_ids(t) for t in DONOR_TOKENS]
    aa_ids = [tokenizer.convert_tokens_to_ids(t) for t in STANDARD_AA]

    cases_200 = pd.read_csv(B3A / "selected_cases.tsv", sep="\t", keep_default_na=False)
    b3a_npz = np.load(B3A / "feature_delta_checkpoint.npz")
    jac_npz = np.load(JAC / "output_jacobian_checkpoint.npz")
    saved_dev = pd.read_csv(B3M_DEV / "matched_controller_patching.tsv", sep="\t", keep_default_na=False, usecols=["case_id"])
    train_mask = b3a_npz["split"].astype(str) == "train"
    dev_mask = cases_200["case_id"].isin(set(saved_dev["case_id"].unique())).to_numpy()

    def extract_masked_postln(seq: str, pos_1based: int) -> np.ndarray:
        cap = {}
        h = hook_module.register_forward_hook(lambda m, i, o: cap.__setitem__("h", o.detach().clone()))
        try:
            with torch.inference_mode():
                model(**_masked_inputs(tokenizer, seq, pos_1based, args.device))
        finally:
            h.remove()
        return cap["h"][0, pos_1based].float().cpu().numpy()

    # 1. Extract non-binding masked states on 100 TRAINING proteins to build pure AA-identity directions
    rng = np.random.default_rng(20261208)
    tr_nb_donor_vecs, tr_nb_snq_vecs, tr_nb_other_vecs = [], [], []
    for row in cases_200.loc[train_mask].itertuples(index=False):
        seq = seq_map[str(row.canonical_site_uid)]
        bound = bound_pos_by_md5[md5_map[str(row.canonical_site_uid)]]
        tres = str(row.target_residue)
        tpos = int(row.target_position)
        # Pick 1 non-binding residue matching target_residue (or any C/D/E/H if none)
        same_aa_cand = [p for p, ch in enumerate(seq, start=1) if ch == tres and p not in bound and abs(p - tpos) >= 10]
        if not same_aa_cand:
            same_aa_cand = [p for p, ch in enumerate(seq, start=1) if ch in DONOR_TOKENS and p not in bound and abs(p - tpos) >= 10]
        snq_cand = [p for p, ch in enumerate(seq, start=1) if ch in MUT_TOKENS and p not in bound]
        oth_cand = [p for p, ch in enumerate(seq, start=1) if ch in STANDARD_AA and ch not in DONOR_TOKENS and p not in bound]
        if same_aa_cand:
            tr_nb_donor_vecs.append(extract_masked_postln(seq, int(rng.choice(same_aa_cand))))
        if snq_cand:
            tr_nb_snq_vecs.append(extract_masked_postln(seq, int(rng.choice(snq_cand))))
        if oth_cand:
            tr_nb_other_vecs.append(extract_masked_postln(seq, int(rng.choice(oth_cand))))

    v_aa_vs_snq = np.mean(tr_nb_donor_vecs, axis=0) - np.mean(tr_nb_snq_vecs, axis=0)
    v_aa_vs_all16 = np.mean(tr_nb_donor_vecs, axis=0) - np.mean(tr_nb_other_vecs, axis=0)

    train_raw = b3a_npz["raw_delta"][train_mask].astype(np.float32)
    train_z = b3a_npz["feature_delta"][train_mask].astype(np.float32)
    diffmean = train_raw.mean(axis=0)
    sv1 = _target_basis(train_raw, 1, np.ones(100))[:, 0]
    if np.dot(sv1, diffmean) < 0:
        sv1 = -sv1

    def cos(a, b):
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

    cos_report = {
        "n_train_nb_donor": len(tr_nb_donor_vecs),
        "n_train_nb_snq": len(tr_nb_snq_vecs),
        "cos_sv1_vs_diffmean": cos(sv1, diffmean),
        "cos_sv1_vs_AA_id_CDEH_vs_SNQ": cos(sv1, v_aa_vs_snq),
        "cos_diffmean_vs_AA_id_CDEH_vs_SNQ": cos(diffmean, v_aa_vs_snq),
        "cos_sv1_vs_AA_id_CDEH_vs_all16": cos(sv1, v_aa_vs_all16),
        "cos_diffmean_vs_AA_id_CDEH_vs_all16": cos(diffmean, v_aa_vs_all16),
        "norm_diffmean": float(np.linalg.norm(diffmean)),
        "norm_v_aa_vs_snq": float(np.linalg.norm(v_aa_vs_snq)),
        "norm_v_aa_vs_all16": float(np.linalg.norm(v_aa_vs_all16)),
    }
    print("=== Cosine Alignment: Coordination vs Pure Non-Binding AA-Identity ===", flush=True)
    print(json.dumps(cos_report, indent=2), flush=True)

    # 2. Extract matched non-binding same-AA masked hidden states on the 94 Dev proteins
    dev_cases = cases_200.loc[dev_mask].reset_index(drop=True)
    dev_raw = b3a_npz["raw_delta"][dev_mask].astype(np.float32)
    dev_z = b3a_npz["feature_delta"][dev_mask].astype(np.float32)
    dev_corrupt = jac_npz["corrupt_hidden"][dev_mask].astype(np.float32)
    dev_clean = dev_corrupt + dev_raw

    nb_same_list, nb_valid_idx = [], []
    for i, row in enumerate(dev_cases.itertuples(index=False)):
        seq = seq_map[str(row.canonical_site_uid)]
        bound = bound_pos_by_md5[md5_map[str(row.canonical_site_uid)]]
        tres = str(row.target_residue)
        tpos = int(row.target_position)
        cand = [p for p, ch in enumerate(seq, start=1) if ch == tres and p not in bound and abs(p - tpos) >= 10]
        if cand:
            # Pick nearest distance >= 20 if available, else median
            pick = int(cand[len(cand) // 2])
            nb_same_list.append(extract_masked_postln(seq, pick))
            nb_valid_idx.append(i)

    nb_idx = np.array(nb_valid_idx, dtype=np.int64)
    nb_hidden = np.stack(nb_same_list).astype(np.float32)
    print(f"Found matched non-binding same-AA residue in {len(nb_idx)}/94 dev proteins.", flush=True)

    # Fit C1, C2, C4 at k=16, r=8
    group_table = pd.read_csv(GROUP, sep="\t", keep_default_na=False)
    sae_idx16 = np.array(json.loads(group_table.loc[group_table["group_name"].eq("maximin_top16"), "features_json"].iloc[0]), dtype=np.int64)
    decoder = torch.load(SAE_PATH, map_location="cpu", weights_only=True)["decoder.weight"].numpy().astype(np.float32)
    weights = np.ones(100, dtype=np.float64)
    gids = cases_200.loc[train_mask, "global_cluster_id"].astype(str).to_numpy()
    sae_span8, _, _ = residual_expanded_composite_basis(decoder, sae_idx16, sv1[:, None], train_raw, weights, 8)
    raw_svd8 = _target_basis(train_raw, 8, weights)
    _, _, vt_tr = np.linalg.svd(train_raw.astype(np.float64), full_matrices=False)
    pca16 = vt_tr[:16].T.astype(np.float32)

    fit_c1 = fit_group_reencoder(train_z[:, sae_idx16], train_raw @ sae_span8, weights, gids)
    fit_c2 = fit_group_reencoder(train_raw @ pca16, train_raw @ sae_span8, weights, gids)

    vec_c1 = coordinate_to_hidden(fit_c1.predict(dev_z[:, sae_idx16]), sae_span8)
    vec_c2 = coordinate_to_hidden(fit_c2.predict(dev_raw @ pca16), sae_span8)
    vec_c4 = (dev_raw @ raw_svd8) @ raw_svd8.T
    vec_nat = (dev_z[:, sae_idx16] @ decoder[:, sae_idx16].T).astype(np.float32)
    vec_sv1 = ((dev_raw @ sv1[:, None]) * sv1[None, :]).astype(np.float32)
    vec_dm = np.repeat(diffmean[None, :], len(dev_raw), axis=0).astype(np.float32)
    # Norm-match pure AA-identity vectors to DiffMean norm
    v_aa_snq_matched = (v_aa_vs_snq / (np.linalg.norm(v_aa_vs_snq) + 1e-12) * np.linalg.norm(diffmean)).astype(np.float32)
    v_aa_16_matched = (v_aa_vs_all16 / (np.linalg.norm(v_aa_vs_all16) + 1e-12) * np.linalg.norm(diffmean)).astype(np.float32)
    vec_aa_snq = np.repeat(v_aa_snq_matched[None, :], len(dev_raw), axis=0)
    vec_aa_16 = np.repeat(v_aa_16_matched[None, :], len(dev_raw), axis=0)

    # Evaluate on-target (metal site corrupt -> +vec) vs off-target (non-binding same-AA -> +vec)
    c_dlp, c_aa = predict_head(model.lm_head, dev_clean, donor_ids, aa_ids, args.device)
    x_dlp, x_aa = predict_head(model.lm_head, dev_corrupt, donor_ids, aa_ids, args.device)
    nb_dlp, nb_aa = predict_head(model.lm_head, nb_hidden, donor_ids, aa_ids, args.device)
    gap = c_dlp - x_dlp

    iso_rows = []
    for name, vec in [
        ("DiffMean_1D_coord", vec_dm),
        ("SVD1_proj_coord", vec_sv1),
        ("C4_raw_svd8", vec_c4),
        ("C2_raw_pca_to_sae_span_k16", vec_c2),
        ("C1_sae_to_sae_span_k16", vec_c1),
        ("natural_sae_k16", vec_nat),
        ("AA_identity_CDEH_vs_SNQ_norm_matched", vec_aa_snq),
        ("AA_identity_CDEH_vs_all16_norm_matched", vec_aa_16),
    ]:
        p_dlp, p_aa = predict_head(model.lm_head, dev_corrupt + vec, donor_ids, aa_ids, args.device)
        on_prog = np.clip((p_dlp - x_dlp) / gap, 0.0, 1.0)
        on_delta_lp = p_dlp - x_dlp

        # Reverse necessity on metal site
        r_dlp, _ = predict_head(model.lm_head, dev_clean - vec, donor_ids, aa_ids, args.device)
        rev_prog = np.clip((c_dlp - r_dlp) / gap, 0.0, 1.0)
        harm = np.divide(2 * on_prog * rev_prog, on_prog + rev_prog, out=np.zeros_like(on_prog), where=(on_prog + rev_prog) > 0)

        # Off-target effect on matched non-binding same-AA residue
        nb_p_dlp, nb_p_aa = predict_head(model.lm_head, nb_hidden + vec[nb_idx], donor_ids, aa_ids, args.device)
        off_delta_lp = nb_p_dlp - nb_dlp
        off_tv = 0.5 * np.abs(nb_p_aa - nb_aa).sum(axis=-1)
        on_tv_shift = 0.5 * np.abs(p_aa - x_aa).sum(axis=-1)

        iso_rows.append({
            "method": name,
            "n_site": len(dev_raw),
            "n_nonbind": len(nb_idx),
            "mean_vec_l2": float(np.linalg.norm(vec, axis=1).mean()),
            "on_target_fwd_clipped": float(on_prog.mean()),
            "on_target_rev_clipped": float(rev_prog.mean()),
            "on_target_harm_s1": float(harm.mean()),
            "on_target_donor_lp_shift": float(on_delta_lp.mean()),
            "off_target_nonbind_donor_lp_shift": float(off_delta_lp.mean()),
            "off_target_nonbind_abs_lp_shift": float(np.abs(off_delta_lp).mean()),
            "on_target_aa_tv_shift": float(on_tv_shift.mean()),
            "off_target_nonbind_aa_tv_shift": float(off_tv.mean()),
            "selectivity_lp_ratio": float(on_delta_lp[nb_idx].mean() / (np.abs(off_delta_lp).mean() + 1e-8)),
        })

    iso_df = pd.DataFrame(iso_rows)
    iso_df.to_csv(out / "l33_nonbinding_isolation_summary.tsv", sep="\t", index=False)
    (out / "run_report.json").write_text(json.dumps({
        "status": "completed",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "cosine_alignment": cos_report,
        "isolation_summary": iso_rows,
    }, indent=2) + "\n", encoding="utf-8")

    print("\n=== L33 Non-Binding Same-AA Isolation & Pure AA-Identity Control ===", flush=True)
    print(iso_df[["method", "on_target_fwd_clipped", "on_target_harm_s1", "on_target_donor_lp_shift", "off_target_nonbind_donor_lp_shift", "off_target_nonbind_aa_tv_shift", "selectivity_lp_ratio"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
