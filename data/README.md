# Released Source Data

This directory contains the compact source-data tables and JSON summaries underlying all main-text figures (Figures 2–4), main-text tables (Tables 1–2), and supplementary tables (Tables S1–S7) in the AAAI 2027 paper **InterProMet: How Protein Language Models Represent Long-Range Metal Coordination**.

> **Note on reading metal-element tables in pandas**: Pass `keep_default_na=False` when loading TSV/CSV files containing metal ion symbols so that sodium (`NA`) is not parsed as a missing value (`NaN`).

## Index of Core Flagship & Reference Data Files

| File | Main Paper | Supplementary | Description |
|---|---|---|---|
| `table2_complete_dev94_conf210.tsv` | Table 2, Fig. 4c, Sec. 5 | Sec. S6 | Unified energy-selected Layer-33 bidirectional control (`r=8, k=32`) for InterPLM ReLU and InterProt TopK SAEs on Dev (`n=94`) and BioLiP2 Confirmation (`n=210` / 169 components) in both `log p` and desaturated log-odds. |
| `table2_paired_bootstrap_cis.tsv` | Sec. 5 | Table S6 | Paired 10,000-bootstrap 95% confidence intervals for key Layer-33 controller contrasts on Dev (`n=94`) and BioLiP2 Confirmation (`n=210`). |
| `biolip2_conf_family_components.json` | Table 1–2, Sec. 2/5 | Sec. S1 | Connected-component InterPro/Pfam metadata for the 210 family-disjoint BioLiP2 cases (`169` components, `268` unique family IDs, `115` strictly `>= 24 aa`). |
| `cumulative_topk_heads_te28_ci.tsv` | Fig. 3b, Sec. 4 | Table S2 | Held-out (`n=28`) cumulative top-`k` head patching curves (`k=1..80`) with 10,000-bootstrap 95% CIs in desaturated log-odds and `log p`. |
| `kv_patching_summary.tsv` | Sec. 4 | Table S3 | Partner `K_only`, `V_only`, and `K+V` patching across Layers 30–33 (`n=128`) in both denoising and noising. |
| `l30_sae_same_protocol_summary.tsv` | Fig. 4d, Sec. 5 | Table S7 | Same-protocol Layer-30 partner patching for Full Raw, Full ReLU SAE, Residual `epsilon`, and Natural SAE (`k=32`) (`n=100`). |
| `single_seq_steering_summary.tsv` | Fig. 4d, Sec. 5 | Table S7 | Same-protocol Layer-30 zero-reference (`DonorCond 4D`, `Ridge-8`, `DiffMean 1D`) and paired (`SVD-8`) steering metrics and collateral background KL (`n=100`). |
| `cross_task_l33_causal_transfer.tsv` | Fig. 2c, Sec. 3 | Sec. S2 | Cross-task 1D Layer-33 log-odds transfer matrix across Metal (All/Cys/HDE), strictly long-range Disulfide, and Salt-Bridge cohorts. |
| `esmfold_3d_behavior_cases.tsv` | Sec. 3 | Table S1 | ESMFold v1 3D pocket C-alpha RMSD and distance errors under clean, joint partner-mutated, and matched-control sequences (`n=20`). |
| `esmfold_3d_causal_patching_summary.tsv` | Sec. 3 | Table S1 | ESMFold `esm_s` causal patching summary across the 10 most structurally responsive cases. |
| `probing_masked_vs_unmasked_l0_l33.tsv` | Fig. 3a, Sec. 4 | Sec. S1 | Layer-by-layer within-protein matched linear probe accuracy on masked vs. unmasked target tokens (`L0–L33`, `n=128`). |
| `sae_desaturated_summary.tsv` | Fig. 4a, Sec. 5 | Sec. S5 | Desaturated log-odds vs. `log p` SAE accounting including the `0.5x` linear-split control at Layer 30 and Layer 33. |
| `topk_sae_accounting_summary.tsv` | Fig. 4a, Sec. 5 | Sec. S5 | InterProt TopK SAE desaturated bidirectional accounting across Layers 28, 32, and 33. |
| `topk_sae_l33_budget_curve.tsv` | Fig. 4b, Sec. 5 | Sec. S5 | Layer-33 budget curves (`k=1..64`) comparing InterProt TopK natural/span, InterPLM ReLU, Raw SVD, and Unsupervised PCA. |
| `distance_stratification_650m.tsv`, `synergy_summary_650m.tsv`, `synergy_case_effects_650m.tsv`, `additive_logits_null_summary.json` | Fig. 2a–b, Sec. 3 | Sec. S1 | NR30 behavioral distance stratification (`n=1,876 / 932 / 591`), super-additivity (`2.03x` `log p`, `1.18x` log-odds), and additive-logits null calibration. |
| `layer_localization_650m.tsv`, `attn_mlp_writein_l28_l33.tsv`, `layer_localization_8m.tsv` | Fig. 3a, Sec. 4 | Sec. S3 | All-layer bidirectional patching and Layers 28–33 Attention vs. MLP write-in decomposition. |
| `l33_postln_probing_stable.tsv`, `l33_postln_probing_loro.tsv`, `l33_lm_head_readout_geometry.tsv`, `l33_nonbinding_isolation.tsv` | Sec. 4 | Table S5 | Post-LN Layer-33 1D/8D recovery (`n=100`), 4-fold LORO (`n=225`), LM-head readout-subspace ablation, and norm-matched `DiffMean` vs. AA-identity isolation. |
