# InterProMet

**Mapping and Auditing Metal-Binding Representations Across Protein Language Model Layers**

Bingkun Liu and Runming Wang (corresponding author) · Preprint, 2026

[Read the paper](paper/InterProMet.pdf) · [Supplementary material](paper/Supplementary.pdf) · [Reproduce Table 2](#reproduce-table-2-on-cpu) · [Methods and data](data/README.md)

When a protein language model fills in a missing metal-coordinating residue, does it use other residues from the same binding site, even when they are far away in sequence? InterProMet tests this by masking one donor residue, perturbing its partners, and restoring parts of the model's internal state to measure which changes recover its prediction.

![Overview of the sequence perturbations, activation patching experiments, and coordinate–controller–span comparison](figures/overview.png)

## What the experiments show

- In ESM-2-650M, the recoverable effect of distant coordinating residues shifts from the partner positions to the masked position in late layers. One shared direction in the hidden state recovers about 80% of the held-out donor effect. A single naturally activated sparse autoencoder (SAE) feature recovers about 3%.
- To test what makes a feature set useful for intervention, we hold the output subspace and its rank fixed and change the coordinates read by a learned controller. At 32 input coordinates, the raw-state controller reaches the bidirectional recovery threshold in 24 of 27 frozen cases, compared with 13 of 27 for the SAE controller. Both can act in the same eight-dimensional SAE decoder subspace.
- The comparison depends on how the controllers are fitted. In a subsequent development-set check at 32 coordinates, raw versus SAE coverage was 90/94 versus 72/94 at a shared ridge penalty of 10, and 26/94 versus 61/94 at a penalty of 100. The paper reports the training-selected penalties.

## Reproduce Table 2 on CPU

From the repository root in a Python 3.11 environment:

```bash
python -m pip install -r environments/table2.txt
python -m scripts.reproduce_table2
```

The example reads the two directional threshold outcomes for every case and recomputes all eight contrasts and their paired 95% cluster-bootstrap intervals. A case counts as covered when both interventions reach 60% recovery. Each direction may reach the threshold at a different dose. The frozen 32-coordinate SAE-minus-raw contrast is **−0.407 [−0.593, −0.222]**. The example runs on the released TSV without downloading models.

## Where to find each experiment

| Paper result | Implementation | Data in this release |
|---|---|---|
| Fig. 2, nonlocal perturbations and layer-wise recovery | [Matched controls](src/interpromet/b0_nonlocal_context.py), [masked prediction](models/interplm/b0_esm_mlm_inference.py), [activation patching](models/interplm/b1_raw_hidden_patching.py) | [Perturbation effects](data/figure2a_same_site_vs_matched_controls_source_data.tsv), [layer and position effects](data/figure2c_layer_position_recovery_source_data.tsv) |
| Fig. 3 and Table 1, low-dimensional recovery and SAE features | [Raw subspaces, both model sizes](models/interplm/b2_raw_subspace.py), [SAE decomposition](models/interplm/b2_sae_accounting.py), [feature sets](models/interplm/b2_sae_feature_complexity.py) | [Raw recovery](data/figure3a_raw_low_rank_recovery_source_data.tsv), [SAE recovery](data/figure3b_single_vs_set_sae_accounting_source_data.tsv), [8M replication](data/a1_esm2_8m_raw_replication_source_data.tsv) |
| Fig. 4 and Table 2, controller and semantic comparisons | [Controller fitting and intervention](models/interplm/b3m_matched_controller_patching.py), [paired analysis](src/interpromet/b3m_matched_controller_analyze.py), [site ranking](src/interpromet/a2_causal_semantic_isolation.py) | [Controller results](data/figure4e_b3m_coordinate_span_audit_source_data.tsv), [semantic ranking](data/a2_causal_semantic_pareto_source_data.tsv), [paired cases](data/table2_cases.tsv) |

## Author contributions

**Bingkun Liu** conceived the study, designed the experiments, implemented the software, ran the experiments, analyzed and visualized the results, and wrote the manuscript. **Runming Wang** supervised the research and serves as the corresponding author.

## Citation and license

Liu, B. and Wang, R. (2026). *InterProMet: Mapping and Auditing Metal-Binding Representations Across Protein Language Model Layers*. Preprint. The [MIT License](LICENSE) covers the original software. The authors retain copyright in the manuscript and figures. Upstream models and resources retain their own licenses.
