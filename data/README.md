# Running the analyses

## Released inputs

The Table 2 example starts from the recorded forward and reverse threshold outcomes for 94 development cases and 27 frozen confirmation cases. Each case belongs to a distinct NR30 cluster within its cohort. The TSV contains three fitted controllers at two feature budgets. The example pairs cases, counts joint success, and resamples NR30 clusters 10,000 times. The comparator named `raw_pca` uses singular vectors of the uncentered training clean–corrupt differences.

The remaining figure TSVs report the estimates plotted in the manuscript. The [shared-penalty results](ridge_sensitivity.tsv) come from a subsequent development-set sensitivity analysis. C1 uses SAE coordinates and C2 uses raw coordinates within the same output span. The [feature groups](feature_groups.tsv) record the selected SAE feature indices. The [split manifest](splits.tsv) identifies training, development and primary confirmation cases before the bidirectional donor-gap filter.

Two details matter when interpreting the preprint. Supplementary Figure S3 reports forward-only coverage on the original cohort. Main Figure 4 requires success in both directions and a donor log-probability gap of at least 0.05. The fixed-dose harmonic progress metric sets negative progress to zero and retains values above one. The development-set 32-feature fits used different training folds for S3 and Figure 4.

## Model inference

Run the modules with `python -m` from the repository root. The model experiments used Python 3.11, PyTorch 2.8.0 with CUDA 12.9, and the packages listed in [the inference environment](../environments/inference.txt). Install PyTorch for your hardware, then the inference requirements. Install the upstream InterPLM library at commit `5f4cbf90a0b3c1c031951ffd0b3b8e11b6f2ed61` with `pip install --no-deps` from its checkout. The statistical environment is specified in [analysis.yml](../environments/analysis.yml).

| Resource | Frozen revision |
|---|---|
| [ESM-2-650M](https://huggingface.co/facebook/esm2_t33_650M_UR50D) | `08e4846e537177426273712802403f7ba8261b6c` |
| [InterPLM 650M SAEs](https://huggingface.co/Elana/InterPLM-esm2-650m) | `5121c4c7f3ad0b5fbe0f3b9a457969192bb9912f`, normalized weights at layers 30 and 33 |
| [ESM-2-8M](https://huggingface.co/facebook/esm2_t6_8M_UR50D) | `c731040fcd8d73dceaa04b0a8e6329b345b0f5df`, layer 6 for Table 1 |
| [InterPLM software](https://github.com/ElanaPearl/InterPLM) | `5f4cbf90a0b3c1c031951ffd0b3b8e11b6f2ed61` |

The full inference pipeline uses the July 13, 2026 MetalSiteBench canonical MetalPDB manifest (`metalpdb_sites_qc_full.tsv`, SHA-256 prefix `e57a2d13`) with global NR30 cluster assignments and protein sequences. This project-specific snapshot and the large activation caches are external inputs. To inquire about access to the exact manifest, contact the authors through a repository issue. The paper's site-ranking analysis also requires the cached site and non-site candidate activations. The CPU example and the released figure estimates are self-contained.

With the canonical manifest and weights available locally, the following sequence constructs the matched controls, computes masked donor predictions and traces their recovery. Set `METALPDB` to the manifest path and `ESM650M` to the directory of the pinned Hugging Face snapshot. Output directories should be new.

```bash
python -m src.interpromet.b0_nonlocal_context \
  --metalpdb "$METALPDB" --output-dir output/cohort
python -m models.interplm.b0_esm_mlm_inference \
  --cases output/cohort/b0_cases.tsv --metalpdb "$METALPDB" \
  --model-name "$ESM650M" --device cuda:0 --max-cases-per-cluster 1 \
  --max-batch-size 8 --token-budget 3000 --seed 20260721 --output-dir output/mlm
python -m models.interplm.b1_raw_hidden_patching \
  --b0-results output/mlm/mlm_variant_results.tsv --variant-manifest output/mlm/variant_manifest.tsv \
  --metalpdb "$METALPDB" --model-name "$ESM650M" --corruption-condition site_joint \
  --max-cases 128 --seed 20260721 --output-dir output/layer_patching
```

For the layer-33 controller comparison, generate the training checkpoint with `models.interplm.b2_sae_feature_complexity` using the same MLM inputs, `--layer 33 --pursuit-rank 1 --corruption-condition site_joint --max-cases 200 --train-cases 100 --seed 20260721`. Pass that output directory as `--b3a-run` to `models.interplm.b3m_matched_controller_patching`, together with `--group-file data/feature_groups.tsv`, the canonical manifest, and either the development variant manifest or `--cohort confirmation --confirmation-cases data/frozen_cases.tsv`. Use `--help` on each module for the full argument list. The 8M raw-space experiment uses `models.interplm.b2_raw_subspace` on its own model-specific MLM results with layer 6 and seed 20260729.
