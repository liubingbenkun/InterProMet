# InterProMet

**InterProMet: How Protein Language Models Represent Long-Range Metal Coordination**

Bingkun Liu and Runming Wang\* (Institute of Biopharmaceutical and Health Engineering, Shenzhen International Graduate School, Tsinghua University) · **AAAI 2027 (Main Technical Track)**

[Read the paper (PDF)](paper/InterProMet.pdf) · [Supplementary information (PDF)](paper/Supplementary.pdf) · [Verify Table 2 & Table S6 on CPU](#verify-table-2-and-paired-cis-on-cpu) · [Released data index](data/README.md)

---

Protein language models (PLMs) predict structure and function from sequence alone, yet it remains unclear how they integrate biochemical constraints across distant residues. **InterProMet** combines controlled distal perturbations, within-protein masked probing, bidirectional (denoising and noising) activation patching, cross-model scaling, desaturated sparse autoencoder (SAE) accounting, and calibrated subspace controls across six PLMs (**ESM-2 8M–3B** and **ESM-C 600M**) and two SAE families (**InterPLM ReLU** and **InterProt TopK**).

![InterProMet experimental framework](figures/overview.png)

## Key Findings

1. **Biophysical coordination gradient and chemistry-selective transfer across shared late heads.** Across 932 NR30 MetalPDB clusters in ESM-2-650M, jointly mutating coordinating partners lowers masked native log-probability by `+0.177 nats` over matched non-site controls (`+0.152 nats` when all partners lie `>= 24 aa` away, `n=591`, `89.8%` positive), following a physical gradient from sidechain-dominated shells (Zn, Cu, Fe; Cys, His) to backbone/water-rich shells (Ca, Mg). Comparing metal sites with strictly long-range (`>= 24 aa`) disulfide (`n=220`) and salt-bridge (`n=220`) cohorts shows all three recruit shared late attention heads (`r = 0.76–0.89`, `L33.H13` first in all three), yet Layer-33 transfer depends on chemistry: disulfide SV1 transfers `83%` to metal-binding Cys (vs. `87%` on disulfides) but only `5%` to metal H/D/E, whereas salt-bridge SV1 does not transfer to metal H/D/E (`0%`).
2. **Probing–causality dissociation, an 8-head Value-driven circuit, and 35M → 150M emergence.** On the exact same 128 masked targets, within-protein linear probes saturate at `89–91%` by Layer 28 while desaturated log-odds causal write-in stays `<10%` through Layer 29 before surging symmetrically across Layers 30–33. Ranked on 100 training cases and evaluated on 28 held-out cases, just **8 heads** (`1.2%` of 660) recover `80.7% / 80.4%` log-odds symmetrically, combining pretrained contact heads (`L33.H13`, `L33.H18`) with zero-contact-weight heads (`L33.H8`). Separate Key/Value interventions across Layers 31–33 (`n=128`) identify Values as the dominant transfer channel (`77.4%` mean / `89.9%` median denoising vs. `1.2%` Key-only noising). Late low-rank compression rises sharply between 35M and 150M (`22.5% → 57.0%`, peaking at `83.3%` on `n=125` / `87.7%` on `n=100` at 650M) and recurs in independent **ESM-C 600M** (`96.3%` 1D `log p`, `59.4%` log-odds, `88–98%` unseen-donor transfer).
3. **Desaturated SAE audit (`0.5x` linear-split control) and reference-free Layer-30 steering.** At Layer-30 partners, two identical halves of the raw activation change (`0.5x` Raw) reproduce the apparent OR-like redundancy of ReLU SAEs under saturated `log p` (`73%` denoising vs. `9%` noising). Desaturated log-odds isolates downstream nonlinearity and ReLU `L1` shrinkage inside the 2D partner subspace (`cos = 0.84` vs. `0.10` full space), where discarded residual `epsilon` carries greater causal effect (`53.5% / 34.0%`) than the full 10,240-latent ReLU SAE (`42.9% / 24.6%`). Across **210 family-disjoint BioLiP2 cases** (169 InterPro/Pfam components), **InterProt TopK SAEs** avoid `L1` attenuation and lift dose-swept log-odds coverage to `92.9%` (matching Raw SVD `91.9%`), yet rank-1 fragmentation and fixed unit-dose deficits persist (`0.647` vs. Raw SVD `0.815`, diff `-0.168`, 95% CI `[-0.197, -0.139]`). Exploiting the upstream two-branch geometry instead, **four static Layer-30 donor vectors** (`DonorCond 4D`, zero clean reference activations) achieve `0.70` mean (`0.80` median) bidirectional log-odds harmonic progress—**92%** of full Layer-30 patching (`0.76`)—outperforming paired SVD-8 (`0.65`, `+0.048`, CI `[+0.022, +0.075]`) at `0.0016 nats` collateral KL on untouched background positions.

## Verify Table 2 and Paired CIs on CPU

From the repository root in Python 3.10+:

```bash
python -m pip install -r environments/table2.txt
python -m scripts.reproduce_table2
```

This script verifies all 12 rows of **Table 2** (Dev `n=94` and family-disjoint BioLiP2 Confirmation `n=210` / 169 components, both InterPLM ReLU and InterProt TopK SAEs, in `log p` and desaturated log-odds), all paired 10,000-bootstrap 95% confidence intervals (**Table S6**), and the same-protocol Layer-30 partner steering comparison (**Table S7**), directly on CPU with no GPU or model downloads required.

## Repository Structure

| Component | Path | Purpose |
|---|---|---|
| Paper & SI | `paper/InterProMet.pdf`, `paper/Supplementary.pdf` | Camera-ready AAAI 2027 manuscript (9 pages) and synchronized Supplementary Information (5 pages). |
| Released source data | `data/` ([index](data/README.md)) | Compact TSV/JSON source-data tables backing Figures 2–4, Tables 1–2, and Supplementary Tables S1–S7. |
| CPU verification | `scripts/reproduce_table2.py` | Verifies Table 2, Table S6 paired bootstrap CIs, and Table S7 Layer-30 steering directly on CPU. |
| Experiment & figure scripts | `scripts/experiments/` | End-to-end GPU experiment scripts and publication figure generation. |
| Core library & unit tests | `src/interpromet/`, `models/interplm/`, `tests/` | Core perturbation, patching, SAE-accounting, and controller modules plus unit tests (`python -m unittest discover -s tests`). |

## Citation and License

```bibtex
@inproceedings{liu2027interpromet,
  title     = {InterProMet: How Protein Language Models Represent Long-Range Metal Coordination},
  author    = {Liu, Bingkun and Wang, Runming},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

The [MIT License](LICENSE) covers the original software in this repository. The authors retain copyright in the manuscript and figures; upstream models (ESM-2, ESM-C, ESMFold, InterPLM, InterProt) and databases (MetalPDB, BioLiP2) retain their respective licenses.
