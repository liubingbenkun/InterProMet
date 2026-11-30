"""Reproduce Table 2 from paired directional threshold outcomes."""

from pathlib import Path

import pandas as pd

from src.interpromet.b3m_matched_controller_analyze import _bootstrap_paired


def main() -> None:
    source = Path(__file__).resolve().parents[1] / "data" / "table2_cases.tsv"
    cases = pd.read_csv(source, sep="\t")
    directions = cases[["reached_sufficiency", "reached_reverse_necessity"]]
    if not directions.isin([0, 1]).all().all():
        raise ValueError("Both directional outcomes must be binary and present")
    cases["covered"] = directions.min(axis=1)
    sae = "selected_sae_to_sae_decoder_span"
    # Seed offsets match the coverage row for each contrast in the paper analysis.
    comparisons = [
        ("raw", "raw_pca_to_sae_decoder_span", 0),
        ("shuffle", sae + "_shuffled_target", 5),
    ]
    print("Cohort       k  SAE   Comparator  Hits   SAE minus comparator [95% CI]")
    for (cohort, budget), frame in cases.groupby(["cohort", "feature_budget"], sort=False):
        keys = ["case_id", "bootstrap_cluster_id"]
        left = frame.loc[frame.controller.eq(sae), keys + ["covered"]]
        for label, method, index in comparisons:
            right = frame.loc[frame.controller.eq(method), keys + ["covered"]]
            pair = left.merge(right, on=keys, how="inner", validate="one_to_one",
                              suffixes=("_sae", "_other"), sort=False)
            if len(pair) != len(left) or len(pair) != len(right) or pair.empty:
                raise ValueError(f"Incomplete pairing for {cohort}, k={budget}, {label}")
            stats = _bootstrap_paired(pair, "covered_sae", "covered_other",
                                      iterations=10000, seed=20260729 + 100000 + 1000 * index + 2)
            n = len(pair)
            hits = f"{int(pair.covered_sae.sum())}/{n}"
            other = f"{int(pair.covered_other.sum())}/{n}"
            print(f"{cohort:12} {budget:2}  {hits:5} {label:10}  {other:5}  "
                  f"{stats['mean']:+.3f} [{stats['ci_low']:+.3f}, {stats['ci_high']:+.3f}]")


if __name__ == "__main__":
    main()
