"""Analyze held-out raw-subspace causal recovery curves."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _bootstrap(values: np.ndarray, iterations: int, rng: np.random.Generator) -> dict[str, float]:
    values = values[np.isfinite(values)]
    indices = rng.integers(0, len(values), size=(iterations, len(values)))
    means = values[indices].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "ci_low": float(np.quantile(means, 0.025)),
        "ci_high": float(np.quantile(means, 0.975)),
    }


def analyze(
    patching_path: Path,
    output_dir: Path,
    *,
    bootstrap_iterations: int = 10000,
    seed: int = 20260721,
) -> dict[str, Any]:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(patching_path, sep="\t", low_memory=False)
    metric_frames: list[pd.DataFrame] = []
    native = frame.copy()
    native["behavior_metric"] = "native_log_probability"
    metric_frames.append(native)
    donor_columns = {
        "donor_absolute_recovery": "absolute_recovery",
        "donor_recovery_fraction": "recovery_fraction",
    }
    if set(donor_columns).issubset(frame.columns):
        donor = frame.drop(
            columns=["absolute_recovery", "recovery_fraction"]
        ).rename(columns=donor_columns)
        donor["behavior_metric"] = "donor_class_log_probability"
        metric_frames.append(donor)
    long_frame = pd.concat(metric_frames, ignore_index=True)
    long_frame["clipped_recovery_fraction"] = long_frame[
        "recovery_fraction"
    ].clip(0, 1)
    collapsed = (
        long_frame.groupby(
            [
                "case_id",
                "global_cluster_id",
                "metal",
                "target_residue",
                "behavior_metric",
                "method",
                "dimension",
            ],
            as_index=False,
        )
        .agg(
            recovery_fraction=("recovery_fraction", "mean"),
            clipped_recovery_fraction=("clipped_recovery_fraction", "mean"),
            absolute_recovery=("absolute_recovery", "mean"),
        )
    )
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for (behavior_metric, method, dimension), group in collapsed.groupby(
        ["behavior_metric", "method", "dimension"]
    ):
        strata: list[tuple[str, str, pd.DataFrame]] = [("ALL", "ALL", group)]
        for stratifier in ("target_residue", "metal"):
            for stratum, subgroup in group.groupby(stratifier, dropna=False):
                if subgroup["global_cluster_id"].nunique() >= 10:
                    strata.append((stratifier, str(stratum), subgroup))
        for stratifier, stratum, subgroup in strata:
            for metric in (
                "absolute_recovery",
                "recovery_fraction",
                "clipped_recovery_fraction",
            ):
                rows.append(
                    {
                        "method": method,
                        "dimension": int(dimension),
                        "behavior_metric": behavior_metric,
                        "stratifier": stratifier,
                        "stratum": stratum,
                        "metric": metric,
                        "cases": int(subgroup["case_id"].nunique()),
                        "clusters": int(subgroup["global_cluster_id"].nunique()),
                        **_bootstrap(
                            subgroup[metric].to_numpy(dtype=float),
                            bootstrap_iterations,
                            rng,
                        ),
                    }
                )
    curve = pd.DataFrame(rows)
    curve.to_csv(output_dir / "subspace_recovery_curve.tsv", sep="\t", index=False)

    clipped_medians = curve[
        curve["metric"].eq("clipped_recovery_fraction")
        & curve["stratifier"].eq("ALL")
        & curve["behavior_metric"].eq("native_log_probability")
    ].pivot(index="dimension", columns="method", values="median")
    shared_thresholds: dict[str, int | None] = {}
    if "shared_svd" in clipped_medians.columns:
        for threshold in (0.25, 0.50, 0.75):
            candidates = clipped_medians.index[
                clipped_medians["shared_svd"] >= threshold
            ].tolist()
            shared_thresholds[f"shared_svd_median_ge_{threshold:.2f}"] = (
                int(min(candidates)) if candidates else None
            )
    report = {
        "status": "completed",
        "scope": "held-out explanation-complexity curve for raw hidden subspaces",
        "counts": {
            "test_cases": int(frame["case_id"].nunique()),
            "clusters": int(frame["global_cluster_id"].nunique()),
            "methods": sorted(frame["method"].unique().tolist()),
            "behavior_metrics": sorted(long_frame["behavior_metric"].unique().tolist()),
        },
        "inference": {
            "unit": "held-out global NR30 cluster",
            "random_subspace_seeds_collapsed_within_case": True,
            "bootstrap_iterations": bootstrap_iterations,
            "seed": seed,
        },
        "complexity": shared_thresholds,
        "interpretation_boundary": "Case-oracle direction is an upper bound, not a shared explanation. Shared-SVD performance is evaluated only on disjoint held-out clusters.",
        "output_files": ["analysis_report.json", "subspace_recovery_curve.tsv"],
    }
    (output_dir / "analysis_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patching", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260721)
    args = parser.parse_args()
    report = analyze(
        args.patching,
        args.output_dir,
        bootstrap_iterations=args.bootstrap_iterations,
        seed=args.seed,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
