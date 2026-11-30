"""Analyze InterPLM SAE reconstruction-residual causal accounting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _bootstrap(
    values: np.ndarray, iterations: int, rng: np.random.Generator
) -> dict[str, float]:
    values = values[np.isfinite(values)]
    if not len(values):
        return {"mean": np.nan, "median": np.nan, "ci_low": np.nan, "ci_high": np.nan}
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
    accounting_path: Path,
    output_dir: Path,
    *,
    split: str = "test",
    bootstrap_iterations: int = 10000,
    seed: int = 20260721,
) -> dict[str, Any]:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    patching = pd.read_csv(patching_path, sep="\t", low_memory=False)
    accounting = pd.read_csv(accounting_path, sep="\t", low_memory=False)
    patching = patching[patching["split"].eq(split)].copy()
    accounting = accounting[accounting["split"].eq(split)].copy()
    if patching.empty or accounting.empty:
        raise ValueError(f"No rows available for split={split}")

    metric_frames: list[pd.DataFrame] = []
    native = patching.copy()
    native["behavior_metric"] = "native_log_probability"
    metric_frames.append(native)
    donor = patching.drop(
        columns=["absolute_recovery", "recovery_fraction"]
    ).rename(
        columns={
            "donor_absolute_recovery": "absolute_recovery",
            "donor_recovery_fraction": "recovery_fraction",
        }
    )
    donor["behavior_metric"] = "donor_class_log_probability"
    metric_frames.append(donor)
    long_frame = pd.concat(metric_frames, ignore_index=True)
    long_frame["clipped_recovery_fraction"] = long_frame[
        "recovery_fraction"
    ].clip(0, 1)

    raw = long_frame[long_frame["method"].eq("raw_clean")][
        [
            "case_id",
            "layer",
            "scope",
            "behavior_metric",
            "absolute_recovery",
        ]
    ].rename(columns={"absolute_recovery": "raw_scope_absolute_recovery"})
    long_frame = long_frame.merge(
        raw,
        on=["case_id", "layer", "scope", "behavior_metric"],
        how="left",
        validate="many_to_one",
    )
    long_frame["scope_completeness"] = np.where(
        long_frame["raw_scope_absolute_recovery"].abs().ge(0.05),
        long_frame["absolute_recovery"]
        / long_frame["raw_scope_absolute_recovery"],
        np.nan,
    )
    long_frame["clipped_scope_completeness"] = long_frame[
        "scope_completeness"
    ].clip(0, 1)

    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    metrics = (
        "absolute_recovery",
        "recovery_fraction",
        "clipped_recovery_fraction",
        "scope_completeness",
        "clipped_scope_completeness",
    )
    for keys, group in long_frame.groupby(
        ["behavior_metric", "layer", "scope", "method"]
    ):
        behavior_metric, layer, scope, method = keys
        for metric in metrics:
            values = group[metric].to_numpy(dtype=float)
            finite = np.isfinite(values)
            rows.append(
                {
                    "behavior_metric": behavior_metric,
                    "layer": int(layer),
                    "scope": scope,
                    "method": method,
                    "metric": metric,
                    "cases": int(group.loc[finite, "case_id"].nunique()),
                    "clusters": int(
                        group.loc[finite, "global_cluster_id"].nunique()
                    ),
                    **_bootstrap(values, bootstrap_iterations, rng),
                }
            )
    curve = pd.DataFrame(rows)
    curve.to_csv(
        output_dir / "sae_channel_recovery.tsv", sep="\t", index=False
    )

    accounting_summary = (
        accounting.groupby(["layer", "state", "scope"], as_index=False)
        .agg(
            cases=("case_id", "nunique"),
            mean_relative_l2_error=("mean_relative_l2_error", "mean"),
            median_relative_l2_error=("mean_relative_l2_error", "median"),
            mean_cosine_similarity=("mean_cosine_similarity", "mean"),
            median_cosine_similarity=("mean_cosine_similarity", "median"),
            mean_active_features=("mean_active_features", "mean"),
            median_active_features=("mean_active_features", "median"),
        )
    )
    accounting_summary.to_csv(
        output_dir / "reconstruction_summary.tsv", sep="\t", index=False
    )

    report = {
        "status": "completed",
        "scope": "held-out InterPLM SAE reconstruction-residual causal accounting",
        "split": split,
        "counts": {
            "cases": int(patching["case_id"].nunique()),
            "clusters": int(patching["global_cluster_id"].nunique()),
            "layers": sorted(patching["layer"].unique().astype(int).tolist()),
            "methods": sorted(patching["method"].unique().tolist()),
            "scopes": sorted(patching["scope"].unique().tolist()),
        },
        "inference": {
            "unit": "held-out global NR30 cluster",
            "bootstrap_iterations": bootstrap_iterations,
            "seed": seed,
        },
        "metric_boundaries": {
            "recovery_fraction": "fraction of the full clean-corrupt behavior gap",
            "scope_completeness": "channel recovery divided by the raw-clean recovery available at the same layer and token scope; only defined when absolute raw recovery is at least 0.05 nats",
        },
        "interpretation_boundary": "SAE reconstruction delta measures behaviorally useful information preserved by the SAE reconstruction channel. Residual delta is not automatically a semantic feature and interactions need not be additive downstream.",
        "output_files": [
            "analysis_report.json",
            "reconstruction_summary.tsv",
            "sae_channel_recovery.tsv",
        ],
    }
    (output_dir / "analysis_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patching", type=Path, required=True)
    parser.add_argument("--accounting", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--bootstrap-iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260721)
    args = parser.parse_args()
    report = analyze(
        args.patching,
        args.accounting,
        args.output_dir,
        split=args.split,
        bootstrap_iterations=args.bootstrap_iterations,
        seed=args.seed,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
