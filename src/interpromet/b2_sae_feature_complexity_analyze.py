"""Analyze held-out SAE feature-count causal completeness against raw baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


RANDOM_METHODS = {
    "sae_random_delta",
    "sae_random_decoder_span",
    "random_subspace",
}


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


def _metric_long(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    native = frame.copy()
    native["behavior_metric"] = "native_log_probability"
    native["metric_value"] = native["recovery_fraction"]
    donor = frame.copy()
    donor["behavior_metric"] = "donor_class_log_probability"
    donor["metric_value"] = donor["donor_recovery_fraction"]
    result = pd.concat([native, donor], ignore_index=True)
    result["source"] = source
    result["clipped_recovery"] = result["metric_value"].clip(0, 1)
    return result


def _collapse_random_replicates(frame: pd.DataFrame) -> pd.DataFrame:
    deterministic = frame[~frame["method"].isin(RANDOM_METHODS)].copy()
    random = frame[frame["method"].isin(RANDOM_METHODS)].copy()
    if random.empty:
        return deterministic
    identifiers = [
        "case_id",
        "global_cluster_id",
        "metal",
        "target_residue",
        "layer",
        "method",
        "dimension",
        "behavior_metric",
        "source",
    ]
    random = (
        random.groupby(identifiers, as_index=False)
        .agg(metric_value=("metric_value", "mean"), clipped_recovery=("clipped_recovery", "mean"))
    )
    random["random_index"] = -2
    return pd.concat([deterministic, random], ignore_index=True, sort=False)


def _curve_auc(group: pd.DataFrame) -> float:
    group = group.sort_values("dimension")
    x = np.log2(group["dimension"].to_numpy(dtype=float))
    y = group["clipped_recovery"].to_numpy(dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    if finite.sum() < 2:
        return np.nan
    x = x[finite]
    y = y[finite]
    span = x[-1] - x[0]
    return float(np.trapezoid(y, x) / span) if span > 0 else float(y[0])


def analyze(
    feature_patching: Path,
    raw_patching: Path,
    output_dir: Path,
    *,
    bootstrap_iterations: int = 10000,
    seed: int = 20260721,
) -> dict[str, Any]:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    feature = pd.read_csv(feature_patching, sep="\t", low_memory=False)
    raw_methods = ["shared_svd", "raw_neuron_axes", "random_subspace"]
    raw = pd.read_csv(raw_patching, sep="\t", low_memory=False)
    raw = raw[raw["method"].isin(raw_methods)].copy()
    feature = feature[~feature["method"].isin(raw_methods)].copy()
    common_cases = sorted(set(feature["case_id"]) & set(raw["case_id"]))
    if len(common_cases) != feature["case_id"].nunique() or len(common_cases) != raw["case_id"].nunique():
        raise ValueError("Feature and raw-space evaluations do not use identical held-out cases")
    feature = feature[feature["case_id"].isin(common_cases)].copy()
    raw = raw[raw["case_id"].isin(common_cases)].copy()
    long_frame = pd.concat(
        [_metric_long(feature, "sae"), _metric_long(raw, "raw")],
        ignore_index=True,
        sort=False,
    )
    long_frame = _collapse_random_replicates(long_frame)
    finite_curve = long_frame[
        long_frame["dimension"].isin([1, 2, 4, 8, 16, 32, 64])
    ].copy()

    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for keys, group in finite_curve.groupby(
        ["behavior_metric", "source", "method", "dimension"], dropna=False
    ):
        behavior_metric, source, method, dimension = keys
        values = group["clipped_recovery"].to_numpy(dtype=float)
        rows.append(
            {
                "behavior_metric": behavior_metric,
                "source": source,
                "method": method,
                "dimension": int(dimension),
                "cases": int(group.loc[np.isfinite(values), "case_id"].nunique()),
                "clusters": int(
                    group.loc[np.isfinite(values), "global_cluster_id"].nunique()
                ),
                **_bootstrap(values, bootstrap_iterations, rng),
            }
        )
    curve = pd.DataFrame(rows)
    curve.to_csv(output_dir / "feature_complexity_curve.tsv", sep="\t", index=False)

    auc_rows: list[dict[str, Any]] = []
    for keys, group in finite_curve.groupby(
        ["case_id", "global_cluster_id", "behavior_metric", "source", "method"]
    ):
        case_id, cluster_id, behavior_metric, source, method = keys
        auc_rows.append(
            {
                "case_id": case_id,
                "global_cluster_id": cluster_id,
                "behavior_metric": behavior_metric,
                "source": source,
                "method": method,
                "log2_budget_auc": _curve_auc(group),
            }
        )
    auc = pd.DataFrame(auc_rows)
    auc.to_csv(output_dir / "case_level_curve_auc.tsv", sep="\t", index=False)

    contrasts = [
        ("contrastive_pursuit_composite", "shared_svd"),
        ("contrastive_pursuit_decoder_span", "shared_svd"),
        ("contrastive_pursuit_composite", "sae_energy_decoder_span"),
        ("contrastive_pursuit_natural_delta", "sae_energy_delta"),
        ("sae_energy_delta", "shared_svd"),
        ("sae_behavior_corr_delta", "shared_svd"),
        ("sae_case_oracle_delta", "shared_svd"),
        ("sae_energy_decoder_span", "sae_energy_delta"),
        ("sae_behavior_corr_decoder_span", "sae_behavior_corr_delta"),
        ("sae_energy_delta", "sae_random_delta"),
    ]
    contrast_rows: list[dict[str, Any]] = []
    for behavior_metric in sorted(auc["behavior_metric"].unique()):
        metric_auc = auc[auc["behavior_metric"].eq(behavior_metric)]
        for method_a, method_b in contrasts:
            left = metric_auc[metric_auc["method"].eq(method_a)][
                ["case_id", "global_cluster_id", "log2_budget_auc"]
            ].rename(columns={"log2_budget_auc": "auc_a"})
            right = metric_auc[metric_auc["method"].eq(method_b)][
                ["case_id", "log2_budget_auc"]
            ].rename(columns={"log2_budget_auc": "auc_b"})
            paired = left.merge(right, on="case_id", validate="one_to_one")
            paired["difference"] = paired["auc_a"] - paired["auc_b"]
            stats = _bootstrap(
                paired["difference"].to_numpy(dtype=float), bootstrap_iterations, rng
            )
            contrast_rows.append(
                {
                    "behavior_metric": behavior_metric,
                    "method_a": method_a,
                    "method_b": method_b,
                    "cases": int(len(paired)),
                    **stats,
                }
            )
    paired_contrasts = pd.DataFrame(contrast_rows)
    paired_contrasts.to_csv(
        output_dir / "curve_auc_contrasts.tsv", sep="\t", index=False
    )

    thresholds = [0.5, 0.8, 0.9]
    threshold_rows: list[dict[str, Any]] = []
    for keys, group in finite_curve.groupby(["behavior_metric", "source", "method"]):
        behavior_metric, source, method = keys
        for threshold in thresholds:
            reached: list[float] = []
            for _, case_group in group.groupby("case_id"):
                passing = case_group.loc[
                    case_group["clipped_recovery"].ge(threshold), "dimension"
                ]
                reached.append(float(passing.min()) if len(passing) else np.nan)
            reached_array = np.asarray(reached, dtype=float)
            threshold_rows.append(
                {
                    "behavior_metric": behavior_metric,
                    "source": source,
                    "method": method,
                    "threshold": threshold,
                    "cases": int(len(reached_array)),
                    "fraction_reaching": float(np.isfinite(reached_array).mean()),
                    "median_budget_among_reached": float(
                        np.nanmedian(reached_array)
                    )
                    if np.isfinite(reached_array).any()
                    else np.nan,
                }
            )
    pd.DataFrame(threshold_rows).to_csv(
        output_dir / "threshold_budget_summary.tsv", sep="\t", index=False
    )

    report = {
        "status": "completed",
        "scope": "held-out SAE feature-count complexity versus raw-space baselines",
        "counts": {
            "cases": int(len(common_cases)),
            "clusters": int(long_frame["global_cluster_id"].nunique()),
            "methods": sorted(long_frame["method"].unique().tolist()),
        },
        "inference": {
            "unit": "held-out global NR30 cluster",
            "bootstrap_iterations": bootstrap_iterations,
            "seed": seed,
            "random_replicates": "averaged within case before cluster bootstrap",
        },
        "metric_boundaries": {
            "curve": "mean clipped recovery at fixed feature/direction budget",
            "log2_budget_auc": "case-level trapezoidal AUC over log2 budgets 1..64, normalized to [0,1] x-axis span",
            "oracle": "test-case-adaptive feature ranking; an upper bound, not a shared explanation",
            "decoder_span": "projection of raw clean-corrupt delta into the selected decoder span; tests geometric capacity rather than natural SAE activation coding",
        },
        "checks": {
            "identical_held_out_cases": True,
            "finite_curve_means": bool(np.isfinite(curve["mean"]).all()),
        },
        "output_files": [
            "analysis_report.json",
            "case_level_curve_auc.tsv",
            "curve_auc_contrasts.tsv",
            "feature_complexity_curve.tsv",
            "threshold_budget_summary.tsv",
        ],
    }
    (output_dir / "analysis_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-patching", type=Path, required=True)
    parser.add_argument("--raw-patching", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260721)
    args = parser.parse_args()
    report = analyze(
        args.feature_patching,
        args.raw_patching,
        args.output_dir,
        bootstrap_iterations=args.bootstrap_iterations,
        seed=args.seed,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
