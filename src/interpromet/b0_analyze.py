"""Analyze B0 masked-donor completion with cluster-aware uncertainty."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "case_id",
    "canonical_site_uid",
    "global_cluster_id",
    "metal",
    "target_residue",
    "condition",
    "native_log_probability",
    "donor_class_log_probability",
}


def _cluster_inference(
    values: pd.DataFrame,
    value_column: str,
    *,
    bootstrap_iterations: int,
    permutation_iterations: int,
    seed: int,
) -> dict[str, float | int]:
    cluster_values = (
        values.groupby("global_cluster_id", dropna=False)[value_column]
        .mean()
        .to_numpy(dtype=float)
    )
    if len(cluster_values) < 2:
        return {
            "clusters": int(len(cluster_values)),
            "mean": float(np.mean(cluster_values)) if len(cluster_values) else np.nan,
            "median": float(np.median(cluster_values)) if len(cluster_values) else np.nan,
            "standardized_effect": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "sign_flip_p": np.nan,
        }
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0, len(cluster_values), size=(bootstrap_iterations, len(cluster_values))
    )
    bootstrap_means = cluster_values[indices].mean(axis=1)
    signs = rng.choice(
        np.asarray([-1.0, 1.0]),
        size=(permutation_iterations, len(cluster_values)),
    )
    observed = float(cluster_values.mean())
    null_means = (signs * cluster_values[None, :]).mean(axis=1)
    p_value = (1 + np.sum(np.abs(null_means) >= abs(observed))) / (
        permutation_iterations + 1
    )
    standard_deviation = float(cluster_values.std(ddof=1))
    return {
        "clusters": int(len(cluster_values)),
        "mean": observed,
        "median": float(np.median(cluster_values)),
        "positive_fraction": float(np.mean(cluster_values > 0)),
        "standardized_effect": observed / standard_deviation
        if standard_deviation > 0
        else np.nan,
        "ci_low": float(np.quantile(bootstrap_means, 0.025)),
        "ci_high": float(np.quantile(bootstrap_means, 0.975)),
        "sign_flip_p": float(p_value),
    }


def _wide_results(results: pd.DataFrame, metric: str) -> pd.DataFrame:
    metadata = [
        "case_id",
        "canonical_site_uid",
        "global_cluster_id",
        "metal",
        "target_residue",
    ]
    wide = results.pivot(index=metadata, columns="condition", values=metric).reset_index()
    required = {"clean", "site_single", "control_single"}
    missing = sorted(required - set(wide.columns))
    if missing:
        raise ValueError(f"B0 results lack required conditions: {missing}")
    wide["site_single_loss"] = wide["clean"] - wide["site_single"]
    wide["control_single_loss"] = wide["clean"] - wide["control_single"]
    wide["single_specific_effect"] = (
        wide["control_single"] - wide["site_single"]
    )
    if {"site_joint", "control_joint"}.issubset(wide.columns):
        wide["site_joint_loss"] = wide["clean"] - wide["site_joint"]
        wide["control_joint_loss"] = wide["clean"] - wide["control_joint"]
        wide["joint_specific_effect"] = wide["control_joint"] - wide["site_joint"]
    return wide


def analyze(
    results_path: Path,
    output_dir: Path,
    *,
    bootstrap_iterations: int = 10000,
    permutation_iterations: int = 10000,
    seed: int = 20260721,
    gate_min_clusters: int = 30,
    gate_min_effect_nats: float = 0.05,
) -> dict[str, Any]:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    results = pd.read_csv(results_path, sep="\t", low_memory=False)
    missing = sorted(REQUIRED_COLUMNS - set(results.columns))
    if missing:
        raise ValueError(f"B0 inference results are missing columns: {missing}")
    duplicates = results.duplicated(["case_id", "condition"], keep=False)
    if duplicates.any():
        raise ValueError("Each case/condition must occur exactly once")

    contrast_rows: list[dict[str, Any]] = []
    case_outputs: list[pd.DataFrame] = []
    for metric_number, metric in enumerate(
        ["native_log_probability", "donor_class_log_probability"]
    ):
        wide = _wide_results(results, metric)
        wide.insert(0, "metric", metric)
        case_outputs.append(wide)
        contrast_names = [
            "site_single_loss",
            "control_single_loss",
            "single_specific_effect",
        ]
        if "joint_specific_effect" in wide.columns:
            contrast_names.extend(
                ["site_joint_loss", "control_joint_loss", "joint_specific_effect"]
            )
        for contrast_number, contrast in enumerate(contrast_names):
            valid = wide.dropna(subset=[contrast])
            inference = _cluster_inference(
                valid,
                contrast,
                bootstrap_iterations=bootstrap_iterations,
                permutation_iterations=permutation_iterations,
                seed=seed + metric_number * 100 + contrast_number,
            )
            contrast_rows.append(
                {
                    "metric": metric,
                    "stratum": "ALL",
                    "contrast": contrast,
                    "cases": int(len(valid)),
                    **inference,
                }
            )
            for stratum_number, (metal, group) in enumerate(
                valid.groupby("metal", dropna=False), start=1
            ):
                if group["global_cluster_id"].nunique() < 10:
                    continue
                metal_inference = _cluster_inference(
                    group,
                    contrast,
                    bootstrap_iterations=bootstrap_iterations,
                    permutation_iterations=permutation_iterations,
                    seed=seed
                    + metric_number * 10000
                    + contrast_number * 100
                    + stratum_number,
                )
                contrast_rows.append(
                    {
                        "metric": metric,
                        "stratum": f"metal:{metal}",
                        "contrast": contrast,
                        "cases": int(len(group)),
                        **metal_inference,
                    }
                )

    contrasts = pd.DataFrame(contrast_rows)
    cases = pd.concat(case_outputs, ignore_index=True)
    contrasts.to_csv(output_dir / "cluster_contrasts.tsv", sep="\t", index=False)
    cases.to_csv(output_dir / "case_effects.tsv", sep="\t", index=False)

    gate_candidates = contrasts[
        contrasts["metric"].eq("native_log_probability")
        & contrasts["stratum"].eq("ALL")
        & contrasts["contrast"].isin(
            ["single_specific_effect", "joint_specific_effect"]
        )
    ].copy()
    gate_candidates["passes"] = (
        gate_candidates["clusters"].ge(gate_min_clusters)
        & gate_candidates["mean"].ge(gate_min_effect_nats)
        & gate_candidates["ci_low"].gt(0)
        & gate_candidates["sign_flip_p"].lt(0.05)
    )
    passing = gate_candidates.loc[gate_candidates["passes"], "contrast"].tolist()
    report = {
        "status": "completed",
        "scope": "cluster-equal-weight B0 behavior qualification",
        "counts": {
            "cases": int(results["case_id"].nunique()),
            "sites": int(results["canonical_site_uid"].nunique()),
            "clusters": int(results["global_cluster_id"].nunique()),
            "metals": sorted(results["metal"].astype(str).unique().tolist()),
        },
        "inference": {
            "unit": "global NR30 cluster mean",
            "bootstrap_iterations": bootstrap_iterations,
            "permutation_iterations": permutation_iterations,
            "seed": seed,
        },
        "gate": {
            "passed": bool(passing),
            "passing_contrasts": passing,
            "min_clusters": gate_min_clusters,
            "min_specific_effect_nats": gate_min_effect_nats,
            "requires_ci_low_above_zero": True,
            "requires_sign_flip_p_below": 0.05,
            "meaning": "A nonlocal same-site mutation changes masked-donor completion more than an identical same-protein non-site mutation; this licenses model-internal mediation analysis, not a biochemical causal claim.",
        },
        "primary_contrasts": json.loads(
            gate_candidates.to_json(orient="records")
        ),
        "output_files": [
            "analysis_report.json",
            "case_effects.tsv",
            "cluster_contrasts.tsv",
        ],
    }
    (output_dir / "analysis_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-iterations", type=int, default=10000)
    parser.add_argument("--permutation-iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260721)
    parser.add_argument("--gate-min-clusters", type=int, default=30)
    parser.add_argument("--gate-min-effect-nats", type=float, default=0.05)
    args = parser.parse_args()
    report = analyze(
        args.results,
        args.output_dir,
        bootstrap_iterations=args.bootstrap_iterations,
        permutation_iterations=args.permutation_iterations,
        seed=args.seed,
        gate_min_clusters=args.gate_min_clusters,
        gate_min_effect_nats=args.gate_min_effect_nats,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
