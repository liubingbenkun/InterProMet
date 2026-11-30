"""Summarize B1 causal transfer trajectories with cluster bootstrap intervals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "case_id",
    "global_cluster_id",
    "layer",
    "scope",
    "absolute_recovery",
    "recovery_fraction",
}


def _bootstrap_summary(
    values: np.ndarray, iterations: int, rng: np.random.Generator
) -> dict[str, float]:
    values = values[np.isfinite(values)]
    if not len(values):
        return {
            "mean": np.nan,
            "median": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
        }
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
    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"B1 patching table is missing columns: {missing}")
    if frame.duplicated(["case_id", "layer", "scope"]).any():
        raise ValueError("B1 case/layer/scope rows must be unique")

    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed)
    for (layer, scope), group in frame.groupby(["layer", "scope"]):
        cluster = group.groupby("global_cluster_id", as_index=False).agg(
            absolute_recovery=("absolute_recovery", "mean"),
            recovery_fraction=("recovery_fraction", "mean"),
        )
        for metric in ("absolute_recovery", "recovery_fraction"):
            summary = _bootstrap_summary(
                cluster[metric].to_numpy(dtype=float), bootstrap_iterations, rng
            )
            rows.append(
                {
                    "layer": int(layer),
                    "scope": scope,
                    "metric": metric,
                    "cases": int(group["case_id"].nunique()),
                    "clusters": int(len(cluster)),
                    **summary,
                }
            )
    curve = pd.DataFrame(rows)
    curve.to_csv(output_dir / "layer_scope_curve.tsv", sep="\t", index=False)

    fraction = curve[curve["metric"].eq("recovery_fraction")].pivot(
        index="layer", columns="scope", values="median"
    )
    required_scopes = {"target", "partners", "target_partners", "all_tokens"}
    missing_scopes = sorted(required_scopes - set(fraction.columns))
    if missing_scopes:
        raise ValueError(f"B1 curve lacks scopes: {missing_scopes}")
    difference = fraction["target"] - fraction["partners"]
    crossover_candidates = difference[difference >= 0]
    crossover_layer = (
        int(crossover_candidates.index.min()) if len(crossover_candidates) else None
    )
    target_threshold_layers: dict[str, int | None] = {}
    for threshold in (0.25, 0.50, 0.75):
        candidates = fraction.index[fraction["target"] >= threshold].tolist()
        target_threshold_layers[f"target_median_ge_{threshold:.2f}"] = (
            int(min(candidates)) if candidates else None
        )
    all_token_deviation = float(np.max(np.abs(fraction["all_tokens"] - 1.0)))
    report = {
        "status": "completed",
        "scope": "cluster-aware layer-by-scope causal transfer trajectory",
        "counts": {
            "cases": int(frame["case_id"].nunique()),
            "clusters": int(frame["global_cluster_id"].nunique()),
            "layers": int(frame["layer"].nunique()),
        },
        "inference": {
            "unit": "global NR30 cluster mean",
            "bootstrap_iterations": bootstrap_iterations,
            "seed": seed,
        },
        "trajectory": {
            "target_partner_median_crossover_layer": crossover_layer,
            **target_threshold_layers,
            "max_all_token_median_recovery_deviation_from_one": all_token_deviation,
            "final_layer_target_median_recovery": float(
                fraction.loc[fraction.index.max(), "target"]
            ),
            "final_layer_partner_median_recovery": float(
                fraction.loc[fraction.index.max(), "partners"]
            ),
        },
        "interpretation_boundary": "Patching localizes model-internal mediation of the B0 MLM effect; it does not establish biochemical metal-binding causality.",
        "output_files": ["analysis_report.json", "layer_scope_curve.tsv"],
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
