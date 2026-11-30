"""Analyze matched-capacity controllers with bidirectional interventions."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_new_output_dir(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {path}")
    path.mkdir(parents=True, exist_ok=True)


def _bootstrap_mean(
    frame: pd.DataFrame,
    value: str,
    *,
    iterations: int,
    seed: int,
) -> dict[str, float | int]:
    finite = frame[np.isfinite(frame[value])].copy()
    if not len(finite):
        return {
            "mean": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "cases": 0,
            "clusters": 0,
        }
    cluster_values = (
        finite.groupby("bootstrap_cluster_id", sort=False)[value]
        .mean()
        .to_numpy(float)
    )
    rng = np.random.default_rng(seed)
    draws = rng.integers(
        0, len(cluster_values), size=(iterations, len(cluster_values))
    )
    bootstrap = cluster_values[draws].mean(axis=1)
    return {
        "mean": float(cluster_values.mean()),
        "ci_low": float(np.quantile(bootstrap, 0.025)),
        "ci_high": float(np.quantile(bootstrap, 0.975)),
        "cases": int(len(finite)),
        "clusters": int(len(cluster_values)),
    }


def _bootstrap_paired(
    frame: pd.DataFrame,
    left: str,
    right: str,
    *,
    iterations: int,
    seed: int,
) -> dict[str, float | int]:
    paired = frame[np.isfinite(frame[left]) & np.isfinite(frame[right])].copy()
    paired["difference"] = paired[left] - paired[right]
    return _bootstrap_mean(
        paired, "difference", iterations=iterations, seed=seed
    )


def _interpolate(
    curve: pd.DataFrame,
    scale: float,
) -> dict[str, float] | None:
    x = curve["scale"].to_numpy(float)
    if not len(x) or scale < x.min() or scale > x.max():
        return None
    return {
        "scale": float(scale),
        "progress": float(
            np.interp(
                scale,
                x,
                curve["donor_progress_fraction"].to_numpy(float),
            )
        ),
        "endpoint_tv": float(
            np.interp(
                scale,
                x,
                curve["all_aa_conditional_tv_to_endpoint"].to_numpy(float),
            )
        ),
        "endpoint_cosine": float(
            np.interp(
                scale,
                x,
                curve[
                    "aa_probability_delta_cosine_to_endpoint"
                ].to_numpy(float),
            )
        ),
    }


def _first_crossing(
    curve: pd.DataFrame,
    threshold: float,
) -> dict[str, float] | None:
    x = curve["scale"].to_numpy(float)
    y = curve["donor_progress_fraction"].to_numpy(float)
    for index in range(len(curve) - 1):
        if not np.isfinite(y[index]) or not np.isfinite(y[index + 1]):
            continue
        if y[index] >= threshold:
            return _interpolate(curve, float(x[index]))
        if y[index] < threshold <= y[index + 1]:
            weight = (
                0.0
                if y[index + 1] == y[index]
                else (threshold - y[index]) / (y[index + 1] - y[index])
            )
            scale = float(
                (1.0 - weight) * x[index] + weight * x[index + 1]
            )
            return _interpolate(curve, scale)
    if len(curve) and np.isfinite(y[-1]) and y[-1] >= threshold:
        return _interpolate(curve, float(x[-1]))
    return None


def _case_metrics(
    data: pd.DataFrame,
    threshold: float,
    fixed_scale: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = [
        "cohort",
        "case_id",
        "bootstrap_cluster_id",
        "controller",
        "feature_budget",
        "execution_rank",
        "input_family",
        "output_family",
        "negative_control",
        "intervention_direction",
    ]
    directional_rows: list[dict[str, object]] = []
    for key, frame in data.groupby(keys, dropna=False, sort=False):
        dimensions = dict(zip(keys, key, strict=True))
        curve = (
            frame.groupby(
                "scale", as_index=False
            )[
                [
                    "donor_progress_fraction",
                    "all_aa_conditional_tv_to_endpoint",
                    "aa_probability_delta_cosine_to_endpoint",
                ]
            ]
            .mean(numeric_only=True)
            .sort_values("scale")
        )
        crossing = _first_crossing(curve, threshold)
        fixed = _interpolate(curve, fixed_scale)
        directional_rows.append(
            {
                **dimensions,
                "reached": float(crossing is not None),
                "matched_scale": (
                    crossing["scale"] if crossing is not None else np.nan
                ),
                "matched_endpoint_tv": (
                    crossing["endpoint_tv"] if crossing is not None else np.nan
                ),
                "matched_endpoint_cosine": (
                    crossing["endpoint_cosine"]
                    if crossing is not None
                    else np.nan
                ),
                "fixed_scale": fixed_scale,
                "fixed_progress": (
                    fixed["progress"] if fixed is not None else np.nan
                ),
                "fixed_endpoint_tv": (
                    fixed["endpoint_tv"] if fixed is not None else np.nan
                ),
                "fixed_endpoint_cosine": (
                    fixed["endpoint_cosine"] if fixed is not None else np.nan
                ),
            }
        )
    directional = pd.DataFrame(directional_rows)

    id_columns = [
        "cohort",
        "case_id",
        "bootstrap_cluster_id",
        "controller",
        "feature_budget",
        "execution_rank",
        "input_family",
        "output_family",
        "negative_control",
    ]
    metric_columns = [
        "reached",
        "matched_scale",
        "matched_endpoint_tv",
        "matched_endpoint_cosine",
        "fixed_progress",
        "fixed_endpoint_tv",
        "fixed_endpoint_cosine",
    ]
    wide = directional.pivot(
        index=id_columns,
        columns="intervention_direction",
        values=metric_columns,
    )
    wide.columns = [f"{metric}_{direction}" for metric, direction in wide.columns]
    wide = wide.reset_index()
    for direction in ("sufficiency", "reverse_necessity"):
        required = f"reached_{direction}"
        if required not in wide:
            raise ValueError(f"Missing intervention direction: {direction}")
    wide["bidirectional_coverage"] = (
        wide["reached_sufficiency"] * wide["reached_reverse_necessity"]
    )
    wide["bidirectional_max_scale"] = np.where(
        wide["bidirectional_coverage"].eq(1),
        np.maximum(
            wide["matched_scale_sufficiency"],
            wide["matched_scale_reverse_necessity"],
        ),
        np.nan,
    )
    wide["bidirectional_mean_tv"] = np.where(
        wide["bidirectional_coverage"].eq(1),
        0.5
        * (
            wide["matched_endpoint_tv_sufficiency"]
            + wide["matched_endpoint_tv_reverse_necessity"]
        ),
        np.nan,
    )
    positive_sufficiency = np.clip(
        wide["fixed_progress_sufficiency"].to_numpy(float), 0.0, None
    )
    positive_necessity = np.clip(
        wide["fixed_progress_reverse_necessity"].to_numpy(float), 0.0, None
    )
    denominator = positive_sufficiency + positive_necessity
    harmonic = np.zeros_like(denominator, dtype=float)
    np.divide(
        2.0 * positive_sufficiency * positive_necessity,
        denominator,
        out=harmonic,
        where=denominator > 0,
    )
    wide["fixed_bidirectional_harmonic_progress"] = harmonic
    return directional, wide


def _random_mean(case_metrics: pd.DataFrame) -> pd.DataFrame:
    random_rows = case_metrics[
        case_metrics["input_family"].eq("raw_random_sketch")
    ].copy()
    if not len(random_rows):
        return case_metrics
    dimensions = [
        "cohort",
        "case_id",
        "bootstrap_cluster_id",
        "feature_budget",
        "execution_rank",
    ]
    numeric = [
        column
        for column in random_rows.columns
        if column not in dimensions
        and pd.api.types.is_numeric_dtype(random_rows[column])
    ]
    averaged = random_rows.groupby(dimensions, as_index=False)[numeric].mean()
    averaged["controller"] = "raw_random_sketch_mean_to_raw_svd"
    averaged["input_family"] = "raw_random_sketch_mean"
    averaged["output_family"] = "raw_svd"
    averaged["negative_control"] = False
    return pd.concat([case_metrics, averaged], ignore_index=True)


def _summary(
    case_metrics: pd.DataFrame,
    *,
    iterations: int,
    seed: int,
) -> pd.DataFrame:
    dimensions = [
        "cohort",
        "controller",
        "feature_budget",
        "execution_rank",
        "input_family",
        "output_family",
        "negative_control",
    ]
    metrics = (
        "reached_sufficiency",
        "reached_reverse_necessity",
        "bidirectional_coverage",
        "matched_scale_sufficiency",
        "matched_scale_reverse_necessity",
        "bidirectional_max_scale",
        "matched_endpoint_tv_sufficiency",
        "matched_endpoint_tv_reverse_necessity",
        "bidirectional_mean_tv",
        "fixed_progress_sufficiency",
        "fixed_progress_reverse_necessity",
        "fixed_bidirectional_harmonic_progress",
        "fixed_endpoint_tv_sufficiency",
        "fixed_endpoint_tv_reverse_necessity",
    )
    rows: list[dict[str, object]] = []
    for group_index, (key, group) in enumerate(
        case_metrics.groupby(dimensions, dropna=False, sort=False)
    ):
        if not isinstance(key, tuple):
            key = (key,)
        metadata = dict(zip(dimensions, key, strict=True))
        for metric_index, metric in enumerate(metrics):
            rows.append(
                {
                    **metadata,
                    "metric": metric,
                    **_bootstrap_mean(
                        group,
                        metric,
                        iterations=iterations,
                        seed=seed + 101 * group_index + metric_index,
                    ),
                }
            )
    return pd.DataFrame(rows)


def _paired_contrasts(
    case_metrics: pd.DataFrame,
    *,
    iterations: int,
    seed: int,
) -> pd.DataFrame:
    comparisons = (
        (
            "selected_sae_to_sae_decoder_span",
            "raw_pca_to_sae_decoder_span",
        ),
        (
            "selected_sae_to_sae_decoder_span",
            "selected_sae_to_raw_svd",
        ),
        (
            "selected_sae_to_sae_decoder_span",
            "raw_pca_to_raw_svd",
        ),
        (
            "selected_sae_to_sae_decoder_span",
            "raw_top_neurons_to_raw_svd",
        ),
        (
            "selected_sae_to_sae_decoder_span",
            "raw_random_sketch_mean_to_raw_svd",
        ),
        (
            "selected_sae_to_sae_decoder_span",
            "selected_sae_to_sae_decoder_span_shuffled_target",
        ),
    )
    metrics = (
        "reached_sufficiency",
        "reached_reverse_necessity",
        "bidirectional_coverage",
        "fixed_progress_sufficiency",
        "fixed_progress_reverse_necessity",
        "fixed_bidirectional_harmonic_progress",
    )
    matched_metrics = (
        "matched_scale_sufficiency",
        "matched_scale_reverse_necessity",
        "bidirectional_max_scale",
        "matched_endpoint_tv_sufficiency",
        "matched_endpoint_tv_reverse_necessity",
        "bidirectional_mean_tv",
    )
    rows: list[dict[str, object]] = []
    for cohort in case_metrics["cohort"].unique():
        for budget in sorted(
            case_metrics.loc[
                case_metrics["feature_budget"].ge(0), "feature_budget"
            ].unique()
        ):
            subset = case_metrics[
                case_metrics["cohort"].eq(cohort)
                & case_metrics["feature_budget"].eq(budget)
            ]
            for comparison_index, (left_name, right_name) in enumerate(
                comparisons
            ):
                left = subset[subset["controller"].eq(left_name)]
                right = subset[subset["controller"].eq(right_name)]
                if not len(left) or not len(right):
                    continue
                keys = ["case_id", "bootstrap_cluster_id"]
                paired = left.merge(
                    right,
                    on=keys,
                    suffixes=("_left", "_right"),
                    validate="one_to_one",
                )
                for metric_index, metric in enumerate(metrics):
                    result = _bootstrap_paired(
                        paired,
                        f"{metric}_left",
                        f"{metric}_right",
                        iterations=iterations,
                        seed=seed + 1000 * comparison_index + metric_index,
                    )
                    rows.append(
                        {
                            "cohort": cohort,
                            "feature_budget": budget,
                            "comparison": f"{left_name}_minus_{right_name}",
                            "metric": metric,
                            **result,
                            "common_reached_cases": np.nan,
                        }
                    )
                common = paired[
                    paired["bidirectional_coverage_left"].eq(1)
                    & paired["bidirectional_coverage_right"].eq(1)
                ]
                for metric_index, metric in enumerate(matched_metrics):
                    result = _bootstrap_paired(
                        common,
                        f"{metric}_left",
                        f"{metric}_right",
                        iterations=iterations,
                        seed=seed + 10_000 + 1000 * comparison_index + metric_index,
                    )
                    rows.append(
                        {
                            "cohort": cohort,
                            "feature_budget": budget,
                            "comparison": f"{left_name}_minus_{right_name}",
                            "metric": metric,
                            **result,
                            "common_reached_cases": int(len(common)),
                        }
                    )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patching", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.6)
    parser.add_argument("--fixed-scale", type=float, default=1.0)
    parser.add_argument("--bootstrap-iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260729)
    args = parser.parse_args()
    _require_new_output_dir(args.output_dir)

    data = pd.concat(
        [pd.read_csv(path, sep="\t", low_memory=False) for path in args.patching],
        ignore_index=True,
    )
    required = {
        "cohort",
        "case_id",
        "global_cluster_id",
        "controller",
        "feature_budget",
        "execution_rank",
        "input_family",
        "output_family",
        "negative_control",
        "intervention_direction",
        "scale",
        "donor_progress_fraction",
        "all_aa_conditional_tv_to_endpoint",
        "aa_probability_delta_cosine_to_endpoint",
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing patching columns: {sorted(missing)}")
    data["bootstrap_cluster_id"] = data["global_cluster_id"].astype(str)
    directional, case_metrics = _case_metrics(
        data, args.threshold, args.fixed_scale
    )
    case_metrics = _random_mean(case_metrics)
    summary = _summary(
        case_metrics,
        iterations=args.bootstrap_iterations,
        seed=args.seed,
    )
    contrasts = _paired_contrasts(
        case_metrics,
        iterations=args.bootstrap_iterations,
        seed=args.seed + 100_000,
    )

    outputs = {
        "directional_case_metrics.tsv": directional,
        "bidirectional_case_metrics.tsv": case_metrics,
        "controller_summary.tsv": summary,
        "paired_controller_contrasts.tsv": contrasts,
    }
    for filename, frame in outputs.items():
        frame.to_csv(args.output_dir / filename, sep="\t", index=False)

    report = {
        "status": "completed",
        "scope": "B3M matched-controller bidirectional analysis",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "scientific_question": (
            "Does the SAE-supported map outperform parameter-matched raw-state "
            "controllers in both corrupt-to-clean recovery and clean-to-corrupt "
            "subtraction?"
        ),
        "threshold": args.threshold,
        "fixed_scale": args.fixed_scale,
        "metric_definitions": {
            "bidirectional_coverage": (
                "Fraction of cases where both intervention directions cross "
                "the donor-progress threshold."
            ),
            "bidirectional_max_scale": (
                "For cases reached in both directions, the larger of the two "
                "first-crossing scales; lower is more efficient."
            ),
            "fixed_bidirectional_harmonic_progress": (
                "Harmonic mean of non-negative donor progress in the two "
                "directions at a common fixed scale; all cases are included."
            ),
        },
        "counts": {
            "input_rows": int(len(data)),
            "cases_by_cohort": {
                str(key): int(value)
                for key, value in data.groupby("cohort")["case_id"].nunique().items()
            },
            "directional_case_rows": int(len(directional)),
            "bidirectional_case_rows": int(len(case_metrics)),
        },
        "bootstrap": {
            "iterations": args.bootstrap_iterations,
            "seed": args.seed,
            "unit": "NR30/global sequence cluster",
        },
        "boundaries": {
            "mechanism": (
                "Winning this audit supports an SAE-specific intervention "
                "interface, not automatic identification of the PLM's natural "
                "causal mechanism."
            ),
            "matched_metrics": (
                "Scale and endpoint TV contrasts use only cases reached by both "
                "methods; fixed-scale metrics retain all cases."
            ),
        },
        "inputs": [
            {"path": str(path), "sha256": _sha256(path)}
            for path in args.patching
        ],
        "output_files": list(outputs),
    }
    (args.output_dir / "analysis_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
