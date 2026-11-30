"""CPU-only A2 audit of causal efficacy, relational semantics, and isolation.

This module re-fits the frozen B3M linear controllers without importing a PLM
or running neural-network inference.  It then joins their already measured
causal behavior with two held-out relational tests:

1. does a real site corruption trigger a larger standardized input-coordinate
   change than matched non-site corruptions; and
2. does the fitted controller emit a larger hidden-state vector for the site?

The same protocol is applied to the B3A development holdout and the frozen B3F
primary confirmation cohort.  Reconstruction and residual channels are kept
separate.  Missing identifiers, row-order evidence, semantic components, or
controller results are never inferred from array shape alone.
"""

from __future__ import annotations

import os

# A2 is deliberately CPU-only.  Set conservative defaults before importing
# NumPy; callers can explicitly override these environment variables.
for _thread_variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_thread_variable, "1")

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from src.interpromet.behavior_aware_group_reencoder import (
    GroupReencoder,
    fit_group_reencoder,
)
from src.interpromet.contrastive_dictionary_pursuit import (
    residual_expanded_composite_basis,
)


CORE_CONTROLLER_CODES = {
    "selected_sae_to_sae_decoder_span": "C1",
    "raw_pca_to_sae_decoder_span": "C2",
    "selected_sae_to_raw_svd": "C3",
    "raw_pca_to_raw_svd": "C4",
    "selected_sae_to_sae_decoder_span_shuffled_target": "shuffled",
    "raw_random_sketch_mean_to_raw_svd": "random_mean",
}
PRIMARY_CAUSAL_METRIC = "fixed_bidirectional_harmonic_progress"
RELATION_METRICS = (
    "coordinate_trigger_norm",
    "predicted_vector_norm",
)
CHANNEL_METRICS = (
    "raw_norm",
    "reconstruction_norm",
    "residual_norm",
    "reconstruction_relative_l2",
    "residual_relative_l2",
    "reconstruction_squared_norm_fraction",
    "residual_squared_norm_fraction",
    "reconstruction_projection_on_raw",
    "residual_projection_on_raw",
)


@dataclass(frozen=True)
class DeltaCheckpoint:
    raw: np.ndarray
    features: np.ndarray
    split: np.ndarray | None
    case_id: np.ndarray | None
    case_index: np.ndarray | None


@dataclass(frozen=True)
class OfflineController:
    name: str
    controller_code: str
    input_family: str
    output_family: str
    feature_budget: int
    execution_rank: int
    basis: np.ndarray
    reencoder: GroupReencoder
    transform: Callable[[np.ndarray, np.ndarray], np.ndarray]
    negative_control: bool = False
    random_seed: int = -1

    def input_coordinates(
        self, raw: np.ndarray, features: np.ndarray
    ) -> np.ndarray:
        coordinates = np.asarray(self.transform(raw, features), dtype=np.float64)
        if coordinates.ndim != 2 or coordinates.shape[1] != len(
            self.reencoder.scale
        ):
            raise ValueError(
                f"{self.name} produced invalid coordinate shape "
                f"{coordinates.shape}"
            )
        return coordinates

    def metrics(
        self, raw: np.ndarray, features: np.ndarray
    ) -> dict[str, np.ndarray]:
        coordinates = self.input_coordinates(raw, features)
        standardized = coordinates / self.reencoder.scale.astype(np.float64)
        trigger_norm = np.sqrt(np.mean(np.square(standardized), axis=1))
        predicted_coordinates = self.reencoder.predict(coordinates).astype(
            np.float64
        )
        # Every output basis is validated as orthonormal.  Its hidden-vector
        # norm therefore equals the norm of the predicted coordinates.
        predicted_norm = np.linalg.norm(predicted_coordinates, axis=1)
        return {
            "coordinate_trigger_norm": trigger_norm,
            "predicted_vector_norm": predicted_norm,
        }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stable_seed(base: int, *parts: object) -> int:
    payload = "|".join([str(base), *(str(part) for part in parts)])
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**32 - 1)


def _require_new_output_dir(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {path}")
    path.mkdir(parents=True, exist_ok=True)


def _require_columns(
    frame: pd.DataFrame, columns: Iterable[str], *, label: str
) -> None:
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{label} is missing columns: {sorted(missing)}")


def _as_bool(values: pd.Series, *, label: str) -> np.ndarray:
    normalized = values.astype(str).str.strip().str.lower()
    mapping = {
        "true": True,
        "1": True,
        "yes": True,
        "false": False,
        "0": False,
        "no": False,
    }
    unknown = sorted(set(normalized) - set(mapping))
    if unknown:
        raise ValueError(f"{label} contains invalid booleans: {unknown}")
    return normalized.map(mapping).to_numpy(dtype=bool)


def _load_checkpoint(path: Path, *, label: str) -> DeltaCheckpoint:
    with np.load(path, allow_pickle=False) as checkpoint:
        missing = {"raw_delta", "feature_delta"} - set(checkpoint.files)
        if missing:
            raise ValueError(f"{label} checkpoint missing arrays: {sorted(missing)}")
        raw = checkpoint["raw_delta"].astype(np.float32)
        features = checkpoint["feature_delta"].astype(np.float32)
        split = (
            checkpoint["split"].astype(str)
            if "split" in checkpoint.files
            else None
        )
        case_id = (
            checkpoint["case_id"].astype(str)
            if "case_id" in checkpoint.files
            else None
        )
        case_index = (
            checkpoint["case_index"].astype(np.int64)
            if "case_index" in checkpoint.files
            else None
        )
    if raw.ndim != 2 or features.ndim != 2:
        raise ValueError(f"{label} deltas must be two-dimensional")
    if len(raw) != len(features):
        raise ValueError(f"{label} raw and feature row counts differ")
    if not len(raw):
        raise ValueError(f"{label} checkpoint is empty")
    if not np.isfinite(raw).all() or not np.isfinite(features).all():
        raise ValueError(f"{label} checkpoint contains non-finite values")
    for name, optional in (
        ("split", split),
        ("case_id", case_id),
        ("case_index", case_index),
    ):
        if optional is not None and len(optional) != len(raw):
            raise ValueError(f"{label} {name} length differs from checkpoint rows")
    return DeltaCheckpoint(raw, features, split, case_id, case_index)


def _load_decoder(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        decoder = np.load(path, allow_pickle=False)
    elif suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if "decoder" in archive.files:
                decoder = archive["decoder"]
            elif len(archive.files) == 1:
                decoder = archive[archive.files[0]]
            else:
                raise ValueError(
                    "Decoder NPZ must contain key 'decoder' or exactly one array"
                )
    elif suffix in {".pt", ".pth"}:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "Loading a .pt decoder requires PyTorch.  Export decoder.weight "
                "to .npy to keep A2 independent of PyTorch."
            ) from exc
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(payload, dict) and "state_dict" in payload:
            payload = payload["state_dict"]
        if not isinstance(payload, dict) or "decoder.weight" not in payload:
            keys = sorted(payload) if isinstance(payload, dict) else []
            raise ValueError(
                "PyTorch checkpoint lacks explicit 'decoder.weight'; "
                f"available keys={keys[:20]}"
            )
        decoder = payload["decoder.weight"].detach().cpu().numpy()
    else:
        raise ValueError("Decoder must be .npy, .npz, .pt, or .pth")
    decoder = np.asarray(decoder, dtype=np.float32)
    if decoder.ndim != 2 or not np.isfinite(decoder).all():
        raise ValueError("Decoder must be a finite two-dimensional matrix")
    return decoder


def _parse_groups(
    path: Path, budgets: tuple[int, ...]
) -> dict[int, np.ndarray]:
    frame = pd.read_csv(path, sep="\t", low_memory=False)
    _require_columns(
        frame, ("group_name", "features_json"), label="group file"
    )
    groups: dict[int, np.ndarray] = {}
    for budget in budgets:
        name = f"maximin_top{budget}"
        rows = frame[frame["group_name"].eq(name)]
        if len(rows) != 1:
            raise ValueError(f"Expected exactly one group row for {name}")
        try:
            group = np.asarray(
                json.loads(rows.iloc[0]["features_json"]), dtype=np.int64
            )
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid features_json for {name}") from exc
        if group.ndim != 1 or len(group) != budget:
            raise ValueError(
                f"{name} has {len(group)} features; expected {budget}"
            )
        if len(np.unique(group)) != len(group) or np.any(group < 0):
            raise ValueError(f"{name} contains duplicate or negative indices")
        groups[budget] = group
    return groups


def _weighted_right_singular_vectors(
    values: np.ndarray, weights: np.ndarray, rank: int
) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if values.ndim != 2 or len(values) != len(weights):
        raise ValueError("Values and weights are inconsistent")
    if rank < 1 or rank > min(values.shape):
        raise ValueError(
            f"Requested rank {rank} exceeds matrix capacity {values.shape}"
        )
    weighted = values * np.sqrt(weights)[:, None]
    _, singular_values, vt = np.linalg.svd(weighted, full_matrices=False)
    if singular_values[rank - 1] <= max(singular_values[0], 1.0) * 1e-10:
        raise ValueError(
            f"Requested rank {rank} includes a numerically zero direction"
        )
    return vt[:rank].T.astype(np.float32)


def _random_orthonormal(
    dimension: int, budget: int, seed: int
) -> np.ndarray:
    if budget > dimension:
        raise ValueError("Random sketch budget exceeds hidden dimension")
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(dimension, budget))
    q, _ = np.linalg.qr(matrix, mode="reduced")
    return q[:, :budget].astype(np.float32)


def _stratified_permutation(labels: np.ndarray, seed: int) -> np.ndarray:
    labels = np.asarray(labels).astype(str)
    output = np.arange(len(labels), dtype=np.int64)
    rng = np.random.default_rng(seed)
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        output[indices] = rng.permutation(indices)
    return output


def _validate_basis(basis: np.ndarray, *, name: str) -> None:
    basis = np.asarray(basis, dtype=np.float64)
    if basis.ndim != 2 or not basis.shape[1]:
        raise ValueError(f"{name} basis is empty")
    gram = basis.T @ basis
    error = float(np.max(np.abs(gram - np.eye(basis.shape[1]))))
    if error > 5e-5:
        raise ValueError(f"{name} basis is not orthonormal; max error={error}")


def _fit_one_controller(
    *,
    name: str,
    controller_code: str,
    input_family: str,
    output_family: str,
    budget: int,
    basis: np.ndarray,
    transform: Callable[[np.ndarray, np.ndarray], np.ndarray],
    train_raw: np.ndarray,
    train_features: np.ndarray,
    weights: np.ndarray,
    group_ids: np.ndarray,
    target_coordinates: np.ndarray | None = None,
    negative_control: bool = False,
    random_seed: int = -1,
) -> tuple[OfflineController, dict[str, object]]:
    _validate_basis(basis, name=name)
    x = np.asarray(transform(train_raw, train_features), dtype=np.float64)
    expected = (
        np.asarray(target_coordinates, dtype=np.float64)
        if target_coordinates is not None
        else np.asarray(train_raw @ basis, dtype=np.float64)
    )
    if x.ndim != 2 or x.shape[1] != budget:
        raise ValueError(
            f"{name} input has shape {x.shape}; expected (*, {budget})"
        )
    if expected.shape != (len(train_raw), basis.shape[1]):
        raise ValueError(f"{name} target coordinates have invalid shape")
    reencoder = fit_group_reencoder(x, expected, weights, group_ids)
    controller = OfflineController(
        name=name,
        controller_code=controller_code,
        input_family=input_family,
        output_family=output_family,
        feature_budget=budget,
        execution_rank=basis.shape[1],
        basis=basis,
        reencoder=reencoder,
        transform=transform,
        negative_control=negative_control,
        random_seed=random_seed,
    )
    row = {
        "controller": name,
        "controller_code": controller_code,
        "feature_budget": budget,
        "execution_rank": basis.shape[1],
        "input_family": input_family,
        "output_family": output_family,
        "random_seed": random_seed,
        "negative_control": negative_control,
        "alpha": reencoder.alpha,
        "cv_normalized_mse": reencoder.cv_normalized_mse,
        "train_normalized_mse": reencoder.train_normalized_mse,
        "parameter_count": int(budget * basis.shape[1]),
    }
    return controller, row


def _fit_controllers(
    *,
    raw: np.ndarray,
    features: np.ndarray,
    cases: pd.DataFrame,
    train_mask: np.ndarray,
    groups: dict[int, np.ndarray],
    decoder: np.ndarray,
    budgets: tuple[int, ...],
    execution_rank: int,
    random_seeds: tuple[int, ...],
    seed: int,
) -> tuple[list[OfflineController], pd.DataFrame]:
    train_raw = raw[train_mask]
    train_features = features[train_mask]
    weights = np.ones(len(train_raw), dtype=np.float64)
    group_ids = cases.loc[
        train_mask, "global_cluster_id"
    ].astype(str).to_numpy()
    target_residue = cases.loc[
        train_mask, "target_residue"
    ].astype(str).to_numpy()
    target_basis = _weighted_right_singular_vectors(
        train_raw, weights, 1
    )
    raw_basis = _weighted_right_singular_vectors(
        train_raw, weights, execution_rank
    )
    reconstruction_train = train_features @ decoder.T
    residual_train = train_raw - reconstruction_train
    controllers: list[OfflineController] = []
    model_rows: list[dict[str, object]] = []

    for budget in budgets:
        group = groups[budget]
        if int(group.max()) >= features.shape[1]:
            raise ValueError(
                f"maximin_top{budget} exceeds feature dimension "
                f"{features.shape[1]}"
            )
        sae_basis, _, _ = residual_expanded_composite_basis(
            decoder,
            group,
            target_basis,
            train_raw,
            weights,
            execution_rank,
        )
        raw_pca_basis = _weighted_right_singular_vectors(
            train_raw, weights, budget
        )
        reconstruction_pca_basis = _weighted_right_singular_vectors(
            reconstruction_train, weights, budget
        )
        residual_pca_basis = _weighted_right_singular_vectors(
            residual_train, weights, budget
        )
        selected_transform = (
            lambda _raw, z, selected=group: z[:, selected]
        )
        raw_pca_transform = (
            lambda h, _z, basis=raw_pca_basis: h @ basis
        )
        reconstruction_transform = (
            lambda _h, z, basis=reconstruction_pca_basis, d=decoder:
            (z @ d.T) @ basis
        )
        residual_transform = (
            lambda h, z, basis=residual_pca_basis, d=decoder:
            (h - z @ d.T) @ basis
        )
        specifications = (
            (
                "selected_sae_to_sae_decoder_span",
                "C1",
                "selected_sae",
                "sae_decoder_span",
                selected_transform,
                sae_basis,
            ),
            (
                "raw_pca_to_sae_decoder_span",
                "C2",
                "raw_pca",
                "sae_decoder_span",
                raw_pca_transform,
                sae_basis,
            ),
            (
                "selected_sae_to_raw_svd",
                "C3",
                "selected_sae",
                "raw_svd",
                selected_transform,
                raw_basis,
            ),
            (
                "raw_pca_to_raw_svd",
                "C4",
                "raw_pca",
                "raw_svd",
                raw_pca_transform,
                raw_basis,
            ),
            (
                "reconstruction_pca_to_sae_decoder_span",
                "reconstruction",
                "reconstruction_pca",
                "sae_decoder_span",
                reconstruction_transform,
                sae_basis,
            ),
            (
                "residual_pca_to_sae_decoder_span",
                "residual",
                "residual_pca",
                "sae_decoder_span",
                residual_transform,
                sae_basis,
            ),
        )
        for (
            name,
            code,
            input_family,
            output_family,
            transform,
            basis,
        ) in specifications:
            controller, row = _fit_one_controller(
                name=name,
                controller_code=code,
                input_family=input_family,
                output_family=output_family,
                budget=budget,
                basis=basis,
                transform=transform,
                train_raw=train_raw,
                train_features=train_features,
                weights=weights,
                group_ids=group_ids,
            )
            controllers.append(controller)
            model_rows.append(row)

        permutation = _stratified_permutation(
            target_residue, seed + budget
        )
        shuffled_target = (train_raw @ sae_basis)[permutation]
        controller, row = _fit_one_controller(
            name="selected_sae_to_sae_decoder_span_shuffled_target",
            controller_code="shuffled",
            input_family="selected_sae",
            output_family="sae_decoder_span",
            budget=budget,
            basis=sae_basis,
            transform=selected_transform,
            train_raw=train_raw,
            train_features=train_features,
            weights=weights,
            group_ids=group_ids,
            target_coordinates=shuffled_target,
            negative_control=True,
            random_seed=seed + budget,
        )
        controllers.append(controller)
        model_rows.append(row)

        for random_seed in random_seeds:
            sketch = _random_orthonormal(
                raw.shape[1],
                budget,
                seed + 1000 * budget + random_seed,
            )
            transform = lambda h, _z, basis=sketch: h @ basis
            name = f"raw_random_sketch_to_raw_svd_s{random_seed}"
            controller, row = _fit_one_controller(
                name=name,
                controller_code=f"random_s{random_seed}",
                input_family="raw_random_sketch",
                output_family="raw_svd",
                budget=budget,
                basis=raw_basis,
                transform=transform,
                train_raw=train_raw,
                train_features=train_features,
                weights=weights,
                group_ids=group_ids,
                random_seed=random_seed,
            )
            controllers.append(controller)
            model_rows.append(row)
    return controllers, pd.DataFrame(model_rows)


def _validate_site_checkpoint(
    checkpoint: DeltaCheckpoint,
    cases: pd.DataFrame,
    *,
    label: str,
) -> None:
    if len(checkpoint.raw) != len(cases):
        raise ValueError(f"{label} case table and checkpoint counts differ")
    _require_columns(
        cases,
        ("case_id", "global_cluster_id", "target_residue"),
        label=f"{label} cases",
    )
    if cases["case_id"].astype(str).duplicated().any():
        raise ValueError(f"{label} case_id must be unique")
    if checkpoint.case_id is not None and not np.array_equal(
        checkpoint.case_id, cases["case_id"].astype(str).to_numpy()
    ):
        raise ValueError(f"{label} case order differs from checkpoint case_id")
    if checkpoint.split is not None:
        _require_columns(cases, ("split",), label=f"{label} cases")
        if not np.array_equal(
            checkpoint.split, cases["split"].astype(str).to_numpy()
        ):
            raise ValueError(f"{label} split differs from checkpoint")


def _primary_mask(cases: pd.DataFrame) -> np.ndarray:
    boolean_mask: np.ndarray | None = None
    tier_mask: np.ndarray | None = None
    if "is_primary_confirmation" in cases.columns:
        boolean_mask = _as_bool(
            cases["is_primary_confirmation"],
            label="is_primary_confirmation",
        )
    if "confirmation_tier" in cases.columns:
        tier_mask = cases["confirmation_tier"].astype(str).eq("primary").to_numpy()
    if boolean_mask is None and tier_mask is None:
        raise ValueError(
            "Frozen cases require is_primary_confirmation or confirmation_tier"
        )
    if (
        boolean_mask is not None
        and tier_mask is not None
        and not np.array_equal(boolean_mask, tier_mask)
    ):
        raise ValueError("Frozen primary flags disagree")
    return boolean_mask if boolean_mask is not None else tier_mask


def _validate_candidate_checkpoint(
    checkpoint: DeltaCheckpoint,
    index: pd.DataFrame,
    site_cases: pd.DataFrame,
    *,
    label: str,
) -> None:
    _require_columns(
        index,
        ("variant_id", "case_id", "case_index"),
        label=f"{label} candidate index",
    )
    if len(checkpoint.raw) != len(index):
        raise ValueError(f"{label} candidate checkpoint and index counts differ")
    if not np.array_equal(
        index["variant_id"].to_numpy(dtype=np.int64),
        np.arange(len(index), dtype=np.int64),
    ):
        raise ValueError(f"{label} variant_id is not contiguous")
    index_case = index["case_index"].to_numpy(dtype=np.int64)
    if np.any(index_case < 0) or np.any(index_case >= len(site_cases)):
        raise ValueError(f"{label} candidate case_index is out of range")
    expected_case_id = site_cases.iloc[index_case]["case_id"].astype(str).to_numpy()
    if not np.array_equal(
        expected_case_id, index["case_id"].astype(str).to_numpy()
    ):
        raise ValueError(f"{label} case_index does not map to candidate case_id")
    if checkpoint.case_index is None:
        raise ValueError(
            f"{label} checkpoint lacks case_index; row alignment cannot be proven"
        )
    if not np.array_equal(checkpoint.case_index, index_case):
        raise ValueError(f"{label} checkpoint case_index differs from index")


def _candidate_subsets(index: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    subsets: dict[str, dict[str, np.ndarray]] = {"all_candidates": {}}
    has_distance = {
        "mean_distance_error",
        "max_distance_error",
        "candidate_id",
    }.issubset(index.columns)
    if has_distance:
        subsets["closest_8"] = {}
    if "candidate_source" in index.columns:
        subsets["original_control"] = {}
    for case_id, group in index.groupby("case_id", sort=False):
        key = str(case_id)
        subsets["all_candidates"][key] = group.index.to_numpy(dtype=np.int64)
        if has_distance:
            ordered = group.sort_values(
                ["mean_distance_error", "max_distance_error", "candidate_id"],
                kind="stable",
            )
            subsets["closest_8"][key] = ordered.head(8).index.to_numpy(
                dtype=np.int64
            )
        if "candidate_source" in index.columns:
            original = group[group["candidate_source"].astype(str).eq("original")]
            if len(original):
                subsets["original_control"][key] = original.index.to_numpy(
                    dtype=np.int64
                )
    return subsets


def _superiority(site_value: float, candidates: np.ndarray) -> float:
    candidates = np.asarray(candidates, dtype=np.float64)
    finite = candidates[np.isfinite(candidates)]
    if not np.isfinite(site_value) or not len(finite):
        return np.nan
    return float(
        (np.sum(site_value > finite) + 0.5 * np.sum(site_value == finite))
        / len(finite)
    )


def _evaluate_relation_cohort(
    *,
    cohort: str,
    site_checkpoint: DeltaCheckpoint,
    site_cases: pd.DataFrame,
    site_mask: np.ndarray,
    candidate_checkpoint: DeltaCheckpoint,
    candidate_index: pd.DataFrame,
    controllers: list[OfflineController],
    concentration_columns: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    selected_cases = site_cases.loc[site_mask].copy()
    selected_indices = np.flatnonzero(site_mask)
    case_ids = set(selected_cases["case_id"].astype(str))
    candidate_selected = candidate_index[
        candidate_index["case_id"].astype(str).isin(case_ids)
    ].copy()
    if not len(candidate_selected):
        raise ValueError(f"{cohort} has no matched candidates")
    present = set(candidate_selected["case_id"].astype(str))
    missing = sorted(case_ids - present)
    if missing:
        raise ValueError(
            f"{cohort} selected cases lack candidates: {missing[:10]}"
        )
    # Preserve checkpoint row positions while giving the subset a dense index
    # used by the per-case candidate maps.
    candidate_rows = candidate_selected.index.to_numpy(dtype=np.int64)
    candidate_selected = candidate_selected.reset_index(drop=True)
    candidate_raw = candidate_checkpoint.raw[candidate_rows]
    candidate_features = candidate_checkpoint.features[candidate_rows]
    subsets = _candidate_subsets(candidate_selected)
    site_raw = site_checkpoint.raw[selected_indices]
    site_features = site_checkpoint.features[selected_indices]
    selected_cases = selected_cases.reset_index(drop=True)

    metadata_columns = [
        column
        for column in concentration_columns
        if column in selected_cases.columns
    ]
    metric_rows: list[dict[str, object]] = []
    site_value_rows: list[dict[str, object]] = []
    for controller in controllers:
        site_metrics = controller.metrics(site_raw, site_features)
        candidate_metrics = controller.metrics(candidate_raw, candidate_features)
        for case_index, case in selected_cases.iterrows():
            case_id = str(case["case_id"])
            for metric in RELATION_METRICS:
                site_value_rows.append(
                    {
                        "cohort": cohort,
                        "case_id": case_id,
                        "global_cluster_id": str(case["global_cluster_id"]),
                        "controller": controller.name,
                        "controller_code": controller.controller_code,
                        "feature_budget": controller.feature_budget,
                        "random_seed": controller.random_seed,
                        "metric": metric,
                        "site_value": float(site_metrics[metric][case_index]),
                        **{
                            column: str(case[column])
                            for column in metadata_columns
                        },
                    }
                )
                for subset, by_case in subsets.items():
                    if case_id not in by_case:
                        continue
                    candidate_values = candidate_metrics[metric][by_case[case_id]]
                    metric_rows.append(
                        {
                            "cohort": cohort,
                            "subset": subset,
                            "case_id": case_id,
                            "global_cluster_id": str(
                                case["global_cluster_id"]
                            ),
                            "controller": controller.name,
                            "controller_code": controller.controller_code,
                            "feature_budget": controller.feature_budget,
                            "execution_rank": controller.execution_rank,
                            "input_family": controller.input_family,
                            "output_family": controller.output_family,
                            "random_seed": controller.random_seed,
                            "negative_control": controller.negative_control,
                            "metric": metric,
                            "candidate_count": int(len(candidate_values)),
                            "within_case_pairwise_superiority": _superiority(
                                float(site_metrics[metric][case_index]),
                                candidate_values,
                            ),
                            "site_value": float(
                                site_metrics[metric][case_index]
                            ),
                            "candidate_median": float(
                                np.median(candidate_values)
                            ),
                            **{
                                column: str(case[column])
                                for column in metadata_columns
                            },
                        }
                    )
    case_level = pd.DataFrame(metric_rows)
    site_values = pd.DataFrame(site_value_rows)
    return _append_random_mean(case_level), _append_random_mean(site_values)


def _append_random_mean(frame: pd.DataFrame) -> pd.DataFrame:
    random_rows = frame[frame["input_family"].eq("raw_random_sketch")].copy() \
        if "input_family" in frame.columns else frame[
            frame["controller_code"].astype(str).str.startswith("random_s")
        ].copy()
    if not len(random_rows):
        raise ValueError("No random-sketch rows were produced")
    dimensions = [
        column
        for column in (
            "cohort",
            "subset",
            "case_id",
            "global_cluster_id",
            "feature_budget",
            "execution_rank",
            "metric",
            "candidate_count",
            "semantic_component_id",
        )
        if column in random_rows.columns
    ]
    numeric = [
        column
        for column in (
            "within_case_pairwise_superiority",
            "site_value",
            "candidate_median",
        )
        if column in random_rows.columns
    ]
    averaged = random_rows.groupby(
        dimensions, as_index=False, dropna=False
    )[numeric].mean()
    averaged["controller"] = "raw_random_sketch_mean_to_raw_svd"
    averaged["controller_code"] = "random_mean"
    averaged["input_family"] = "raw_random_sketch_mean"
    averaged["output_family"] = "raw_svd"
    averaged["random_seed"] = -2
    averaged["negative_control"] = False
    return pd.concat([frame, averaged], ignore_index=True, sort=False)


def _bootstrap_mean(
    frame: pd.DataFrame,
    value_column: str,
    cluster_column: str,
    *,
    iterations: int,
    seed: int,
) -> dict[str, float | int]:
    finite = frame[np.isfinite(frame[value_column])].copy()
    if not len(finite):
        return {
            "mean": np.nan,
            "median": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "cases": 0,
            "clusters": 0,
        }
    cluster_values = (
        finite.groupby(cluster_column, sort=False)[value_column]
        .mean()
        .to_numpy(dtype=float)
    )
    rng = np.random.default_rng(seed)
    draws = rng.integers(
        0, len(cluster_values), size=(iterations, len(cluster_values))
    )
    bootstrap = cluster_values[draws].mean(axis=1)
    return {
        "mean": float(cluster_values.mean()),
        "median": float(np.median(cluster_values)),
        "ci_low": float(np.quantile(bootstrap, 0.025)),
        "ci_high": float(np.quantile(bootstrap, 0.975)),
        "cases": int(len(finite)),
        "clusters": int(len(cluster_values)),
    }


def _bootstrap_cluster_column(frame: pd.DataFrame) -> str:
    if (
        "semantic_component_id" in frame.columns
        and frame["semantic_component_id"].notna().all()
    ):
        return "semantic_component_id"
    return "global_cluster_id"


def _summarize_relations(
    case_level: pd.DataFrame, *, iterations: int, seed: int
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    dimensions = [
        "cohort",
        "subset",
        "controller",
        "controller_code",
        "feature_budget",
        "execution_rank",
        "input_family",
        "output_family",
        "negative_control",
        "metric",
    ]
    for key, group in case_level.groupby(dimensions, dropna=False, sort=False):
        metadata = dict(zip(dimensions, key, strict=True))
        cluster_column = _bootstrap_cluster_column(group)
        summary = _bootstrap_mean(
            group,
            "within_case_pairwise_superiority",
            cluster_column,
            iterations=iterations,
            seed=_stable_seed(seed, *key),
        )
        rows.append(
            {
                **metadata,
                **summary,
                "bootstrap_unit": cluster_column,
                "site_greater_case_fraction": float(
                    np.mean(
                        group["within_case_pairwise_superiority"].to_numpy(
                            dtype=float
                        )
                        > 0.5
                    )
                ),
                "no_information_reference": 0.5,
            }
        )
    return pd.DataFrame(rows)


def _paired_relation_contrasts(
    case_level: pd.DataFrame, *, iterations: int, seed: int
) -> pd.DataFrame:
    comparisons = (
        ("C1", "C2"),
        ("C3", "C4"),
        ("C1", "C3"),
        ("C2", "C4"),
        ("C1", "shuffled"),
        ("C4", "random_mean"),
        ("reconstruction", "residual"),
    )
    rows: list[dict[str, object]] = []
    for (cohort, subset, budget, metric), block in case_level.groupby(
        ["cohort", "subset", "feature_budget", "metric"], sort=False
    ):
        for left_code, right_code in comparisons:
            left = block[block["controller_code"].eq(left_code)]
            right = block[block["controller_code"].eq(right_code)]
            if not len(left) or not len(right):
                continue
            columns = [
                "case_id",
                "global_cluster_id",
                "within_case_pairwise_superiority",
            ]
            if (
                "semantic_component_id" in block.columns
                and block["semantic_component_id"].notna().all()
            ):
                columns.append("semantic_component_id")
            paired = left[columns].merge(
                right[columns],
                on=[
                    column
                    for column in columns
                    if column != "within_case_pairwise_superiority"
                ],
                suffixes=("_left", "_right"),
                validate="one_to_one",
            )
            paired["difference"] = (
                paired["within_case_pairwise_superiority_left"]
                - paired["within_case_pairwise_superiority_right"]
            )
            cluster_column = _bootstrap_cluster_column(paired)
            result = _bootstrap_mean(
                paired,
                "difference",
                cluster_column,
                iterations=iterations,
                seed=_stable_seed(
                    seed,
                    cohort,
                    subset,
                    budget,
                    metric,
                    left_code,
                    right_code,
                ),
            )
            rows.append(
                {
                    "cohort": cohort,
                    "subset": subset,
                    "feature_budget": budget,
                    "metric": metric,
                    "comparison": f"{left_code}_minus_{right_code}",
                    **result,
                    "bootstrap_unit": cluster_column,
                }
            )
    return pd.DataFrame(rows)


def _channel_metrics(
    raw: np.ndarray, features: np.ndarray, decoder: np.ndarray
) -> dict[str, np.ndarray]:
    raw64 = np.asarray(raw, dtype=np.float64)
    reconstruction = np.asarray(features, dtype=np.float64) @ np.asarray(
        decoder, dtype=np.float64
    ).T
    residual = raw64 - reconstruction
    raw_norm = np.linalg.norm(raw64, axis=1)
    reconstruction_norm = np.linalg.norm(reconstruction, axis=1)
    residual_norm = np.linalg.norm(residual, axis=1)
    raw_squared = np.square(raw_norm)
    closure = np.linalg.norm(raw64 - reconstruction - residual, axis=1)
    safe = np.maximum(raw_norm, 1e-12)
    safe_squared = np.maximum(raw_squared, 1e-24)
    return {
        "raw_norm": raw_norm,
        "reconstruction_norm": reconstruction_norm,
        "residual_norm": residual_norm,
        "reconstruction_relative_l2": reconstruction_norm / safe,
        "residual_relative_l2": residual_norm / safe,
        "reconstruction_squared_norm_fraction": (
            np.square(reconstruction_norm) / safe_squared
        ),
        "residual_squared_norm_fraction": (
            np.square(residual_norm) / safe_squared
        ),
        "reconstruction_projection_on_raw": (
            np.sum(reconstruction * raw64, axis=1) / safe_squared
        ),
        "residual_projection_on_raw": (
            np.sum(residual * raw64, axis=1) / safe_squared
        ),
        "closure_error": closure,
    }


def _channel_accounting_cohort(
    *,
    cohort: str,
    site_checkpoint: DeltaCheckpoint,
    site_cases: pd.DataFrame,
    site_mask: np.ndarray,
    candidate_checkpoint: DeltaCheckpoint,
    candidate_index: pd.DataFrame,
    decoder: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    selected_cases = site_cases.loc[site_mask].copy().reset_index()
    selected_ids = set(selected_cases["case_id"].astype(str))
    candidate_selected = candidate_index[
        candidate_index["case_id"].astype(str).isin(selected_ids)
    ].copy()
    candidate_rows = candidate_selected.index.to_numpy(dtype=np.int64)
    candidate_selected = candidate_selected.reset_index(drop=True)
    subsets = _candidate_subsets(candidate_selected)
    site_metrics = _channel_metrics(
        site_checkpoint.raw[selected_cases["index"].to_numpy(dtype=int)],
        site_checkpoint.features[selected_cases["index"].to_numpy(dtype=int)],
        decoder,
    )
    candidate_metrics = _channel_metrics(
        candidate_checkpoint.raw[candidate_rows],
        candidate_checkpoint.features[candidate_rows],
        decoder,
    )
    rows: list[dict[str, object]] = []
    relation_rows: list[dict[str, object]] = []
    for row_index, case in selected_cases.iterrows():
        case_id = str(case["case_id"])
        site_row = {
            "cohort": cohort,
            "observation_type": "site",
            "case_id": case_id,
            "candidate_id": "",
            "global_cluster_id": str(case["global_cluster_id"]),
        }
        if "semantic_component_id" in selected_cases.columns:
            site_row["semantic_component_id"] = str(
                case["semantic_component_id"]
            )
        site_row.update(
            {name: float(values[row_index]) for name, values in site_metrics.items()}
        )
        rows.append(site_row)
        for metric in CHANNEL_METRICS:
            for subset, by_case in subsets.items():
                if case_id not in by_case:
                    continue
                values = candidate_metrics[metric][by_case[case_id]]
                relation_rows.append(
                    {
                        "cohort": cohort,
                        "subset": subset,
                        "case_id": case_id,
                        "global_cluster_id": str(case["global_cluster_id"]),
                        "metric": metric,
                        "candidate_count": int(len(values)),
                        "within_case_pairwise_superiority": _superiority(
                            float(site_metrics[metric][row_index]), values
                        ),
                        "site_value": float(site_metrics[metric][row_index]),
                        "candidate_median": float(np.median(values)),
                        **(
                            {
                                "semantic_component_id": str(
                                    case["semantic_component_id"]
                                )
                            }
                            if "semantic_component_id"
                            in selected_cases.columns
                            else {}
                        ),
                    }
                )
    for candidate_row, candidate in candidate_selected.iterrows():
        row = {
            "cohort": cohort,
            "observation_type": "candidate",
            "case_id": str(candidate["case_id"]),
            "candidate_id": str(
                candidate.get("candidate_id", candidate["variant_id"])
            ),
            "global_cluster_id": str(candidate.get("global_cluster_id", "")),
        }
        if "semantic_component_id" in candidate_selected.columns:
            row["semantic_component_id"] = str(
                candidate["semantic_component_id"]
            )
        row.update(
            {
                name: float(values[candidate_row])
                for name, values in candidate_metrics.items()
            }
        )
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(relation_rows)


def _summarize_channel_relations(
    case_level: pd.DataFrame, *, iterations: int, seed: int
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for key, group in case_level.groupby(
        ["cohort", "subset", "metric"], sort=False
    ):
        cluster_column = _bootstrap_cluster_column(group)
        result = _bootstrap_mean(
            group,
            "within_case_pairwise_superiority",
            cluster_column,
            iterations=iterations,
            seed=_stable_seed(seed, *key),
        )
        rows.append(
            {
                "cohort": key[0],
                "subset": key[1],
                "metric": key[2],
                **result,
                "bootstrap_unit": cluster_column,
                "no_information_reference": 0.5,
            }
        )
    return pd.DataFrame(rows)


def _load_causal_metrics(
    paths: tuple[Path, ...],
    *,
    budgets: tuple[int, ...],
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for supplied in paths:
        path = supplied / "controller_summary.tsv" if supplied.is_dir() else supplied
        if not path.is_file():
            raise FileNotFoundError(f"Missing B3M controller summary: {path}")
        frame = pd.read_csv(path, sep="\t", low_memory=False)
        frame["source_path"] = str(path)
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    required = (
        "cohort",
        "controller",
        "feature_budget",
        "execution_rank",
        "input_family",
        "output_family",
        "negative_control",
        "metric",
        "mean",
        "ci_low",
        "ci_high",
        "cases",
        "clusters",
    )
    _require_columns(data, required, label="B3M controller summary")
    data = data[
        data["controller"].isin(CORE_CONTROLLER_CODES)
        & data["feature_budget"].isin(budgets)
    ].copy()
    data["controller_code"] = data["controller"].map(CORE_CONTROLLER_CODES)
    if data.duplicated(["cohort", "controller", "feature_budget", "metric"]).any():
        raise ValueError("B3M summaries contain duplicate controller metrics")
    expected_codes = set(CORE_CONTROLLER_CODES.values())
    for cohort in sorted(data["cohort"].astype(str).unique()):
        for budget in budgets:
            present = set(
                data[
                    data["cohort"].astype(str).eq(cohort)
                    & data["feature_budget"].eq(budget)
                    & data["metric"].eq(PRIMARY_CAUSAL_METRIC)
                ]["controller_code"]
            )
            missing = expected_codes - present
            if missing:
                raise ValueError(
                    f"B3M {cohort}/k{budget} lacks primary causal metrics "
                    f"for {sorted(missing)}"
                )
    return data.reset_index(drop=True)


def _causal_semantic_join(
    causal: pd.DataFrame, relation_summary: pd.DataFrame
) -> pd.DataFrame:
    semantic = relation_summary[
        relation_summary["controller_code"].isin(
            set(CORE_CONTROLLER_CODES.values())
        )
    ].copy()
    semantic = semantic.rename(
        columns={
            "metric": "relation_metric",
            "mean": "relation_mean_superiority",
            "median": "relation_median_superiority",
            "ci_low": "relation_ci_low",
            "ci_high": "relation_ci_high",
            "cases": "relation_cases",
            "clusters": "relation_clusters",
        }
    )
    causal = causal.rename(
        columns={
            "metric": "causal_metric",
            "mean": "causal_mean",
            "ci_low": "causal_ci_low",
            "ci_high": "causal_ci_high",
            "cases": "causal_cases",
            "clusters": "causal_clusters",
        }
    )
    joined = causal.merge(
        semantic[
            [
                "cohort",
                "subset",
                "controller",
                "controller_code",
                "feature_budget",
                "relation_metric",
                "relation_mean_superiority",
                "relation_median_superiority",
                "relation_ci_low",
                "relation_ci_high",
                "relation_cases",
                "relation_clusters",
                "bootstrap_unit",
                "no_information_reference",
            ]
        ],
        on=[
            "cohort",
            "controller",
            "controller_code",
            "feature_budget",
        ],
        how="left",
        validate="many_to_many",
    )
    if joined["relation_mean_superiority"].isna().any():
        missing = joined.loc[
            joined["relation_mean_superiority"].isna(),
            ["cohort", "controller_code", "feature_budget"],
        ].drop_duplicates()
        raise ValueError(
            "Causal rows lack relational results: "
            f"{missing.to_dict(orient='records')}"
        )
    return joined


def _component_concentration(
    site_values: pd.DataFrame,
    *,
    concentration_columns: tuple[str, ...],
    require_concentration: bool,
) -> tuple[pd.DataFrame, dict[str, object]]:
    rows: list[dict[str, object]] = []
    available_by_cohort: dict[str, list[str]] = {}
    for cohort, cohort_frame in site_values.groupby("cohort", sort=False):
        available = [
            column
            for column in concentration_columns
            if column in cohort_frame.columns
            and cohort_frame[column].notna().all()
            and cohort_frame[column].astype(str).str.len().gt(0).all()
        ]
        available_by_cohort[str(cohort)] = available
        for column in available:
            dimensions = [
                "controller",
                "controller_code",
                "feature_budget",
                "metric",
            ]
            for key, group in cohort_frame.groupby(dimensions, sort=False):
                values = np.clip(group["site_value"].to_numpy(float), 0.0, None)
                if values.sum() <= 0:
                    continue
                weighted = pd.DataFrame(
                    {
                        "component": group[column].astype(str).to_numpy(),
                        "mass": values / values.sum(),
                    }
                ).groupby("component", as_index=False)["mass"].sum()
                mass = weighted["mass"].to_numpy(float)
                counts = (
                    group[column].astype(str).value_counts(normalize=True).to_numpy()
                )
                entropy = float(-np.sum(mass * np.log(mass + 1e-300)))
                normalized_entropy = (
                    entropy / math.log(len(mass)) if len(mass) > 1 else 0.0
                )
                hhi = float(np.sum(np.square(mass)))
                baseline_hhi = float(np.sum(np.square(counts)))
                rows.append(
                    {
                        "cohort": cohort,
                        "controller": key[0],
                        "controller_code": key[1],
                        "feature_budget": key[2],
                        "metric": key[3],
                        "component_column": column,
                        "cases": int(len(group)),
                        "components": int(len(mass)),
                        "dominant_component_mass": float(mass.max()),
                        "normalized_entropy": normalized_entropy,
                        "effective_component_count": float(np.exp(entropy)),
                        "response_hhi": hhi,
                        "case_distribution_hhi": baseline_hhi,
                        "hhi_lift": hhi - baseline_hhi,
                    }
                )
    if require_concentration:
        observed_columns = {
            column
            for available in available_by_cohort.values()
            for column in available
        }
        missing = set(concentration_columns) - observed_columns
        if missing:
            raise ValueError(
                "Requested concentration axes lack complete labels in every "
                f"cohort where they could be evaluated: {sorted(missing)}"
            )
    return pd.DataFrame(rows), {
        "requested_columns": list(concentration_columns),
        "available_by_cohort": available_by_cohort,
        "status": "available" if rows else "unavailable",
    }


def analyze(
    *,
    b3a_checkpoint_path: Path,
    b3a_cases_path: Path,
    development_candidate_checkpoint_path: Path,
    development_candidate_index_path: Path,
    frozen_site_checkpoint_path: Path,
    frozen_cases_path: Path,
    frozen_candidate_checkpoint_path: Path,
    frozen_candidate_index_path: Path,
    b3m_controller_summaries: tuple[Path, ...],
    group_file: Path,
    decoder_path: Path,
    output_dir: Path,
    budgets: tuple[int, ...] = (16, 32),
    execution_rank: int = 8,
    random_seeds: tuple[int, ...] = tuple(range(10)),
    bootstrap_iterations: int = 10_000,
    seed: int = 20260729,
    concentration_columns: tuple[str, ...] = ("semantic_component_id",),
    require_concentration: bool = False,
) -> dict[str, object]:
    _require_new_output_dir(output_dir)
    if tuple(sorted(set(budgets))) != budgets or any(budget < 1 for budget in budgets):
        raise ValueError("budgets must be unique, positive, and sorted")
    if len(set(random_seeds)) != len(random_seeds) or not random_seeds:
        raise ValueError("random_seeds must be non-empty and unique")
    if execution_rank < 1 or bootstrap_iterations < 100:
        raise ValueError("execution_rank must be positive; bootstrap >= 100")

    decoder = _load_decoder(decoder_path)
    b3a = _load_checkpoint(b3a_checkpoint_path, label="B3A")
    b3a_cases = pd.read_csv(b3a_cases_path, sep="\t", low_memory=False)
    _validate_site_checkpoint(b3a, b3a_cases, label="B3A")
    if b3a.split is None:
        raise ValueError("B3A checkpoint must include its frozen split")
    split = b3a.split
    if set(split) != {"train", "test"}:
        raise ValueError(f"B3A split must be train/test, observed {set(split)}")
    train_mask = split == "train"
    test_mask = split == "test"
    if len(np.unique(b3a_cases.loc[train_mask, "global_cluster_id"])) < 2:
        raise ValueError("B3A training set needs at least two sequence clusters")

    development_candidates = _load_checkpoint(
        development_candidate_checkpoint_path,
        label="development candidates",
    )
    development_index = pd.read_csv(
        development_candidate_index_path, sep="\t", low_memory=False
    )
    _validate_candidate_checkpoint(
        development_candidates,
        development_index,
        b3a_cases,
        label="development",
    )

    frozen = _load_checkpoint(
        frozen_site_checkpoint_path, label="frozen site"
    )
    frozen_cases = pd.read_csv(frozen_cases_path, sep="\t", low_memory=False)
    _validate_site_checkpoint(frozen, frozen_cases, label="frozen")
    frozen_mask = _primary_mask(frozen_cases)
    if not frozen_mask.any():
        raise ValueError("Frozen primary cohort is empty")
    development_case_ids = set(b3a_cases["case_id"].astype(str))
    frozen_primary_ids = set(
        frozen_cases.loc[frozen_mask, "case_id"].astype(str)
    )
    if development_case_ids & frozen_primary_ids:
        raise ValueError("Frozen primary cases overlap B3A development cases")
    development_clusters = set(
        b3a_cases["global_cluster_id"].astype(str)
    )
    frozen_clusters = set(
        frozen_cases.loc[frozen_mask, "global_cluster_id"].astype(str)
    )
    if development_clusters & frozen_clusters:
        raise ValueError("Frozen primary clusters overlap B3A development")

    frozen_candidates = _load_checkpoint(
        frozen_candidate_checkpoint_path,
        label="frozen candidates",
    )
    frozen_index = pd.read_csv(
        frozen_candidate_index_path, sep="\t", low_memory=False
    )
    _validate_candidate_checkpoint(
        frozen_candidates,
        frozen_index,
        frozen_cases,
        label="frozen",
    )

    if b3a.raw.shape[1] != frozen.raw.shape[1]:
        raise ValueError("Development and frozen hidden dimensions differ")
    if b3a.features.shape[1] != frozen.features.shape[1]:
        raise ValueError("Development and frozen feature dimensions differ")
    if decoder.shape != (b3a.raw.shape[1], b3a.features.shape[1]):
        raise ValueError(
            "Decoder shape must be hidden_dimension x feature_dimension; "
            f"observed {decoder.shape}, expected "
            f"{(b3a.raw.shape[1], b3a.features.shape[1])}"
        )
    for label, checkpoint in (
        ("development candidates", development_candidates),
        ("frozen candidates", frozen_candidates),
    ):
        if checkpoint.raw.shape[1] != b3a.raw.shape[1]:
            raise ValueError(f"{label} hidden dimension differs from B3A")
        if checkpoint.features.shape[1] != b3a.features.shape[1]:
            raise ValueError(f"{label} feature dimension differs from B3A")

    groups = _parse_groups(group_file, budgets)
    controllers, controller_models = _fit_controllers(
        raw=b3a.raw,
        features=b3a.features,
        cases=b3a_cases,
        train_mask=train_mask,
        groups=groups,
        decoder=decoder,
        budgets=budgets,
        execution_rank=execution_rank,
        random_seeds=random_seeds,
        seed=seed,
    )
    development_relation, development_sites = _evaluate_relation_cohort(
        cohort="development",
        site_checkpoint=b3a,
        site_cases=b3a_cases,
        site_mask=test_mask,
        candidate_checkpoint=development_candidates,
        candidate_index=development_index,
        controllers=controllers,
        concentration_columns=concentration_columns,
    )
    frozen_relation, frozen_sites = _evaluate_relation_cohort(
        cohort="confirmation",
        site_checkpoint=frozen,
        site_cases=frozen_cases,
        site_mask=frozen_mask,
        candidate_checkpoint=frozen_candidates,
        candidate_index=frozen_index,
        controllers=controllers,
        concentration_columns=concentration_columns,
    )
    relation_case = pd.concat(
        [development_relation, frozen_relation], ignore_index=True
    )
    relation_summary = _summarize_relations(
        relation_case,
        iterations=bootstrap_iterations,
        seed=seed,
    )
    relation_contrasts = _paired_relation_contrasts(
        relation_case,
        iterations=bootstrap_iterations,
        seed=seed + 100_000,
    )

    development_channel, development_channel_relation = (
        _channel_accounting_cohort(
            cohort="development",
            site_checkpoint=b3a,
            site_cases=b3a_cases,
            site_mask=test_mask,
            candidate_checkpoint=development_candidates,
            candidate_index=development_index,
            decoder=decoder,
        )
    )
    frozen_channel, frozen_channel_relation = _channel_accounting_cohort(
        cohort="confirmation",
        site_checkpoint=frozen,
        site_cases=frozen_cases,
        site_mask=frozen_mask,
        candidate_checkpoint=frozen_candidates,
        candidate_index=frozen_index,
        decoder=decoder,
    )
    channel_accounting = pd.concat(
        [development_channel, frozen_channel], ignore_index=True
    )
    channel_relation = pd.concat(
        [development_channel_relation, frozen_channel_relation],
        ignore_index=True,
    )
    channel_summary = _summarize_channel_relations(
        channel_relation,
        iterations=bootstrap_iterations,
        seed=seed + 200_000,
    )
    closure_max = float(channel_accounting["closure_error"].max())
    if closure_max > 1e-8:
        raise ValueError(
            f"Reconstruction + residual closure failed: {closure_max}"
        )

    causal_metrics = _load_causal_metrics(
        b3m_controller_summaries, budgets=budgets
    )
    causal_semantic_join = _causal_semantic_join(
        causal_metrics, relation_summary
    )
    site_values = pd.concat(
        [development_sites, frozen_sites], ignore_index=True, sort=False
    )
    concentration, concentration_report = _component_concentration(
        site_values,
        concentration_columns=concentration_columns,
        require_concentration=require_concentration,
    )

    outputs = {
        "controller_models.tsv": controller_models,
        "target_causal_metrics.tsv": causal_metrics,
        "relation_case_metrics.tsv": relation_case,
        "relation_summary.tsv": relation_summary,
        "relation_paired_contrasts.tsv": relation_contrasts,
        "causal_semantic_isolation_join.tsv": causal_semantic_join,
        "channel_accounting.tsv": channel_accounting,
        "channel_relation_case_metrics.tsv": channel_relation,
        "channel_summary.tsv": channel_summary,
        "component_concentration.tsv": concentration,
    }
    for filename, frame in outputs.items():
        frame.to_csv(output_dir / filename, sep="\t", index=False)

    input_paths = {
        "b3a_checkpoint": b3a_checkpoint_path,
        "b3a_cases": b3a_cases_path,
        "development_candidate_checkpoint": (
            development_candidate_checkpoint_path
        ),
        "development_candidate_index": development_candidate_index_path,
        "frozen_site_checkpoint": frozen_site_checkpoint_path,
        "frozen_cases": frozen_cases_path,
        "frozen_candidate_checkpoint": frozen_candidate_checkpoint_path,
        "frozen_candidate_index": frozen_candidate_index_path,
        "group_file": group_file,
        "decoder": decoder_path,
    }
    report: dict[str, object] = {
        "status": "completed",
        "scope": "A2 causal-semantic-isolation offline audit",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "scientific_question": (
            "Do controller coordinates that causally alter masked donor "
            "completion also respond preferentially to relational site "
            "corruptions rather than matched non-site corruptions, and how do "
            "SAE reconstruction and residual channels contribute?"
        ),
        "parameters": {
            "budgets": list(budgets),
            "execution_rank": execution_rank,
            "random_seeds": list(random_seeds),
            "bootstrap_iterations": bootstrap_iterations,
            "seed": seed,
            "cpu_thread_defaults": {
                name: os.environ.get(name)
                for name in (
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                )
            },
        },
        "counts": {
            "b3a_train_cases": int(train_mask.sum()),
            "development_heldout_cases": int(test_mask.sum()),
            "frozen_primary_cases": int(frozen_mask.sum()),
            "development_candidates": int(
                development_index["case_id"]
                .astype(str)
                .isin(set(b3a_cases.loc[test_mask, "case_id"].astype(str)))
                .sum()
            ),
            "frozen_primary_candidates": int(
                frozen_index["case_id"]
                .astype(str)
                .isin(frozen_primary_ids)
                .sum()
            ),
            "fitted_controllers": int(len(controllers)),
            "relation_case_rows": int(len(relation_case)),
            "causal_semantic_join_rows": int(len(causal_semantic_join)),
        },
        "checks": {
            "development_frozen_case_overlap": 0,
            "development_frozen_cluster_overlap": 0,
            "max_channel_closure_error": closure_max,
            "finite_relation_superiority": bool(
                np.isfinite(
                    relation_case[
                        "within_case_pairwise_superiority"
                    ].to_numpy(float)
                ).all()
            ),
            "primary_causal_metric": PRIMARY_CAUSAL_METRIC,
        },
        "metric_definitions": {
            "coordinate_trigger_norm": (
                "Root-mean-square input coordinate magnitude after scaling by "
                "the B3M training-set second moment used by its ridge map."
            ),
            "predicted_vector_norm": (
                "L2 norm of the controller-emitted hidden-state vector; output "
                "bases are orthonormal, so this equals coordinate-vector norm."
            ),
            "within_case_pairwise_superiority": (
                "Fraction of matched non-site candidates below the site value, "
                "with ties worth one half; 0.5 is the no-ranking reference."
            ),
        },
        "concentration": concentration_report,
        "boundaries": {
            "semantic_scope": (
                "The test distinguishes observed same-site partner corruption "
                "from matched non-site corruption. It does not establish metal "
                "affinity, selectivity, or direct-donor localization."
            ),
            "causal_scope": (
                "Causal efficacy is imported from frozen B3M exact patching. "
                "Offline vector norms are not treated as causal effects."
            ),
            "controller_refit": (
                "All maps are deterministically re-fitted on the frozen B3A "
                "training split; development test and frozen primary cases are "
                "never used for fitting or coordinate scaling."
            ),
            "pareto_interpretation": (
                "Causal progress, endpoint-distribution damage, relational "
                "superiority, and concentration remain separate axes. The "
                "joined table supports Pareto comparison; it does not collapse "
                "them into an unvalidated scalar score."
            ),
            "channel_energy": (
                "Reconstruction and residual are an exact additive state "
                "decomposition but are not orthogonal. Their squared-norm "
                "fractions need not sum to one and must not be interpreted as "
                "an ANOVA-style variance partition."
            ),
            "control_norm": (
                "B3D/B3F candidate deltas are retained at their natural "
                "magnitudes for relational detection. Coordinate-trigger and "
                "predicted-vector norms are reported rather than silently "
                "rescaled. A norm-matched same-protein causal control must be "
                "generated by exact patching and cannot be inferred offline."
            ),
        },
        "inputs": {
            name: {"path": str(path), "sha256": _sha256(path)}
            for name, path in input_paths.items()
        }
        | {
            "b3m_controller_summaries": [
                {
                    "path": str(path),
                    "sha256": _sha256(
                        path / "controller_summary.tsv"
                        if path.is_dir()
                        else path
                    ),
                }
                for path in b3m_controller_summaries
            ]
        },
        "output_files": [*outputs, "analysis_report.json"],
    }
    (output_dir / "analysis_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b3a-checkpoint", type=Path, required=True)
    parser.add_argument("--b3a-cases", type=Path, required=True)
    parser.add_argument(
        "--development-candidate-checkpoint", type=Path, required=True
    )
    parser.add_argument(
        "--development-candidate-index", type=Path, required=True
    )
    parser.add_argument(
        "--frozen-site-checkpoint", type=Path, required=True
    )
    parser.add_argument("--frozen-cases", type=Path, required=True)
    parser.add_argument(
        "--frozen-candidate-checkpoint", type=Path, required=True
    )
    parser.add_argument(
        "--frozen-candidate-index", type=Path, required=True
    )
    parser.add_argument(
        "--b3m-controller-summary",
        nargs="+",
        type=Path,
        required=True,
        help="One or more controller_summary.tsv files or analysis directories.",
    )
    parser.add_argument("--group-file", type=Path, required=True)
    parser.add_argument("--decoder", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--budgets", nargs="+", type=int, default=[16, 32])
    parser.add_argument("--execution-rank", type=int, default=8)
    parser.add_argument(
        "--random-seeds", nargs="+", type=int, default=list(range(10))
    )
    parser.add_argument("--bootstrap-iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260729)
    parser.add_argument(
        "--concentration-columns",
        nargs="+",
        default=["semantic_component_id"],
    )
    parser.add_argument("--require-concentration", action="store_true")
    args = parser.parse_args()
    report = analyze(
        b3a_checkpoint_path=args.b3a_checkpoint,
        b3a_cases_path=args.b3a_cases,
        development_candidate_checkpoint_path=(
            args.development_candidate_checkpoint
        ),
        development_candidate_index_path=args.development_candidate_index,
        frozen_site_checkpoint_path=args.frozen_site_checkpoint,
        frozen_cases_path=args.frozen_cases,
        frozen_candidate_checkpoint_path=args.frozen_candidate_checkpoint,
        frozen_candidate_index_path=args.frozen_candidate_index,
        b3m_controller_summaries=tuple(args.b3m_controller_summary),
        group_file=args.group_file,
        decoder_path=args.decoder,
        output_dir=args.output_dir,
        budgets=tuple(args.budgets),
        execution_rank=args.execution_rank,
        random_seeds=tuple(args.random_seeds),
        bootstrap_iterations=args.bootstrap_iterations,
        seed=args.seed,
        concentration_columns=tuple(args.concentration_columns),
        require_concentration=args.require_concentration,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
