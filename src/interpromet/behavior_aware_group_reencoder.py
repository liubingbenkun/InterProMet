from __future__ import annotations

from dataclasses import dataclass

import numpy as np

@dataclass(frozen=True)
class GroupReencoder:
    """A zero-intercept weighted ridge map from SAE deltas to group coordinates."""

    scale: np.ndarray
    coefficient: np.ndarray
    alpha: float
    cv_normalized_mse: float
    train_normalized_mse: float

    def predict(self, feature_delta: np.ndarray) -> np.ndarray:
        values = np.asarray(feature_delta, dtype=np.float64)
        return ((values / self.scale) @ self.coefficient).astype(np.float32)

def _validate_xyw(
    x: np.ndarray, y: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("x and y must be two-dimensional")
    if len(x) != len(y) or len(x) != len(weights):
        raise ValueError("x, y, and weights must have the same row count")
    if not len(x) or x.shape[1] == 0 or y.shape[1] == 0:
        raise ValueError("x and y must be non-empty")
    if np.any(~np.isfinite(x)) or np.any(~np.isfinite(y)):
        raise ValueError("x and y must be finite")
    if np.any(~np.isfinite(weights)) or np.any(weights <= 0):
        raise ValueError("weights must be finite and positive")
    return x, y, weights

def weighted_normalized_mse(
    observed: np.ndarray,
    expected: np.ndarray,
    weights: np.ndarray,
) -> float:
    """Weighted MSE divided by the zero-prediction error."""
    observed = np.asarray(observed, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    numerator = float(np.sum(weights[:, None] * np.square(observed - expected)))
    denominator = float(np.sum(weights[:, None] * np.square(expected)))
    return numerator / denominator if denominator > 0 else np.nan

def _fit_fixed_alpha(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    weighted_second_moment = np.average(np.square(x), axis=0, weights=weights)
    scale = np.sqrt(weighted_second_moment)
    scale = np.where(scale > 1e-8, scale, 1.0)
    standardized = x / scale
    root_weight = np.sqrt(weights)[:, None]
    xw = standardized * root_weight
    yw = y * root_weight
    gram = xw.T @ xw
    rhs = xw.T @ yw
    regularized = gram + float(alpha) * np.eye(gram.shape[0], dtype=np.float64)
    try:
        coefficient = np.linalg.solve(regularized, rhs)
    except np.linalg.LinAlgError:
        coefficient = np.linalg.pinv(regularized, rcond=1e-10) @ rhs
    return scale, coefficient

def fit_group_reencoder(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    group_ids: np.ndarray,
    *,
    alphas: tuple[float, ...] = (0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
    folds: int = 5,
) -> GroupReencoder:
    """Select ridge strength by deterministic group-fold cross-validation."""
    x, y, weights = _validate_xyw(x, y, weights)
    group_ids = np.asarray(group_ids).astype(str)
    if len(group_ids) != len(x):
        raise ValueError("group_ids must have one value per row")
    unique_groups = np.unique(group_ids)
    if len(unique_groups) < 2:
        raise ValueError("at least two groups are required")
    folds = min(int(folds), len(unique_groups))
    if folds < 2:
        raise ValueError("folds must be at least two")
    fold_by_group = {group: index % folds for index, group in enumerate(unique_groups)}
    fold_id = np.asarray([fold_by_group[group] for group in group_ids], dtype=np.int64)

    alpha_scores: list[float] = []
    for alpha in alphas:
        predictions = np.zeros_like(y)
        for fold in range(folds):
            validation = fold_id == fold
            training = ~validation
            scale, coefficient = _fit_fixed_alpha(
                x[training], y[training], weights[training], float(alpha)
            )
            predictions[validation] = (x[validation] / scale) @ coefficient
        alpha_scores.append(weighted_normalized_mse(predictions, y, weights))
    best_index = int(np.nanargmin(np.asarray(alpha_scores, dtype=float)))
    best_alpha = float(alphas[best_index])
    scale, coefficient = _fit_fixed_alpha(x, y, weights, best_alpha)
    train_prediction = (x / scale) @ coefficient
    return GroupReencoder(
        scale=scale.astype(np.float32),
        coefficient=coefficient.astype(np.float32),
        alpha=best_alpha,
        cv_normalized_mse=float(alpha_scores[best_index]),
        train_normalized_mse=weighted_normalized_mse(train_prediction, y, weights),
    )

def coordinate_to_hidden(coordinates: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Map one or more low-rank coordinates back to hidden-state differences."""
    coordinates = np.asarray(coordinates, dtype=np.float64)
    basis = np.asarray(basis, dtype=np.float64)
    if coordinates.ndim == 1:
        return (basis @ coordinates).astype(np.float32)
    if coordinates.ndim == 2:
        return (coordinates @ basis.T).astype(np.float32)
    raise ValueError("coordinates must be one- or two-dimensional")
