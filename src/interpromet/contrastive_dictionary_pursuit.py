from __future__ import annotations

import numpy as np

def orthonormal_basis(matrix: np.ndarray, *, tolerance: float = 1e-8) -> np.ndarray:
    """Return a numerically stable orthonormal basis for ``matrix`` columns."""
    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("matrix must be two-dimensional")
    if values.shape[1] == 0:
        return np.zeros((values.shape[0], 0), dtype=np.float32)
    u, singular_values, _ = np.linalg.svd(values, full_matrices=False)
    if not len(singular_values) or singular_values[0] == 0:
        return np.zeros((values.shape[0], 0), dtype=np.float32)
    keep = singular_values > singular_values[0] * tolerance
    return u[:, keep].astype(np.float32)

def simultaneous_omp_order(
    decoder: np.ndarray,
    target_basis: np.ndarray,
    max_atoms: int,
    *,
    eligible: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Select decoder atoms that greedily capture a target subspace.

    Decoder columns are normalized for atom selection, so arbitrary decoder
    scaling cannot change the order.  After each selection, the residual is
    recomputed from the joint selected span rather than by subtracting the last
    atom alone.  This is simultaneous OMP when ``target_basis`` has more than
    one column.

    Returns
    -------
    order:
        Selected decoder-column indices in greedy order.
    captured_fraction:
        Fraction of target-subspace Frobenius energy captured after each atom.
    """
    dictionary = np.asarray(decoder, dtype=np.float64)
    target = orthonormal_basis(target_basis).astype(np.float64)
    if dictionary.ndim != 2 or target.ndim != 2:
        raise ValueError("decoder and target_basis must be two-dimensional")
    if dictionary.shape[0] != target.shape[0]:
        raise ValueError("decoder and target_basis must share hidden dimension")
    if target.shape[1] == 0:
        raise ValueError("target_basis has zero numerical rank")
    if max_atoms < 1:
        raise ValueError("max_atoms must be positive")

    norms = np.linalg.norm(dictionary, axis=0)
    if eligible is None:
        candidates = np.flatnonzero(norms > 0)
    else:
        candidates = np.asarray(eligible, dtype=np.int64)
        candidates = candidates[norms[candidates] > 0]
    if len(candidates) < max_atoms:
        raise ValueError("fewer eligible nonzero decoder atoms than max_atoms")

    normalized = np.zeros_like(dictionary)
    normalized[:, candidates] = dictionary[:, candidates] / norms[candidates]
    selected: list[int] = []
    captured: list[float] = []
    residual = target.copy()
    target_energy = float(np.sum(target * target))
    available = np.zeros(dictionary.shape[1], dtype=bool)
    available[candidates] = True

    for _ in range(max_atoms):
        correlations = normalized.T @ residual
        scores = np.sum(correlations * correlations, axis=1)
        scores[~available] = -np.inf
        best = int(np.argmax(scores))
        if not np.isfinite(scores[best]):
            raise RuntimeError("SOMP exhausted all eligible atoms")
        selected.append(best)
        available[best] = False
        span = orthonormal_basis(dictionary[:, selected]).astype(np.float64)
        projection = span @ (span.T @ target)
        residual = target - projection
        captured.append(float(np.sum(projection * projection) / target_energy))

    return np.asarray(selected, dtype=np.int64), np.asarray(captured, dtype=np.float64)

def composite_basis(
    decoder: np.ndarray, indices: np.ndarray, target_basis: np.ndarray
) -> np.ndarray:
    """Rotate a selected decoder span toward the target subspace."""
    selected = np.asarray(indices, dtype=np.int64)
    if selected.ndim != 1 or not len(selected):
        raise ValueError("indices must contain at least one decoder atom")
    decoder_span = orthonormal_basis(np.asarray(decoder)[:, selected])
    target = orthonormal_basis(target_basis)
    projected_target = decoder_span @ (decoder_span.T @ target)
    result = orthonormal_basis(projected_target)
    rank = min(target.shape[1], result.shape[1])
    return result[:, :rank]

def residual_expanded_composite_basis(
    decoder: np.ndarray,
    indices: np.ndarray,
    target_basis: np.ndarray,
    raw_train: np.ndarray,
    weights: np.ndarray,
    max_rank: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Expand a behavior-aligned basis with train-only residual directions.

    The first columns are the usual behavior-aligned composite basis.  Further
    columns are weighted principal directions of the raw train deltas that:

    1. lie inside the selected decoder-atom span; and
    2. remain after removing the behavior-aligned projection.

    This separates atom budget from explanation rank while keeping every
    intervention traceable to the same selected dictionary atoms.

    Returns
    -------
    basis:
        Nested orthonormal basis, with at most ``max_rank`` columns.
    selected_span:
        Full orthonormal span of the selected decoder atoms.
    cumulative_residual_fraction:
        Fraction of weighted residual energy captured by each added auxiliary
        direction.  Primary behavior-aligned columns have value zero.
    """
    selected = np.asarray(indices, dtype=np.int64)
    raw = np.asarray(raw_train, dtype=np.float64)
    row_weights = np.asarray(weights, dtype=np.float64)
    if raw.ndim != 2:
        raise ValueError("raw_train must be two-dimensional")
    if len(raw) != len(row_weights):
        raise ValueError("raw_train and weights must have the same row count")
    if np.any(~np.isfinite(raw)) or np.any(~np.isfinite(row_weights)):
        raise ValueError("raw_train and weights must be finite")
    if np.any(row_weights <= 0):
        raise ValueError("weights must be positive")
    if max_rank < 1:
        raise ValueError("max_rank must be positive")

    dictionary = np.asarray(decoder, dtype=np.float64)
    selected_span = orthonormal_basis(dictionary[:, selected]).astype(np.float64)
    if selected_span.shape[1] == 0:
        raise ValueError("selected decoder atoms have zero numerical rank")
    requested_rank = min(int(max_rank), selected_span.shape[1])
    primary = composite_basis(dictionary, selected, target_basis).astype(np.float64)
    if primary.shape[1] > requested_rank:
        primary = primary[:, :requested_rank]

    projected = raw @ selected_span @ selected_span.T
    residual = projected - raw @ primary @ primary.T
    root_weight = np.sqrt(row_weights / row_weights.sum())[:, None]
    _, _, vt = np.linalg.svd(root_weight * residual, full_matrices=False)
    auxiliary = vt.T
    if primary.shape[1]:
        auxiliary = auxiliary - primary @ (primary.T @ auxiliary)
    auxiliary = selected_span @ (selected_span.T @ auxiliary)
    auxiliary_needed = max(0, requested_rank - primary.shape[1])
    auxiliary_columns: list[np.ndarray] = []
    for column in auxiliary.T:
        vector = column.copy()
        for previous in auxiliary_columns:
            vector -= previous * float(previous @ vector)
        norm = float(np.linalg.norm(vector))
        if norm > 1e-8:
            auxiliary_columns.append(vector / norm)
        if len(auxiliary_columns) == auxiliary_needed:
            break
    auxiliary = (
        np.stack(auxiliary_columns, axis=1)
        if auxiliary_columns
        else np.zeros((dictionary.shape[0], 0), dtype=np.float64)
    )

    if auxiliary.shape[1]:
        combined = np.concatenate([primary, auxiliary], axis=1)
    else:
        combined = primary
    # Modified Gram-Schmidt preserves the leading behavior-aligned columns.
    columns: list[np.ndarray] = []
    for column in combined.T:
        vector = column.copy()
        for previous in columns:
            vector -= previous * float(previous @ vector)
        norm = float(np.linalg.norm(vector))
        if norm > 1e-8:
            columns.append(vector / norm)
    if not columns:
        raise ValueError("expanded composite basis has zero numerical rank")
    basis = np.stack(columns, axis=1)[:, :requested_rank]

    residual_energy = float(np.sum(row_weights[:, None] * np.square(residual)))
    cumulative = np.zeros(basis.shape[1], dtype=np.float64)
    primary_rank = primary.shape[1]
    if residual_energy > 0 and basis.shape[1] > primary_rank:
        for rank in range(primary_rank + 1, basis.shape[1] + 1):
            added = basis[:, primary_rank:rank]
            captured = residual @ added
            cumulative[rank - 1] = float(
                np.sum(row_weights[:, None] * np.square(captured)) / residual_energy
            )
    return (
        basis.astype(np.float32),
        selected_span.astype(np.float32),
        cumulative,
    )

def project_rows(values: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Project one vector or a matrix of row vectors into an orthonormal span."""
    rows = np.asarray(values, dtype=np.float64)
    q = orthonormal_basis(basis).astype(np.float64)
    if rows.ndim == 1:
        return (q @ (q.T @ rows)).astype(np.float32)
    if rows.ndim == 2:
        return (rows @ q @ q.T).astype(np.float32)
    raise ValueError("values must be one- or two-dimensional")
