from __future__ import annotations

import numpy as np

def _target_basis(raw: np.ndarray, rank: int, weights: np.ndarray) -> np.ndarray:
    weighted = raw.astype(np.float64, copy=False) * np.sqrt(weights)[:, None]
    _, _, vt = np.linalg.svd(weighted, full_matrices=False)
    return vt[:rank].T.astype(np.float32)
