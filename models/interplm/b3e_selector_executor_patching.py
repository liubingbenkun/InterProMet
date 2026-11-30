from __future__ import annotations

import json

from pathlib import Path

import numpy as np

import pandas as pd

def _parse_groups(path: Path, names: tuple[str, ...]) -> dict[str, np.ndarray]:
    evaluation = pd.read_csv(path, sep="\t")
    groups: dict[str, np.ndarray] = {}
    for name in names:
        rows = evaluation[evaluation["group_name"].eq(name)]
        if len(rows) != 1:
            raise ValueError(f"Expected exactly one hard-group row for {name}")
        group = np.asarray(json.loads(rows.iloc[0]["features_json"]), dtype=np.int64)
        if group.ndim != 1 or len(group) < 1 or len(np.unique(group)) != len(group):
            raise ValueError(f"Invalid non-empty unique feature definition for {name}")
        groups[name] = group
    return groups
