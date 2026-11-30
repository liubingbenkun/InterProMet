from __future__ import annotations

from pathlib import Path

import pandas as pd

def _load_confirmation_cases(
    confirmation_cases: Path,
    metalpdb: Path,
) -> pd.DataFrame:
    cases = pd.read_csv(
        confirmation_cases, sep="\t", dtype=str, low_memory=False
    )
    manifest = pd.read_csv(
        metalpdb,
        sep="\t",
        dtype=str,
        usecols=["canonical_site_uid", "uniprot_sequence"],
        low_memory=False,
    )
    if manifest["canonical_site_uid"].duplicated().any():
        raise ValueError("MetalPDB canonical_site_uid must be unique")
    cases = cases.merge(
        manifest,
        on="canonical_site_uid",
        how="left",
        validate="one_to_one",
    )
    required = [
        "site_mutations_json",
        "uniprot_sequence",
        "semantic_component_id",
        "confirmation_tier",
    ]
    if cases[required].isna().any().any():
        raise ValueError("Confirmation cohort is missing required inputs")
    return cases
