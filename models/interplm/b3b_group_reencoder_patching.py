from __future__ import annotations

from pathlib import Path

import pandas as pd

import torch

DONOR_TOKENS = tuple("CDEH")

STANDARD_AA = tuple("ACDEFGHIKLMNPQRSTVWY")

def _require_new_output_dir(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {path}")
    path.mkdir(parents=True, exist_ok=True)

def _conditional_tv(
    logits_a: torch.Tensor, logits_b: torch.Tensor, token_ids: torch.Tensor
) -> torch.Tensor:
    """Total variation between distributions normalized within selected tokens."""
    pa = torch.softmax(logits_a.float().index_select(1, token_ids), dim=1)
    pb = torch.softmax(logits_b.float().index_select(1, token_ids), dim=1)
    return 0.5 * torch.sum(torch.abs(pa - pb), dim=1)

def _conditional_probabilities(
    logits: torch.Tensor, token_ids: torch.Tensor
) -> torch.Tensor:
    """Probability distribution normalized within selected tokens."""
    return torch.softmax(logits.float().index_select(1, token_ids), dim=1)

def _delta_geometry(
    patched_probabilities: torch.Tensor,
    baseline_probabilities: torch.Tensor,
    clean_probabilities: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Alignment, projection and off-axis energy of patch-induced output change."""
    patch_delta = patched_probabilities - baseline_probabilities
    clean_delta = clean_probabilities - baseline_probabilities
    clean_squared_norm = torch.sum(clean_delta.square(), dim=1)
    patch_norm = torch.linalg.vector_norm(patch_delta, dim=1)
    clean_norm = torch.sqrt(clean_squared_norm)
    cosine = torch.sum(patch_delta * clean_delta, dim=1) / (
        patch_norm * clean_norm
    ).clamp_min(1e-12)
    projection = torch.sum(patch_delta * clean_delta, dim=1) / clean_squared_norm.clamp_min(
        1e-12
    )
    off_axis = torch.linalg.vector_norm(
        patch_delta - projection.unsqueeze(1) * clean_delta,
        dim=1,
    )
    valid = (patch_norm > 1e-12) & (clean_norm > 1e-12)
    cosine = torch.where(valid, cosine, torch.full_like(cosine, float("nan")))
    projection = torch.where(
        clean_norm > 1e-12,
        projection,
        torch.full_like(projection, float("nan")),
    )
    return cosine, projection, off_axis

def _log_probability(
    logits: torch.Tensor, target_position: int, token_ids: torch.Tensor
) -> torch.Tensor:
    selected = torch.log_softmax(logits[:, target_position, :].float(), dim=-1)
    selected = selected.index_select(1, token_ids)
    return torch.logsumexp(selected, dim=1)

def _load_case_inputs(
    selected_cases: Path,
    variant_manifest: Path,
    metalpdb: Path,
    corruption_condition: str,
) -> pd.DataFrame:
    cases = pd.read_csv(selected_cases, sep="\t", dtype=str, low_memory=False)
    variants = pd.read_csv(variant_manifest, sep="\t", dtype=str, low_memory=False)
    control_condition = corruption_condition.replace("site_", "control_")
    mutations = variants[
        variants["condition"].isin([corruption_condition, control_condition])
    ][["case_id", "condition", "mutations_json"]].pivot(
        index="case_id", columns="condition", values="mutations_json"
    ).reset_index()
    mutations = mutations.rename(
        columns={
            corruption_condition: "site_mutations_json",
            control_condition: "control_mutations_json",
        }
    )
    manifest = pd.read_csv(
        metalpdb,
        sep="\t",
        dtype=str,
        usecols=["canonical_site_uid", "uniprot_sequence"],
        low_memory=False,
    )
    cases = cases.merge(mutations, on="case_id", how="left", validate="one_to_one")
    cases = cases.merge(manifest, on="canonical_site_uid", how="left", validate="many_to_one")
    required = ["site_mutations_json", "control_mutations_json", "uniprot_sequence"]
    if cases[required].isna().any().any():
        raise ValueError("Missing site/control mutation or sequence data")
    return cases
