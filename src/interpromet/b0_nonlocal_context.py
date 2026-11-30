"""Build the B0 nonlocal coordination-context cohort.

Each row masks one observed direct donor (the target) and contrasts mutation of
another donor from the same canonical site with the identical mutation at a
same-residue, non-site position in the same protein.  These are model-level
controlled perturbations, not claims about biochemical loss of binding.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd


TOKEN_PATTERN = re.compile(r"^([A-Z])(\d+)$")
PRIMARY_DONORS = frozenset("CDEH")
DONOR_DISRUPTION = {"C": "S", "D": "N", "E": "Q", "H": "N"}
REQUIRED_COLUMNS = {
    "canonical_site_uid",
    "protein_target_uid",
    "uniprot_id",
    "uniprot_sequence",
    "uniprot_sequence_md5",
    "metal",
    "canonical_residue_set",
    "quality_tier",
    "global_cluster_id",
    "pdb_id",
    "main_donor_chain_auth",
}


def _stable_key(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _parse_residue_set(value: Any) -> list[tuple[str, int]]:
    residues: list[tuple[str, int]] = []
    for token in str(value or "").split():
        match = TOKEN_PATTERN.fullmatch(token)
        if match is None:
            raise ValueError(f"Unparseable canonical residue token: {token!r}")
        residues.append((match.group(1), int(match.group(2))))
    return residues


def _assign_controls(
    *,
    sequence: str,
    target_position: int,
    partners: list[tuple[str, int]],
    excluded_positions: set[int],
    local_radius: int,
) -> list[int] | None:
    """Greedily distance-match unique same-residue controls."""

    used: set[int] = set()
    controls: list[int] = []
    for residue, partner_position in sorted(
        partners, key=lambda item: (-abs(item[1] - target_position), item[1])
    ):
        partner_distance = abs(partner_position - target_position)
        candidates = [
            position
            for position, observed in enumerate(sequence, start=1)
            if observed == residue
            and position not in excluded_positions
            and position not in used
            and abs(position - target_position) > local_radius
        ]
        if not candidates:
            return None
        control = min(
            candidates,
            key=lambda position: (
                abs(abs(position - target_position) - partner_distance),
                abs(position - partner_position),
                position,
            ),
        )
        used.add(control)
        controls.append(control)
    return controls


def build_cohort(
    metalpdb_path: Path,
    output_dir: Path,
    *,
    max_sequence_length: int = 1022,
    min_partner_distance: int = 6,
    max_control_distance_error: int = 20,
    quality_tier: str = "A",
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(metalpdb_path, sep="\t", dtype=str, low_memory=False)
    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"MetalPDB manifest is missing columns: {missing}")
    if frame["canonical_site_uid"].duplicated().any():
        raise ValueError("canonical_site_uid must be unique")

    frame = frame.copy()
    frame["quality_tier_norm"] = frame["quality_tier"].fillna("").str.upper()
    frame["metal_norm"] = frame["metal"].fillna("").str.upper()
    frame["sequence_length"] = frame["uniprot_sequence"].fillna("").str.len()
    eligible = frame[
        frame["quality_tier_norm"].eq(quality_tier.upper())
        & frame["sequence_length"].le(max_sequence_length)
    ].copy()

    known_positions: dict[str, set[int]] = defaultdict(set)
    for row in frame.itertuples(index=False):
        for _, position in _parse_residue_set(row.canonical_residue_set):
            known_positions[str(row.uniprot_sequence_md5)].add(position)

    rows: list[dict[str, Any]] = []
    site_audit: list[dict[str, Any]] = []
    for site in eligible.itertuples(index=False):
        sequence = str(site.uniprot_sequence)
        donors = _parse_residue_set(site.canonical_residue_set)
        valid_donors = [
            (residue, position)
            for residue, position in donors
            if residue in PRIMARY_DONORS
            and 1 <= position <= len(sequence)
            and sequence[position - 1] == residue
        ]
        produced = 0
        for target_residue, target_position in valid_donors:
            partners = [
                (residue, position)
                for residue, position in valid_donors
                if position != target_position
                and abs(position - target_position) >= min_partner_distance
            ]
            if not partners:
                continue
            partners = sorted(
                partners,
                key=lambda item: (-abs(item[1] - target_position), item[1], item[0]),
            )
            single_partner = partners[0]
            single_controls = _assign_controls(
                sequence=sequence,
                target_position=target_position,
                partners=[single_partner],
                excluded_positions=known_positions[str(site.uniprot_sequence_md5)],
                local_radius=min_partner_distance - 1,
            )
            if single_controls is None:
                continue
            control_position = single_controls[0]
            partner_distance = abs(single_partner[1] - target_position)
            control_distance = abs(control_position - target_position)
            if abs(control_distance - partner_distance) > max_control_distance_error:
                continue

            all_controls = _assign_controls(
                sequence=sequence,
                target_position=target_position,
                partners=partners,
                excluded_positions=known_positions[str(site.uniprot_sequence_md5)],
                local_radius=min_partner_distance - 1,
            )
            case_id = "b0_" + _stable_key(
                f"{site.canonical_site_uid}|{target_position}"
            )[:16]
            rows.append(
                {
                    "case_id": case_id,
                    "canonical_site_uid": site.canonical_site_uid,
                    "protein_target_uid": site.protein_target_uid,
                    "uniprot_id": site.uniprot_id,
                    "uniprot_sequence_md5": site.uniprot_sequence_md5,
                    "global_cluster_id": site.global_cluster_id,
                    "metal": site.metal_norm,
                    "pdb_id": site.pdb_id,
                    "chain": site.main_donor_chain_auth,
                    "sequence_length": len(sequence),
                    "target_residue": target_residue,
                    "target_position": target_position,
                    "single_partner_residue": single_partner[0],
                    "single_partner_position": single_partner[1],
                    "single_partner_mutant": DONOR_DISRUPTION[single_partner[0]],
                    "single_partner_distance": partner_distance,
                    "single_control_position": control_position,
                    "single_control_distance": control_distance,
                    "single_control_distance_error": abs(
                        control_distance - partner_distance
                    ),
                    "all_partner_residues_json": json.dumps(
                        [residue for residue, _ in partners]
                    ),
                    "all_partner_positions_json": json.dumps(
                        [position for _, position in partners]
                    ),
                    "all_partner_mutants_json": json.dumps(
                        [DONOR_DISRUPTION[residue] for residue, _ in partners]
                    ),
                    "all_control_positions_json": json.dumps(all_controls or []),
                    "joint_control_available": all_controls is not None,
                    "nonlocal_partner_count": len(partners),
                }
            )
            produced += 1
        site_audit.append(
            {
                "canonical_site_uid": site.canonical_site_uid,
                "metal": site.metal_norm,
                "global_cluster_id": site.global_cluster_id,
                "sequence_length": len(sequence),
                "canonical_donor_count": len(donors),
                "valid_primary_donor_count": len(valid_donors),
                "selected_target_count": produced,
            }
        )

    cohort = pd.DataFrame(rows)
    if cohort.empty:
        raise ValueError("No B0 cases passed the cohort criteria")
    cohort = cohort.sort_values(
        ["global_cluster_id", "canonical_site_uid", "target_position"]
    ).reset_index(drop=True)
    audit = pd.DataFrame(site_audit)
    cohort.to_csv(output_dir / "b0_cases.tsv", sep="\t", index=False)
    audit.to_csv(output_dir / "site_eligibility_audit.tsv", sep="\t", index=False)

    summary = (
        cohort.groupby("metal", dropna=False)
        .agg(
            cases=("case_id", "size"),
            sites=("canonical_site_uid", "nunique"),
            proteins=("uniprot_sequence_md5", "nunique"),
            clusters=("global_cluster_id", "nunique"),
            joint_cases=("joint_control_available", "sum"),
            median_partner_distance=("single_partner_distance", "median"),
            median_control_distance_error=("single_control_distance_error", "median"),
        )
        .reset_index()
    )
    summary.to_csv(output_dir / "cohort_summary.tsv", sep="\t", index=False)
    report = {
        "status": "completed",
        "scope": "observed direct-donor, nonlocal model perturbation cohort",
        "parameters": {
            "quality_tier": quality_tier.upper(),
            "max_sequence_length": max_sequence_length,
            "min_partner_distance": min_partner_distance,
            "max_control_distance_error": max_control_distance_error,
            "primary_donor_residues": sorted(PRIMARY_DONORS),
            "donor_disruption_map": DONOR_DISRUPTION,
        },
        "counts": {
            "eligible_tier_length_sites": int(len(eligible)),
            "cases": int(len(cohort)),
            "sites": int(cohort["canonical_site_uid"].nunique()),
            "proteins": int(cohort["uniprot_sequence_md5"].nunique()),
            "clusters": int(cohort["global_cluster_id"].nunique()),
            "joint_cases": int(cohort["joint_control_available"].sum()),
        },
        "output_files": [
            "b0_cases.tsv",
            "cohort_report.json",
            "cohort_summary.tsv",
            "site_eligibility_audit.tsv",
        ],
    }
    (output_dir / "cohort_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metalpdb", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-sequence-length", type=int, default=1022)
    parser.add_argument("--min-partner-distance", type=int, default=6)
    parser.add_argument("--max-control-distance-error", type=int, default=20)
    parser.add_argument("--quality-tier", default="A")
    args = parser.parse_args()
    report = build_cohort(
        args.metalpdb,
        args.output_dir,
        max_sequence_length=args.max_sequence_length,
        min_partner_distance=args.min_partner_distance,
        max_control_distance_error=args.max_control_distance_error,
        quality_tier=args.quality_tier,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
