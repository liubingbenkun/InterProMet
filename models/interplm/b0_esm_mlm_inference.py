"""Run ESM-2 masked-donor completion for B0 controlled perturbations."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, EsmForMaskedLM

from src.interpromet.e1_inference_inputs import sha256_file


CASE_COLUMNS = {
    "case_id",
    "canonical_site_uid",
    "uniprot_sequence_md5",
    "global_cluster_id",
    "metal",
    "target_residue",
    "target_position",
    "single_partner_residue",
    "single_partner_position",
    "single_partner_mutant",
    "single_control_position",
    "all_partner_residues_json",
    "all_partner_positions_json",
    "all_partner_mutants_json",
    "all_control_positions_json",
    "joint_control_available",
    "nonlocal_partner_count",
}
MANIFEST_COLUMNS = {
    "canonical_site_uid",
    "uniprot_sequence",
    "uniprot_sequence_md5",
}
DONOR_TOKENS = tuple("CDEH")


def _require_new_output_dir(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {path}")
    path.mkdir(parents=True, exist_ok=True)


def _parse_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "t", "yes"}


def _mutate(sequence: str, mutations: list[tuple[int, str, str]]) -> str:
    output = list(sequence)
    for position, expected, replacement in mutations:
        if not 1 <= position <= len(output):
            raise ValueError(f"Mutation position outside sequence: {position}")
        observed = output[position - 1]
        if observed != expected:
            raise ValueError(
                f"Mutation identity mismatch at {position}: {observed} != {expected}"
            )
        output[position - 1] = replacement
    return "".join(output)


def prepare_variants(cases_path: Path, metalpdb_path: Path) -> pd.DataFrame:
    cases = pd.read_csv(cases_path, sep="\t", dtype=str, low_memory=False)
    missing = sorted(CASE_COLUMNS - set(cases.columns))
    if missing:
        raise ValueError(f"B0 case manifest is missing columns: {missing}")
    manifest = pd.read_csv(
        metalpdb_path,
        sep="\t",
        dtype=str,
        usecols=lambda column: column in MANIFEST_COLUMNS,
        low_memory=False,
    )
    missing = sorted(MANIFEST_COLUMNS - set(manifest.columns))
    if missing:
        raise ValueError(f"MetalPDB manifest is missing columns: {missing}")
    if manifest["canonical_site_uid"].duplicated().any():
        raise ValueError("canonical_site_uid must be unique")
    joined = cases.merge(
        manifest,
        on="canonical_site_uid",
        how="left",
        validate="many_to_one",
        suffixes=("_case", "_manifest"),
    )
    if joined["uniprot_sequence"].isna().any():
        raise ValueError("At least one B0 site is absent from the MetalPDB manifest")
    if not joined["uniprot_sequence_md5_case"].eq(
        joined["uniprot_sequence_md5_manifest"]
    ).all():
        raise ValueError("B0/MetalPDB sequence MD5 mismatch")

    rows: list[dict[str, Any]] = []
    for case in joined.itertuples(index=False):
        sequence = str(case.uniprot_sequence)
        target_position = int(case.target_position)
        target_residue = str(case.target_residue)
        if sequence[target_position - 1] != target_residue:
            raise ValueError(f"Target identity mismatch for {case.case_id}")

        partner_mutation = [
            (
                int(case.single_partner_position),
                str(case.single_partner_residue),
                str(case.single_partner_mutant),
            )
        ]
        control_mutation = [
            (
                int(case.single_control_position),
                str(case.single_partner_residue),
                str(case.single_partner_mutant),
            )
        ]
        conditions = {
            "clean": [],
            "site_single": partner_mutation,
            "control_single": control_mutation,
        }
        if _parse_bool(case.joint_control_available) and int(
            case.nonlocal_partner_count
        ) > 1:
            partner_residues = json.loads(case.all_partner_residues_json)
            partner_positions = json.loads(case.all_partner_positions_json)
            partner_mutants = json.loads(case.all_partner_mutants_json)
            control_positions = json.loads(case.all_control_positions_json)
            if not (
                len(partner_residues)
                == len(partner_positions)
                == len(partner_mutants)
                == len(control_positions)
            ):
                raise ValueError(f"Joint mutation arrays differ for {case.case_id}")
            conditions["site_joint"] = list(
                zip(partner_positions, partner_residues, partner_mutants)
            )
            conditions["control_joint"] = list(
                zip(control_positions, partner_residues, partner_mutants)
            )

        for condition, mutations in conditions.items():
            mutated_sequence = _mutate(sequence, mutations)
            rows.append(
                {
                    "case_id": case.case_id,
                    "canonical_site_uid": case.canonical_site_uid,
                    "global_cluster_id": case.global_cluster_id,
                    "metal": case.metal,
                    "target_residue": target_residue,
                    "target_position": target_position,
                    "condition": condition,
                    "mutation_count": len(mutations),
                    "mutations_json": json.dumps(mutations),
                    "sequence": mutated_sequence,
                    "sequence_length": len(mutated_sequence),
                    "sequence_sha256": hashlib.sha256(
                        mutated_sequence.encode("utf-8")
                    ).hexdigest(),
                }
            )
    variants = pd.DataFrame(rows)
    variants["variant_id"] = range(len(variants))
    return variants


def _dynamic_batches(
    variants: pd.DataFrame, max_batch_size: int, token_budget: int
) -> list[pd.DataFrame]:
    ordered = variants.sort_values(
        ["sequence_length", "case_id", "condition"]
    ).reset_index(drop=True)
    batches: list[pd.DataFrame] = []
    start = 0
    while start < len(ordered):
        end = start
        maximum = 0
        while end < len(ordered) and end - start < max_batch_size:
            maximum = max(maximum, int(ordered.iloc[end]["sequence_length"]) + 2)
            if maximum * (end - start + 1) > token_budget and end > start:
                break
            end += 1
        batches.append(ordered.iloc[start:end].copy())
        start = end
    return batches


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--metalpdb", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--model-name", default="facebook/esm2_t33_650M_UR50D"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--max-cases-per-cluster", type=int, default=0)
    parser.add_argument("--max-batch-size", type=int, default=8)
    parser.add_argument("--token-budget", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=20260721)
    args = parser.parse_args()
    _require_new_output_dir(args.output_dir)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    variants = prepare_variants(args.cases, args.metalpdb)
    if args.max_cases_per_cluster > 0:
        case_table = variants[["case_id", "global_cluster_id"]].drop_duplicates()
        case_table["stable_order"] = case_table["case_id"].map(
            lambda value: hashlib.sha256(str(value).encode("utf-8")).hexdigest()
        )
        selected_cases = set(
            case_table.sort_values(["global_cluster_id", "stable_order"])
            .groupby("global_cluster_id", group_keys=False)
            .head(args.max_cases_per_cluster)["case_id"]
        )
        variants = variants[variants["case_id"].isin(selected_cases)].copy()
    if args.max_cases > 0:
        selected_cases = sorted(variants["case_id"].unique())[: args.max_cases]
        variants = variants[variants["case_id"].isin(selected_cases)].copy()
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name, clean_up_tokenization_spaces=True, local_files_only=True
    )
    model = EsmForMaskedLM.from_pretrained(
        args.model_name, local_files_only=True
    ).to(args.device)
    model.eval()
    donor_ids = torch.as_tensor(
        [tokenizer.convert_tokens_to_ids(token) for token in DONOR_TOKENS],
        device=args.device,
        dtype=torch.long,
    )
    if tokenizer.mask_token_id is None:
        raise RuntimeError("Tokenizer has no mask token")

    result_rows: list[dict[str, Any]] = []
    batches = _dynamic_batches(variants, args.max_batch_size, args.token_budget)
    for batch_number, batch in enumerate(batches, start=1):
        encoded = tokenizer(
            batch["sequence"].tolist(),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
        )
        input_ids = encoded["input_ids"]
        target_indices = torch.as_tensor(
            batch["target_position"].astype(int).to_numpy(), dtype=torch.long
        )
        native_ids = torch.as_tensor(
            [
                tokenizer.convert_tokens_to_ids(residue)
                for residue in batch["target_residue"]
            ],
            dtype=torch.long,
        )
        for row_index, (token_index, native_id) in enumerate(
            zip(target_indices.tolist(), native_ids.tolist())
        ):
            observed = int(input_ids[row_index, token_index].item())
            if observed != native_id:
                raise RuntimeError(
                    f"Tokenizer coordinate mismatch in batch {batch_number}: "
                    f"observed={observed} native={native_id}"
                )
            input_ids[row_index, token_index] = tokenizer.mask_token_id
        encoded["input_ids"] = input_ids
        encoded = {key: value.to(args.device) for key, value in encoded.items()}
        target_indices_device = target_indices.to(args.device)
        native_ids_device = native_ids.to(args.device)
        with torch.inference_mode():
            outputs = model(**encoded)
            row_indices = torch.arange(len(batch), device=args.device)
            logits = outputs.logits[row_indices, target_indices_device, :].float()
            log_probs = torch.log_softmax(logits, dim=-1)
            native_log_probs = log_probs[row_indices, native_ids_device]
            native_logits = logits[row_indices, native_ids_device]
            native_ranks = 1 + (logits > native_logits[:, None]).sum(dim=1)
            donor_log_mass = torch.logsumexp(
                log_probs.index_select(1, donor_ids), dim=1
            )
            top_ids = logits.argmax(dim=1)
        for local_index, (_, variant) in enumerate(batch.iterrows()):
            result_rows.append(
                {
                    "variant_id": int(variant.variant_id),
                    "case_id": variant.case_id,
                    "canonical_site_uid": variant.canonical_site_uid,
                    "global_cluster_id": variant.global_cluster_id,
                    "metal": variant.metal,
                    "target_residue": variant.target_residue,
                    "target_position": int(variant.target_position),
                    "condition": variant.condition,
                    "mutation_count": int(variant.mutation_count),
                    "mutations_json": variant.mutations_json,
                    "sequence_length": int(variant.sequence_length),
                    "sequence_sha256": variant.sequence_sha256,
                    "native_log_probability": float(
                        native_log_probs[local_index].cpu().item()
                    ),
                    "native_rank": int(native_ranks[local_index].cpu().item()),
                    "donor_class_log_probability": float(
                        donor_log_mass[local_index].cpu().item()
                    ),
                    "top_prediction": tokenizer.convert_ids_to_tokens(
                        int(top_ids[local_index].cpu().item())
                    ),
                }
            )
        if batch_number % 10 == 0 or batch_number == len(batches):
            print(
                f"processed_batches={batch_number}/{len(batches)} "
                f"variants={len(result_rows)}/{len(variants)}",
                flush=True,
            )

    results = pd.DataFrame(result_rows).sort_values("variant_id")
    results.to_csv(args.output_dir / "mlm_variant_results.tsv", sep="\t", index=False)
    variants.drop(columns=["sequence"]).to_csv(
        args.output_dir / "variant_manifest.tsv", sep="\t", index=False
    )
    report = {
        "status": "completed",
        "scope": "ESM-2 masked-donor completion under controlled sequence perturbations",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "command": " ".join(sys.argv),
        "inputs": {
            "cases": str(args.cases),
            "cases_sha256": sha256_file(args.cases),
            "metalpdb": str(args.metalpdb),
            "metalpdb_sha256": sha256_file(args.metalpdb),
        },
        "model": args.model_name,
        "counts": {
            "cases": int(results["case_id"].nunique()),
            "variants": int(len(results)),
            "clusters": int(results["global_cluster_id"].nunique()),
            "batches": len(batches),
        },
        "batching": {
            "max_batch_size": args.max_batch_size,
            "token_budget": args.token_budget,
            "max_cases_per_cluster": args.max_cases_per_cluster,
        },
        "checks": {
            "token_coordinate_failures": 0,
            "finite_log_probabilities": bool(
                np.isfinite(results["native_log_probability"]).all()
                and np.isfinite(results["donor_class_log_probability"]).all()
            ),
        },
        "environment": {
            "python": sys.version,
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(torch.device(args.device))
            if torch.cuda.is_available()
            else None,
        },
        "output_files": [
            "mlm_variant_results.tsv",
            "run_report.json",
            "variant_manifest.tsv",
        ],
    }
    (args.output_dir / "run_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
