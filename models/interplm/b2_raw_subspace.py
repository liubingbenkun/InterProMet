"""Test shared low-rank explanations of B0 effects in raw ESM hidden space."""

from __future__ import annotations

import argparse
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

from models.interplm.b1_raw_hidden_patching import (
    _masked_inputs,
    _mutate,
    _native_log_probability,
    _select_cases,
)
from src.interpromet.e1_inference_inputs import sha256_file


DONOR_TOKENS = tuple("CDEH")


def _require_new_output_dir(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {path}")
    path.mkdir(parents=True, exist_ok=True)


def _project(delta: np.ndarray, basis: np.ndarray, k: int) -> np.ndarray:
    selected = basis[:, :k]
    return selected @ (selected.T @ delta)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b0-results", type=Path, required=True)
    parser.add_argument("--variant-manifest", type=Path, required=True)
    parser.add_argument("--metalpdb", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--model-name", default="facebook/esm2_t33_650M_UR50D"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--layer", type=int, default=33)
    parser.add_argument("--corruption-condition", default="site_joint")
    parser.add_argument("--min-site-loss", type=float, default=0.10)
    parser.add_argument("--min-specific-effect", type=float, default=0.05)
    parser.add_argument("--max-cases", type=int, default=200)
    parser.add_argument("--train-cases", type=int, default=100)
    parser.add_argument(
        "--split-mode", choices=["stable", "leave-one-residue-out"], default="stable"
    )
    parser.add_argument("--held-out-residue", choices=list("CDEH"))
    parser.add_argument(
        "--dimensions", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32, 64]
    )
    parser.add_argument("--random-seeds", type=int, default=3)
    parser.add_argument("--patch-batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260721)
    args = parser.parse_args()
    if sorted(set(args.dimensions)) != args.dimensions or args.dimensions[0] < 1:
        raise ValueError("--dimensions must be unique, sorted positive integers")
    _require_new_output_dir(args.output_dir)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    cases = _select_cases(
        args.b0_results,
        args.variant_manifest,
        args.metalpdb,
        corruption_condition=args.corruption_condition,
        min_site_loss=args.min_site_loss,
        min_specific_effect=args.min_specific_effect,
        max_cases=args.max_cases,
    )
    cases = cases.copy()
    if args.split_mode == "stable":
        if not 1 <= args.train_cases < len(cases):
            raise ValueError("--train-cases must leave at least one held-out case")
        cases["split"] = "test"
        cases.loc[: args.train_cases - 1, "split"] = "train"
    else:
        if args.held_out_residue is None:
            raise ValueError("--held-out-residue is required for leave-one-residue-out")
        cases["split"] = np.where(
            cases["target_residue"].eq(args.held_out_residue), "test", "train"
        )
        if not cases["split"].eq("test").any() or not cases["split"].eq("train").any():
            raise ValueError("Leave-one-residue-out split produced an empty partition")
    train_case_count = int(cases["split"].eq("train").sum())
    if args.dimensions[-1] > train_case_count:
        raise ValueError("Largest subspace dimension cannot exceed train case count")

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
    if not 1 <= args.layer <= model.config.num_hidden_layers:
        raise ValueError("--layer must refer to a transformer layer output")

    hidden_records: list[dict[str, Any]] = []
    clean_hidden_rows: list[np.ndarray] = []
    corrupt_hidden_rows: list[np.ndarray] = []
    for case_number, case in enumerate(cases.itertuples(index=False), start=1):
        clean_sequence = str(case.uniprot_sequence)
        mutations = json.loads(case.mutations_json)
        corrupt_sequence = _mutate(clean_sequence, mutations)
        target_position = int(case.target_position)
        native_id = tokenizer.convert_tokens_to_ids(str(case.target_residue))
        clean_inputs = _masked_inputs(
            tokenizer, clean_sequence, target_position, args.device
        )
        corrupt_inputs = _masked_inputs(
            tokenizer, corrupt_sequence, target_position, args.device
        )
        captured: dict[str, torch.Tensor] = {}

        def capture_clean(
            _module: torch.nn.Module,
            _inputs: tuple[torch.Tensor, ...],
            output: torch.Tensor,
        ) -> None:
            captured["clean"] = output.detach().clone()

        clean_handle = model.esm.encoder.layer[args.layer - 1].register_forward_hook(
            capture_clean
        )
        try:
            with torch.inference_mode():
                clean_outputs = model(**clean_inputs)
        finally:
            clean_handle.remove()

        def capture_corrupt(
            _module: torch.nn.Module,
            _inputs: tuple[torch.Tensor, ...],
            output: torch.Tensor,
        ) -> None:
            captured["corrupt"] = output.detach().clone()

        corrupt_handle = model.esm.encoder.layer[args.layer - 1].register_forward_hook(
            capture_corrupt
        )
        try:
            with torch.inference_mode():
                corrupt_outputs = model(**corrupt_inputs)
        finally:
            corrupt_handle.remove()
        clean_hidden = captured["clean"][0, target_position].float().cpu().numpy()
        corrupt_hidden = captured["corrupt"][0, target_position].float().cpu().numpy()
        clean_lp = float(
            _native_log_probability(
                clean_outputs.logits, target_position, native_id
            )[0]
            .cpu()
            .item()
        )
        corrupt_lp = float(
            _native_log_probability(
                corrupt_outputs.logits, target_position, native_id
            )[0]
            .cpu()
            .item()
        )
        clean_donor_lp = float(
            torch.logsumexp(
                torch.log_softmax(
                    clean_outputs.logits[:, target_position, :].float(), dim=-1
                ).index_select(1, donor_ids),
                dim=1,
            )[0]
            .cpu()
            .item()
        )
        corrupt_donor_lp = float(
            torch.logsumexp(
                torch.log_softmax(
                    corrupt_outputs.logits[:, target_position, :].float(), dim=-1
                ).index_select(1, donor_ids),
                dim=1,
            )[0]
            .cpu()
            .item()
        )
        clean_hidden_rows.append(clean_hidden)
        corrupt_hidden_rows.append(corrupt_hidden)
        hidden_records.append(
            {
                "case_id": case.case_id,
                "canonical_site_uid": case.canonical_site_uid,
                "global_cluster_id": case.global_cluster_id,
                "metal": case.metal,
                "target_residue": case.target_residue,
                "target_position": target_position,
                "split": case.split,
                "clean_log_probability": clean_lp,
                "corrupt_log_probability": corrupt_lp,
                "behavior_gap": clean_lp - corrupt_lp,
                "clean_donor_log_probability": clean_donor_lp,
                "corrupt_donor_log_probability": corrupt_donor_lp,
                "donor_behavior_gap": clean_donor_lp - corrupt_donor_lp,
                "sequence_length": len(clean_sequence),
                "mutations_json": case.mutations_json,
                "uniprot_sequence": clean_sequence,
            }
        )
        if case_number % 20 == 0 or case_number == len(cases):
            print(f"extracted_hidden={case_number}/{len(cases)}", flush=True)

    clean_matrix = np.stack(clean_hidden_rows).astype(np.float32)
    corrupt_matrix = np.stack(corrupt_hidden_rows).astype(np.float32)
    differences = clean_matrix - corrupt_matrix
    train_mask = cases["split"].eq("train").to_numpy()
    test_mask = ~train_mask
    train_differences = differences[train_mask]
    _, singular_values, vt = np.linalg.svd(train_differences, full_matrices=False)
    pca_basis = vt.T.astype(np.float32)
    mean_abs = np.mean(np.abs(train_differences), axis=0)
    neuron_order = np.argsort(-mean_abs)
    neuron_basis = np.eye(differences.shape[1], dtype=np.float32)[:, neuron_order]
    random_bases: list[np.ndarray] = []
    for random_index in range(args.random_seeds):
        rng = np.random.default_rng(args.seed + 1000 + random_index)
        matrix = rng.normal(
            size=(differences.shape[1], args.dimensions[-1])
        ).astype(np.float32)
        q, _ = np.linalg.qr(matrix, mode="reduced")
        random_bases.append(q.astype(np.float32))

    records = pd.DataFrame(hidden_records)
    evaluation_rows: list[dict[str, Any]] = []
    test_indices = np.flatnonzero(test_mask)
    layer_module = model.esm.encoder.layer[args.layer - 1]
    for test_number, case_index in enumerate(test_indices, start=1):
        case = records.iloc[case_index]
        clean_sequence = str(case.uniprot_sequence)
        mutations = json.loads(case.mutations_json)
        corrupt_sequence = _mutate(clean_sequence, mutations)
        target_position = int(case.target_position)
        native_id = tokenizer.convert_tokens_to_ids(str(case.target_residue))
        delta = differences[case_index]
        corrupt_hidden = corrupt_matrix[case_index]
        patch_specs: list[tuple[str, int, int, np.ndarray]] = []
        for k in args.dimensions:
            patch_specs.append(("shared_svd", k, -1, _project(delta, pca_basis, k)))
            patch_specs.append(
                ("raw_neuron_axes", k, -1, _project(delta, neuron_basis, k))
            )
            for random_index, basis in enumerate(random_bases):
                patch_specs.append(
                    ("random_subspace", k, random_index, _project(delta, basis, k))
                )
        patch_specs.append(("case_oracle_direction", 1, -1, delta.copy()))
        patch_specs.append(("full_hidden", differences.shape[1], -1, delta.copy()))

        corrupt_inputs = _masked_inputs(
            tokenizer, corrupt_sequence, target_position, args.device
        )
        for start in range(0, len(patch_specs), args.patch_batch_size):
            chunk = patch_specs[start : start + args.patch_batch_size]
            repeated_inputs = {
                key: value.repeat(len(chunk), 1) for key, value in corrupt_inputs.items()
            }
            patched_states = torch.as_tensor(
                np.stack([corrupt_hidden + spec[3] for spec in chunk]),
                device=args.device,
                dtype=next(model.parameters()).dtype,
            )

            def patch_hook(
                _module: torch.nn.Module,
                _inputs: tuple[torch.Tensor, ...],
                output: torch.Tensor,
                *,
                patched_states: torch.Tensor = patched_states,
            ) -> torch.Tensor:
                patched = output.clone()
                patched[:, target_position, :] = patched_states
                return patched

            handle = layer_module.register_forward_hook(patch_hook)
            try:
                with torch.inference_mode():
                    outputs = model(**repeated_inputs)
            finally:
                handle.remove()
            log_probabilities = (
                _native_log_probability(outputs.logits, target_position, native_id)
                .detach()
                .cpu()
                .numpy()
            )
            donor_log_probabilities = (
                torch.logsumexp(
                    torch.log_softmax(
                        outputs.logits[:, target_position, :].float(), dim=-1
                    ).index_select(1, donor_ids),
                    dim=1,
                )
                .detach()
                .cpu()
                .numpy()
            )
            for spec, patched_lp, patched_donor_lp in zip(
                chunk, log_probabilities, donor_log_probabilities
            ):
                method, dimension, random_index, _ = spec
                absolute_recovery = float(patched_lp) - float(
                    case.corrupt_log_probability
                )
                denominator = float(case.behavior_gap)
                donor_absolute_recovery = float(patched_donor_lp) - float(
                    case.corrupt_donor_log_probability
                )
                donor_denominator = float(case.donor_behavior_gap)
                evaluation_rows.append(
                    {
                        "case_id": case.case_id,
                        "global_cluster_id": case.global_cluster_id,
                        "metal": case.metal,
                        "target_residue": case.target_residue,
                        "layer": args.layer,
                        "method": method,
                        "dimension": dimension,
                        "random_index": random_index,
                        "clean_log_probability": float(case.clean_log_probability),
                        "corrupt_log_probability": float(case.corrupt_log_probability),
                        "patched_log_probability": float(patched_lp),
                        "absolute_recovery": absolute_recovery,
                        "recovery_fraction": absolute_recovery / denominator
                        if abs(denominator) >= 1e-6
                        else np.nan,
                        "clean_donor_log_probability": float(
                            case.clean_donor_log_probability
                        ),
                        "corrupt_donor_log_probability": float(
                            case.corrupt_donor_log_probability
                        ),
                        "patched_donor_log_probability": float(patched_donor_lp),
                        "donor_absolute_recovery": donor_absolute_recovery,
                        "donor_recovery_fraction": donor_absolute_recovery
                        / donor_denominator
                        if abs(donor_denominator) >= 0.05
                        else np.nan,
                    }
                )
        if test_number % 10 == 0 or test_number == len(test_indices):
            print(
                f"evaluated_test_cases={test_number}/{len(test_indices)} "
                f"rows={len(evaluation_rows)}",
                flush=True,
            )

    evaluation = pd.DataFrame(evaluation_rows)
    selected_output = records.drop(columns=["uniprot_sequence"])
    selected_output.to_csv(args.output_dir / "selected_cases.tsv", sep="\t", index=False)
    evaluation.to_csv(args.output_dir / "subspace_patching.tsv", sep="\t", index=False)
    energy = np.square(singular_values)
    basis_rows = []
    for k in args.dimensions:
        basis_rows.append(
            {
                "dimension": k,
                "train_difference_energy_fraction": float(
                    energy[:k].sum() / energy.sum()
                ),
            }
        )
    pd.DataFrame(basis_rows).to_csv(
        args.output_dir / "basis_summary.tsv", sep="\t", index=False
    )
    report = {
        "status": "completed",
        "scope": "held-out shared raw-hidden subspace causal recovery",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "command": " ".join(sys.argv),
        "inputs": {
            "b0_results": str(args.b0_results),
            "b0_results_sha256": sha256_file(args.b0_results),
            "variant_manifest": str(args.variant_manifest),
            "variant_manifest_sha256": sha256_file(args.variant_manifest),
            "metalpdb": str(args.metalpdb),
            "metalpdb_sha256": sha256_file(args.metalpdb),
        },
        "model": args.model_name,
        "layer": args.layer,
        "selection": {
            "max_cases": args.max_cases,
            "train_cases": int(train_mask.sum()),
            "test_cases": int(test_mask.sum()),
            "split_mode": args.split_mode,
            "held_out_residue": args.held_out_residue,
            "train_test_cluster_overlap": int(
                len(
                    set(cases.loc[train_mask, "global_cluster_id"])
                    & set(cases.loc[test_mask, "global_cluster_id"])
                )
            ),
            "min_site_loss": args.min_site_loss,
            "min_specific_effect": args.min_specific_effect,
        },
        "dimensions": args.dimensions,
        "random_seeds": args.random_seeds,
        "checks": {
            "finite_hidden": bool(
                np.isfinite(clean_matrix).all() and np.isfinite(corrupt_matrix).all()
            ),
            "finite_patched_log_probabilities": bool(
                np.isfinite(evaluation["patched_log_probability"]).all()
                and np.isfinite(evaluation["patched_donor_log_probability"]).all()
            ),
            "hook_count_after_run": len(layer_module._forward_hooks),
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
            "basis_summary.tsv",
            "run_report.json",
            "selected_cases.tsv",
            "subspace_patching.tsv",
        ],
    }
    (args.output_dir / "run_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
