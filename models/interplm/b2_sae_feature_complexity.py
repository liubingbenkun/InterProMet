"""Measure held-out causal completeness of sparse InterPLM SAE feature sets."""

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
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, EsmForMaskedLM

from models.interplm.b1_raw_hidden_patching import (
    _masked_inputs,
    _mutate,
    _native_log_probability,
    _select_cases,
)
from models.interplm.b2_sae_accounting import (
    _load_relu_sae,
    _sae_hook_module,
)
from src.interpromet.e1_inference_inputs import sha256_file
from src.interpromet.contrastive_dictionary_pursuit import (
    composite_basis,
    project_rows,
    simultaneous_omp_order,
)


DONOR_TOKENS = tuple("CDEH")


def _require_new_output_dir(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {path}")
    path.mkdir(parents=True, exist_ok=True)


def _feature_energy(delta_z: np.ndarray, decoder_norms: np.ndarray) -> np.ndarray:
    """RMS decoded contribution of each feature on the training cases."""
    activation_rms = np.sqrt(
        np.mean(np.square(delta_z, dtype=np.float64), axis=0)
    )
    return activation_rms * decoder_norms.astype(np.float64, copy=False)


def _absolute_correlation(delta_z: np.ndarray, behavior_gap: np.ndarray) -> np.ndarray:
    """Training-only absolute Pearson correlation with behavior-gap magnitude."""
    x = delta_z.astype(np.float64, copy=False)
    y = behavior_gap.astype(np.float64, copy=False)
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean()
    denominator = np.sqrt(np.sum(x * x, axis=0)) * np.sqrt(np.sum(y * y))
    numerator = np.abs(x.T @ y)
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator > 0,
    )


def _stable_descending(values: np.ndarray) -> np.ndarray:
    """Descending ranking with feature index as deterministic tie-breaker."""
    indices = np.arange(len(values), dtype=np.int64)
    return np.lexsort((indices, -np.nan_to_num(values, nan=-np.inf)))


def _decoder_contribution(
    delta_z: np.ndarray, decoder: np.ndarray, indices: np.ndarray
) -> np.ndarray:
    if not len(indices):
        return np.zeros(decoder.shape[0], dtype=np.float32)
    return (decoder[:, indices] @ delta_z[indices]).astype(np.float32)


def _project_to_decoder_span(
    raw_delta: np.ndarray, decoder: np.ndarray, indices: np.ndarray
) -> np.ndarray:
    if not len(indices):
        return np.zeros_like(raw_delta, dtype=np.float32)
    u, singular_values, _ = np.linalg.svd(
        decoder[:, indices].astype(np.float64, copy=False), full_matrices=False
    )
    if not len(singular_values) or singular_values[0] == 0:
        return np.zeros_like(raw_delta, dtype=np.float32)
    keep = singular_values > singular_values[0] * 1e-8
    q = u[:, keep]
    return (q @ (q.T @ raw_delta)).astype(np.float32)


def _case_oracle_order(
    delta_z: np.ndarray, decoder_norms: np.ndarray
) -> np.ndarray:
    return _stable_descending(np.abs(delta_z) * decoder_norms)


def _patch_specs_for_case(
    *,
    delta_z: np.ndarray,
    raw_delta: np.ndarray,
    decoder: np.ndarray,
    dimensions: list[int],
    energy_order: np.ndarray,
    behavior_order: np.ndarray,
    random_orders: list[np.ndarray],
    decoder_norms: np.ndarray,
    pursuit_order: np.ndarray | None = None,
    pursuit_target_basis: np.ndarray | None = None,
) -> list[tuple[str, int, int, np.ndarray]]:
    specs: list[tuple[str, int, int, np.ndarray]] = []
    oracle_order = _case_oracle_order(delta_z, decoder_norms)
    for k in dimensions:
        if pursuit_order is not None and pursuit_target_basis is not None:
            selected = pursuit_order[:k]
            group_basis = composite_basis(decoder, selected, pursuit_target_basis)
            specs.extend(
                [
                    (
                        "contrastive_pursuit_natural_delta",
                        k,
                        -1,
                        _decoder_contribution(delta_z, decoder, selected),
                    ),
                    (
                        "contrastive_pursuit_decoder_span",
                        k,
                        -1,
                        _project_to_decoder_span(raw_delta, decoder, selected),
                    ),
                    (
                        "contrastive_pursuit_composite",
                        k,
                        -1,
                        project_rows(raw_delta, group_basis),
                    ),
                ]
            )
        for name, order in (
            ("sae_energy_delta", energy_order),
            ("sae_behavior_corr_delta", behavior_order),
            ("sae_case_oracle_delta", oracle_order),
        ):
            selected = order[:k]
            specs.append(
                (name, k, -1, _decoder_contribution(delta_z, decoder, selected))
            )
        for name, order in (
            ("sae_energy_decoder_span", energy_order),
            ("sae_behavior_corr_decoder_span", behavior_order),
        ):
            selected = order[:k]
            specs.append(
                (name, k, -1, _project_to_decoder_span(raw_delta, decoder, selected))
            )
        for random_index, order in enumerate(random_orders):
            selected = order[:k]
            specs.append(
                (
                    "sae_random_delta",
                    k,
                    random_index,
                    _decoder_contribution(delta_z, decoder, selected),
                )
            )
            specs.append(
                (
                    "sae_random_decoder_span",
                    k,
                    random_index,
                    _project_to_decoder_span(raw_delta, decoder, selected),
                )
            )
    specs.append(
        (
            "full_sae_reconstruction",
            decoder.shape[1],
            -1,
            (decoder @ delta_z).astype(np.float32),
        )
    )
    specs.append(("full_raw", decoder.shape[0], -1, raw_delta.astype(np.float32)))
    return specs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b0-results", type=Path, required=True)
    parser.add_argument("--variant-manifest", type=Path, required=True)
    parser.add_argument("--metalpdb", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-name", default="facebook/esm2_t33_650M_UR50D")
    parser.add_argument("--sae-repo", default="Elana/InterPLM-esm2-650m")
    parser.add_argument(
        "--sae-revision",
        default="5121c4c7f3ad0b5fbe0f3b9a457969192bb9912f",
    )
    parser.add_argument("--layer", type=int, default=33)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--corruption-condition", default="site_joint")
    parser.add_argument("--min-site-loss", type=float, default=0.10)
    parser.add_argument("--min-specific-effect", type=float, default=0.05)
    parser.add_argument("--max-cases", type=int, default=200)
    parser.add_argument("--train-cases", type=int, default=100)
    parser.add_argument(
        "--dimensions", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32, 64]
    )
    parser.add_argument("--random-seeds", type=int, default=3)
    parser.add_argument("--pursuit-rank", type=int, default=1)
    parser.add_argument("--patch-batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260721)
    args = parser.parse_args()
    if sorted(set(args.dimensions)) != args.dimensions or args.dimensions[0] < 1:
        raise ValueError("--dimensions must be unique, sorted positive integers")
    if not 1 <= args.train_cases < args.max_cases:
        raise ValueError("--train-cases must leave a non-empty held-out partition")
    if args.random_seeds < 1 or args.patch_batch_size < 1:
        raise ValueError("random seeds and patch batch size must be positive")
    if not 1 <= args.pursuit_rank <= args.train_cases:
        raise ValueError("--pursuit-rank must be between 1 and train-cases")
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
    ).copy()
    if len(cases) != args.max_cases:
        raise ValueError(f"Expected {args.max_cases} selected cases, observed {len(cases)}")
    cases["split"] = "test"
    cases.loc[: args.train_cases - 1, "split"] = "train"

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name, clean_up_tokenization_spaces=True, local_files_only=True
    )
    model = EsmForMaskedLM.from_pretrained(
        args.model_name, local_files_only=True
    ).to(args.device)
    model.eval()
    layer_module, hook_point = _sae_hook_module(model, args.layer)
    donor_ids = torch.as_tensor(
        [tokenizer.convert_tokens_to_ids(token) for token in DONOR_TOKENS],
        device=args.device,
        dtype=torch.long,
    )
    sae_path = Path(
        hf_hub_download(
            repo_id=args.sae_repo,
            filename=f"layer_{args.layer}/ae_normalized.pt",
            revision=args.sae_revision,
            local_files_only=True,
        )
    )
    sae = _load_relu_sae(sae_path, args.device)
    if sae.normalize_to_sqrt_d:
        raise NotImplementedError(
            "Feature-wise additive accounting is only exact for this artifact's "
            "normalize_to_sqrt_d=false setting"
        )
    decoder = sae.decoder.weight.detach().float().cpu().numpy()
    decoder_norms = np.linalg.norm(decoder, axis=0)

    records: list[dict[str, Any]] = []
    raw_deltas: list[np.ndarray] = []
    feature_deltas: list[np.ndarray] = []
    corrupt_targets: list[np.ndarray] = []
    sequences: list[str] = []
    mutations_by_case: list[list[list[Any]]] = []
    max_decoder_decomposition_error = 0.0

    for case_number, case in enumerate(cases.itertuples(index=False), start=1):
        clean_sequence = str(case.uniprot_sequence)
        mutations = json.loads(case.mutations_json)
        corrupt_sequence = _mutate(clean_sequence, mutations)
        target_position = int(case.target_position)
        native_id = tokenizer.convert_tokens_to_ids(str(case.target_residue))
        clean_inputs = _masked_inputs(tokenizer, clean_sequence, target_position, args.device)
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

        handle = layer_module.register_forward_hook(capture_clean)
        try:
            with torch.inference_mode():
                clean_outputs = model(**clean_inputs)
        finally:
            handle.remove()

        def capture_corrupt(
            _module: torch.nn.Module,
            _inputs: tuple[torch.Tensor, ...],
            output: torch.Tensor,
        ) -> None:
            captured["corrupt"] = output.detach().clone()

        handle = layer_module.register_forward_hook(capture_corrupt)
        try:
            with torch.inference_mode():
                corrupt_outputs = model(**corrupt_inputs)
        finally:
            handle.remove()

        clean_target = captured["clean"][0, target_position]
        corrupt_target = captured["corrupt"][0, target_position]
        with torch.inference_mode():
            clean_reconstruction, clean_features = sae(
                clean_target, output_features=True, unnormalize=True
            )
            corrupt_reconstruction, corrupt_features = sae(
                corrupt_target, output_features=True, unnormalize=True
            )
        raw_delta = (clean_target - corrupt_target).float().cpu().numpy()
        delta_z = (clean_features - corrupt_features).float().cpu().numpy()
        decoded_delta = decoder @ delta_z
        reconstruction_delta = (
            clean_reconstruction - corrupt_reconstruction
        ).float().cpu().numpy()
        max_decoder_decomposition_error = max(
            max_decoder_decomposition_error,
            float(np.max(np.abs(decoded_delta - reconstruction_delta))),
        )
        clean_lp = float(
            _native_log_probability(clean_outputs.logits, target_position, native_id)[0]
            .cpu()
            .item()
        )
        corrupt_lp = float(
            _native_log_probability(corrupt_outputs.logits, target_position, native_id)[0]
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
        records.append(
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
                "active_clean_features": int((clean_features > 0).sum().cpu().item()),
                "active_corrupt_features": int(
                    (corrupt_features > 0).sum().cpu().item()
                ),
                "changed_features": int((delta_z != 0).sum()),
            }
        )
        raw_deltas.append(raw_delta.astype(np.float32))
        feature_deltas.append(delta_z.astype(np.float32))
        corrupt_targets.append(corrupt_target.float().cpu().numpy().astype(np.float32))
        sequences.append(clean_sequence)
        mutations_by_case.append(mutations)
        if case_number % 20 == 0 or case_number == len(cases):
            print(f"extracted={case_number}/{len(cases)}", flush=True)

    records_frame = pd.DataFrame(records)
    raw_delta_matrix = np.stack(raw_deltas)
    feature_delta_matrix = np.stack(feature_deltas)
    corrupt_target_matrix = np.stack(corrupt_targets)
    train_mask = records_frame["split"].eq("train").to_numpy()
    test_mask = ~train_mask
    train_features = feature_delta_matrix[train_mask]
    energy = _feature_energy(train_features, decoder_norms)
    behavior_corr = _absolute_correlation(
        train_features,
        records_frame.loc[train_mask, "donor_behavior_gap"].to_numpy(dtype=float),
    )
    energy_order = _stable_descending(energy)
    behavior_weighted_score = behavior_corr * energy
    behavior_order = _stable_descending(behavior_weighted_score)
    eligible = np.flatnonzero(energy > 0)
    if len(eligible) < args.dimensions[-1]:
        raise ValueError("Too few train-observed changing SAE features")
    random_orders: list[np.ndarray] = []
    for random_index in range(args.random_seeds):
        rng = np.random.default_rng(args.seed + 2000 + random_index)
        random_orders.append(rng.permutation(eligible))

    _, raw_singular_values, raw_vt = np.linalg.svd(
        raw_delta_matrix[train_mask].astype(np.float64, copy=False),
        full_matrices=False,
    )
    pursuit_target_basis = raw_vt[: args.pursuit_rank].T.astype(np.float32)
    pursuit_order, pursuit_captured = simultaneous_omp_order(
        decoder,
        pursuit_target_basis,
        args.dimensions[-1],
        eligible=eligible,
    )

    ranks_energy = np.empty(len(energy_order), dtype=np.int64)
    ranks_energy[energy_order] = np.arange(1, len(energy_order) + 1)
    ranks_behavior = np.empty(len(behavior_order), dtype=np.int64)
    ranks_behavior[behavior_order] = np.arange(1, len(behavior_order) + 1)
    ranks_pursuit = np.full(len(energy_order), -1, dtype=np.int64)
    ranks_pursuit[pursuit_order] = np.arange(1, len(pursuit_order) + 1)
    ranking = pd.DataFrame(
        {
            "feature_index": np.arange(len(energy), dtype=np.int64),
            "train_delta_energy": energy,
            "train_behavior_abs_correlation": behavior_corr,
            "train_behavior_weighted_score": behavior_weighted_score,
            "train_changed_cases": np.count_nonzero(train_features, axis=0),
            "decoder_norm": decoder_norms,
            "energy_rank": ranks_energy,
            "behavior_rank": ranks_behavior,
            "contrastive_pursuit_rank": ranks_pursuit,
        }
    ).sort_values("energy_rank")

    evaluation_rows: list[dict[str, Any]] = []
    test_indices = np.flatnonzero(test_mask)
    max_full_raw_exactness_error = 0.0
    for test_number, case_index in enumerate(test_indices, start=1):
        case = records_frame.iloc[case_index]
        target_position = int(case.target_position)
        native_id = tokenizer.convert_tokens_to_ids(str(case.target_residue))
        corrupt_sequence = _mutate(sequences[case_index], mutations_by_case[case_index])
        corrupt_inputs = _masked_inputs(
            tokenizer, corrupt_sequence, target_position, args.device
        )
        specs = _patch_specs_for_case(
            delta_z=feature_delta_matrix[case_index],
            raw_delta=raw_delta_matrix[case_index],
            decoder=decoder,
            dimensions=args.dimensions,
            energy_order=energy_order,
            behavior_order=behavior_order,
            random_orders=random_orders,
            decoder_norms=decoder_norms,
            pursuit_order=pursuit_order,
            pursuit_target_basis=pursuit_target_basis,
        )
        for start in range(0, len(specs), args.patch_batch_size):
            chunk = specs[start : start + args.patch_batch_size]
            repeated_inputs = {
                key: value.repeat(len(chunk), 1) for key, value in corrupt_inputs.items()
            }
            patched_targets = torch.as_tensor(
                np.stack(
                    [corrupt_target_matrix[case_index] + spec[3] for spec in chunk]
                ),
                device=args.device,
                dtype=next(model.parameters()).dtype,
            )

            def patch_hook(
                _module: torch.nn.Module,
                _inputs: tuple[torch.Tensor, ...],
                output: torch.Tensor,
                *,
                patched_targets: torch.Tensor = patched_targets,
            ) -> torch.Tensor:
                patched = output.clone()
                patched[:, target_position, :] = patched_targets
                return patched

            handle = layer_module.register_forward_hook(patch_hook)
            try:
                with torch.inference_mode():
                    outputs = model(**repeated_inputs)
            finally:
                handle.remove()
            native_lps = (
                _native_log_probability(outputs.logits, target_position, native_id)
                .detach()
                .cpu()
                .numpy()
            )
            donor_lps = (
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
            for spec, patched_lp, patched_donor_lp in zip(chunk, native_lps, donor_lps):
                method, dimension, random_index, _ = spec
                absolute = float(patched_lp) - float(case.corrupt_log_probability)
                donor_absolute = float(patched_donor_lp) - float(
                    case.corrupt_donor_log_probability
                )
                if method == "full_raw":
                    max_full_raw_exactness_error = max(
                        max_full_raw_exactness_error,
                        abs(float(patched_lp) - float(case.clean_log_probability)),
                    )
                evaluation_rows.append(
                    {
                        "case_id": case.case_id,
                        "global_cluster_id": case.global_cluster_id,
                        "metal": case.metal,
                        "target_residue": case.target_residue,
                        "split": case.split,
                        "layer": args.layer,
                        "method": method,
                        "dimension": dimension,
                        "random_index": random_index,
                        "clean_log_probability": float(case.clean_log_probability),
                        "corrupt_log_probability": float(case.corrupt_log_probability),
                        "patched_log_probability": float(patched_lp),
                        "absolute_recovery": absolute,
                        "recovery_fraction": absolute / float(case.behavior_gap),
                        "clean_donor_log_probability": float(
                            case.clean_donor_log_probability
                        ),
                        "corrupt_donor_log_probability": float(
                            case.corrupt_donor_log_probability
                        ),
                        "patched_donor_log_probability": float(patched_donor_lp),
                        "donor_absolute_recovery": donor_absolute,
                        "donor_recovery_fraction": donor_absolute
                        / float(case.donor_behavior_gap)
                        if abs(float(case.donor_behavior_gap)) >= 0.05
                        else np.nan,
                    }
                )
        if test_number % 10 == 0 or test_number == len(test_indices):
            print(
                f"evaluated={test_number}/{len(test_indices)} rows={len(evaluation_rows)}",
                flush=True,
            )

    evaluation = pd.DataFrame(evaluation_rows)
    records_frame.to_csv(args.output_dir / "selected_cases.tsv", sep="\t", index=False)
    ranking.to_csv(args.output_dir / "feature_ranking.tsv", sep="\t", index=False)
    pd.DataFrame(
        {
            "atom_budget": np.arange(1, len(pursuit_order) + 1),
            "feature_index": pursuit_order,
            "target_subspace_fraction_captured": pursuit_captured,
        }
    ).to_csv(
        args.output_dir / "contrastive_pursuit_geometry.tsv", sep="\t", index=False
    )
    evaluation.to_csv(
        args.output_dir / "feature_set_patching.tsv", sep="\t", index=False
    )
    np.savez_compressed(
        args.output_dir / "feature_delta_checkpoint.npz",
        raw_delta=raw_delta_matrix,
        feature_delta=feature_delta_matrix,
        split=records_frame["split"].to_numpy(dtype="U5"),
    )
    top_set_overlap = {
        str(k): int(
            len(set(energy_order[:k].tolist()) & set(behavior_order[:k].tolist()))
        )
        for k in args.dimensions
    }
    report = {
        "status": "completed",
        "scope": "held-out layer-33 SAE feature-count causal completeness",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "command": " ".join(sys.argv),
        "inputs": {
            "b0_results": str(args.b0_results),
            "b0_results_sha256": sha256_file(args.b0_results),
            "variant_manifest": str(args.variant_manifest),
            "variant_manifest_sha256": sha256_file(args.variant_manifest),
            "metalpdb": str(args.metalpdb),
            "metalpdb_sha256": sha256_file(args.metalpdb),
            "sae_path": str(sae_path),
            "sae_sha256": sha256_file(sae_path),
        },
        "model": args.model_name,
        "layer": args.layer,
        "hook_point": hook_point,
        "dimensions": args.dimensions,
        "random_seeds": args.random_seeds,
        "contrastive_pursuit": {
            "target_rank": args.pursuit_rank,
            "selection": "SOMP over train-observed decoder atoms",
            "raw_train_energy_fraction_in_target_rank": float(
                np.square(raw_singular_values[: args.pursuit_rank]).sum()
                / np.square(raw_singular_values).sum()
            ),
            "target_subspace_fraction_captured_at_max_budget": float(
                pursuit_captured[-1]
            ),
        },
        "selection": {
            "train_cases": int(train_mask.sum()),
            "test_cases": int(test_mask.sum()),
            "train_test_cluster_overlap": int(
                len(
                    set(records_frame.loc[train_mask, "global_cluster_id"])
                    & set(records_frame.loc[test_mask, "global_cluster_id"])
                )
            ),
            "eligible_train_changing_features": int(len(eligible)),
            "top_set_overlap_energy_vs_behavior": top_set_overlap,
        },
        "checks": {
            "finite_feature_deltas": bool(np.isfinite(feature_delta_matrix).all()),
            "finite_evaluation": bool(
                np.isfinite(evaluation["patched_log_probability"]).all()
                and np.isfinite(evaluation["patched_donor_log_probability"]).all()
            ),
            "decoder_norm_min": float(decoder_norms.min()),
            "decoder_norm_max": float(decoder_norms.max()),
            "max_decoder_decomposition_error": max_decoder_decomposition_error,
            "max_full_raw_exactness_error": max_full_raw_exactness_error,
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
            "feature_delta_checkpoint.npz",
            "feature_ranking.tsv",
            "contrastive_pursuit_geometry.tsv",
            "feature_set_patching.tsv",
            "run_report.json",
            "selected_cases.tsv",
        ],
    }
    (args.output_dir / "run_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
