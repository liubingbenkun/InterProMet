"""Exact clean-to-corrupt activation patching for B0-qualified ESM behavior."""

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


SCOPES = ("target", "partners", "target_partners", "all_tokens")


def _require_new_output_dir(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {path}")
    path.mkdir(parents=True, exist_ok=True)


def _mutate(sequence: str, mutations: list[list[Any]]) -> str:
    output = list(sequence)
    for raw_position, expected, replacement in mutations:
        position = int(raw_position)
        if output[position - 1] != str(expected):
            raise ValueError(
                f"Mutation identity mismatch at {position}: "
                f"{output[position - 1]} != {expected}"
            )
        output[position - 1] = str(replacement)
    return "".join(output)


def _select_cases(
    results_path: Path,
    variant_manifest_path: Path,
    metalpdb_path: Path,
    *,
    corruption_condition: str,
    min_site_loss: float,
    min_specific_effect: float,
    max_cases: int,
) -> pd.DataFrame:
    results = pd.read_csv(results_path, sep="\t", low_memory=False)
    variants = pd.read_csv(variant_manifest_path, sep="\t", dtype=str, low_memory=False)
    control_condition = corruption_condition.replace("site_", "control_")
    metric = results.pivot(
        index=[
            "case_id",
            "canonical_site_uid",
            "global_cluster_id",
            "metal",
            "target_residue",
            "target_position",
        ],
        columns="condition",
        values="native_log_probability",
    ).reset_index()
    required = {"clean", corruption_condition, control_condition}
    missing = sorted(required - set(metric.columns))
    if missing:
        raise ValueError(f"B1 selection lacks B0 conditions: {missing}")
    metric["site_loss"] = metric["clean"] - metric[corruption_condition]
    metric["specific_effect"] = (
        metric[control_condition] - metric[corruption_condition]
    )
    metric = metric[
        metric["site_loss"].ge(min_site_loss)
        & metric["specific_effect"].ge(min_specific_effect)
    ].copy()
    if metric.empty:
        raise ValueError("No B0 cases satisfy the B1 behavior thresholds")
    metric["stable_order"] = metric["case_id"].map(
        lambda value: hashlib.sha256(str(value).encode("utf-8")).hexdigest()
    )
    metric = (
        metric.sort_values(["global_cluster_id", "stable_order"])
        .groupby("global_cluster_id", group_keys=False)
        .head(1)
        .sort_values("stable_order")
    )
    if max_cases > 0:
        metric = metric.head(max_cases).copy()

    corrupt_variants = variants[
        variants["condition"].eq(corruption_condition)
    ][["case_id", "mutations_json"]]
    metric = metric.merge(
        corrupt_variants, on="case_id", how="left", validate="one_to_one"
    )
    manifest = pd.read_csv(
        metalpdb_path,
        sep="\t",
        dtype=str,
        usecols=["canonical_site_uid", "uniprot_sequence"],
        low_memory=False,
    )
    metric = metric.merge(
        manifest, on="canonical_site_uid", how="left", validate="many_to_one"
    )
    if metric[["mutations_json", "uniprot_sequence"]].isna().any().any():
        raise ValueError("B1 selection is missing mutation or sequence data")
    return metric.reset_index(drop=True)


def _masked_inputs(
    tokenizer: Any, sequence: str, target_position: int, device: str, repeats: int = 1
) -> dict[str, torch.Tensor]:
    encoded = tokenizer(
        [sequence] * repeats,
        return_tensors="pt",
        padding=False,
        truncation=True,
        max_length=1024,
    )
    encoded["input_ids"][:, target_position] = tokenizer.mask_token_id
    return {key: value.to(device) for key, value in encoded.items()}


def _native_log_probability(
    logits: torch.Tensor, target_position: int, native_id: int
) -> torch.Tensor:
    return torch.log_softmax(logits[:, target_position, :].float(), dim=-1)[
        :, native_id
    ]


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
    parser.add_argument("--corruption-condition", default="site_single")
    parser.add_argument("--min-site-loss", type=float, default=0.10)
    parser.add_argument("--min-specific-effect", type=float, default=0.05)
    parser.add_argument("--max-cases", type=int, default=128)
    parser.add_argument("--layers", nargs="+", type=int, default=list(range(1, 34)))
    parser.add_argument("--seed", type=int, default=20260721)
    args = parser.parse_args()
    if sorted(set(args.layers)) != args.layers or args.layers[0] < 1:
        raise ValueError("--layers must be unique, sorted, and start at layer 1 or later")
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
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name, clean_up_tokenization_spaces=True, local_files_only=True
    )
    model = EsmForMaskedLM.from_pretrained(
        args.model_name, local_files_only=True
    ).to(args.device)
    model.eval()
    if args.layers[-1] > model.config.num_hidden_layers:
        raise ValueError("Requested patch layer exceeds model depth")

    output_rows: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []
    for case_number, case in enumerate(cases.itertuples(index=False), start=1):
        clean_sequence = str(case.uniprot_sequence)
        mutations = json.loads(case.mutations_json)
        corrupt_sequence = _mutate(clean_sequence, mutations)
        target_position = int(case.target_position)
        native_id = tokenizer.convert_tokens_to_ids(str(case.target_residue))
        partner_positions = [int(mutation[0]) for mutation in mutations]
        clean_inputs = _masked_inputs(
            tokenizer, clean_sequence, target_position, args.device
        )
        corrupt_inputs = _masked_inputs(
            tokenizer, corrupt_sequence, target_position, args.device
        )
        clean_layer_outputs: dict[int, torch.Tensor] = {}
        cache_handles = []
        for cache_layer in args.layers:
            def cache_hook(
                _module: torch.nn.Module,
                _inputs: tuple[torch.Tensor, ...],
                output: torch.Tensor,
                *,
                cache_layer: int = cache_layer,
            ) -> None:
                clean_layer_outputs[cache_layer] = output.detach().clone()

            cache_handles.append(
                model.esm.encoder.layer[cache_layer - 1].register_forward_hook(
                    cache_hook
                )
            )
        try:
            with torch.inference_mode():
                clean_outputs = model(**clean_inputs)
        finally:
            for cache_handle in cache_handles:
                cache_handle.remove()
        with torch.inference_mode():
            corrupt_outputs = model(**corrupt_inputs)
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
        denominator = clean_lp - corrupt_lp
        selected_rows.append(
            {
                "case_id": case.case_id,
                "canonical_site_uid": case.canonical_site_uid,
                "global_cluster_id": case.global_cluster_id,
                "metal": case.metal,
                "target_residue": case.target_residue,
                "target_position": target_position,
                "partner_positions_json": json.dumps(partner_positions),
                "b0_site_loss": float(case.site_loss),
                "b0_specific_effect": float(case.specific_effect),
                "recomputed_clean_log_probability": clean_lp,
                "recomputed_corrupt_log_probability": corrupt_lp,
            }
        )

        repeated_inputs = {
            key: value.repeat(len(SCOPES), 1) for key, value in corrupt_inputs.items()
        }
        for layer in args.layers:
            clean_state = clean_layer_outputs[layer][0]

            def patch_hook(
                _module: torch.nn.Module,
                _inputs: tuple[torch.Tensor, ...],
                output: torch.Tensor,
                *,
                clean_state: torch.Tensor = clean_state,
            ) -> torch.Tensor:
                patched = output.clone()
                patched[0, target_position, :] = clean_state[target_position, :]
                patched[1, partner_positions, :] = clean_state[partner_positions, :]
                both = sorted(set([target_position, *partner_positions]))
                patched[2, both, :] = clean_state[both, :]
                patched[3, 1 : len(clean_sequence) + 1, :] = clean_state[
                    1 : len(clean_sequence) + 1, :
                ]
                return patched

            handle = model.esm.encoder.layer[layer - 1].register_forward_hook(
                patch_hook
            )
            try:
                with torch.inference_mode():
                    patched_outputs = model(**repeated_inputs)
            finally:
                handle.remove()
            patched_lp = _native_log_probability(
                patched_outputs.logits, target_position, native_id
            ).detach().cpu().numpy()
            for scope, value in zip(SCOPES, patched_lp):
                absolute_recovery = float(value) - corrupt_lp
                output_rows.append(
                    {
                        "case_id": case.case_id,
                        "canonical_site_uid": case.canonical_site_uid,
                        "global_cluster_id": case.global_cluster_id,
                        "metal": case.metal,
                        "target_residue": case.target_residue,
                        "target_position": target_position,
                        "corruption_condition": args.corruption_condition,
                        "layer": layer,
                        "scope": scope,
                        "clean_log_probability": clean_lp,
                        "corrupt_log_probability": corrupt_lp,
                        "patched_log_probability": float(value),
                        "absolute_recovery": absolute_recovery,
                        "recovery_fraction": absolute_recovery / denominator
                        if abs(denominator) >= 1e-6
                        else np.nan,
                    }
                )
        del clean_outputs, corrupt_outputs, clean_layer_outputs
        if case_number % 5 == 0 or case_number == len(cases):
            print(
                f"processed_cases={case_number}/{len(cases)} "
                f"patch_rows={len(output_rows)}",
                flush=True,
            )

    patching = pd.DataFrame(output_rows)
    selected = pd.DataFrame(selected_rows)
    patching.to_csv(args.output_dir / "patching_results.tsv", sep="\t", index=False)
    selected.to_csv(args.output_dir / "selected_cases.tsv", sep="\t", index=False)
    layer_summary = (
        patching.groupby(["layer", "scope"], as_index=False)
        .agg(
            cases=("case_id", "nunique"),
            mean_absolute_recovery=("absolute_recovery", "mean"),
            median_absolute_recovery=("absolute_recovery", "median"),
            mean_recovery_fraction=("recovery_fraction", "mean"),
            median_recovery_fraction=("recovery_fraction", "median"),
        )
    )
    layer_summary.to_csv(args.output_dir / "layer_scope_summary.tsv", sep="\t", index=False)
    report = {
        "status": "completed",
        "scope": "exact clean-to-corrupt raw-hidden activation patching",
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
        "selection": {
            "corruption_condition": args.corruption_condition,
            "min_site_loss": args.min_site_loss,
            "min_specific_effect": args.min_specific_effect,
            "max_cases": args.max_cases,
            "selected_cases": int(len(selected)),
            "selected_clusters": int(selected["global_cluster_id"].nunique()),
        },
        "layers": args.layers,
        "scopes": list(SCOPES),
        "checks": {
            "finite_patched_log_probabilities": bool(
                np.isfinite(patching["patched_log_probability"]).all()
            ),
            "hook_count_after_run": sum(
                len(module._forward_hooks)
                for module in model.esm.encoder.layer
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
            "layer_scope_summary.tsv",
            "patching_results.tsv",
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
