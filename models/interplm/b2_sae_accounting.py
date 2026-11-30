"""Account for B0 causal effects in InterPLM SAE reconstruction and residual channels."""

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

from interplm.sae.dictionary import ReLUSAE
from models.interplm.b1_raw_hidden_patching import (
    _masked_inputs,
    _mutate,
    _native_log_probability,
    _select_cases,
)
from src.interpromet.e1_inference_inputs import sha256_file


DONOR_TOKENS = tuple("CDEH")
SCOPES = ("target", "partners", "target_partners", "all_tokens")
METHODS = (
    "raw_clean",
    "sae_reconstruction_delta",
    "residual_delta",
    "sae_plus_residual_delta",
    "clean_reconstruction",
)


def _require_new_output_dir(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {path}")
    path.mkdir(parents=True, exist_ok=True)


def _load_relu_sae(path: Path, device: str) -> ReLUSAE:
    state_dict = torch.load(
        path, map_location=torch.device(device), weights_only=True
    )
    dict_size, activation_dim = state_dict["encoder.weight"].shape
    normalize_to_sqrt_d = bool(
        state_dict.get("normalize_to_sqrt_d", torch.tensor(False)).item()
    )
    sae = ReLUSAE(
        activation_dim=activation_dim,
        dict_size=dict_size,
        normalize_to_sqrt_d=normalize_to_sqrt_d,
    ).to(device)
    sae.load_state_dict(state_dict)
    sae.eval()
    for parameter in sae.parameters():
        parameter.requires_grad_(False)
    return sae


def _sae_hook_module(
    model: EsmForMaskedLM, layer: int
) -> tuple[torch.nn.Module, str]:
    """Return the representation point used by the official InterPLM SAE."""
    if layer == model.config.num_hidden_layers:
        return model.esm.encoder.emb_layer_norm_after, "post_final_layer_norm"
    return model.esm.encoder.layer[layer - 1], "transformer_block_output"


def _scope_indices(
    scope: str,
    *,
    target_position: int,
    partner_positions: list[int],
    sequence_length: int,
) -> list[int]:
    if scope == "target":
        return [target_position]
    if scope == "partners":
        return sorted(set(partner_positions))
    if scope == "target_partners":
        return sorted(set([target_position, *partner_positions]))
    if scope == "all_tokens":
        return list(range(1, sequence_length + 1))
    raise ValueError(f"Unknown scope: {scope}")


def _make_patch(
    clean: torch.Tensor,
    corrupt: torch.Tensor,
    clean_reconstruction: torch.Tensor,
    corrupt_reconstruction: torch.Tensor,
    *,
    method: str,
    indices: list[int],
) -> torch.Tensor:
    """Return a corrupt state with one exact decomposition channel patched."""
    patched = corrupt.clone()
    index = torch.as_tensor(indices, device=corrupt.device, dtype=torch.long)
    clean_residual = clean - clean_reconstruction
    corrupt_residual = corrupt - corrupt_reconstruction
    if method == "raw_clean":
        patched[index] = clean[index]
    elif method == "sae_reconstruction_delta":
        patched[index] = corrupt[index] + (
            clean_reconstruction[index] - corrupt_reconstruction[index]
        )
    elif method == "residual_delta":
        patched[index] = corrupt[index] + (
            clean_residual[index] - corrupt_residual[index]
        )
    elif method == "sae_plus_residual_delta":
        patched[index] = corrupt[index] + (
            clean_reconstruction[index] - corrupt_reconstruction[index]
        ) + (clean_residual[index] - corrupt_residual[index])
    elif method == "clean_reconstruction":
        patched[index] = clean_reconstruction[index]
    else:
        raise ValueError(f"Unknown accounting method: {method}")
    return patched


def _reconstruction_stats(
    state: torch.Tensor,
    reconstruction: torch.Tensor,
    features: torch.Tensor,
    indices: list[int],
) -> dict[str, float]:
    index = torch.as_tensor(indices, device=state.device, dtype=torch.long)
    selected = state[index].float()
    selected_reconstruction = reconstruction[index].float()
    error = selected - selected_reconstruction
    relative_l2 = error.norm(dim=-1) / selected.norm(dim=-1).clamp_min(1e-8)
    cosine = torch.nn.functional.cosine_similarity(
        selected, selected_reconstruction, dim=-1
    )
    active = features[index].gt(0).sum(dim=-1).float()
    return {
        "mean_relative_l2_error": float(relative_l2.mean().cpu().item()),
        "mean_cosine_similarity": float(cosine.mean().cpu().item()),
        "mean_active_features": float(active.mean().cpu().item()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b0-results", type=Path, required=True)
    parser.add_argument("--variant-manifest", type=Path, required=True)
    parser.add_argument("--metalpdb", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--model-name", default="facebook/esm2_t33_650M_UR50D"
    )
    parser.add_argument("--sae-repo", default="Elana/InterPLM-esm2-650m")
    parser.add_argument(
        "--sae-revision",
        default="5121c4c7f3ad0b5fbe0f3b9a457969192bb9912f",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--layers", nargs="+", type=int, default=[30, 33])
    parser.add_argument("--corruption-condition", default="site_joint")
    parser.add_argument("--min-site-loss", type=float, default=0.10)
    parser.add_argument("--min-specific-effect", type=float, default=0.05)
    parser.add_argument("--max-cases", type=int, default=200)
    parser.add_argument("--train-cases", type=int, default=100)
    parser.add_argument("--patch-batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260721)
    args = parser.parse_args()
    if sorted(set(args.layers)) != args.layers:
        raise ValueError("--layers must be unique and sorted")
    if args.patch_batch_size < 1:
        raise ValueError("--patch-batch-size must be positive")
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
    if not 1 <= args.train_cases < len(cases):
        raise ValueError("--train-cases must leave a non-empty held-out partition")
    cases["split"] = "test"
    cases.loc[: args.train_cases - 1, "split"] = "train"

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name, clean_up_tokenization_spaces=True, local_files_only=True
    )
    model = EsmForMaskedLM.from_pretrained(
        args.model_name, local_files_only=True
    ).to(args.device)
    model.eval()
    if args.layers[-1] > model.config.num_hidden_layers:
        raise ValueError("Requested layer exceeds model depth")
    layer_modules: dict[int, torch.nn.Module] = {}
    hook_points: dict[int, str] = {}
    for layer in args.layers:
        layer_modules[layer], hook_points[layer] = _sae_hook_module(model, layer)
    donor_ids = torch.as_tensor(
        [tokenizer.convert_tokens_to_ids(token) for token in DONOR_TOKENS],
        device=args.device,
        dtype=torch.long,
    )

    sae_paths: dict[int, Path] = {}
    saes: dict[int, ReLUSAE] = {}
    for layer in args.layers:
        path = Path(
            hf_hub_download(
                repo_id=args.sae_repo,
                filename=f"layer_{layer}/ae_normalized.pt",
                revision=args.sae_revision,
                local_files_only=True,
            )
        )
        sae_paths[layer] = path
        saes[layer] = _load_relu_sae(path, args.device)
        if saes[layer].activation_dim != model.config.hidden_size:
            raise ValueError(
                f"Layer {layer} SAE activation dim does not match ESM hidden size"
            )

    patch_rows: list[dict[str, Any]] = []
    accounting_rows: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []
    max_decomposition_error = 0.0
    max_raw_equivalence_error = 0.0

    for case_number, case in enumerate(cases.itertuples(index=False), start=1):
        clean_sequence = str(case.uniprot_sequence)
        corrupt_sequence = _mutate(
            clean_sequence, json.loads(case.mutations_json)
        )
        target_position = int(case.target_position)
        partner_positions = [
            int(mutation[0]) for mutation in json.loads(case.mutations_json)
        ]
        native_id = tokenizer.convert_tokens_to_ids(str(case.target_residue))
        clean_inputs = _masked_inputs(
            tokenizer, clean_sequence, target_position, args.device
        )
        corrupt_inputs = _masked_inputs(
            tokenizer, corrupt_sequence, target_position, args.device
        )
        clean_states: dict[int, torch.Tensor] = {}
        corrupt_states: dict[int, torch.Tensor] = {}

        clean_handles = []
        for layer in args.layers:
            def clean_hook(
                _module: torch.nn.Module,
                _inputs: tuple[torch.Tensor, ...],
                output: torch.Tensor,
                *,
                layer: int = layer,
            ) -> None:
                clean_states[layer] = output.detach().clone()

            clean_handles.append(
                layer_modules[layer].register_forward_hook(clean_hook)
            )
        try:
            with torch.inference_mode():
                clean_outputs = model(**clean_inputs)
        finally:
            for handle in clean_handles:
                handle.remove()

        corrupt_handles = []
        for layer in args.layers:
            def corrupt_hook(
                _module: torch.nn.Module,
                _inputs: tuple[torch.Tensor, ...],
                output: torch.Tensor,
                *,
                layer: int = layer,
            ) -> None:
                corrupt_states[layer] = output.detach().clone()

            corrupt_handles.append(
                layer_modules[layer].register_forward_hook(corrupt_hook)
            )
        try:
            with torch.inference_mode():
                corrupt_outputs = model(**corrupt_inputs)
        finally:
            for handle in corrupt_handles:
                handle.remove()

        clean_lp = float(
            _native_log_probability(
                clean_outputs.logits, target_position, native_id
            )[0].cpu().item()
        )
        corrupt_lp = float(
            _native_log_probability(
                corrupt_outputs.logits, target_position, native_id
            )[0].cpu().item()
        )
        clean_donor_lp = float(
            torch.logsumexp(
                torch.log_softmax(
                    clean_outputs.logits[:, target_position, :].float(), dim=-1
                ).index_select(1, donor_ids),
                dim=1,
            )[0].cpu().item()
        )
        corrupt_donor_lp = float(
            torch.logsumexp(
                torch.log_softmax(
                    corrupt_outputs.logits[:, target_position, :].float(), dim=-1
                ).index_select(1, donor_ids),
                dim=1,
            )[0].cpu().item()
        )
        selected_rows.append(
            {
                "case_id": case.case_id,
                "canonical_site_uid": case.canonical_site_uid,
                "global_cluster_id": case.global_cluster_id,
                "metal": case.metal,
                "target_residue": case.target_residue,
                "target_position": target_position,
                "partner_positions_json": json.dumps(partner_positions),
                "split": case.split,
                "clean_log_probability": clean_lp,
                "corrupt_log_probability": corrupt_lp,
                "clean_donor_log_probability": clean_donor_lp,
                "corrupt_donor_log_probability": corrupt_donor_lp,
                "behavior_gap": clean_lp - corrupt_lp,
                "donor_behavior_gap": clean_donor_lp - corrupt_donor_lp,
            }
        )

        for layer in args.layers:
            clean_state = clean_states[layer][0]
            corrupt_state = corrupt_states[layer][0]
            sae = saes[layer]
            with torch.inference_mode():
                clean_reconstruction, clean_features = sae(
                    clean_state, output_features=True, unnormalize=True
                )
                corrupt_reconstruction, corrupt_features = sae(
                    corrupt_state, output_features=True, unnormalize=True
                )
            clean_residual = clean_state - clean_reconstruction
            corrupt_residual = corrupt_state - corrupt_reconstruction
            decomposition_error = max(
                float(
                    (clean_reconstruction + clean_residual - clean_state)
                    .abs().max().cpu().item()
                ),
                float(
                    (corrupt_reconstruction + corrupt_residual - corrupt_state)
                    .abs().max().cpu().item()
                ),
            )
            max_decomposition_error = max(
                max_decomposition_error, decomposition_error
            )

            for state_name, state, reconstruction, features in (
                ("clean", clean_state, clean_reconstruction, clean_features),
                (
                    "corrupt",
                    corrupt_state,
                    corrupt_reconstruction,
                    corrupt_features,
                ),
            ):
                for scope in SCOPES:
                    indices = _scope_indices(
                        scope,
                        target_position=target_position,
                        partner_positions=partner_positions,
                        sequence_length=len(clean_sequence),
                    )
                    stats = _reconstruction_stats(
                        state, reconstruction, features, indices
                    )
                    accounting_rows.append(
                        {
                            "case_id": case.case_id,
                            "global_cluster_id": case.global_cluster_id,
                            "metal": case.metal,
                            "target_residue": case.target_residue,
                            "split": case.split,
                            "layer": layer,
                            "state": state_name,
                            "scope": scope,
                            "positions": len(indices),
                            **stats,
                        }
                    )

            specs = [(method, scope) for method in METHODS for scope in SCOPES]
            layer_module = layer_modules[layer]
            for start in range(0, len(specs), args.patch_batch_size):
                chunk = specs[start : start + args.patch_batch_size]
                repeated_inputs = {
                    key: value.repeat(len(chunk), 1)
                    for key, value in corrupt_inputs.items()
                }
                patch_states: list[torch.Tensor] = []
                patch_indices: list[list[int]] = []
                for method, scope in chunk:
                    indices = _scope_indices(
                        scope,
                        target_position=target_position,
                        partner_positions=partner_positions,
                        sequence_length=len(clean_sequence),
                    )
                    patch_states.append(
                        _make_patch(
                            clean_state,
                            corrupt_state,
                            clean_reconstruction,
                            corrupt_reconstruction,
                            method=method,
                            indices=indices,
                        )
                    )
                    patch_indices.append(indices)
                stacked_states = torch.stack(patch_states).to(
                    device=args.device, dtype=corrupt_state.dtype
                )

                def patch_hook(
                    _module: torch.nn.Module,
                    _inputs: tuple[torch.Tensor, ...],
                    output: torch.Tensor,
                    *,
                    stacked_states: torch.Tensor = stacked_states,
                    patch_indices: list[list[int]] = patch_indices,
                ) -> torch.Tensor:
                    patched = output.clone()
                    for row_index, indices in enumerate(patch_indices):
                        patched[row_index, indices, :] = stacked_states[
                            row_index, indices, :
                        ]
                    return patched

                handle = layer_module.register_forward_hook(patch_hook)
                try:
                    with torch.inference_mode():
                        patched_outputs = model(**repeated_inputs)
                finally:
                    handle.remove()
                patched_native = _native_log_probability(
                    patched_outputs.logits, target_position, native_id
                ).detach().cpu().numpy()
                patched_donor = (
                    torch.logsumexp(
                        torch.log_softmax(
                            patched_outputs.logits[:, target_position, :].float(),
                            dim=-1,
                        ).index_select(1, donor_ids),
                        dim=1,
                    ).detach().cpu().numpy()
                )
                for (method, scope), native_lp, donor_lp in zip(
                    chunk, patched_native, patched_donor
                ):
                    native_absolute = float(native_lp) - corrupt_lp
                    donor_absolute = float(donor_lp) - corrupt_donor_lp
                    patch_rows.append(
                        {
                            "case_id": case.case_id,
                            "global_cluster_id": case.global_cluster_id,
                            "metal": case.metal,
                            "target_residue": case.target_residue,
                            "split": case.split,
                            "layer": layer,
                            "method": method,
                            "scope": scope,
                            "clean_log_probability": clean_lp,
                            "corrupt_log_probability": corrupt_lp,
                            "patched_log_probability": float(native_lp),
                            "absolute_recovery": native_absolute,
                            "recovery_fraction": native_absolute / (clean_lp - corrupt_lp)
                            if abs(clean_lp - corrupt_lp) >= 1e-6
                            else np.nan,
                            "clean_donor_log_probability": clean_donor_lp,
                            "corrupt_donor_log_probability": corrupt_donor_lp,
                            "patched_donor_log_probability": float(donor_lp),
                            "donor_absolute_recovery": donor_absolute,
                            "donor_recovery_fraction": donor_absolute
                            / (clean_donor_lp - corrupt_donor_lp)
                            if abs(clean_donor_lp - corrupt_donor_lp) >= 0.05
                            else np.nan,
                        }
                    )

            for scope in SCOPES:
                indices = _scope_indices(
                    scope,
                    target_position=target_position,
                    partner_positions=partner_positions,
                    sequence_length=len(clean_sequence),
                )
                raw_patch = _make_patch(
                    clean_state,
                    corrupt_state,
                    clean_reconstruction,
                    corrupt_reconstruction,
                    method="raw_clean",
                    indices=indices,
                )
                summed_patch = _make_patch(
                    clean_state,
                    corrupt_state,
                    clean_reconstruction,
                    corrupt_reconstruction,
                    method="sae_plus_residual_delta",
                    indices=indices,
                )
                max_raw_equivalence_error = max(
                    max_raw_equivalence_error,
                    float((raw_patch - summed_patch).abs().max().cpu().item()),
                )
            del clean_features, corrupt_features

        del clean_outputs, corrupt_outputs, clean_states, corrupt_states
        if case_number % 5 == 0 or case_number == len(cases):
            print(
                f"processed_cases={case_number}/{len(cases)} "
                f"patch_rows={len(patch_rows)}",
                flush=True,
            )

    patching = pd.DataFrame(patch_rows)
    accounting = pd.DataFrame(accounting_rows)
    selected = pd.DataFrame(selected_rows)
    patching.to_csv(
        args.output_dir / "sae_channel_patching.tsv", sep="\t", index=False
    )
    accounting.to_csv(
        args.output_dir / "representation_accounting.tsv", sep="\t", index=False
    )
    selected.to_csv(
        args.output_dir / "selected_cases.tsv", sep="\t", index=False
    )
    report = {
        "status": "completed",
        "scope": "InterPLM SAE reconstruction-residual causal accounting",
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
        "sae": {
            "repo": args.sae_repo,
            "revision": args.sae_revision,
            "layers": {
                str(layer): {
                    "path": str(sae_paths[layer]),
                    "sha256": sha256_file(sae_paths[layer]),
                    "activation_dim": saes[layer].activation_dim,
                    "dict_size": saes[layer].dict_size,
                    "normalize_to_sqrt_d": bool(
                        saes[layer].normalize_to_sqrt_d
                    ),
                    "hook_point": hook_points[layer],
                }
                for layer in args.layers
            },
        },
        "selection": {
            "corruption_condition": args.corruption_condition,
            "min_site_loss": args.min_site_loss,
            "min_specific_effect": args.min_specific_effect,
            "selected_cases": int(len(selected)),
            "selected_clusters": int(selected["global_cluster_id"].nunique()),
            "train_cases": int(selected["split"].eq("train").sum()),
            "test_cases": int(selected["split"].eq("test").sum()),
            "train_test_cluster_overlap": int(
                len(
                    set(
                        selected.loc[
                            selected["split"].eq("train"), "global_cluster_id"
                        ]
                    )
                    & set(
                        selected.loc[
                            selected["split"].eq("test"), "global_cluster_id"
                        ]
                    )
                )
            ),
        },
        "layers": args.layers,
        "methods": list(METHODS),
        "scopes": list(SCOPES),
        "checks": {
            "max_decomposition_identity_error": max_decomposition_error,
            "max_raw_vs_sae_plus_residual_state_error": max_raw_equivalence_error,
            "finite_patched_log_probabilities": bool(
                np.isfinite(patching["patched_log_probability"]).all()
                and np.isfinite(patching["patched_donor_log_probability"]).all()
            ),
            "hook_count_after_run": sum(
                len(module._forward_hooks) for module in layer_modules.values()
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
            "representation_accounting.tsv",
            "run_report.json",
            "sae_channel_patching.tsv",
            "selected_cases.tsv",
        ],
    }
    (args.output_dir / "run_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
