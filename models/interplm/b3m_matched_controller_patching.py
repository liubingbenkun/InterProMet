"""Matched-capacity controller audit for layer-33 causal interventions.

The learned SAE re-encoder is compared with equally sized controllers that
receive raw hidden-state coordinates.  Input coordinate system and output
basis are crossed while keeping the train/test split, ridge fitting, execution
rank, dose grid, and exact patch locus fixed.  Both corrupt-to-clean recovery
(sufficiency) and clean-to-corrupt subtraction (reverse necessity) are tested.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, EsmForMaskedLM

from models.interplm.b1_raw_hidden_patching import _masked_inputs, _mutate
from models.interplm.b2_sae_accounting import _load_relu_sae, _sae_hook_module
from models.interplm.b3b_group_reencoder_patching import (
    DONOR_TOKENS,
    STANDARD_AA,
    _conditional_probabilities,
    _conditional_tv,
    _delta_geometry,
    _load_case_inputs,
    _log_probability,
    _require_new_output_dir,
)
from models.interplm.b3e_selector_executor_patching import _parse_groups
from models.interplm.b3f_family_heldout_patching import _load_confirmation_cases
from src.interpromet.b3b_reencoder_screen import _target_basis
from src.interpromet.behavior_aware_group_reencoder import (
    GroupReencoder,
    coordinate_to_hidden,
    fit_group_reencoder,
)
from src.interpromet.contrastive_dictionary_pursuit import (
    project_rows,
    residual_expanded_composite_basis,
)
from src.interpromet.e1_inference_inputs import sha256_file


@dataclass(frozen=True)
class Controller:
    name: str
    input_family: str
    output_family: str
    feature_budget: int
    execution_rank: int
    basis: np.ndarray
    reencoder: GroupReencoder | None
    input_transform: Callable[[np.ndarray, np.ndarray], np.ndarray] | None
    fixed_vector: np.ndarray | None = None
    negative_control: bool = False
    random_seed: int = -1

    def vector(self, raw_delta: np.ndarray, feature_delta: np.ndarray) -> np.ndarray:
        if self.fixed_vector is not None:
            return self.fixed_vector[None, :].astype(np.float32)
        if self.reencoder is None or self.input_transform is None:
            raise RuntimeError(f"Controller {self.name} is incomplete")
        coordinates = self.reencoder.predict(
            self.input_transform(raw_delta, feature_delta)
        )
        return coordinate_to_hidden(coordinates, self.basis)


def _weighted_right_singular_vectors(
    values: np.ndarray,
    weights: np.ndarray,
    rank: int,
) -> np.ndarray:
    weighted = np.asarray(values, dtype=np.float64) * np.sqrt(weights)[:, None]
    _, _, vt = np.linalg.svd(weighted, full_matrices=False)
    return vt[:rank].T.astype(np.float32)


def _top_variance_neurons(
    values: np.ndarray,
    weights: np.ndarray,
    budget: int,
) -> np.ndarray:
    second_moment = np.average(
        np.square(values, dtype=np.float64), axis=0, weights=weights
    )
    return np.argsort(-second_moment, kind="stable")[:budget].astype(np.int64)


def _random_orthonormal(
    dimension: int,
    budget: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(dimension, budget))
    q, _ = np.linalg.qr(matrix, mode="reduced")
    return q[:, :budget].astype(np.float32)


def _stratified_permutation(
    labels: np.ndarray,
    seed: int,
) -> np.ndarray:
    labels = np.asarray(labels).astype(str)
    output = np.arange(len(labels), dtype=np.int64)
    rng = np.random.default_rng(seed)
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        output[indices] = rng.permutation(indices)
    return output


def _fit_controllers(
    raw: np.ndarray,
    features: np.ndarray,
    cases: pd.DataFrame,
    train_mask: np.ndarray,
    groups: dict[str, np.ndarray],
    decoder: np.ndarray,
    *,
    budgets: tuple[int, ...],
    rank: int,
    random_seeds: tuple[int, ...],
    seed: int,
) -> tuple[list[Controller], pd.DataFrame, dict[int, np.ndarray]]:
    train_raw = raw[train_mask]
    train_features = features[train_mask]
    weights = np.ones(len(train_raw), dtype=np.float64)
    group_ids = cases.loc[train_mask, "global_cluster_id"].astype(str).to_numpy()
    target_basis = _target_basis(train_raw, 1, weights)
    raw_basis = _target_basis(train_raw, rank, weights)
    controllers: list[Controller] = []
    model_rows: list[dict[str, object]] = []
    sae_bases: dict[int, np.ndarray] = {}

    for budget in budgets:
        group_name = f"maximin_top{budget}"
        if group_name not in groups:
            raise ValueError(f"Missing frozen group {group_name}")
        feature_group = groups[group_name]
        if len(feature_group) != budget:
            raise ValueError(
                f"{group_name} has {len(feature_group)} features, expected {budget}"
            )
        sae_basis, _, _ = residual_expanded_composite_basis(
            decoder,
            feature_group,
            target_basis,
            train_raw,
            weights,
            rank,
        )
        sae_bases[budget] = sae_basis
        pca_basis = _weighted_right_singular_vectors(train_raw, weights, budget)
        top_neurons = _top_variance_neurons(train_raw, weights, budget)

        transforms: dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
            "selected_sae": (
                lambda _raw, z, group=feature_group: z[:, group]
            ),
            "raw_pca": (
                lambda h, _z, basis=pca_basis: h @ basis
            ),
            "raw_top_neurons": (
                lambda h, _z, neurons=top_neurons: h[:, neurons]
            ),
        }
        output_bases = {
            "sae_decoder_span": sae_basis,
            "raw_svd": raw_basis,
        }
        factorial = (
            ("selected_sae", "sae_decoder_span"),
            ("raw_pca", "sae_decoder_span"),
            ("selected_sae", "raw_svd"),
            ("raw_pca", "raw_svd"),
            ("raw_top_neurons", "raw_svd"),
        )
        for input_family, output_family in factorial:
            transform = transforms[input_family]
            basis = output_bases[output_family]
            reencoder = fit_group_reencoder(
                transform(train_raw, train_features),
                train_raw @ basis,
                weights,
                group_ids,
            )
            name = f"{input_family}_to_{output_family}"
            controllers.append(
                Controller(
                    name=name,
                    input_family=input_family,
                    output_family=output_family,
                    feature_budget=budget,
                    execution_rank=basis.shape[1],
                    basis=basis,
                    reencoder=reencoder,
                    input_transform=transform,
                )
            )
            model_rows.append(
                {
                    "controller": name,
                    "feature_budget": budget,
                    "execution_rank": basis.shape[1],
                    "input_family": input_family,
                    "output_family": output_family,
                    "random_seed": -1,
                    "negative_control": False,
                    "alpha": reencoder.alpha,
                    "cv_normalized_mse": reencoder.cv_normalized_mse,
                    "train_normalized_mse": reencoder.train_normalized_mse,
                    "parameter_count": int(budget * basis.shape[1]),
                    "input_metadata": (
                        json.dumps(top_neurons.tolist())
                        if input_family == "raw_top_neurons"
                        else ""
                    ),
                }
            )

        permutation = _stratified_permutation(
            cases.loc[train_mask, "target_residue"].to_numpy(),
            seed + budget,
        )
        shuffled_transform = transforms["selected_sae"]
        shuffled = fit_group_reencoder(
            shuffled_transform(train_raw, train_features),
            (train_raw @ sae_basis)[permutation],
            weights,
            group_ids,
        )
        shuffled_name = "selected_sae_to_sae_decoder_span_shuffled_target"
        controllers.append(
            Controller(
                name=shuffled_name,
                input_family="selected_sae",
                output_family="sae_decoder_span",
                feature_budget=budget,
                execution_rank=sae_basis.shape[1],
                basis=sae_basis,
                reencoder=shuffled,
                input_transform=shuffled_transform,
                negative_control=True,
                random_seed=seed + budget,
            )
        )
        model_rows.append(
            {
                "controller": shuffled_name,
                "feature_budget": budget,
                "execution_rank": sae_basis.shape[1],
                "input_family": "selected_sae",
                "output_family": "sae_decoder_span",
                "random_seed": seed + budget,
                "negative_control": True,
                "alpha": shuffled.alpha,
                "cv_normalized_mse": shuffled.cv_normalized_mse,
                "train_normalized_mse": shuffled.train_normalized_mse,
                "parameter_count": int(budget * sae_basis.shape[1]),
                "input_metadata": "target coordinates permuted within donor type",
            }
        )

        for random_seed in random_seeds:
            sketch = _random_orthonormal(
                train_raw.shape[1], budget, seed + 1000 * budget + random_seed
            )
            transform = lambda h, _z, basis=sketch: h @ basis
            reencoder = fit_group_reencoder(
                transform(train_raw, train_features),
                train_raw @ raw_basis,
                weights,
                group_ids,
            )
            name = f"raw_random_sketch_to_raw_svd_s{random_seed}"
            controllers.append(
                Controller(
                    name=name,
                    input_family="raw_random_sketch",
                    output_family="raw_svd",
                    feature_budget=budget,
                    execution_rank=raw_basis.shape[1],
                    basis=raw_basis,
                    reencoder=reencoder,
                    input_transform=transform,
                    random_seed=random_seed,
                )
            )
            model_rows.append(
                {
                    "controller": name,
                    "feature_budget": budget,
                    "execution_rank": raw_basis.shape[1],
                    "input_family": "raw_random_sketch",
                    "output_family": "raw_svd",
                    "random_seed": random_seed,
                    "negative_control": False,
                    "alpha": reencoder.alpha,
                    "cv_normalized_mse": reencoder.cv_normalized_mse,
                    "train_normalized_mse": reencoder.train_normalized_mse,
                    "parameter_count": int(budget * raw_basis.shape[1]),
                    "input_metadata": "",
                }
            )

        mean_vector = np.average(train_raw, axis=0, weights=weights).astype(np.float32)
        controllers.append(
            Controller(
                name="mean_raw_direction",
                input_family="none",
                output_family="raw_hidden",
                feature_budget=budget,
                execution_rank=1,
                basis=np.empty((raw.shape[1], 0), dtype=np.float32),
                reencoder=None,
                input_transform=None,
                fixed_vector=mean_vector,
            )
        )
        model_rows.append(
            {
                "controller": "mean_raw_direction",
                "feature_budget": budget,
                "execution_rank": 1,
                "input_family": "none",
                "output_family": "raw_hidden",
                "random_seed": -1,
                "negative_control": False,
                "alpha": np.nan,
                "cv_normalized_mse": np.nan,
                "train_normalized_mse": np.nan,
                "parameter_count": int(raw.shape[1]),
                "input_metadata": "train-only weighted mean clean-minus-corrupt vector",
            }
        )
    return controllers, pd.DataFrame(model_rows), sae_bases


def _load_evaluation_cases(
    args: argparse.Namespace,
    training_cases: pd.DataFrame,
) -> pd.DataFrame:
    if args.cohort == "development":
        cases = _load_case_inputs(
            args.b3a_run / "selected_cases.tsv",
            args.variant_manifest,
            args.metalpdb,
            args.corruption_condition,
        )
        cases = cases[cases["split"].eq("test")].copy()
    else:
        cases = _load_confirmation_cases(
            args.confirmation_cases,
            args.metalpdb,
        )
        cases = cases[cases["confirmation_tier"].eq("primary")].copy()
        if set(cases["case_id"]) & set(training_cases["case_id"]):
            raise ValueError("Confirmation cases overlap development cases")
        if set(cases["global_cluster_id"]) & set(
            training_cases["global_cluster_id"]
        ):
            raise ValueError("Confirmation NR30 clusters overlap development")
        if cases["shared_development_semantic_count"].astype(int).max() != 0:
            raise ValueError("Confirmation semantics overlap development")
    if args.max_cases > 0:
        cases = cases.head(args.max_cases).copy()
    return cases.reset_index(drop=True)


def _native_log_probability(logits: torch.Tensor, token_id: int) -> torch.Tensor:
    return torch.log_softmax(logits.float(), dim=1)[:, token_id]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b3a-run", type=Path, required=True)
    parser.add_argument("--group-file", type=Path, required=True)
    parser.add_argument("--variant-manifest", type=Path)
    parser.add_argument("--confirmation-cases", type=Path)
    parser.add_argument("--metalpdb", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--cohort", choices=["development", "confirmation"], required=True
    )
    parser.add_argument("--budgets", nargs="+", type=int, default=[16, 32])
    parser.add_argument("--execution-rank", type=int, default=8)
    parser.add_argument(
        "--random-seeds",
        nargs="+",
        type=int,
        default=[11, 23, 37, 41, 53, 67, 79, 83, 97, 101],
    )
    parser.add_argument(
        "--scales",
        nargs="+",
        type=float,
        default=[0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0],
    )
    parser.add_argument("--layer", type=int, default=33)
    parser.add_argument("--model-name", default="facebook/esm2_t33_650M_UR50D")
    parser.add_argument("--sae-repo", default="Elana/InterPLM-esm2-650m")
    parser.add_argument(
        "--sae-revision",
        default="5121c4c7f3ad0b5fbe0f3b9a457969192bb9912f",
    )
    parser.add_argument("--corruption-condition", default="site_joint")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--patch-batch-size", type=int, default=16)
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260729)
    args = parser.parse_args()

    if args.cohort == "development" and args.variant_manifest is None:
        parser.error("--variant-manifest is required for development")
    if args.cohort == "confirmation" and args.confirmation_cases is None:
        parser.error("--confirmation-cases is required for confirmation")
    if sorted(set(args.budgets)) != args.budgets:
        parser.error("--budgets must be unique and sorted")
    if sorted(set(args.scales)) != args.scales:
        parser.error("--scales must be unique and sorted")
    if 0.0 not in args.scales or 1.0 not in args.scales:
        parser.error("--scales must include 0 and 1")
    _require_new_output_dir(args.output_dir)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    checkpoint_path = args.b3a_run / "feature_delta_checkpoint.npz"
    checkpoint = np.load(checkpoint_path)
    raw = checkpoint["raw_delta"].astype(np.float32)
    features = checkpoint["feature_delta"].astype(np.float32)
    split = checkpoint["split"].astype(str)
    training_cases = pd.read_csv(
        args.b3a_run / "selected_cases.tsv", sep="\t", low_memory=False
    )
    if len(training_cases) != len(raw) or len(training_cases) != len(features):
        raise ValueError("B3A cases and checkpoints disagree")
    train_mask = split == "train"
    if int(train_mask.sum()) != 100:
        raise ValueError("Frozen protocol expects exactly 100 training cases")

    group_names = tuple(f"maximin_top{budget}" for budget in args.budgets)
    groups = _parse_groups(args.group_file, group_names)
    evaluation_cases = _load_evaluation_cases(args, training_cases)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        clean_up_tokenization_spaces=True,
        local_files_only=True,
    )
    model = EsmForMaskedLM.from_pretrained(
        args.model_name, local_files_only=True
    ).to(args.device)
    model.eval()
    layer_module, _ = _sae_hook_module(model, args.layer)
    sae_path = Path(
        hf_hub_download(
            repo_id=args.sae_repo,
            filename=f"layer_{args.layer}/ae_normalized.pt",
            revision=args.sae_revision,
            local_files_only=True,
        )
    )
    sae = _load_relu_sae(sae_path, args.device)
    decoder = sae.decoder.weight.detach().float().cpu().numpy()
    controllers, controller_models, sae_bases = _fit_controllers(
        raw,
        features,
        training_cases,
        train_mask,
        groups,
        decoder,
        budgets=tuple(args.budgets),
        rank=args.execution_rank,
        random_seeds=tuple(args.random_seeds),
        seed=args.seed,
    )

    donor_ids = torch.as_tensor(
        [tokenizer.convert_tokens_to_ids(token) for token in DONOR_TOKENS],
        device=args.device,
        dtype=torch.long,
    )
    aa_ids = torch.as_tensor(
        [tokenizer.convert_tokens_to_ids(token) for token in STANDARD_AA],
        device=args.device,
        dtype=torch.long,
    )
    rows: list[dict[str, object]] = []
    max_full_raw_exactness_error = 0.0

    for case_number, case in enumerate(
        evaluation_cases.itertuples(index=False), start=1
    ):
        clean_sequence = str(case.uniprot_sequence)
        corrupt_sequence = _mutate(
            clean_sequence, json.loads(case.site_mutations_json)
        )
        target_position = int(case.target_position)
        inputs = {
            "clean": _masked_inputs(
                tokenizer, clean_sequence, target_position, args.device
            ),
            "corrupt": _masked_inputs(
                tokenizer, corrupt_sequence, target_position, args.device
            ),
        }
        states: dict[str, torch.Tensor] = {}
        logits: dict[str, torch.Tensor] = {}
        for condition in ("clean", "corrupt"):

            def capture(
                _module: torch.nn.Module,
                _module_inputs: tuple[torch.Tensor, ...],
                output: torch.Tensor,
                *,
                condition: str = condition,
            ) -> None:
                states[condition] = output.detach().clone()

            handle = layer_module.register_forward_hook(capture)
            try:
                with torch.inference_mode():
                    output = model(**inputs[condition])
            finally:
                handle.remove()
            logits[condition] = output.logits[:, target_position, :].detach()

        clean_state = states["clean"][0, target_position]
        corrupt_state = states["corrupt"][0, target_position]
        raw_delta = (
            (clean_state - corrupt_state).float().cpu().numpy()[None, :]
        )
        with torch.inference_mode():
            _, clean_z = sae(
                clean_state.unsqueeze(0), output_features=True, unnormalize=True
            )
            _, corrupt_z = sae(
                corrupt_state.unsqueeze(0), output_features=True, unnormalize=True
            )
        feature_delta = (clean_z - corrupt_z).float().cpu().numpy()

        native_id = tokenizer.convert_tokens_to_ids(str(case.target_residue))
        endpoint_values: dict[str, dict[str, object]] = {}
        for condition in ("clean", "corrupt"):
            condition_logits = logits[condition]
            endpoint_values[condition] = {
                "native_lp": float(
                    _native_log_probability(condition_logits, native_id)[0].cpu()
                ),
                "donor_lp": float(
                    _log_probability(
                        condition_logits.unsqueeze(1), 0, donor_ids
                    )[0].cpu()
                ),
                "aa_probabilities": _conditional_probabilities(
                    condition_logits, aa_ids
                ),
            }
        behavior_gap = (
            float(endpoint_values["clean"]["donor_lp"])
            - float(endpoint_values["corrupt"]["donor_lp"])
        )
        if behavior_gap < 0.05:
            continue

        specs: list[
            tuple[str, int, int, str, str, int, bool, float, np.ndarray, str]
        ] = []
        for controller in controllers:
            vector = controller.vector(raw_delta, feature_delta)
            for direction in ("sufficiency", "reverse_necessity"):
                for scale in args.scales:
                    specs.append(
                        (
                            controller.name,
                            controller.feature_budget,
                            controller.execution_rank,
                            controller.input_family,
                            controller.output_family,
                            controller.random_seed,
                            controller.negative_control,
                            scale,
                            vector,
                        )
                        + (direction,)
                    )
        for budget in args.budgets:
            group = groups[f"maximin_top{budget}"]
            natural = (feature_delta[:, group] @ decoder[:, group].T).astype(
                np.float32
            )
            oracle = project_rows(raw_delta, sae_bases[budget])
            for name, input_family, output_family, vector in (
                ("natural_sae_decoder", "selected_sae", "sae_decoder_span", natural),
                ("sae_span_oracle", "raw_hidden", "sae_decoder_span", oracle),
            ):
                for direction in ("sufficiency", "reverse_necessity"):
                    for scale in args.scales:
                        specs.append(
                        (
                            name,
                            budget,
                            (
                                budget
                                if name == "natural_sae_decoder"
                                else args.execution_rank
                                if name == "sae_span_oracle"
                                else args.execution_rank
                            ),
                            input_family,
                            output_family,
                                -1,
                                False,
                                scale,
                                vector,
                                direction,
                            )
                        )
        for direction in ("sufficiency", "reverse_necessity"):
            for scale in args.scales:
                specs.append(
                    (
                        "full_raw",
                        -1,
                        raw.shape[1],
                        "raw_hidden",
                        "raw_hidden",
                        -1,
                        False,
                        scale,
                        raw_delta,
                        direction,
                    )
                )

        for start in range(0, len(specs), args.patch_batch_size):
            chunk = specs[start : start + args.patch_batch_size]
            for direction in ("sufficiency", "reverse_necessity"):
                directional = [spec for spec in chunk if spec[9] == direction]
                if not directional:
                    continue
                origin = "corrupt" if direction == "sufficiency" else "clean"
                endpoint = "clean" if direction == "sufficiency" else "corrupt"
                sign = 1.0 if direction == "sufficiency" else -1.0
                repeated_inputs = {
                    key: value.repeat(len(directional), 1)
                    for key, value in inputs[origin].items()
                }
                origin_state = states[origin][0, target_position]
                patch_states = torch.as_tensor(
                    np.stack(
                        [
                            origin_state.float().cpu().numpy()
                            + sign * spec[7] * spec[8][0]
                            for spec in directional
                        ]
                    ),
                    device=args.device,
                    dtype=next(model.parameters()).dtype,
                )

                def patch_hook(
                    _module: torch.nn.Module,
                    _module_inputs: tuple[torch.Tensor, ...],
                    output: torch.Tensor,
                    *,
                    patch_states: torch.Tensor = patch_states,
                ) -> torch.Tensor:
                    patched = output.clone()
                    patched[:, target_position, :] = patch_states
                    return patched

                handle = layer_module.register_forward_hook(patch_hook)
                try:
                    with torch.inference_mode():
                        patched_output = model(**repeated_inputs)
                finally:
                    handle.remove()
                patched_logits = patched_output.logits[:, target_position, :]
                native_lp = _native_log_probability(patched_logits, native_id)
                donor_lp = torch.logsumexp(
                    torch.log_softmax(patched_logits.float(), dim=1).index_select(
                        1, donor_ids
                    ),
                    dim=1,
                )
                endpoint_logits = logits[endpoint].repeat(len(directional), 1)
                endpoint_tv = _conditional_tv(
                    patched_logits, endpoint_logits, aa_ids
                )
                patched_probabilities = _conditional_probabilities(
                    patched_logits, aa_ids
                )
                cosine, projection, off_axis = _delta_geometry(
                    patched_probabilities,
                    endpoint_values[origin]["aa_probabilities"].repeat(
                        len(directional), 1
                    ),
                    endpoint_values[endpoint]["aa_probabilities"].repeat(
                        len(directional), 1
                    ),
                )
                origin_native = float(endpoint_values[origin]["native_lp"])
                endpoint_native = float(endpoint_values[endpoint]["native_lp"])
                origin_donor = float(endpoint_values[origin]["donor_lp"])
                endpoint_donor = float(endpoint_values[endpoint]["donor_lp"])
                for spec, native, donor, tv, cos, proj, off in zip(
                    directional,
                    native_lp,
                    donor_lp,
                    endpoint_tv,
                    cosine,
                    projection,
                    off_axis,
                ):
                    (
                        name,
                        budget,
                        effective_rank,
                        input_family,
                        output_family,
                        random_seed,
                        negative_control,
                        scale,
                        _vector,
                        _direction,
                    ) = spec
                    native_value = float(native.cpu())
                    donor_value = float(donor.cpu())
                    if name == "full_raw" and abs(scale - 1.0) < 1e-12:
                        max_full_raw_exactness_error = max(
                            max_full_raw_exactness_error,
                            abs(native_value - endpoint_native),
                            abs(donor_value - endpoint_donor),
                        )
                    rows.append(
                        {
                            "cohort": args.cohort,
                            "case_id": case.case_id,
                            "global_cluster_id": case.global_cluster_id,
                            "metal": case.metal,
                            "target_residue": case.target_residue,
                            "layer": args.layer,
                            "controller": name,
                            "feature_budget": budget,
                            "execution_rank": effective_rank,
                            "input_family": input_family,
                            "output_family": output_family,
                            "random_seed": random_seed,
                            "negative_control": negative_control,
                            "intervention_direction": direction,
                            "scale": scale,
                            "origin_native_log_probability": origin_native,
                            "endpoint_native_log_probability": endpoint_native,
                            "patched_native_log_probability": native_value,
                            "native_progress_fraction": (
                                (native_value - origin_native)
                                / (endpoint_native - origin_native)
                                if abs(endpoint_native - origin_native) >= 0.05
                                else np.nan
                            ),
                            "origin_donor_log_probability": origin_donor,
                            "endpoint_donor_log_probability": endpoint_donor,
                            "patched_donor_log_probability": donor_value,
                            "donor_progress_fraction": (
                                (donor_value - origin_donor)
                                / (endpoint_donor - origin_donor)
                            ),
                            "all_aa_conditional_tv_to_endpoint": float(tv.cpu()),
                            "aa_probability_delta_cosine_to_endpoint": float(
                                cos.cpu()
                            ),
                            "aa_probability_delta_projection_to_endpoint": float(
                                proj.cpu()
                            ),
                            "aa_probability_delta_off_axis_l2": float(off.cpu()),
                        }
                    )
        if case_number % 10 == 0 or case_number == len(evaluation_cases):
            print(
                f"cohort={args.cohort} evaluated={case_number}/"
                f"{len(evaluation_cases)} rows={len(rows)}",
                flush=True,
            )

    results = pd.DataFrame(rows)
    results.to_csv(
        args.output_dir / "matched_controller_patching.tsv",
        sep="\t",
        index=False,
    )
    controller_models.to_csv(
        args.output_dir / "matched_controller_models.tsv",
        sep="\t",
        index=False,
    )
    report = {
        "status": "completed",
        "scope": "B3M matched-capacity controller exclusion",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "cohort": args.cohort,
        "scientific_question": (
            "Does the selected SAE coordinate system support a more compact "
            "bidirectional intervention than parameter-matched raw-state "
            "controllers, or is the learned map a generic contrast-conditioned "
            "controller?"
        ),
        "budgets": args.budgets,
        "execution_rank": args.execution_rank,
        "random_seeds": args.random_seeds,
        "scales": args.scales,
        "counts": {
            "input_cases": int(len(evaluation_cases)),
            "evaluated_cases": int(results["case_id"].nunique()) if len(results) else 0,
            "controllers": int(controller_models["controller"].nunique()),
            "patching_rows": int(len(results)),
        },
        "checks": {
            "full_raw_scale1_endpoint_error": max_full_raw_exactness_error,
            "finite_core_metrics": bool(
                np.isfinite(
                    results[
                        [
                            "donor_progress_fraction",
                            "all_aa_conditional_tv_to_endpoint",
                        ]
                    ].to_numpy(float)
                ).all()
            ),
        },
        "boundaries": {
            "contrast_conditioning": (
                "Every learned controller receives a clean-minus-corrupt "
                "contrast at test time. Success is intervention efficacy, not "
                "proof that the controller is a naturally used model circuit."
            ),
            "reverse_necessity": (
                "Subtracting the same contrast-conditioned vector from the "
                "clean state tests bidirectional local control, not classical "
                "causal necessity under an independently identified mediator."
            ),
            "biology": (
                "The behavior concerns masked donor completion under observed "
                "same-site partner corruption, not metal affinity or selectivity."
            ),
        },
        "inputs": {
            "b3a_checkpoint": str(checkpoint_path),
            "b3a_checkpoint_sha256": sha256_file(checkpoint_path),
            "group_file": str(args.group_file),
            "group_file_sha256": sha256_file(args.group_file),
            "metalpdb": str(args.metalpdb),
            "metalpdb_sha256": sha256_file(args.metalpdb),
        },
        "output_files": [
            "matched_controller_patching.tsv",
            "matched_controller_models.tsv",
            "run_report.json",
        ],
    }
    (args.output_dir / "run_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
