from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.interpromet.a2_causal_semantic_isolation import analyze


CAUSAL_CONTROLLERS = {
    "selected_sae_to_sae_decoder_span": (
        "selected_sae",
        "sae_decoder_span",
        False,
    ),
    "raw_pca_to_sae_decoder_span": (
        "raw_pca",
        "sae_decoder_span",
        False,
    ),
    "selected_sae_to_raw_svd": (
        "selected_sae",
        "raw_svd",
        False,
    ),
    "raw_pca_to_raw_svd": ("raw_pca", "raw_svd", False),
    "selected_sae_to_sae_decoder_span_shuffled_target": (
        "selected_sae",
        "sae_decoder_span",
        True,
    ),
    "raw_random_sketch_mean_to_raw_svd": (
        "raw_random_sketch_mean",
        "raw_svd",
        False,
    ),
}


class A2CausalSemanticIsolationTest(unittest.TestCase):
    def _write_checkpoint(
        self,
        path: Path,
        raw: np.ndarray,
        features: np.ndarray,
        *,
        split: np.ndarray | None = None,
        case_id: np.ndarray | None = None,
        case_index: np.ndarray | None = None,
    ) -> None:
        arrays: dict[str, np.ndarray] = {
            "raw_delta": raw.astype(np.float32),
            "feature_delta": features.astype(np.float32),
        }
        if split is not None:
            arrays["split"] = split
        if case_id is not None:
            arrays["case_id"] = case_id
        if case_index is not None:
            arrays["case_index"] = case_index
        np.savez_compressed(path, **arrays)

    def _candidate_data(
        self,
        rng: np.random.Generator,
        site_raw: np.ndarray,
        site_features: np.ndarray,
        cases: pd.DataFrame,
        count: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
        raw_rows: list[np.ndarray] = []
        feature_rows: list[np.ndarray] = []
        case_indices: list[int] = []
        index_rows: list[dict[str, object]] = []
        for case_index, case in cases.iterrows():
            for candidate_number in range(count):
                raw_rows.append(
                    0.2 * site_raw[case_index]
                    + rng.normal(0, 0.03, site_raw.shape[1])
                )
                feature_rows.append(
                    0.2 * site_features[case_index]
                    + rng.normal(0, 0.03, site_features.shape[1])
                )
                case_indices.append(case_index)
                index_rows.append(
                    {
                        "variant_id": len(index_rows),
                        "candidate_id": (
                            f"{case['case_id']}-c{candidate_number}"
                        ),
                        "case_id": case["case_id"],
                        "case_index": case_index,
                        "global_cluster_id": case["global_cluster_id"],
                        "candidate_source": (
                            "original" if candidate_number == 0 else "matched"
                        ),
                        "mean_distance_error": float(candidate_number),
                        "max_distance_error": float(candidate_number + 0.5),
                    }
                )
        return (
            np.asarray(raw_rows, dtype=np.float32),
            np.asarray(feature_rows, dtype=np.float32),
            np.asarray(case_indices, dtype=np.int64),
            pd.DataFrame(index_rows),
        )

    def _build_inputs(self, root: Path) -> dict[str, Path]:
        rng = np.random.default_rng(47)
        hidden_dimension = 8
        feature_dimension = 12
        decoder = rng.normal(
            0, 0.3, size=(hidden_dimension, feature_dimension)
        ).astype(np.float32)
        np.save(root / "decoder.npy", decoder)

        development_count = 32
        development_features = rng.normal(
            size=(development_count, feature_dimension)
        ).astype(np.float32)
        development_raw = (
            development_features @ decoder.T
            + rng.normal(
                0, 0.4, size=(development_count, hidden_dimension)
            )
        ).astype(np.float32)
        split = np.asarray(
            ["train"] * 24 + ["test"] * 8, dtype="U5"
        )
        development_cases = pd.DataFrame(
            {
                "case_id": [f"development-{index}" for index in range(32)],
                "global_cluster_id": [
                    f"development-cluster-{index}" for index in range(32)
                ],
                "target_residue": [
                    ("C", "D", "E", "H")[index % 4]
                    for index in range(32)
                ],
                "split": split,
            }
        )
        development_cases.to_csv(
            root / "b3a_cases.tsv", sep="\t", index=False
        )
        self._write_checkpoint(
            root / "b3a_checkpoint.npz",
            development_raw,
            development_features,
            split=split,
        )
        (
            development_candidate_raw,
            development_candidate_features,
            development_case_index,
            development_candidate_index,
        ) = self._candidate_data(
            rng,
            development_raw,
            development_features,
            development_cases,
            3,
        )
        self._write_checkpoint(
            root / "development_candidates.npz",
            development_candidate_raw,
            development_candidate_features,
            case_index=development_case_index,
        )
        development_candidate_index.to_csv(
            root / "development_candidate_index.tsv",
            sep="\t",
            index=False,
        )

        frozen_count = 8
        frozen_features = rng.normal(
            size=(frozen_count, feature_dimension)
        ).astype(np.float32)
        frozen_raw = (
            frozen_features @ decoder.T
            + rng.normal(0, 0.4, size=(frozen_count, hidden_dimension))
        ).astype(np.float32)
        frozen_cases = pd.DataFrame(
            {
                "case_id": [f"frozen-{index}" for index in range(frozen_count)],
                "global_cluster_id": [
                    f"frozen-cluster-{index}" for index in range(frozen_count)
                ],
                "target_residue": [
                    ("C", "D", "E", "H")[index % 4]
                    for index in range(frozen_count)
                ],
                "confirmation_tier": [
                    "primary" if index < 6 else "extended"
                    for index in range(frozen_count)
                ],
                "is_primary_confirmation": [
                    index < 6 for index in range(frozen_count)
                ],
                "semantic_component_id": [
                    f"component-{index % 3}" for index in range(frozen_count)
                ],
            }
        )
        frozen_cases.to_csv(
            root / "frozen_cases.tsv", sep="\t", index=False
        )
        self._write_checkpoint(
            root / "frozen_sites.npz",
            frozen_raw,
            frozen_features,
            case_id=frozen_cases["case_id"].to_numpy(dtype="U32"),
        )
        (
            frozen_candidate_raw,
            frozen_candidate_features,
            frozen_case_index,
            frozen_candidate_index,
        ) = self._candidate_data(
            rng, frozen_raw, frozen_features, frozen_cases, 3
        )
        frozen_candidate_index = frozen_candidate_index.merge(
            frozen_cases[
                [
                    "case_id",
                    "semantic_component_id",
                    "confirmation_tier",
                    "is_primary_confirmation",
                ]
            ],
            on="case_id",
            how="left",
            validate="many_to_one",
        )
        self._write_checkpoint(
            root / "frozen_candidates.npz",
            frozen_candidate_raw,
            frozen_candidate_features,
            case_index=frozen_case_index,
        )
        frozen_candidate_index.to_csv(
            root / "frozen_candidate_index.tsv",
            sep="\t",
            index=False,
        )

        pd.DataFrame(
            [
                {
                    "group_name": "maximin_top2",
                    "features_json": json.dumps([0, 1]),
                },
                {
                    "group_name": "maximin_top4",
                    "features_json": json.dumps([0, 1, 2, 3]),
                },
            ]
        ).to_csv(root / "groups.tsv", sep="\t", index=False)

        causal_rows: list[dict[str, object]] = []
        for cohort, cases, clusters in (
            ("development", 8, 8),
            ("confirmation", 6, 3),
        ):
            for budget in (2, 4):
                for controller, metadata in CAUSAL_CONTROLLERS.items():
                    causal_rows.append(
                        {
                            "cohort": cohort,
                            "controller": controller,
                            "feature_budget": budget,
                            "execution_rank": 2,
                            "input_family": metadata[0],
                            "output_family": metadata[1],
                            "negative_control": metadata[2],
                            "metric": (
                                "fixed_bidirectional_harmonic_progress"
                            ),
                            "mean": 0.5,
                            "ci_low": 0.4,
                            "ci_high": 0.6,
                            "cases": cases,
                            "clusters": clusters,
                        }
                    )
        pd.DataFrame(causal_rows).to_csv(
            root / "controller_summary.tsv", sep="\t", index=False
        )
        return {
            "b3a_checkpoint_path": root / "b3a_checkpoint.npz",
            "b3a_cases_path": root / "b3a_cases.tsv",
            "development_candidate_checkpoint_path": (
                root / "development_candidates.npz"
            ),
            "development_candidate_index_path": (
                root / "development_candidate_index.tsv"
            ),
            "frozen_site_checkpoint_path": root / "frozen_sites.npz",
            "frozen_cases_path": root / "frozen_cases.tsv",
            "frozen_candidate_checkpoint_path": (
                root / "frozen_candidates.npz"
            ),
            "frozen_candidate_index_path": (
                root / "frozen_candidate_index.tsv"
            ),
            "b3m_controller_summaries": (
                root / "controller_summary.tsv",
            ),
            "group_file": root / "groups.tsv",
            "decoder_path": root / "decoder.npy",
        }

    def test_end_to_end_is_deterministic_and_complete(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = self._build_inputs(root)
            reports = []
            summaries = []
            for run in ("run1", "run2"):
                report = analyze(
                    **inputs,
                    output_dir=root / run,
                    budgets=(2, 4),
                    execution_rank=2,
                    random_seeds=(0, 1),
                    bootstrap_iterations=200,
                    seed=1234,
                    concentration_columns=("semantic_component_id",),
                    require_concentration=True,
                )
                reports.append(report)
                summaries.append(
                    pd.read_csv(
                        root / run / "relation_summary.tsv", sep="\t"
                    )
                )
            pd.testing.assert_frame_equal(summaries[0], summaries[1])
            self.assertEqual(reports[0]["counts"]["development_heldout_cases"], 8)
            self.assertEqual(reports[0]["counts"]["frozen_primary_cases"], 6)

            relation = pd.read_csv(
                root / "run1" / "relation_case_metrics.tsv", sep="\t"
            )
            self.assertTrue(
                {
                    "C1",
                    "C2",
                    "C3",
                    "C4",
                    "shuffled",
                    "random_mean",
                    "reconstruction",
                    "residual",
                }.issubset(set(relation["controller_code"]))
            )
            self.assertEqual(
                set(relation["cohort"]), {"development", "confirmation"}
            )
            self.assertTrue(
                relation["within_case_pairwise_superiority"].between(0, 1).all()
            )

            causal_join = pd.read_csv(
                root
                / "run1"
                / "causal_semantic_isolation_join.tsv",
                sep="\t",
            )
            self.assertFalse(causal_join.empty)
            self.assertEqual(
                set(causal_join["controller_code"]),
                {"C1", "C2", "C3", "C4", "shuffled", "random_mean"},
            )

            channels = pd.read_csv(
                root / "run1" / "channel_accounting.tsv", sep="\t"
            )
            self.assertLess(channels["closure_error"].max(), 1e-8)
            concentration = pd.read_csv(
                root / "run1" / "component_concentration.tsv", sep="\t"
            )
            self.assertEqual(
                set(concentration["cohort"]), {"confirmation"}
            )

    def test_candidate_checkpoint_without_case_index_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = self._build_inputs(root)
            with np.load(
                inputs["development_candidate_checkpoint_path"],
                allow_pickle=False,
            ) as checkpoint:
                raw = checkpoint["raw_delta"]
                features = checkpoint["feature_delta"]
            self._write_checkpoint(
                inputs["development_candidate_checkpoint_path"],
                raw,
                features,
            )
            with self.assertRaisesRegex(ValueError, "lacks case_index"):
                analyze(
                    **inputs,
                    output_dir=root / "failure",
                    budgets=(2, 4),
                    execution_rank=2,
                    random_seeds=(0,),
                    bootstrap_iterations=100,
                    seed=1234,
                )


if __name__ == "__main__":
    unittest.main()
