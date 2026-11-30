from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.interpromet.b0_nonlocal_context import build_cohort


class B0NonlocalContextTest(unittest.TestCase):
    def test_builds_distance_matched_single_and_joint_controls(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sequence = list("A" * 60)
            for position, residue in {
                5: "H",
                20: "D",
                40: "E",
                50: "D",
                55: "E",
            }.items():
                sequence[position - 1] = residue
            sequence = "".join(sequence)
            manifest = pd.DataFrame(
                [
                    {
                        "canonical_site_uid": "site-1",
                        "protein_target_uid": "protein-1",
                        "uniprot_id": "P00001",
                        "uniprot_sequence": sequence,
                        "uniprot_sequence_md5": "md5-1",
                        "metal": "ZN",
                        "canonical_residue_set": "H5 D20 E40",
                        "quality_tier": "A",
                        "global_cluster_id": "cluster-1",
                        "pdb_id": "1abc",
                        "main_donor_chain_auth": "A",
                    }
                ]
            )
            path = root / "metalpdb.tsv"
            output = root / "out"
            manifest.to_csv(path, sep="\t", index=False)
            report = build_cohort(
                path,
                output,
                min_partner_distance=6,
                max_control_distance_error=20,
            )
            self.assertEqual(report["status"], "completed")
            cases = pd.read_csv(output / "b0_cases.tsv", sep="\t")
            target_five = cases.loc[cases["target_position"].eq(5)].iloc[0]
            self.assertEqual(target_five["single_partner_position"], 40)
            self.assertEqual(target_five["single_partner_mutant"], "Q")
            self.assertTrue(target_five["joint_control_available"])
            controls = json.loads(target_five["all_control_positions_json"])
            self.assertNotIn(20, controls)
            self.assertNotIn(40, controls)
            self.assertIn(55, controls)
            self.assertIn(50, controls)


if __name__ == "__main__":
    unittest.main()
