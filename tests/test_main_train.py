from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd

from main_train import prepare_features_csv
from tests.test_support import workspace_tmpdir


class MainTrainPreparationTests(unittest.TestCase):
    def test_prepare_features_csv_from_fasta_and_metadata(self) -> None:
        with workspace_tmpdir() as root:
            fasta_path = root / "train.fasta"
            metadata_path = root / "meta.csv"
            artifact_root = root / "artifacts"

            fasta_path.write_text(">s1\nACGTACGT\n>s2\nTTTTCCCC\n", encoding="utf-8")
            pd.DataFrame(
                {
                    "seq_id": ["s1", "s2"],
                    "label": [1, 0],
                    "gene1": ["GENEA", "GENEX"],
                    "gene2": ["GENEB", "GENEY"],
                    "junction_point": [4, 4],
                }
            ).to_csv(metadata_path, index=False)

            features_csv = prepare_features_csv(
                input_path=fasta_path,
                input_type="fasta",
                artifact_root=artifact_root,
                sequence_col="sequence",
                label_col="label",
                metadata_csv=metadata_path,
                metadata_id_col="seq_id",
                pipeline="ab",
                tau_list=(1,),
                k_list=(3,),
                keep_N=False,
                include_compression=False,
                include_sketch=False,
                k_sketch=31,
                n_hash=128,
                sketch_stride=3,
                sketch_window=10,
                min_len=None,
                n_jobs=1,
                no_progress=True,
            )

            df_feat = pd.read_csv(features_csv)

            self.assertTrue(features_csv.exists())
            self.assertEqual(len(df_feat), 2)
            self.assertIn("gene1", df_feat.columns)
            self.assertIn("gene2", df_feat.columns)
            self.assertIn("junction_point", df_feat.columns)
            self.assertIn("shannon", df_feat.columns)


if __name__ == "__main__":
    unittest.main()
