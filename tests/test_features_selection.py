from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd

from features_selection import extract_features_from_file
from tests.test_support import workspace_tmpdir


class FeatureSelectionTests(unittest.TestCase):
    def test_extract_features_from_csv_keeps_metadata(self) -> None:
        with workspace_tmpdir() as tmpdir:
            csv_path = tmpdir / "train.csv"
            pd.DataFrame(
                {
                    "sequence": ["ACGTACGT", "AAAACCCC"],
                    "label": [1, 0],
                    "sample_id": ["s1", "s2"],
                }
            ).to_csv(csv_path, index=False)

            df_feat = extract_features_from_file(
                input_path=csv_path,
                input_format="csv",
                sequence_col="sequence",
                label_col="label",
                tau_list=(1, 2),
                k_list=(3,),
                include_entropies=True,
                include_mi=True,
                include_rmi=True,
                include_gc=True,
                include_kmer=True,
                include_seq_len=True,
                show_progress=False,
            )

            self.assertEqual(len(df_feat), 2)
            self.assertIn("sample_id", df_feat.columns)
            self.assertIn("shannon", df_feat.columns)
            self.assertIn("MIF_tau1", df_feat.columns)
            self.assertIn("unique_3mer_ratio_r1000", df_feat.columns)
            self.assertIn("seq_len", df_feat.columns)

    def test_extract_features_from_fasta_reads_headers(self) -> None:
        with workspace_tmpdir() as tmpdir:
            fasta_path = tmpdir / "sample.fasta"
            fasta_path.write_text(">seq1 desc\nACGTACGT\n>seq2\nTTTTCCCC\n", encoding="utf-8")

            df_feat = extract_features_from_file(
                input_path=fasta_path,
                input_format="fasta",
                tau_list=(1,),
                k_list=(3,),
                include_entropies=True,
                include_mi=False,
                include_rmi=False,
                include_gc=True,
                include_kmer=True,
                include_seq_len=True,
                show_progress=False,
            )

            self.assertEqual(len(df_feat), 2)
            self.assertIn("seq_id", df_feat.columns)
            self.assertIn("fasta_header", df_feat.columns)
            self.assertIn("gc_content", df_feat.columns)


if __name__ == "__main__":
    unittest.main()
