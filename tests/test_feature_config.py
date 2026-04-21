from __future__ import annotations

import json
import unittest
from argparse import Namespace
from pathlib import Path

from feature_config import load_feature_config, resolve_feature_config_from_args
from tests.test_support import workspace_tmpdir


class FeatureConfigTests(unittest.TestCase):
    def test_load_feature_config_from_pipeline_dir_parent_summary(self) -> None:
        with workspace_tmpdir() as root:
            (root / "pipeline_a").mkdir()

            summary = {
                "feature_config": {
                    "tau_list": [2, 4],
                    "k_list": [5],
                    "keep_N": True,
                    "include_entropies": True,
                    "include_mi": True,
                    "include_rmi": True,
                    "include_gc": True,
                    "include_kmer": True,
                    "include_compression": True,
                    "include_seq_len": True,
                    "include_sketch": True,
                    "k_sketch": 21,
                    "n_hash": 64,
                    "sketch_stride": 5,
                    "sketch_window": 12,
                    "min_len": 50,
                }
            }
            (root / "preprocessing_summary.json").write_text(json.dumps(summary), encoding="utf-8")

            config, source = load_feature_config(pipeline_a_artifact_dir=root / "pipeline_a")

            self.assertIsNotNone(config)
            self.assertEqual(config["tau_list"], [2, 4])
            self.assertTrue(config["include_sketch"])
            self.assertEqual(source, root / "preprocessing_summary.json")

    def test_cli_overrides_take_precedence_over_training_config(self) -> None:
        args = Namespace(
            tau_list="1,3",
            k_list=None,
            keep_N=False,
            include_compression=None,
            include_sketch=True,
            k_sketch=None,
            n_hash=None,
            sketch_stride=None,
            sketch_window=None,
            min_len=None,
        )
        training_config = {
            "tau_list": [2, 4, 6],
            "k_list": [7],
            "keep_N": True,
            "include_entropies": True,
            "include_mi": True,
            "include_rmi": True,
            "include_gc": True,
            "include_kmer": True,
            "include_compression": False,
            "include_seq_len": True,
            "include_sketch": False,
            "k_sketch": 31,
            "n_hash": 128,
            "sketch_stride": 3,
            "sketch_window": 10,
            "min_len": 25,
        }

        resolved = resolve_feature_config_from_args(args, training_config=training_config)

        self.assertEqual(resolved["tau_list"], [1, 3])
        self.assertEqual(resolved["k_list"], [7])
        self.assertFalse(resolved["keep_N"])
        self.assertTrue(resolved["include_sketch"])
        self.assertEqual(resolved["min_len"], 25)


if __name__ == "__main__":
    unittest.main()
