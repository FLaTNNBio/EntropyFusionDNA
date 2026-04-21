from __future__ import annotations

import unittest

import pandas as pd

from balance_dataset import undersample_dataset


class BalanceDatasetTests(unittest.TestCase):
    def test_undersample_to_minority_preserves_columns(self) -> None:
        df = pd.DataFrame(
            {
                "sequence": ["AAAA", "CCCC", "GGGG", "TTTT", "ACGT"],
                "label": [0, 0, 0, 1, 1],
                "meta": ["a", "b", "c", "d", "e"],
            }
        )

        balanced = undersample_dataset(df, label_col="label", strategy="minority", seed=7)

        self.assertEqual(set(balanced.columns), set(df.columns))
        self.assertEqual(balanced["label"].value_counts().to_dict(), {0: 2, 1: 2})


if __name__ == "__main__":
    unittest.main()
