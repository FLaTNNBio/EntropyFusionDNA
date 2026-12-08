"""Command-line tools end to end on 400 records of dataset/smoke_5k_stratified.csv and on a synthetic bank.

Run: python -m unittest discover -s tests -v   (or: python -m pytest tests)
"""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from entropyfusion.cli import (build_reference_bank, extract_eds, predict, train_decoder,  # noqa: E402
                               train_detector)

SAMPLE = ROOT / "dataset" / "smoke_5k_stratified.csv"


class CliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        df = pd.read_csv(SAMPLE)
        sub = pd.concat([df[df.label == 1].head(200), df[df.label == 0].head(200)])
        sub.insert(0, "id", [f"r{i}" for i in range(len(sub))])
        sub.loc[sub.index[0], "sequence"] = "ACGTNACGT" * 60        # one invalid sequence must be skipped
        cls.train = d / "train.csv"
        sub.to_csv(cls.train, index=False)
        cls.d = d

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_1_extract(self):
        extract_eds.main(["--input", str(self.train), "--out", str(self.d / "eds.tsv")])
        eds = pd.read_csv(self.d / "eds.tsv", sep="\t")
        self.assertEqual(len(eds), 400)
        self.assertEqual(int(eds["shannon"].isna().sum()), 1)

    def test_2_train_and_predict(self):
        det, dec = self.d / "m" / "detector.pt", self.d / "m" / "decoder.pt"
        train_detector.main(["--input", str(self.train), "--out", str(det), "--group-col", "gene1",
                             "--device", "cpu"])
        train_decoder.main(["--input", str(self.train), "--out", str(dec), "--device", "cpu"])
        fa = self.d / "tx.fa"
        rows = pd.read_csv(self.train).query("label == 1").head(30)
        with open(fa, "w") as f:                                    # toy bank: the partner transcripts' pieces
            for i, r in enumerate(rows.itertuples()):
                f.write(f">T{i}a|G|-|-|x|{r.gene1}|\n{r.sequence[:r.junction_point]}\n")
                f.write(f">T{i}b|G|-|-|x|{r.gene2}|\n{r.sequence[r.junction_point:]}\n")
        build_reference_bank.main(["--transcripts", str(fa), "--out", str(self.d / "bank")])
        out = self.d / "pred.tsv"
        predict.main(["--input", str(self.train), "--out", str(out), "--detector", str(det),
                      "--decoder", str(dec), "--bank", str(self.d / "bank"), "--device", "cpu"])
        p = pd.read_csv(out, sep="\t", keep_default_na=False)
        self.assertEqual(len(p), 400)
        self.assertIn("non-ACGT", p.loc[0, "note"])
        for c in ("fusion_score", "decoder_gene5", "ref_gene5", "ref_cut"):
            self.assertIn(c, p.columns)

    def test_3_entry_point_help(self):
        r = subprocess.run([sys.executable, "-m", "entropyfusion.cli.predict", "--help"], cwd=ROOT,
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0)
        self.assertIn("fusion-predict", r.stdout)


if __name__ == "__main__":
    unittest.main()
