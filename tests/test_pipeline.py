"""Tests on synthetic data. Run: python -m unittest discover -s tests -v   (or: python -m pytest tests)

Genes are simulated as first-order Markov chains with gene-specific transition matrices; fusion sequences
join the 5' part of one gene's transcript to the 3' part of another's.
"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from entropyfusion.data import inner_folds  # noqa: E402
from entropyfusion.eds import FEATURE_NAMES, eds_matrix, eds_windows, encode, extract_eds  # noqa: E402

RNG = np.random.default_rng(0)


def markov_seq(P, n, rng):
    s = np.empty(n, dtype=np.int64)
    s[0] = rng.integers(4)
    u = rng.random(n)
    C = P.cumsum(1)
    for i in range(1, n):
        s[i] = min(3, int(np.searchsorted(C[s[i - 1]], u[i])))
    return "".join("ACGT"[c] for c in s)


def transcriptome(n_genes=40, seed=1):
    rng = np.random.default_rng(seed)
    genes = {}
    for g in range(n_genes):
        P = rng.dirichlet([0.4] * 4, size=4)
        base = markov_seq(P, int(rng.integers(2000, 3500)), rng)
        iso = [base, base[: int(len(base) * 0.85)]]          # two isoforms sharing the start
        genes[f"GENE{g:03d}"] = iso
    return genes


def fusion(genes, g5, g3, rng):
    a, b = genes[g5][0], genes[g3][0]
    c5 = int(rng.integers(600, len(a) - 300))
    c3 = int(rng.integers(300, len(b) - 600))
    return a[:c5] + b[c3:], c5


def check_eds_reference_identities():
    s = markov_seq(np.full((4, 4), 0.25), 3000, RNG)
    f = extract_eds(s)
    assert list(f) == list(FEATURE_NAMES) and len(f) == 31
    for lag in range(1, 6):
        tot = sum(f[f"rMIF_{b}_tau{lag}"] for b in "ACGT")
        assert abs(f[f"MIF_tau{lag}"] - tot) < 1e-12
    assert abs(f["gc_content"] - (s.count("G") + s.count("C")) / len(s)) < 1e-15


def check_vectorised_windows_match_reference():
    wins = [markov_seq(RNG.dirichlet([0.5] * 4, size=4), 240, RNG) for _ in range(50)]
    ref = np.array([[extract_eds(w)[c] for c in FEATURE_NAMES] for w in wins])
    vec = eds_windows(np.stack([encode(w) for w in wins]))
    assert np.abs(ref - vec).max() < 1e-9


def check_detector_learns_a_separable_signal():
    from sklearn.metrics import roc_auc_score
    from entropyfusion.detection import Detector
    rng = np.random.default_rng(2)
    pos = [markov_seq(np.array([[.1, .4, .4, .1]] * 4), 400, rng) for _ in range(150)]
    neg = [markov_seq(np.full((4, 4), .25), 400, rng) for _ in range(150)]
    X, y = eds_matrix(pos + neg), np.r_[np.ones(150), np.zeros(150)]
    det = Detector.fit(X, y, inner_folds(300, labels=y), grid=[dict(h=(64, 32), lr=1e-3)], device="cpu",
                       log=lambda *_: None)
    assert roc_auc_score(y, det.predict_proba(X, "cpu")) > 0.95


def check_decoder_trains_and_predicts(tmp_path):
    from entropyfusion.decoder import Decoder
    genes = transcriptome(12, seed=3)
    names = sorted(genes)
    rng = np.random.default_rng(4)
    seqs, g1, g2, bp = [], [], [], []
    for _ in range(240):
        a, b = rng.choice(names, 2, replace=False)
        s, c = fusion(genes, a, b, rng)
        seqs.append(s); g1.append(a); g2.append(b); bp.append(c / len(s))
    X = eds_matrix(seqs)
    dec = Decoder.fit(X, g1, g2, bp, inner_folds(len(X)), learning_rates=(1e-3, 1e-2), device="cpu",
                      log=lambda *_: None)
    pr = dec.predict(X, device="cpu")
    assert pr["gene1"].shape == (240, 5) and set(pr["gene1"].ravel()) <= set(names)
    assert ((pr["bp"] >= 0) & (pr["bp"] <= 1)).all()
    path = Path(tmp_path) / "decoder_test.pt"
    dec.save(path)
    assert (Decoder.load(path).predict(X[:5], device="cpu")["gene1"] == pr["gene1"][:5]).all()


def check_reference_decoding_names_unseen_genes(tmp_path):
    from entropyfusion.reference import ReferenceBank, decode, decode_at
    genes = transcriptome(40, seed=5)
    bank = ReferenceBank.build(((f"{g}-T{i}", g, s) for g, iso in genes.items() for i, s in enumerate(iso)),
                               device="cpu", log=lambda *_: None)
    folder = Path(tmp_path) / "bank_test"
    bank.save(folder)
    bank = ReferenceBank.load(folder, device="cpu")
    rng = np.random.default_rng(6)
    names = sorted(genes)
    pairs = [tuple(rng.choice(names, 2, replace=False)) for _ in range(30)]
    made = [fusion(genes, a, b, rng) for a, b in pairs]
    res = decode(bank, [s for s, _ in made], 0.5)
    joint = np.mean([r["gene5"] == a and r["gene3"] == b for r, (a, b) in zip(res, pairs)])
    err = np.median([abs(r["cut"] - c) for r, (_, c) in zip(res, made)])
    at = decode_at(bank, [s for s, _ in made], [c for _, c in made])
    joint_true = np.mean([r["gene5"] == a and r["gene3"] == b for r, (a, b) in zip(at, pairs)])
    print(f"reference decoding: joint top-1 {joint:.2f}, median cut error {err:.0f} nt, at true cut {joint_true:.2f}")
    assert joint >= 0.8 and err <= 120 and joint_true >= 0.8


class SyntheticTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_eds_reference_identities(self):
        check_eds_reference_identities()

    def test_vectorised_windows_match_reference(self):
        check_vectorised_windows_match_reference()

    def test_detector_learns_a_separable_signal(self):
        check_detector_learns_a_separable_signal()

    def test_decoder_trains_and_predicts(self):
        check_decoder_trains_and_predicts(self.tmp.name)

    def test_reference_decoding_names_unseen_genes(self):
        check_reference_decoding_names_unseen_genes(self.tmp.name)


if __name__ == "__main__":
    unittest.main()
