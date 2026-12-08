"""Write a small synthetic dataset to try the pipeline end to end (a few minutes on a CPU).

    python examples/make_demo_data.py --out demo/

Files written:
  transcripts.fa       reference transcripts with GENCODE-style headers (ENST|ENSG|-|-|name|GENE|len|)
  train_detection.tsv  fusions (label 1) and exon-cut chimeras of unrelated synthetic genes (label 0)
  train_decoder.tsv    the fusions only, with gene1, gene2, junction_point
  candidates.fa        new sequences, including fusions of genes that never occur in the training tables
The data are random Markov sequences: they test the software, not the biology.
Then follow the "Synthetic demo" section of the README.
"""
import argparse
from pathlib import Path

import numpy as np


def markov_seq(P, n, rng):
    s = np.empty(n, dtype=np.int64)
    s[0] = rng.integers(4)
    u, C = rng.random(n), P.cumsum(1)
    for i in range(1, n):
        s[i] = min(3, int(np.searchsorted(C[s[i - 1]], u[i])))
    return "".join("ACGT"[c] for c in s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="demo")
    ap.add_argument("--genes", type=int, default=60)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    genes = {}
    for g in range(a.genes):
        P = rng.dirichlet([0.4] * 4, size=4)
        base = markov_seq(P, int(rng.integers(2000, 3500)), rng)
        genes[f"GENE{g:03d}"] = [base, base[: int(len(base) * 0.85)]]
    with open(out / "transcripts.fa", "w") as f:
        for g, iso in genes.items():
            for i, s in enumerate(iso):
                f.write(f">ENST{g[4:]}{i}|ENSG{g[4:]}|-|-|{g}-20{i}|{g}|{len(s)}|\n{s}\n")
    names = sorted(genes)
    seen, unseen = names[: int(0.75 * len(names))], names[int(0.75 * len(names)):]

    def chimera(g5, g3):
        x, y = genes[g5][0], genes[g3][0]
        c5, c3 = int(rng.integers(600, len(x) - 300)), int(rng.integers(300, len(y) - 600))
        return x[:c5] + y[c3:], c5

    # fusions favour a fixed set of "fusion-prone" pairs among the seen genes; controls pair other genes
    hot = [tuple(rng.choice(seen, 2, replace=False)) for _ in range(40)]
    rows = []
    for i in range(400):
        g5, g3 = hot[int(rng.integers(len(hot)))]
        s, c = chimera(g5, g3)
        rows.append((f"fus{i}", s, 1, g5, g3, c))
    for i in range(400):
        g5, g3 = rng.choice(seen, 2, replace=False)
        s, c = chimera(g5, g3)
        rows.append((f"ctl{i}", s, 0, g5, g3, c))
    with open(out / "train_detection.tsv", "w") as f:
        f.write("id\tsequence\tlabel\tgene1\tgene2\tjunction_point\tpair\n")
        for r in rows:
            f.write("\t".join(map(str, r)) + f"\t{'|'.join(sorted(r[3:5]))}\n")
    with open(out / "train_decoder.tsv", "w") as f:
        f.write("id\tsequence\tgene1\tgene2\tjunction_point\n")
        for r in rows:
            if r[2] == 1:
                f.write("\t".join(map(str, (r[0], r[1], r[3], r[4], r[5]))) + "\n")
    with open(out / "candidates.fa", "w") as f, open(out / "candidates_truth.tsv", "w") as t:
        t.write("id\tgene1\tgene2\tjunction_point\tgenes_in_training\n")
        for i in range(30):
            pool = unseen if i < 15 else seen
            g5, g3 = rng.choice(pool, 2, replace=False)
            s, c = chimera(g5, g3)
            f.write(f">cand{i}\n{s}\n")
            t.write(f"cand{i}\t{g5}\t{g3}\t{c}\t{'no' if i < 15 else 'yes'}\n")
    print(f"demo data written to {out}/")


if __name__ == "__main__":
    main()
