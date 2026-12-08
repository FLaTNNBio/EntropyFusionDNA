"""Reference-guided decoding: naming fusion partners that were never seen in training.

Nothing is learned. A reference bank holds the EDS31 of every 240-nt window (stride 120, plus the final
window) of a set of annotated transcripts, each labelled with its gene (in the paper: GENCODE v19,
1,424,456 windows, 19,857 genes). A query window is matched to the bank by squared Euclidean distance
after standardising with the bank's own mean and SD (label-free, independent of any training fold);
its gene is the gene of the nearest bank window, and its top-5 are the first five distinct genes among the
64 nearest windows.

Decoding a candidate fusion sequence:
  1. the sequence is tiled with 240-nt windows (stride 60) and every window gets its nearest gene;
  2. for every candidate cut c (grid 240 + 60 j) the score is
        #windows left of c (ending <= c) voting for their modal gene A
      + #windows right of c (starting >= c) voting for their modal gene B;
  3. the estimated junction c* maximises the score (ties: closest to the prior cut, e.g. the
     training-median relative breakpoint or the Decoder's breakpoint);
  4. predictions: (A, B) at c* ("vote", the primary output), and the top-5 genes of the window ending at
     c* and of the window starting at c*.
Sequences shorter than 480 nt (no cut with 240 nt on each side) get no prediction.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import torch

from .eds import FEATURE_NAMES, encode, eds_windows

W, BANK_STRIDE, SCAN_STRIDE, KWIN, KGENE = 240, 120, 60, 64, 5
FN = list(FEATURE_NAMES)
VARIANTS = {
    "EDS31": FN,
    "EDS_noMI26": [c for c in FN if not c.startswith("MIF_")],
    "rMI_entropy22": ["shannon", "renyi2"] + [c for c in FN if c.startswith("rMIF_")],
    "rMI20": [c for c in FN if c.startswith("rMIF_")],
    "entropy_GC3": ["shannon", "renyi2", "gc_content"],
}


def window_starts(length: int, width: int = W, stride: int = BANK_STRIDE) -> np.ndarray:
    """Starts of all windows of `width` with `stride`, plus the final window flush with the end."""
    if length < width:
        return np.zeros(0, dtype=np.int64)
    st = list(range(0, length - width + 1, stride))
    if st[-1] != length - width:
        st.append(length - width)
    return np.array(st, dtype=np.int64)


def read_transcripts(path, gene_field: int = 5):
    """Yield (transcript_id, gene_name, sequence) from a FASTA (.fa/.fa.gz) or a TSV with columns
    transcript_id, gene, sequence. For GENCODE FASTA headers (ENST|ENSG|...|transcript|GENE|...),
    the gene name is field `gene_field` (0-based) of the '|'-separated header."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    name = path.name.lower().removesuffix(".gz")
    if name.endswith((".tsv", ".txt", ".csv")):
        import pandas as pd
        df = pd.read_csv(path, sep="," if name.endswith(".csv") else "\t", dtype=str)
        gcol = "gene" if "gene" in df.columns else "gene1"
        tcol = "transcript_id" if "transcript_id" in df.columns else df.columns[0]
        for t, g, s in zip(df[tcol], df[gcol], df["sequence"]):
            yield str(t), str(g), str(s)
        return
    with opener(path, "rt") as f:
        header, parts = None, []
        for line in f:
            line = line.rstrip()
            if line.startswith(">"):
                if header is not None:
                    yield header[0], header[1], "".join(parts)
                fields = line[1:].split("|")
                header = (fields[0], fields[gene_field] if len(fields) > gene_field else fields[0])
                parts = []
            elif line:
                parts.append(line)
        if header is not None:
            yield header[0], header[1], "".join(parts)


class ReferenceBank:
    def __init__(self, D, transcript, start, gene, gene_names, transcript_ids, device=None):
        self.D = np.asarray(D)
        self.transcript, self.start, self.gene = transcript, start, gene
        self.gene_names, self.transcript_ids = list(gene_names), list(transcript_ids)
        self.by_name = {n: i for i, n in enumerate(self.gene_names)}
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        D64 = self.D.astype(np.float64)
        self.mu, self.sd = D64.mean(0), D64.std(0)
        self.sd[self.sd == 0] = 1.0
        self.Z = (D64 - self.mu) / self.sd
        self.gene_t = torch.as_tensor(self.gene.astype(np.int64), device=self.device)
        self._cache = {}

    # ------------------------------------------------------------------ build / save / load
    @classmethod
    def build(cls, transcripts, *, chunk: int = 50000, log=print, device=None):
        """transcripts: iterable of (transcript_id, gene_name, sequence). Windows with non-ACGT symbols are
        skipped. Window order follows the input order, as in the paper's bank."""
        tx_ids, gene_of_tx, starts, tx_of, buf, feats = [], [], [], [], [], []
        genes = {}

        def flush():
            if buf:
                feats.append(eds_windows(np.stack(buf)))
                buf.clear()

        for t, g, s in transcripts:
            codes = encode(s)
            ti = len(tx_ids)
            tx_ids.append(t)
            gene_of_tx.append(g)
            for p in window_starts(len(codes)):
                x = codes[p:p + W]
                if (x == 255).any():
                    continue
                buf.append(x)
                starts.append(p)
                tx_of.append(ti)
                if len(buf) >= chunk:
                    flush()
                    log(f"  {len(starts):,} windows from {len(tx_ids):,} transcripts")
        flush()
        names = sorted(set(gene_of_tx))
        genes = {n: i for i, n in enumerate(names)}
        tx_of = np.asarray(tx_of, dtype=np.int64)
        gene = np.array([genes[gene_of_tx[i]] for i in tx_of], dtype=np.int64)
        D = np.concatenate(feats) if feats else np.zeros((0, 31))
        return cls(D, tx_of, np.asarray(starts, dtype=np.int64), gene, names, tx_ids, device)

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "bank_eds31.npy", self.D)
        np.savez_compressed(folder / "bank_index.npz", transcript=self.transcript, start=self.start, gene=self.gene)
        (folder / "genes.txt").write_text("\n".join(self.gene_names) + "\n", encoding="utf-8")
        (folder / "transcripts.txt").write_text("\n".join(self.transcript_ids) + "\n", encoding="utf-8")
        (folder / "bank.json").write_text(json.dumps(dict(
            window=W, stride=BANK_STRIDE, n_windows=int(len(self.D)), n_genes=len(self.gene_names),
            n_transcripts=len(self.transcript_ids), feature_names=FN, estimator="primary"), indent=2))

    @classmethod
    def load(cls, folder, device=None):
        folder = Path(folder)
        z = np.load(folder / "bank_index.npz")
        genes = (folder / "genes.txt").read_text(encoding="utf-8").splitlines()
        txs = (folder / "transcripts.txt").read_text(encoding="utf-8").splitlines()
        return cls(np.load(folder / "bank_eds31.npy", mmap_mode="r"), z["transcript"], z["start"], z["gene"],
                   genes, txs, device)

    # ------------------------------------------------------------------ nearest-window search
    def _tensor(self, var):
        if var not in self._cache:
            cols = [FN.index(c) for c in VARIANTS[var]]
            b = torch.as_tensor(self.Z[:, cols], dtype=torch.float32, device=self.device)
            self._cache = {var: (cols, b, (b * b).sum(1))}
        return self._cache[var]

    @torch.no_grad()
    def search(self, F, var="EDS31", qbatch=1024, bchunk=262144):
        """F: (m, 31) raw EDS of query windows -> top-1 gene (m,), its distance (m,),
        top-5 distinct genes among the 64 nearest windows (m, 5; -1 padded)."""
        cols, B, bn = self._tensor(var)
        dev = self.device
        kwin = min(KWIN, B.shape[0])
        Q = torch.as_tensor(((np.asarray(F) - self.mu) / self.sd)[:, cols], dtype=torch.float32, device=dev)
        g1 = np.empty(len(F), dtype=np.int64)
        d1 = np.empty(len(F), dtype=np.float32)
        g5 = np.empty((len(F), KGENE), dtype=np.int64)
        tri = torch.tril(torch.ones(kwin, kwin, dtype=torch.bool, device=dev), -1)
        for s in range(0, len(F), qbatch):
            q = Q[s:s + qbatch]
            qn = (q * q).sum(1, keepdim=True)
            bd = bi = None
            for c in range(0, B.shape[0], bchunk):
                d = qn + bn[c:c + bchunk][None, :] - 2.0 * q @ B[c:c + bchunk].T
                v, i = torch.topk(d, min(kwin, d.shape[1]), dim=1, largest=False)
                i = i + c
                if bd is None:
                    bd, bi = v, i
                else:
                    v2, j = torch.topk(torch.cat([bd, v], 1), kwin, dim=1, largest=False)
                    bi = torch.gather(torch.cat([bi, i], 1), 1, j)
                    bd = v2
            G = self.gene_t[bi]                                    # (b, kwin), sorted by distance
            dup = ((G[:, :, None] == G[:, None, :]) & tri[:G.shape[1], :G.shape[1]]).any(2)
            first = ~dup
            rank = torch.cumsum(first.int(), 1) - 1
            sel = first & (rank < KGENE)
            top = torch.full((len(G), KGENE), -1, dtype=torch.long, device=dev)
            rr, cc = torch.nonzero(sel, as_tuple=True)
            top[rr, rank[rr, cc]] = G[rr, cc]
            e = s + len(q)
            g1[s:e] = G[:, 0].cpu().numpy()
            d1[s:e] = bd[:, 0].cpu().numpy()
            g5[s:e] = top.cpu().numpy()
        return g1, d1, g5

    def names(self, idx):
        arr = np.asarray(idx)
        out = np.empty(arr.shape, dtype=object)
        flat = arr.ravel()
        out.ravel()[:] = [self.gene_names[i] if i >= 0 else "" for i in flat]
        return out


# ---------------------------------------------------------------------- decoding
def _scan(seqs):
    rec_of, start_of, X = [], [], []
    for r, s in enumerate(seqs):
        codes = encode(s)
        for p in window_starts(len(codes), W, SCAN_STRIDE):
            x = codes[p:p + W]
            if (x == 255).any():
                continue
            rec_of.append(r)
            start_of.append(p)
            X.append(x)
    return np.asarray(rec_of, dtype=np.int64), np.asarray(start_of, dtype=np.int64), X


def _segment(starts, g, L, prior_cut):
    """Best cut for one sequence from its scan windows (starts, nearest genes g)."""
    cands = np.arange(W, L - W + 1, SCAN_STRIDE)
    if len(starts) == 0 or len(cands) == 0:
        return None
    sc = np.zeros(len(cands), dtype=np.int64)
    A, B = np.full(len(cands), -1), np.full(len(cands), -1)
    for j, c in enumerate(cands):
        gl, gr = g[starts + W <= c], g[starts >= c]
        if len(gl) == 0 or len(gr) == 0:
            continue
        ua, ca = np.unique(gl, return_counts=True)
        ub, cb = np.unique(gr, return_counts=True)
        A[j], B[j] = ua[ca.argmax()], ub[cb.argmax()]
        sc[j] = ca.max() + cb.max()
    if sc.max() == 0:
        return None
    best = np.flatnonzero(sc == sc.max())
    j = best[np.argmin(np.abs(cands[best] - prior_cut))]
    return int(cands[j]), int(A[j]), int(B[j]), int(sc[j])


def decode(bank: ReferenceBank, seqs, prior_rel_bp=0.5, variant="EDS31", chunk=50000, log=None):
    """Reference-guided decoding of a list of sequences. prior_rel_bp: scalar or one value per sequence
    (relative breakpoint used only to break ties between equally scored cuts).

    Returns one dict per sequence: cut (nt), gene5/gene3 (segment votes, primary prediction), vote_score,
    gene5_top5/gene3_top5 (windows ending/starting at the cut), n_windows; cut = -1 if not decodable.
    """
    seqs = [s.upper() for s in seqs]
    prior = np.broadcast_to(np.asarray(prior_rel_bp, dtype=np.float64), (len(seqs),))
    rec_of, start_of, X = _scan(seqs)
    if len(X):
        F = np.concatenate([eds_windows(np.stack(X[i:i + chunk])) for i in range(0, len(X), chunk)])
        g1, _, g5 = bank.search(F, variant)
    else:
        g1, g5 = np.zeros(0, dtype=np.int64), np.zeros((0, KGENE), dtype=np.int64)
    if log:
        log(f"  {len(X):,} query windows searched")
    out = []
    bounds = np.searchsorted(rec_of, np.arange(len(seqs) + 1))
    for r, s in enumerate(seqs):
        a, b = bounds[r], bounds[r + 1]
        st, g, t5 = start_of[a:b], g1[a:b], g5[a:b]
        L = len(s)
        prior_cut = min(L - 1, max(1, int(np.floor(L * prior[r] + 0.5))))
        res = _segment(st, g, L, prior_cut)
        row = dict(length=L, n_windows=int(b - a), cut=-1, gene5="", gene3="", vote_score=0,
                   gene5_top5="", gene3_top5="")
        if res is not None:
            cut, A, B, score = res
            left = np.flatnonzero(st == cut - W)
            right = np.flatnonzero(st == cut)
            row.update(cut=cut, gene5=bank.gene_names[A], gene3=bank.gene_names[B], vote_score=score)
            if len(left):
                row["gene5_top5"] = ",".join(n for n in bank.names(t5[left[0]]) if n)
            if len(right):
                row["gene3_top5"] = ",".join(n for n in bank.names(t5[right[0]]) if n)
        out.append(row)
    return out


def decode_at(bank: ReferenceBank, seqs, cuts, variant="EDS31"):
    """Decoding at a given cut (e.g. a known junction or the Decoder's breakpoint): the window ending at the
    cut names the 5' partner, the window starting at the cut names the 3' partner (top-1 and top-5)."""
    out = []
    left, right, idx = [], [], []
    for r, (s, c) in enumerate(zip(seqs, cuts)):
        s = s.upper()
        lw, rw = encode(s[max(0, c - W):c]), encode(s[c:c + W])
        okl, okr = c >= W and not (lw == 255).any(), len(s) - c >= W and not (rw == 255).any()
        idx.append((okl, okr))
        if okl:
            left.append(lw)
        if okr:
            right.append(rw)
    res = {}
    for side, xs in (("L", left), ("R", right)):
        if xs:
            g1, _, g5 = bank.search(eds_windows(np.stack(xs)), variant)
            res[side] = iter(zip(g1, g5))
    for okl, okr in idx:
        row = dict(gene5="", gene3="", gene5_top5="", gene3_top5="")
        if okl:
            a, a5 = next(res["L"])
            row.update(gene5=bank.gene_names[a], gene5_top5=",".join(n for n in bank.names(a5) if n))
        if okr:
            b, b5 = next(res["R"])
            row.update(gene3=bank.gene_names[b], gene3_top5=",".join(n for n in bank.names(b5) if n))
        out.append(row)
    return out
