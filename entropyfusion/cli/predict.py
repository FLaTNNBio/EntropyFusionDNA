"""Run the pipeline on candidate sequences: Detection, then closed-set Decoder and/or reference-guided decoding.

    fusion-predict --input candidates.fa --out predictions.tsv \
        --detector models/detector.pt --decoder models/decoder.pt --bank bank/

Each component is optional. With --detector, only sequences scoring at least --threshold are decoded
(--decode-all decodes every sequence). Output columns:
  fusion_score, called                           Detection network
  decoder_gene5, decoder_gene3 (top-5, best first), decoder_bp_rel, decoder_bp_nt
                                                 closed-set Decoder (genes seen in training only)
  ref_gene5, ref_gene3, ref_cut, ref_vote_score, ref_gene5_top5, ref_gene3_top5
                                                 reference-guided decoding (any gene of the bank)
  note                                           why a sequence was not scored
Ties between equally scored reference cuts are broken with the Decoder's breakpoint (--prior decoder,
default), with the training-median breakpoint stored in the Decoder (--prior median), or, without a Decoder,
with --prior-value (default 0.5). Output format follows the extension: .tsv, .csv or .json.
"""
import argparse
import time
from pathlib import Path

import numpy as np

from entropyfusion.cli.common import add_device_arg, add_input_args, device
from entropyfusion.data import features_for, read_sequences
from entropyfusion.reference import W


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fusion-predict", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_input_args(ap)
    ap.add_argument("--out", required=True)
    ap.add_argument("--detector", help="model file from fusion-train-detector")
    ap.add_argument("--decoder", help="model file from fusion-train-decoder")
    ap.add_argument("--bank", help="folder written by fusion-build-bank")
    ap.add_argument("--threshold", type=float, default=0.5, help="Detection score needed to decode (default 0.5)")
    ap.add_argument("--decode-all", action="store_true", help="decode every sequence, whatever its score")
    ap.add_argument("--topk", type=int, default=5, help="genes listed by the closed-set Decoder (default 5)")
    ap.add_argument("--variant", default="EDS31", help="descriptor subset for the reference search (default EDS31)")
    ap.add_argument("--prior", choices=["decoder", "median"], default="decoder")
    ap.add_argument("--prior-value", type=float, default=0.5)
    add_device_arg(ap)
    a = ap.parse_args(argv)
    if not (a.detector or a.decoder or a.bank):
        ap.error("give at least one of --detector, --decoder, --bank")
    t0 = time.time()
    df = read_sequences(a.input, a.sequence_col, a.id_col)
    out = df[["id"]].copy()
    out["length"] = df.sequence.str.len().to_numpy()
    note = np.full(len(df), "", dtype=object)
    ok = np.ones(len(df), dtype=bool)
    X = None
    if a.detector or a.decoder:
        X = features_for(df, a.features, a.n_jobs)
        ok = np.isfinite(X).all(1)
        note[~ok] = "non-ACGT sequence"
    todo = ok.copy()

    if a.detector:
        from entropyfusion.detection import Detector
        p = np.full(len(df), np.nan)
        p[ok] = Detector.load(a.detector).predict_proba(X[ok], device(a))
        out["fusion_score"] = p
        out["called"] = np.where(ok, (p >= a.threshold).astype(int), -1)
        if not a.decode_all:
            todo &= p >= a.threshold
    idx = np.flatnonzero(todo)
    prior = np.full(len(df), a.prior_value)

    if a.decoder:
        from entropyfusion.decoder import Decoder
        dec = Decoder.load(a.decoder)
        out["decoder_gene5"] = ""
        out["decoder_gene3"] = ""
        out["decoder_bp_rel"] = np.nan
        out["decoder_bp_nt"] = np.nan
        if len(idx):
            pr = dec.predict(X[idx], k=a.topk, device=device(a))
            out.loc[idx, "decoder_gene5"] = [",".join(r) for r in pr["gene1"]]
            out.loc[idx, "decoder_gene3"] = [",".join(r) for r in pr["gene2"]]
            out.loc[idx, "decoder_bp_rel"] = pr["bp"]
            out.loc[idx, "decoder_bp_nt"] = np.rint(pr["bp"] * out.length.to_numpy()[idx])
            prior[idx] = pr["bp"] if a.prior == "decoder" else dec.train_median_bp

    if a.bank:
        from entropyfusion.reference import ReferenceBank, decode
        bank = ReferenceBank.load(a.bank, device=device(a))
        cols = ["ref_gene5", "ref_gene3", "ref_cut", "ref_vote_score", "ref_gene5_top5", "ref_gene3_top5"]
        for c in cols:
            out[c] = "" if "gene" in c else -1
        if len(idx):
            res = decode(bank, df.sequence.to_numpy()[idx].tolist(), prior[idx], a.variant, log=print)
            for c, k in zip(cols, ["gene5", "gene3", "cut", "vote_score", "gene5_top5", "gene3_top5"]):
                out.loc[idx, c] = [r[k] for r in res]
            short = idx[out.length.to_numpy()[idx] < 2 * W]
            note[short] = np.where(note[short] == "", f"shorter than {2 * W} nt: no reference decoding", note[short])

    out["note"] = note
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    if a.out.endswith(".json"):
        out.to_json(a.out, orient="records", indent=1)
    else:
        out.to_csv(a.out, sep="," if a.out.endswith(".csv") else "\t", index=False)
    print(f"{len(df)} sequences, {len(idx)} decoded -> {a.out} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
