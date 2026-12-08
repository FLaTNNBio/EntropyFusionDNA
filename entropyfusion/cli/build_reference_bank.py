"""Build the reference bank used to name partner genes absent from training.

    fusion-build-bank --transcripts gencode.v19.pc_transcripts.fa.gz --out bank/

Every 240-nt window (stride 120, plus the final window) of every transcript is described by EDS31 and
labelled with the transcript's gene. Input: a GENCODE transcript FASTA (gene name = 6th '|' field of the
header; change with --gene-field) or a table with columns transcript_id, gene, sequence.
Windows with symbols other than A, C, G, T are skipped.
"""
import argparse
import time

from entropyfusion.reference import ReferenceBank, read_transcripts


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fusion-build-bank", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--transcripts", required=True, help="transcript FASTA (.fa[.gz]) or table")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--gene-field", type=int, default=5, help="0-based '|' field of the FASTA header (default 5)")
    a = ap.parse_args(argv)
    t0 = time.time()
    bank = ReferenceBank.build(read_transcripts(a.transcripts, a.gene_field), device="cpu")
    bank.save(a.out)
    print(f"{len(bank.D):,} windows, {len(bank.gene_names):,} genes, {len(bank.transcript_ids):,} transcripts "
          f"-> {a.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
