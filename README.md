# EntropyFusionDNA

Alignment-free detection and characterisation of gene-fusion sequences from entropy-derived descriptors.

> G. Benevento, D. Malandrino, A. Ture, R. Zaccagnino. *Entropy Fusion DNA: An Interpretable Alignment-Free Framework for Gene-Fusion Sequence Classification and Characterization.* Manuscript under review.

![EntropyFusionDNA pipeline](figures/fig1_pipeline_3d_complete (1).pdf)

Every candidate sequence is described by **EDS31**, a fixed set of 31 entropy-derived descriptors. Three components use them:

| Component | What it predicts | Model |
|---|---|---|
| **Detection network** (formerly Pipeline A) | probability that the sequence is a fusion | feed-forward network on EDS31 |
| **Closed-set Decoder** (formerly Pipeline B) | 5′ and 3′ partner genes (top-5) and breakpoint | multi-task network on EDS31; names only genes seen in training |
| **Reference-guided decoder** (new) | 5′ and 3′ partner genes and junction | no training: windows of the sequence are matched to a bank of annotated transcripts, so it also names **genes that never occur in the training data** |

As in v1, Detection can act as a gate: only sequences scoring above a threshold are passed to the decoders. The input is a transcript-derived candidate sequence (for example an assembled chimeric transcript), not sequencing reads.

## Contents

- [What changed since v1](#what-changed-since-v1)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Reference-guided decoding](#reference-guided-decoding)
- [Data formats](#data-formats)
- [Command reference](#command-reference)
- [Python API](#python-api)
- [Method details](#method-details)
- [Repository structure](#repository-structure)
- [Citation and license](#citation-and-license)

## What changed since v1

Version 2 is the code of the revised paper. The v1 toolkit (KNN Pipeline A, configurable feature extractor) remains available from the repository history; see [Previous version](#previous-version).

- **Fixed descriptor set.** v1 could add k-mer frequencies, sequence length, compression and sketch features. v2 uses exactly the 31 entropy-derived descriptors evaluated in the paper. Sequence length is no longer a feature, because on the original benchmark length alone already reached an AUROC of about 0.66, a shortcut unrelated to fusion biology.
- **Detection: KNN replaced by a feed-forward network.** On the controlled benchmark of the paper, the KNN reached an AUROC of about 0.79 on random splits but about 0.51 on gene-disjoint splits: it recognised sequences of genes already seen in training rather than fusions.
- **Decoder retrained** with the protocol of the paper: inner-fold model selection, refit, and breakpoint as a relative position.
- **New reference-guided decoder** for partner genes absent from training.
- **Group-aware model selection.** `--group-col` keeps genes (or gene pairs or communities) apart between inner training and validation folds.

## Installation

Python 3.10 or later.

```bash
git clone https://github.com/FLaTNNBio/EntropyFusionDNA.git
cd EntropyFusionDNA
pip install -e .              # installs the fusion-* commands
```

Alternatively, `conda env create -f environment.yml && conda activate entropyfusion` creates an environment with Python 3.12 and PyTorch built for CUDA 13.0; then run `pip install -e .`. A GPU is used automatically when available (`--device` forces `cpu` or `cuda`). The sample data below train in about a minute on a CPU.

Run the tests:

```bash
python -m unittest discover -s tests -v
```

## Quick start

The repository includes one sample dataset, `dataset/smoke_5k_stratified.csv`. It contains 2,500 fusions and 2,500 non-fusion chimeras from the original benchmark, with columns `sequence,label,gene1,gene2,junction_point`. It is meant as a smoke test: scores on it do not reproduce the controlled benchmark of the paper.

```bash
# 1. EDS31 once, reused by the next steps (optional: every tool can compute it)
fusion-extract-eds --input dataset/smoke_5k_stratified.csv --out artifacts/smoke_eds.tsv --n-jobs 4

# 2. Detection network (validation folds keep 5' genes apart)
fusion-train-detector --input dataset/smoke_5k_stratified.csv --features artifacts/smoke_eds.npy \
    --group-col gene1 --out artifacts/detector.pt

# 3. Closed-set Decoder (uses the rows with label 1)
fusion-train-decoder --input dataset/smoke_5k_stratified.csv --features artifacts/smoke_eds.npy \
    --out artifacts/decoder.pt

# 4. Prediction on new sequences (FASTA or table)
fusion-predict --input query.fasta --out results/predictions.tsv \
    --detector artifacts/detector.pt --decoder artifacts/decoder.pt
```

Each `fusion-*` command can also be run as `python -m entropyfusion.cli.<name>`, where `<name>` is `extract_eds`, `train_detector`, `train_decoder`, `build_reference_bank` or `predict`.

## Reference-guided decoding

The closed-set Decoder can only answer with genes it saw in training. The reference-guided decoder needs a **reference bank** instead: the EDS31 of every 240-nt window of a set of annotated transcripts, built once.

```bash
# GENCODE v19 protein-coding transcripts, as in the paper:
# https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_19/gencode.v19.pc_transcripts.fa.gz
fusion-build-bank --transcripts gencode.v19.pc_transcripts.fa.gz --out bank/

fusion-predict --input query.fasta --out results/predictions.tsv \
    --detector artifacts/detector.pt --decoder artifacts/decoder.pt --bank bank/
```

- **Building the bank.** The bank takes a few minutes to build and about 0.4 GB on disk. Any other transcript set works: a FASTA whose header holds the gene name (`--gene-field`, default the 6th `|` field as in GENCODE), or a table with columns `transcript_id, gene, sequence`. The paper's bank had 1,424,456 windows from 19,857 genes. The count depends on the transcripts given as input.
- **Speed.** Decoding a few sequences on a CPU is fast. For thousands of sequences against the full bank, a GPU is recommended.

**Synthetic demo** (no download): `python examples/make_demo_data.py --out demo` writes a small transcriptome, training tables and candidates. Half of the candidates join genes absent from training, and `demo/candidates_truth.tsv` gives the true partners:

```bash
fusion-train-detector --input demo/train_detection.tsv --group-col pair --out demo/detector.pt
fusion-train-decoder  --input demo/train_decoder.tsv --out demo/decoder.pt
fusion-build-bank     --transcripts demo/transcripts.fa --out demo/bank
fusion-predict --input demo/candidates.fa --out demo/predictions.tsv \
    --detector demo/detector.pt --decoder demo/decoder.pt --bank demo/bank --decode-all
```

## Data formats

**Training tables** are CSV or TSV (optionally gzipped), as in v1:

| Tool | Required columns |
|---|---|
| `fusion-train-detector` | `sequence`, `label` (1 = fusion, 0 = non-fusion) |
| `fusion-train-decoder` | `sequence`, `gene1` (5′ partner), `gene2` (3′ partner), `junction_point` (length of the 5′ part, nt); rows with `label` = 0 are ignored if a `label` column exists |

```csv
sequence,label,gene1,gene2,junction_point
ACGTACGT...,1,GENE_A,GENE_B,812
TGCATGCA...,0,GENE_X,GENE_Y,640
```

Other columns are allowed. `--sequence-col` and `--id-col` handle other column names.

**Query sequences** can be FASTA (`>id` header) or a table with a sequence column.

**Valid sequences.** EDS31 is defined for A, C, G and T only. Sequences with other symbols (for example N) are skipped, with a message and a `note` in the prediction output. v1 removed those symbols instead.

**Prediction output** is `.tsv`, `.csv` or `.json`, chosen by the extension:

| Column | Meaning |
|---|---|
| `fusion_score`, `called` | Detection score and call at `--threshold` (−1 if not scored) |
| `decoder_gene5`, `decoder_gene3` | closed-set Decoder, top-5 genes, best first |
| `decoder_bp_rel`, `decoder_bp_nt` | predicted breakpoint, relative and in nucleotides |
| `ref_gene5`, `ref_gene3` | reference-guided partners |
| `ref_cut`, `ref_vote_score` | estimated junction (nt) and number of agreeing windows (−1 if not decoded) |
| `ref_gene5_top5`, `ref_gene3_top5` | top-5 genes of the windows ending and starting at the junction |
| `note` | why a sequence was not scored or decoded |

With `--detector`, only sequences with `fusion_score` ≥ `--threshold` (default 0.5) are decoded; `--decode-all` decodes everything.

## Command reference

| Command | Purpose | Main options |
|---|---|---|
| `fusion-extract-eds` | EDS31 table (+ `.npy`) | `--input`, `--out`, `--n-jobs` |
| `fusion-train-detector` | train the Detection network | `--input`, `--out`, `--features`, `--label-col`, `--group-col`, `--seed`, `--device` |
| `fusion-train-decoder` | train the closed-set Decoder | `--input`, `--out`, `--features`, `--group-col`, `--seed`, `--device` |
| `fusion-build-bank` | build the reference bank | `--transcripts`, `--out`, `--gene-field` |
| `fusion-predict` | run any combination of the three components | `--input`, `--out`, `--detector`, `--decoder`, `--bank`, `--threshold`, `--decode-all`, `--topk`, `--prior`, `--device` |

Every command prints its full help with `--help`. Each trained model is saved as a single `.pt` file containing the weights, the standardisation statistics and the settings. A `.selection.json` file next to it lists the inner-fold result of every setting tried.

## Python API

```python
from entropyfusion.eds import eds_matrix
from entropyfusion.detection import Detector
from entropyfusion.decoder import Decoder
from entropyfusion.reference import ReferenceBank, decode

X = eds_matrix(sequences)                                   # (n, 31), ACGT sequences
p = Detector.load("artifacts/detector.pt").predict_proba(X) # fusion scores
d = Decoder.load("artifacts/decoder.pt").predict(X)         # d["gene1"], d["gene2"] (top-5), d["bp"]
bank = ReferenceBank.load("bank/")
partners = decode(bank, sequences, prior_rel_bp=d["bp"])    # dicts with gene5, gene3, cut, ...
```

## Method details

**EDS31** (`entropyfusion/eds.py`) groups 31 descriptors, in bits:

- Shannon and Rényi-2 entropy of the base composition (2);
- mutual information between bases τ positions apart, τ = 1…5 (5);
- per-base resolved mutual information rMI_A/C/G/T at the same lags (20);
- GC content (1);
- 3-, 4- and 5-mer richness on at most 1,000 sampled positions (3).

Frequencies are plug-in estimates from the lag-τ joint table, so for each τ the MI equals the sum of the four rMI terms.

**Detection network** (`entropyfusion/detection.py`):

- architecture 31 → h₁ → h₂ → 1 with ReLU and dropout 0.2 / 0.1;
- AdamW (weight decay 1e-4), binary cross-entropy, batch 256;
- at most 40 epochs, early stopping with patience 6.

Settings (h₁, h₂) ∈ {(128, 64), (64, 32)} × learning rate ∈ {1e-3, 3e-4} are compared by the mean AUROC over 3 inner folds. The best setting is refitted on all training data for the median best inner epoch. Inputs are standardised with training statistics.

**Closed-set Decoder** (`entropyfusion/decoder.py`):

- architecture 31 → 384 → 192 → 128 with BatchNorm, ReLU and dropout 0.4 / 0.3;
- three heads: 5′ gene, 3′ gene (softmax over the training genes) and relative breakpoint;
- loss ½(CE₅′ + CE₃′) + ½ MSE, Adam;
- learning rate ∈ {1e-4, 1e-3, 1e-2}, chosen by the mean validation loss over 3 inner folds;
- at most 80 epochs, patience 10, batch 256; refit for the median best inner epoch;
- trained on fusions only.

Validation genes unseen in the inner training fold are masked from the cross-entropy terms.

**Reference-guided decoder** (`entropyfusion/reference.py`):

- *Bank.* EDS31 of every 240-nt window (stride 120, plus the final window) of the reference transcripts, standardised with the bank's own mean and SD.
- *Nearest gene.* A query window takes the gene of its nearest bank window (Euclidean distance). Its top-5 are the first five distinct genes among the 64 nearest windows.
- *Tiling.* The candidate sequence is tiled with 240-nt windows at stride 60.
- *Junction.* For each cut c = 240 + 60j, the score counts the windows left of c that agree on their majority gene A, plus the windows right of c that agree on their majority gene B. The junction is the best-scoring cut. Ties go to the cut closest to the Decoder's breakpoint, or to the training median with `--prior median`.
- *Output.* A and B are the predicted partners.
- *Limit.* Sequences shorter than 480 nt are not decoded.

## Repository structure

```text
EntropyFusionDNA/
├── entropyfusion/
│   ├── eds.py              # EDS31 descriptors
│   ├── detection.py        # Detection network
│   ├── decoder.py          # closed-set Decoder
│   ├── reference.py        # reference bank and reference-guided decoding
│   ├── data.py             # input tables, inner folds
│   └── cli/                # fusion-* commands
├── dataset/smoke_5k_stratified.csv
├── examples/make_demo_data.py
├── figures/pipeline.png
├── tests/
├── pyproject.toml
├── requirements.txt
└── environment.yml
```

## Previous version

The v1 toolkit (KNN Pipeline A, PyTorch Pipeline B, configurable features, `main_*.py` scripts) is the code of the originally submitted manuscript. It is kept under the tag `v1.0` (see the *Releases* / *Tags* page). To use it: `git checkout v1.0`.

## Citation and license

If you use this software, please cite the paper above (full reference to be added on publication). Released under the MIT License. GENCODE data are subject to their own terms of use.

Contact: Gerardo Benevento, gbenevento@unisa.it
