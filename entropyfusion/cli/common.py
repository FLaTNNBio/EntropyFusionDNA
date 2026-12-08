"""Arguments shared by the command-line tools."""


def add_input_args(ap, required=True):
    ap.add_argument("--input", required=required,
                    help="FASTA (.fa/.fasta[.gz]) or table (.csv/.tsv[.gz]) with a sequence column")
    ap.add_argument("--sequence-col", default="sequence", help="sequence column of a table (default: sequence)")
    ap.add_argument("--id-col", default="id", help="identifier column of a table (default: id; row numbers if absent)")
    ap.add_argument("--features", help="precomputed EDS31 (.npy, .tsv or .csv from fusion-extract-eds), same row order")
    ap.add_argument("--n-jobs", type=int, default=1, help="processes for EDS31 extraction")


def add_device_arg(ap):
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")


def device(a):
    return None if a.device == "auto" else a.device
