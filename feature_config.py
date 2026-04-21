from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional


DEFAULT_FEATURE_CONFIG: dict[str, Any] = {
    "tau_list": [1, 2, 3, 4, 5],
    "k_list": [3, 4, 5],
    "keep_N": False,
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
    "min_len": None,
}


def parse_int_list(text: str) -> list[int]:
    values = []
    for item in str(text).split(","):
        item = item.strip()
        if item:
            values.append(int(item))
    return values


def candidate_feature_config_paths(
    *,
    feature_config_root: Optional[str | Path] = None,
    pipeline_a_artifact_dir: Optional[str | Path] = None,
    pipeline_b_artifact_dir: Optional[str | Path] = None,
) -> list[Path]:
    candidates: list[Path] = []

    def add_candidate(base: Optional[str | Path]) -> None:
        if base is None:
            return

        path = Path(base).resolve()

        if path.is_file():
            candidates.append(path)
            return

        candidates.append(path / "preprocessing_summary.json")
        candidates.append(path / "metadata.json")

        if path.name in {"pipeline_a", "pipeline_b"}:
            candidates.append(path.parent / "preprocessing_summary.json")

    add_candidate(feature_config_root)
    add_candidate(pipeline_a_artifact_dir)
    add_candidate(pipeline_b_artifact_dir)

    unique_candidates: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        if candidate not in seen:
            unique_candidates.append(candidate)
            seen.add(candidate)
    return unique_candidates


def load_feature_config(
    *,
    feature_config_root: Optional[str | Path] = None,
    pipeline_a_artifact_dir: Optional[str | Path] = None,
    pipeline_b_artifact_dir: Optional[str | Path] = None,
) -> tuple[Optional[dict[str, Any]], Optional[Path]]:
    for candidate in candidate_feature_config_paths(
        feature_config_root=feature_config_root,
        pipeline_a_artifact_dir=pipeline_a_artifact_dir,
        pipeline_b_artifact_dir=pipeline_b_artifact_dir,
    ):
        if not candidate.exists():
            continue

        with candidate.open("r", encoding="utf-8") as handle:
            data = json.load(handle)

        if "feature_config" in data and isinstance(data["feature_config"], dict):
            return dict(data["feature_config"]), candidate

        # Backward-compatible support for existing preprocessing_summary.json files.
        if any(key in data for key in DEFAULT_FEATURE_CONFIG):
            return {
                key: data.get(key, default_value)
                for key, default_value in DEFAULT_FEATURE_CONFIG.items()
            }, candidate

    return None, None


def add_feature_config_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--feature-config-root",
        default=None,
        help=(
            "Optional path to a training artifact root or JSON file containing feature extraction "
            "settings. If omitted, the script tries to infer the configuration from the provided "
            "artifact directories."
        ),
    )
    parser.add_argument("--tau-list", default=None)
    parser.add_argument("--k-list", default=None)
    parser.add_argument(
        "--keep-N",
        dest="keep_N",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Keep ambiguous base N during feature extraction.",
    )
    parser.add_argument(
        "--include-compression",
        dest="include_compression",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable compression-ratio features.",
    )
    parser.add_argument(
        "--include-sketch",
        dest="include_sketch",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable sketch/MinHash-derived features.",
    )
    parser.add_argument("--k-sketch", type=int, default=None)
    parser.add_argument("--n-hash", type=int, default=None)
    parser.add_argument("--sketch-stride", type=int, default=None)
    parser.add_argument("--sketch-window", type=int, default=None)
    parser.add_argument("--min-len", type=int, default=None)


def resolve_feature_config_from_args(
    args,
    *,
    training_config: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    training_config = training_config or {}

    def pick(name: str) -> Any:
        arg_value = getattr(args, name)
        if arg_value is not None:
            return arg_value
        if name in training_config and training_config[name] is not None:
            return training_config[name]
        return DEFAULT_FEATURE_CONFIG[name]

    tau_list = pick("tau_list")
    k_list = pick("k_list")

    if not isinstance(tau_list, list):
        tau_list = parse_int_list(str(tau_list))
    if not isinstance(k_list, list):
        k_list = parse_int_list(str(k_list))

    return {
        "tau_list": tau_list,
        "k_list": k_list,
        "keep_N": bool(pick("keep_N")),
        "include_entropies": bool(training_config.get("include_entropies", DEFAULT_FEATURE_CONFIG["include_entropies"])),
        "include_mi": bool(training_config.get("include_mi", DEFAULT_FEATURE_CONFIG["include_mi"])),
        "include_rmi": bool(training_config.get("include_rmi", DEFAULT_FEATURE_CONFIG["include_rmi"])),
        "include_gc": bool(training_config.get("include_gc", DEFAULT_FEATURE_CONFIG["include_gc"])),
        "include_kmer": bool(training_config.get("include_kmer", DEFAULT_FEATURE_CONFIG["include_kmer"])),
        "include_compression": bool(pick("include_compression")),
        "include_seq_len": bool(training_config.get("include_seq_len", DEFAULT_FEATURE_CONFIG["include_seq_len"])),
        "include_sketch": bool(pick("include_sketch")),
        "k_sketch": int(pick("k_sketch")),
        "n_hash": int(pick("n_hash")),
        "sketch_stride": int(pick("sketch_stride")),
        "sketch_window": int(pick("sketch_window")),
        "min_len": pick("min_len"),
    }
