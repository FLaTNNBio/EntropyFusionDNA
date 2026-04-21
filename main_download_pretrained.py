from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse


# =========================================================
# DEFAULTS
# =========================================================

DEFAULT_MANIFEST_FILENAME = "pretrained_models_manifest.json"
CHUNK_SIZE = 1024 * 1024  # 1 MB


# =========================================================
# IO / JSON
# =========================================================

def read_json_from_path(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_json_from_url(url: str) -> dict[str, Any]:
    with urllib.request.urlopen(url) as response:
        if response.status != 200:
            raise RuntimeError(f"Failed to fetch manifest from URL: {url} (status={response.status})")
        data = response.read().decode("utf-8")
    return json.loads(data)


def load_manifest(manifest: Optional[str]) -> tuple[dict[str, Any], str]:
    """
    Load manifest from:
      1. --manifest if provided (URL or local file)
      2. sibling file next to this script: pretrained_models_manifest.json
    """
    if manifest is not None:
        if manifest.startswith("http://") or manifest.startswith("https://"):
            return read_json_from_url(manifest), manifest
        return read_json_from_path(manifest), str(Path(manifest).resolve())

    default_path = Path(__file__).resolve().with_name(DEFAULT_MANIFEST_FILENAME)
    if not default_path.exists():
        raise FileNotFoundError(
            f"No manifest provided and default manifest not found: {default_path}\n"
            f"Create {DEFAULT_MANIFEST_FILENAME} next to this script or pass --manifest."
        )
    return read_json_from_path(default_path), str(default_path.resolve())


# =========================================================
# CHECKSUM
# =========================================================

def sha256_of_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK_SIZE), b""):
            h.update(chunk)
    return h.hexdigest()


# =========================================================
# DOWNLOAD
# =========================================================

def format_bytes(n: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(n)
    unit = 0
    while size >= 1024.0 and unit < len(units) - 1:
        size /= 1024.0
        unit += 1
    return f"{size:.1f} {units[unit]}"


def infer_filename_from_url(url: str) -> str:
    parsed = urlparse(url)
    name = Path(parsed.path).name
    return name if name else "download.bin"


def download_file(
    url: str,
    destination: str | Path,
    *,
    show_progress: bool = True,
) -> Path:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Entropy-Fusion-DNA-pretrained-downloader/1.0"},
    )

    with urllib.request.urlopen(req) as response:
        if response.status != 200:
            raise RuntimeError(f"Failed to download {url} (status={response.status})")

        total = response.headers.get("Content-Length")
        total = int(total) if total is not None else None

        with tempfile.NamedTemporaryFile(delete=False, dir=str(destination.parent)) as tmp:
            tmp_path = Path(tmp.name)
            downloaded = 0

            while True:
                chunk = response.read(CHUNK_SIZE)
                if not chunk:
                    break
                tmp.write(chunk)
                downloaded += len(chunk)

                if show_progress:
                    if total is not None and total > 0:
                        pct = downloaded / total * 100.0
                        print(
                            f"\rDownloading {destination.name}: {format_bytes(downloaded)} / {format_bytes(total)} "
                            f"({pct:5.1f}%)",
                            end="",
                            flush=True,
                        )
                    else:
                        print(
                            f"\rDownloading {destination.name}: {format_bytes(downloaded)}",
                            end="",
                            flush=True,
                        )

    if show_progress:
        print()

    tmp_path.replace(destination)
    return destination


# =========================================================
# MANIFEST VALIDATION
# =========================================================

def validate_manifest(manifest: dict[str, Any]) -> None:
    if "models" not in manifest:
        raise ValueError("Manifest must contain a top-level 'models' object")

    if not isinstance(manifest["models"], dict) or len(manifest["models"]) == 0:
        raise ValueError("Manifest field 'models' must be a non-empty object")

    for bundle_name, bundle in manifest["models"].items():
        if "files" not in bundle:
            raise ValueError(f"Bundle '{bundle_name}' is missing 'files'")
        if not isinstance(bundle["files"], list) or len(bundle["files"]) == 0:
            raise ValueError(f"Bundle '{bundle_name}' has an empty or invalid 'files' list")

        for i, item in enumerate(bundle["files"], start=1):
            if "url" not in item:
                raise ValueError(f"Bundle '{bundle_name}', file #{i} is missing 'url'")
            if "path" not in item:
                raise ValueError(f"Bundle '{bundle_name}', file #{i} is missing 'path'")


def list_bundles(manifest: dict[str, Any]) -> None:
    print("Available pretrained bundles:\n")
    for bundle_name, bundle in manifest["models"].items():
        description = bundle.get("description", "")
        print(f"- {bundle_name}")
        if description:
            print(f"  {description}")
        for item in bundle["files"]:
            sha = item.get("sha256", None)
            sha_info = f" | sha256={sha[:12]}..." if sha else ""
            print(f"    - {item['path']} <- {item['url']}{sha_info}")
        print()


# =========================================================
# BUNDLE DOWNLOAD
# =========================================================

def should_skip_existing_file(
    out_path: str | Path,
    expected_sha256: Optional[str],
    force: bool,
    verify_sha256: bool,
) -> bool:
    out_path = Path(out_path)
    if force or not out_path.exists():
        return False

    if verify_sha256 and expected_sha256:
        local_sha = sha256_of_file(out_path)
        if local_sha.lower() == expected_sha256.lower():
            return True
        return False

    return True


def download_bundle(
    manifest: dict[str, Any],
    *,
    bundle_name: str,
    output_dir: str | Path,
    force: bool,
    verify_sha256: bool,
    show_progress: bool,
) -> dict[str, Any]:
    models = manifest["models"]
    if bundle_name not in models:
        raise KeyError(
            f"Unknown bundle '{bundle_name}'. Available bundles: {', '.join(sorted(models.keys()))}"
        )

    bundle = models[bundle_name]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    downloaded_files = []
    skipped_files = []

    print(f"=== DOWNLOADING BUNDLE: {bundle_name} ===")
    if bundle.get("description"):
        print(bundle["description"])

    for item in bundle["files"]:
        url = item["url"]
        rel_path = item["path"]
        expected_sha = item.get("sha256")
        out_path = output_dir / rel_path

        if should_skip_existing_file(
            out_path,
            expected_sha256=expected_sha,
            force=force,
            verify_sha256=verify_sha256,
        ):
            print(f"[SKIP] {out_path}")
            skipped_files.append(str(out_path))
            continue

        print(f"[GET ] {url}")
        download_file(url, out_path, show_progress=show_progress)

        if verify_sha256 and expected_sha:
            actual_sha = sha256_of_file(out_path)
            if actual_sha.lower() != expected_sha.lower():
                out_path.unlink(missing_ok=True)
                raise RuntimeError(
                    f"SHA256 mismatch for {out_path}\n"
                    f"Expected: {expected_sha}\n"
                    f"Actual  : {actual_sha}"
                )

        downloaded_files.append(str(out_path))

    result = {
        "bundle": bundle_name,
        "description": bundle.get("description", ""),
        "output_dir": str(output_dir.resolve()),
        "downloaded_files": downloaded_files,
        "skipped_files": skipped_files,
        "n_downloaded": len(downloaded_files),
        "n_skipped": len(skipped_files),
    }
    return result


# =========================================================
# CLI
# =========================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Download pretrained model artifacts from a manifest JSON. "
            "The manifest can be a local file or a URL."
        )
    )

    parser.add_argument(
        "--manifest",
        default=None,
        help=(
            "Path or URL to pretrained manifest JSON. "
            f"If omitted, the script looks for '{DEFAULT_MANIFEST_FILENAME}' next to itself."
        ),
    )

    parser.add_argument(
        "--list",
        action="store_true",
        help="List available pretrained bundles and exit.",
    )

    parser.add_argument(
        "--bundle",
        default=None,
        help="Bundle name to download (for example: pipeline_a, pipeline_b, pipeline_ab)",
    )

    parser.add_argument(
        "--output-dir",
        default="artifacts/pretrained",
        help="Directory where pretrained artifacts will be downloaded",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if files already exist",
    )

    parser.add_argument(
        "--no-verify-sha256",
        action="store_true",
        help="Disable sha256 verification even if hashes are present in the manifest",
    )

    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable progress display while downloading",
    )

    parser.add_argument(
        "--metadata-out",
        default=None,
        help="Optional path to save download metadata JSON",
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()

    manifest, manifest_source = load_manifest(args.manifest)
    validate_manifest(manifest)

    print(f"Manifest source: {manifest_source}")

    if args.list:
        list_bundles(manifest)
        return

    if not args.bundle:
        raise ValueError("You must provide --bundle unless using --list")

    result = download_bundle(
        manifest,
        bundle_name=args.bundle,
        output_dir=args.output_dir,
        force=args.force,
        verify_sha256=not args.no_verify_sha256,
        show_progress=not args.no_progress,
    )

    metadata = {
        "manifest_source": manifest_source,
        "manifest_version": manifest.get("version"),
        **result,
    }

    if args.metadata_out is not None:
        save_json(metadata, args.metadata_out)
        print(f"Saved metadata to: {args.metadata_out}")

    print("\n=== DONE ===")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()