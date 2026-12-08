"""Manifests that record what was downloaded and the SHA-256 of each raw file."""

import hashlib
import json
from pathlib import Path


def write_manifest(root: Path, name: str, info: dict, files: list[Path]) -> Path:
    """Write data/manifests/<name>.json with the download info and the SHA-256 of
    each file, and return its path.

    The hash identifies the exact version of the data that a result used. File
    paths are stored relative to the repository root with forward slashes, so the
    manifest reads the same on every operating system.
    """
    manifest = {
        **info,
        "files": [
            {
                "file": path.relative_to(root).as_posix(),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for path in files
        ],
    }
    manifest_path = root / "data" / "manifests" / f"{name}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest_path


def latest_manifest(root: Path, prefix: str) -> Path:
    """Return the newest manifest named `<prefix>_<time>.json`.

    Manifest names end in the download time, so the newest sorts last.
    """
    return sorted((root / "data" / "manifests").glob(f"{prefix}_*.json"))[-1]


def latest_download(root: Path, prefix: str) -> list[Path]:
    """Return the files of the newest manifest of `prefix`.

    Each file is checked against the SHA-256 in the manifest, so a result never
    silently uses data that differs from what was recorded.
    """
    manifest = json.loads(latest_manifest(root, prefix).read_text())
    paths = []
    for entry in manifest["files"]:
        path = root / entry["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"{entry['file']} does not match its manifest")
        paths.append(path)
    return paths
