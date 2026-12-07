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
