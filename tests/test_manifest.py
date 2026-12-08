"""Tests of writing and reading download manifests in a temporary directory."""

import hashlib
import json

import pytest

from boiler_forecast.manifest import latest_download, write_manifest


def test_manifest_records_info_relative_paths_and_hashes(tmp_path):
    (tmp_path / "data" / "raw").mkdir(parents=True)
    (tmp_path / "data" / "manifests").mkdir()
    raw = tmp_path / "data" / "raw" / "example.csv"
    raw.write_bytes(b"a,b\n1,2\n")

    path = write_manifest(tmp_path, "example", {"url": "https://x"}, [raw])

    manifest = json.loads(path.read_text())
    assert manifest == {
        "url": "https://x",
        "files": [
            {
                "file": "data/raw/example.csv",
                "sha256": hashlib.sha256(b"a,b\n1,2\n").hexdigest(),
            }
        ],
    }


def test_latest_download_returns_newest_files_and_checks_hashes(tmp_path):
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    (tmp_path / "data" / "manifests").mkdir()
    old, new = raw_dir / "x_20260101T000000Z.csv", raw_dir / "x_20260201T000000Z.csv"
    old.write_bytes(b"old")
    new.write_bytes(b"new")
    write_manifest(tmp_path, "x_20260101T000000Z", {}, [old])
    write_manifest(tmp_path, "x_20260201T000000Z", {}, [new])

    assert latest_download(tmp_path, "x") == [new]

    new.write_bytes(b"changed")
    with pytest.raises(ValueError, match="does not match"):
        latest_download(tmp_path, "x")
