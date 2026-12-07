import hashlib
import json

from boiler_forecast.data.manifest import write_manifest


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
