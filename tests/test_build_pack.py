import hashlib
import json
import zipfile

import pytest

from tools.build_pack import build


@pytest.mark.parametrize(
    "name", ["../model", "A", "a/../b", "/tmp/a", "manifest.json", "a\\b"]
)
def test_unsafe_member(tmp_path, name):
    root = tmp_path / "input"
    root.mkdir()
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "kind": "model",
                "format_version": "3.0",
                "id": "test",
                "revision": 1,
                "files": [{"path": name}],
            }
        )
    )
    with pytest.raises(ValueError):
        build(root, tmp_path)


@pytest.mark.skipif(
    not hasattr(zipfile, "ZIP_ZSTANDARD"), reason="ZIP method 93 needs Python 3.14"
)
def test_archive(tmp_path):
    root = tmp_path / "input"
    root.mkdir()
    (root / "dictionary.sqlite3").write_bytes(b"abc")
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "kind": "dictionary",
                "format_version": "1.0",
                "id": "test",
                "revision": 1,
                "files": [
                    {
                        "path": "dictionary.sqlite3",
                        "size": 3,
                        "sha256": hashlib.sha256(b"abc").hexdigest(),
                    }
                ],
            }
        )
    )
    out = build(root, tmp_path)
    with zipfile.ZipFile(tmp_path / out["path"]) as z:
        assert z.getinfo("dictionary.sqlite3").compress_type == 93
        assert z.read("dictionary.sqlite3") == b"abc"
