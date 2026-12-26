import json
import sqlite3
from types import SimpleNamespace

import pytest

from export.dictionary import convert, initialize
from export.package import check_checkpoint, generate


def test_bad_checkpoint(tmp_path):
    (tmp_path / "pre_model").mkdir()
    (tmp_path / "pre_model/config.json").write_text(
        json.dumps(
            {
                "model_dim": 768,
                "layers": [],
                "mhsa_heads": 4,
                "attn_dim": 256,
                "rope_theta": 1000,
            }
        )
    )
    with pytest.raises(ValueError, match="pre"):
        check_checkpoint(tmp_path)


def test_readings():
    initialize(None, None, None)
    assert convert([("嗯啊", "n a")]) == [("嗯啊", "n a", None)]
    for reading in ["b j", "bei  jing", " bei jing", "bei j", "n a", "bei Jing"]:
        with pytest.raises(ValueError):
            convert([("北京", reading)])


def test_plain_dictionary(tmp_path):
    source = tmp_path / "dict.csv"
    metadata = tmp_path / "meta.json"
    metadata.write_text(
        json.dumps(
            {
                "id": "test",
                "revision": 1,
                "name": "Test",
                "languages": ["zh-CN"],
                "author": "test",
                "license": "NOASSERTION",
                "sources": [],
                "description": "test",
            }
        )
    )
    args = SimpleNamespace(
        output=tmp_path / "pack",
        kind="dictionary",
        csv=source,
        model=None,
        core=None,
        workers=1,
        metadata=metadata,
    )
    source.write_text("word,pinyin\n长大,zhang da\n长大,zhang da\n", encoding="utf8")
    with pytest.raises(ValueError, match="duplicate"):
        generate(args)
    assert not args.output.exists()
    source.write_text("word,pinyin\n长大,zhang da\n长大,chang da\n", encoding="utf8")
    generate(args)
    manifest = json.loads((args.output / "manifest.json").read_text())
    assert manifest["dictionary"]["encoding"] is None
    with sqlite3.connect(args.output / "dictionary.sqlite3") as db:
        assert db.execute("select count(*),count(codes) from entry").fetchone() == (
            2,
            0,
        )
    with pytest.raises(FileExistsError):
        generate(args)
