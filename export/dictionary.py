"""Stream CSV into an immutable SQLite dictionary with the SDK's own encoder."""

import csv
import ctypes as c
import json
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from itertools import batched
from multiprocessing import get_context
from pathlib import Path

from .package import NORMALIZATION, finish


class Encoder:
    def __init__(self, core, root, identity):
        lib = self.lib = c.CDLL(str(core.resolve()))
        lib.phono_last_error_message.restype = c.c_char_p
        lib.phono_encoder_encoding_id.restype = c.c_char_p
        self.handle = c.c_void_p()
        if lib.phono_encoder_create(str(root).encode(), c.byref(self.handle)):
            raise RuntimeError(lib.phono_last_error_message())
        if lib.phono_encoder_encoding_id(self.handle).decode() != identity:
            raise ValueError("encoding_id")
        lib.phono_encoder_capacity.restype = c.c_size_t
        self.data = c.create_string_buffer(lib.phono_encoder_capacity(self.handle))
        self.length = c.c_size_t()

    def __del__(self):
        if getattr(self, "handle", None):
            self.lib.phono_encoder_destroy(self.handle)

    def encode(self, word, reading):
        status = self.lib.phono_encoder_encode(
            self.handle,
            word.encode(),
            reading.encode(),
            self.data,
            c.c_size_t(len(self.data)),
            c.byref(self.length),
        )
        if status == 1:
            return None
        if status:
            raise RuntimeError(self.lib.phono_last_error_message())
        return self.data.raw[: self.length.value]


def initialize(core, root, identity):
    global encoder, exceptions, stride, initials
    if root:
        codec = json.loads((root / "manifest.json").read_text(encoding="utf8"))[
            "model"
        ]["term_codec"]
        tokens = (
            (root / "vocabs/pinyin_vocab.txt").read_text(encoding="utf8").splitlines()
        )
        initials = {tokens[i] for i in codec["initials"]}
        exceptions = codec["reading_exceptions"]
        stride = codec["bytes_per_token"]
    else:
        initials = INITIALS
        exceptions = json.loads(
            (
                Path(__file__).resolve().parents[1] / "vocabs/reading_exceptions.json"
            ).read_text(encoding="utf8")
        )
    encoder = Encoder(core, root, identity) if root else None


def convert(rows):
    result = []
    for word, reading in rows:
        if (
            not word
            or "\0" in word
            or not reading
            or reading != " ".join(reading.split())
            or not all(
                p.isascii()
                and p.isalpha()
                and p.islower()
                and (
                    p not in initials
                    or (
                        len(word) == len(reading.split())
                        and word[i] in exceptions.get(p, ())
                    )
                )
                for i, p in enumerate(reading.split())
            )
        ):
            raise ValueError("invalid word or reading")
        codes = encoder.encode(word, reading) if encoder else None
        if codes and len(codes) != stride * len(reading.split()):
            raise ValueError("code length")
        result.append((word, reading, codes))
    return result


INITIALS = set("bpmfdtnlgkhjqxrzcsyw") | {"zh", "ch", "sh"}


def build(root, args, meta):
    if bool(args.core) != bool(args.model):
        raise ValueError("pass --core and --model together")
    codec = (
        json.loads((args.model / "manifest.json").read_text(encoding="utf8"))["model"][
            "term_codec"
        ]
        if args.model
        else None
    )
    with closing(sqlite3.connect(root / "dictionary.sqlite3")) as db:
        return populate(db, root, args, codec, meta)


def populate(db, root, args, codec, meta):
    db.execute(
        "CREATE TABLE entry(id INTEGER PRIMARY KEY,surface TEXT NOT NULL,reading TEXT NOT NULL,codes BLOB)"
    )
    init = (args.core, args.model, codec and codec["encoding_id"])
    with (
        args.csv.open(encoding="utf-8-sig", newline="") as stream,
        ProcessPoolExecutor(
            args.workers,
            mp_context=get_context("spawn"),
            initializer=initialize,
            initargs=init,
        ) as pool,
    ):
        rows = csv.reader(stream)
        if next(rows) != ["word", "pinyin"]:
            raise ValueError("expected word,pinyin")
        for group in batched(batched(rows, 512), args.workers * 8):
            for batch in pool.map(convert, group):
                db.executemany(
                    "INSERT INTO entry(surface,reading,codes) VALUES(?,?,?)", batch
                )
    if db.execute(
        "SELECT 1 FROM entry GROUP BY surface,reading HAVING count(*)>1 LIMIT 1"
    ).fetchone():
        raise ValueError("duplicate entry")
    n, e, t = db.execute(
        "SELECT count(*),count(codes),coalesce(sum(1+length(reading)-length(replace(reading,' ',''))),0) FROM entry"
    ).fetchone()
    db.commit()
    db.close()
    finish(
        root,
        "dictionary",
        meta,
        {
            "database": "dictionary.sqlite3",
            "schema_version": "1.0",
            "normalization": NORMALIZATION,
            "entry_count": n,
            "encoded_count": e,
            "token_count": t,
            "relations": [],
            "encoding": codec,
        },
        ["sqlite-entry-v1"],
    )
