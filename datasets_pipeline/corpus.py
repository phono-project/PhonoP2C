"""Disk-backed group isolation before utterance splitting or augmentation."""

from collections import Counter
import hashlib
import json
import zlib
from pathlib import Path
import sqlite3

import numpy as np
import pyarrow.parquet as pq

from .storage import seed


def records(cfg, hashes):
    root = Path(cfg["root"])
    for src, spec in cfg["sources"].items():
        paths = sorted(root.glob(spec["pattern"]))
        if not paths:
            raise FileNotFoundError(root / spec["pattern"])
        sizes = Counter()
        if src == "IC2":
            for path in paths:
                sizes[path.relative_to(root).parts[1]] += pq.read_metadata(path).num_rows
        for path in paths:
            domain = path.relative_to(root).parts[1] if sizes else ""
            prob = 1.0
            if sizes and spec.get("documents"):
                prob = min(
                    1.0, spec["documents"] / sum(np.sqrt(list(sizes.values()))) / np.sqrt(sizes[domain])
                )
            with path.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            hashes[str(path)] = digest
            key = (src, domain, digest)
            if path.suffix == ".jsonl":
                with path.open(encoding="utf8") as f:
                    for i, line in enumerate(f):
                        if line.strip():
                            yield src, domain, seed(key, i), json.loads(line), prob
            else:
                offset = 0
                rng = np.random.default_rng(seed(cfg["seed"], key))
                for batch in pq.ParquetFile(path).iter_batches(2048, columns=spec["columns"]):
                    idx = np.flatnonzero(rng.random(len(batch)) < prob)
                    for i, row in zip(idx, batch.take(idx).to_pylist()):
                        yield src, domain, seed(key, int(i) + offset), list(row.values()), prob
                    offset += len(batch)


def grams(text, n):
    return {text[i : i + n] for i in range(len(text) - n + 1)}


class Corpus:
    def __init__(self, path, cfg):
        if min(cfg["split"].values()) < 0 or sum(cfg["split"].values()) >= 1:
            raise ValueError("val and test must leave positive training capacity")
        self.db = sqlite3.connect(path)
        self.db.executescript("""
            PRAGMA journal_mode=OFF;
            PRAGMA synchronous=OFF;
            PRAGMA cache_size=-262144;
            CREATE TABLE docs(id INTEGER PRIMARY KEY, digest BLOB UNIQUE, src, domain,
                              gid, body, split, prob, parent INTEGER);
            CREATE TABLE bands(hash INTEGER, doc INTEGER, PRIMARY KEY(hash,doc)) WITHOUT ROWID;
        """)
        self.cfg = cfg
        d = cfg["dedup"]
        a, b = np.random.default_rng(cfg["seed"]).integers(
            1, 2**32, (2, d["bands"] * d["rows"]), dtype=np.uint32
        )
        self.a, self.b = a | 1, b

    def parent(self, doc):
        while True:
            parent = self.db.execute("SELECT parent FROM docs WHERE id=?", (doc,)).fetchone()[0]
            if parent is None:
                return doc
            doc = parent

    def add(self, src, domain, gid, parts, prob):
        text = "\n".join(parts)
        if not text:
            return
        digest = hashlib.blake2b(text.encode(), digest_size=16).digest()
        split = self.cfg["split"]
        u = seed(self.cfg["seed"], digest) / 2**64
        name = "test" if u < split["test"] else "val" if u < sum(split.values()) else "train"
        cur = self.db.execute(
            "INSERT OR IGNORE INTO docs(digest,src,domain,gid,body,split,prob) " "VALUES(?,?,?,?,?,?,?)",
            (digest, src, domain, str(gid), text, name, prob),
        )
        d = self.cfg["dedup"]
        if not cur.rowcount or len(text) < d["min_length"]:
            return
        doc = cur.lastrowid
        features = grams(text, d["ngram"])
        hashes = np.fromiter((zlib.crc32(g.encode()) for g in features), np.uint32)
        sig = np.full(len(self.a), 0xFFFFFFFF, np.uint32)
        for i in range(0, len(hashes), 1024):
            np.minimum(sig, (hashes[i : i + 1024, None] * self.a + self.b).min(0), out=sig)
        keys = [seed(i, band.tobytes()) >> 1 for i, band in enumerate(sig.reshape(d["bands"], -1))]
        marks = ",".join("?" for _ in keys)
        matches = self.db.execute(f"SELECT DISTINCT doc FROM bands WHERE hash IN ({marks})", keys)
        parents = {doc}
        for (candidate,) in matches:
            other = self.db.execute("SELECT body FROM docs WHERE id=?", (candidate,)).fetchone()[0]
            g = grams(other, d["ngram"])
            if len(g & features) >= d["threshold"] * len(g | features):
                parents.add(self.parent(candidate))
        root = min(parents)
        self.db.executemany("UPDATE docs SET parent=? WHERE id=?", [(root, i) for i in parents if i != root])
        self.db.executemany("INSERT INTO bands VALUES(?,?)", ((key, doc) for key in keys))

    def freeze(self):
        self.db.execute("DROP TABLE bands")
        self.db.execute("CREATE INDEX groups_idx ON docs(split,src,domain) WHERE parent IS NULL")
        self.db.commit()

    def groups(self, split):
        return self.db.execute(
            "SELECT DISTINCT src,domain,prob FROM docs " "WHERE parent IS NULL AND split=?", (split,)
        ).fetchall()

    def rows(self, split, src, domain):
        rows = self.db.execute(
            "SELECT gid,body FROM docs WHERE parent IS NULL "
            "AND split=? AND src=? AND domain=? ORDER BY id",
            (split, src, domain),
        )
        for gid, text in rows:
            yield int(gid), text
