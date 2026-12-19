"""Numeric Arrow IPC shards. Source and industry are constant per training shard."""

import bisect
import hashlib
import json
from itertools import batched
from pathlib import Path

import pyarrow as pa


def seed(*parts):
    return int.from_bytes(hashlib.blake2b(repr(parts).encode(), digest_size=8).digest(), "little")


ids = pa.list_(pa.uint16())
train_schema = pa.schema(dict(id=pa.uint64(), group=pa.uint64(), text=ids, pinyin=ids))
eval_schema = pa.schema(
    dict(
        id=pa.uint64(),
        group=pa.uint64(),
        source=pa.string(),
        industry=pa.string(),
        bucket=pa.string(),
        prefix=ids,
        target=ids,
        full=ids,
        pinyin=ids,
        beam=pa.bool_(),
        start=pa.int16(),
        end=pa.int16(),
        frequency=pa.int64(),
        reserved=pa.bool_(),
        references=pa.list_(ids),
    )
)


def write_shards(root, rows, limit, schema, **meta):
    root.mkdir(parents=True, exist_ok=True)
    chunks = batched(rows, 8192)
    while chunk := next(chunks, None):
        path = root / f"{chunk[0]['id']:016x}.arrow"
        count = 0
        with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_file(sink, schema) as writer:
            while chunk:
                writer.write_batch(pa.RecordBatch.from_pylist(list(chunk), schema=schema))
                count += len(chunk)
                if sink.tell() >= limit:
                    break
                chunk = next(chunks, None)
        yield dict(file=path.name, samples=count, **meta)


class Shards:
    def __init__(self, root):
        self.root = Path(root)
        self.shards = json.loads((self.root / "index.json").read_text())["shards"]
        self.ends = []
        self.tables = {}
        end = 0
        for shard in self.shards:
            end += shard["samples"]
            self.ends.append(end)

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def __getitem__(self, i):
        if i < 0 or i >= len(self):
            raise IndexError(i)
        j = bisect.bisect_right(self.ends, i)
        if j not in self.tables:
            with pa.memory_map(str(self.root / self.shards[j]["file"])) as f:
                self.tables[j] = pa.ipc.open_file(f).read_all()
        return self.tables[j].slice(int(i) - (self.ends[j - 1] if j else 0), 1).to_pylist()[0]
