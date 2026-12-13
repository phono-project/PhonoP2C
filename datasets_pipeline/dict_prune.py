"""Build a compact CSV from uncapped training exposures in original term order."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.csv as csv
import pyarrow.parquet as pq
from omegaconf import OmegaConf


def run_dict_prune(task):
    source = Path(task.stats_dir) / "stats.parquet"
    dest = Path(task.output_dir)
    threshold = task.pruning.min_retrieved_count
    rate = task.pruning.min_match_rate
    if type(threshold) is not int or threshold < 1 or not 0 <= rate <= 1:
        raise ValueError("Expected positive exposure threshold and match rate in [0, 1]")
    stats = pq.read_table(source)
    if not np.array_equal(stats["term_id"].to_numpy(), np.arange(len(stats))):
        raise ValueError("Expected dense term IDs in dictionary order")
    n = stats["retrieved_count"].to_numpy()
    matches = stats["matched_count"].to_numpy()
    drop = (n >= threshold) & (matches < n * rate)
    if drop.all():
        raise ValueError("Pruning would remove all entries")
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {dest}")
    with TemporaryDirectory(dir=dest) as tmp:
        root = Path(tmp)
        csv.write_csv(stats.select(["word", "pinyin"]).filter(~drop), root / "dict.csv")
        pq.write_table(stats.filter(drop), root / "removed.parquet", compression="zstd")
        metadata = dict(task=OmegaConf.to_container(task, resolve=True), original=len(stats),
                        removed=int(drop.sum()), retained=int((~drop).sum()),
                        stats_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                        dict_sha256=hashlib.sha256((root / "dict.csv").read_bytes()).hexdigest())
        (root / "metadata.json").write_text(json.dumps(metadata, indent=2))
        for name in ("removed.parquet", "dict.csv", "metadata.json"):
            (root / name).replace(dest / name)
    print(metadata)
