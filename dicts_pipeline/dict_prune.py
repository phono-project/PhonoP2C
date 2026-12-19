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


def run_empirical_prune(cfg):
    """Keep term IDs and disable only full, non-boundary matches."""
    import shutil

    task = cfg.task
    stats = Path(task.stats_dir)
    output = Path(task.output_dir)
    source = Path(cfg.dataset.dict_dir) / "dict.csv"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    meta = json.loads((stats / "metadata.json").read_text())
    key = str(Path(meta["dataset"]["dict_dir"]) / "dict.csv")
    if meta["sha256"][key] != digest:
        raise ValueError("Experience statistics do not match the source dictionary")
    minimum, limit = task.min_full_matches, task.max_full_mean_nll
    if type(minimum) is not int or minimum < 1 or not 0 <= limit < float("inf"):
        raise ValueError("Invalid match count or NLL threshold")
    table = pq.read_table(stats / "stats.parquet", columns=[
        "word", "pinyin", "full_matched_count", "full_matched_tokens", "full_capped_nll"
    ])
    matches = table["full_matched_count"].to_numpy()
    tokens = table["full_matched_tokens"].to_numpy()
    drop = (matches >= minimum) & (tokens > 0) & (table["full_capped_nll"].to_numpy() <= tokens * limit)
    disabled = table.select(["word", "pinyin"]).filter(drop)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "result"
        sources = [(root, source)]
        if cfg.dataset.get("extended_dict_dir"):
            sources.append((root / "extended", Path(cfg.dataset.extended_dict_dir) / "dict.csv"))
        for dest, path in sources:
            dest.mkdir()
            shutil.copyfile(path, dest / "dict.csv")
            csv.write_csv(disabled, dest / "disabled_full.csv")
        info = dict(task=OmegaConf.to_container(task, resolve=True), disabled_full=len(disabled),
                    source_sha256=digest, teacher=meta["task"]["checkpoint"])
        (root / "metadata.json").write_text(json.dumps(info, indent=2))
        root.rename(output)
    print(info)
