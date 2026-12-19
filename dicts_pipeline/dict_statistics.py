"""Offline training-only dictionary exposure statistics, independent of model weights."""
import hashlib
import json
import multiprocessing as mp
import random
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from omegaconf import OmegaConf
from streaming.base.format.mds.reader import MDSReader

from tokenizer import P2CTokenizer
from datasets_pipeline.dataset import _select_suffix
from datasets_pipeline.pinyin import augment_pinyin_sequence, sample_pinyin_list
from .term_retrieval import TermDictionary, encoded_terms

MODES = ("full", "abbreviated", "boundary_full", "boundary_abbreviated")
FIELDS = ("retrieved_count", "matched_count", "token_cost",
          "selected_count", "selected_matched_count", "selected_token_cost")


def classify(hits, target, initials, lengths, limits):
    remaining = limits["max_sequence_length"] - 1
    for rank, (idx, chars, _, start) in enumerate(hits):
        size = len(chars)
        end = start + size
        kind = 2 * int(lengths[idx] > size) + any(initials[start:end])
        matched = chars == target[start:end]
        remaining -= size
        selected = rank < limits["max_terms"] and remaining >= 0
        yield idx, kind, matched, size, selected


def scan(rows, cfg, epoch, index, lengths, lookup, counts, corpus):
    tok = index.tokenizer
    aug = cfg["augmentation"]
    summary = Counter()
    for row in rows:
        parts, labels = row["text_list"], row["labels"]
        text = "".join(parts)
        for width in index.groups:
            for i in range(len(text) - width + 1):
                term = lookup.get(text[i:i + width])
                if term is not None:
                    corpus[term] += 1
        prefix, target, sounds = _select_suffix(
            parts, json.loads(row["pinyin_list"]), labels, cfg["online_policy"], epoch)
        sounds = sample_pinyin_list(sounds, target, tok, aug["heteronym_confusion"])
        sounds = augment_pinyin_sequence(sounds, aug)
        hits = index.recall(prefix, sounds)
        y = tok.encode_context(target)
        if len(y) != len(sounds):
            raise ValueError("unaligned target")
        initials = [tok.is_pinyin_initial(s) for s in sounds]
        used = 0
        for idx, mode, good, size, selected in classify(hits, y, initials, lengths, cfg["term_retrieval"]):
            v = counts[idx, mode]
            v[0] += 1
            v[1] += good
            v[2] += size
            if selected:
                used += 1
                v[3] += 1
                v[4] += good
                v[5] += size
        summary.update(samples=1, target_chars=len(y), empty=int(not hits), truncated=int(used < len(hits)))
    return summary


def read_rows(root, shard, ids):
    reader = MDSReader.from_json(root, "", shard)
    reader.validate(False)
    # Read a raw local shard once, in order, without changing the streaming cache.
    with open(Path(root) / reader.raw_data.basename, "rb") as file:
        offsets = np.fromfile(file, dtype=np.uint32, count=reader.samples + 1, offset=4)
        for i in ids:
            file.seek(int(offsets[i]))
            yield reader.decode_sample(file.read(int(offsets[i+1] - offsets[i])))


def worker(path, jobs, cfg, sampling):
    index, lengths, lookup = _shared
    data = np.zeros((index.size, len(MODES) * len(FIELDS) + 1), dtype=np.int64)
    counts = data[:, :-1].reshape(-1, len(MODES), len(FIELDS))
    totals = Counter()
    for number, shard, ids in jobs:
        random.seed(sampling["seed"] + number)
        rows = read_rows(cfg["train_dir_mds"], shard, ids)
        totals.update(scan(rows, cfg, sampling["epoch"], index, lengths, lookup, counts, data[:, -1]))
        print(f"shard={number} samples={len(ids)}", flush=True)
    np.save(path, data)
    return totals


def partitions(shards, sampling, workers):
    ends = np.cumsum([s["samples"] for s in shards])
    rng = np.random.default_rng(sampling["seed"])
    ids = np.sort(rng.choice(int(ends[-1]), sampling["num_samples"], replace=False))
    jobs = [[] for _ in range(workers)]
    load = [0] * workers
    for i, shard in enumerate(shards):
        start = ends[i] - shard["samples"]
        local = ids[ids.searchsorted(start):ids.searchsorted(ends[i])] - start
        if len(local):
            k = load.index(min(load))
            jobs[k].append((i, shard, local))
            load[k] += len(local)
    return [j for j in jobs if j]


def save(path, data, words, readings, canonical):
    cols = {"term_id": np.arange(len(words)), "word": words, "pinyin": readings,
            "corpus_count": data[canonical, -1]}
    counts = data[:, :-1].reshape(-1, len(MODES), len(FIELDS))
    for j, name in enumerate(FIELDS):
        cols[name] = counts[:, :, j].sum(axis=1)
        for k, mode in enumerate(MODES):
            cols[f"{mode}_{name}"] = counts[:, k, j]
    pq.write_table(pa.table(cols), path, compression="zstd")
    return {name: int(cols[name].sum()) for name in FIELDS}


def run_dict_statistics(cfg):
    global _shared
    started = time.monotonic()
    task = OmegaConf.to_container(cfg.task, resolve=True)
    dataset = OmegaConf.to_container(cfg.dataset, resolve=True)
    sampling = task["sampling"]
    out = Path(task["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Statistics directory must be empty: {out}")
    index_path = Path(dataset["train_dir_mds"]) / "index.json"
    shards = json.loads(index_path.read_text())["shards"]
    jobs = partitions(shards, sampling, task["processing"]["num_workers"])
    if not jobs:
        raise ValueError("No samples selected")
    tok = P2CTokenizer.from_config(dataset["vocabs_config"])
    directory = dataset["dict_dir"]
    params = dict(dataset["term_retrieval"], max_terms=sys.maxsize, max_sequence_length=sys.maxsize)
    index = TermDictionary(directory, tok, **params)
    words, readings, lookup = [], [], {}
    canonical = np.empty(index.size, np.int32)
    for i, (word, py, _, _) in enumerate(encoded_terms(directory, tok)):
        canonical[i] = lookup.setdefault(word, i)
        words.append(word)
        readings.append(py)
    lengths = np.array(list(map(len, words)), np.int32)
    # Fork shares the immutable index. Each process writes only its own counters.
    _shared = index, lengths, lookup
    totals = Counter()
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        paths = [Path(tmp) / f"{i}.npy" for i in range(len(jobs))]
        with ProcessPoolExecutor(len(jobs), mp_context=mp.get_context("fork")) as pool:
            futures = [pool.submit(worker, p, job, dataset, sampling) for p, job in zip(paths, jobs)]
            for future in as_completed(futures):
                totals.update(future.result())
        del _shared
        if totals["samples"] != sampling["num_samples"]:
            raise RuntimeError("sample count mismatch")
        merged = np.load(paths[0])
        for p in paths[1:]:
            merged += np.load(p, mmap_mode="r")
        totals.update(save(Path(tmp)/"stats.parquet", merged, words, readings, canonical))
        meta = dict(task=task, dataset=dataset, terms=index.size, distinct_words=len(lookup),
                    totals=totals, elapsed_seconds=time.monotonic()-started,
                    sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in [index_path, Path(directory)/"dict.csv", Path(dataset["vocabs_config"])]})
        (Path(tmp)/"metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        for name in ("stats.parquet", "metadata.json"):
            (Path(tmp)/name).replace(out/name)
    print(totals)
