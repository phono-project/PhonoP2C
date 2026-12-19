"""Measure a frozen, retrieval-free teacher on selected training dictionary hits."""
import hashlib
import json
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file

from datasets_pipeline.dataset import encode_example, training_input
from datasets_pipeline.loader import decode
from datasets_pipeline.storage import Shards, seed
from model.config import PostModelConfig, PreModelConfig
from model.model import PhonoP2CPostModel, PhonoP2CPreModel
from model.wrapper import PhonoP2CTrainWrapper
from tokenizer import P2CTokenizer
from .dict_statistics import MODES, classify
from .term_retrieval import TermDictionary, encoded_terms

FIELDS = ("selected_count", "token_cost", "matched_count", "matched_tokens",
          "top1_errors", "top3_errors", "nll", "capped_nll")


def check_checkpoint(root):
    config = json.loads((root / "pre_model/config.json").read_text())
    if (root / "terms_model").exists() or any(b.get("term_mhca") for b in config.get("layers", [])):
        raise ValueError("dict_experience requires a checkpoint trained without retrieval")


def load_teacher(root, tok):
    check_checkpoint(root)
    pre = PhonoP2CPreModel(PreModelConfig.from_pretrained(root / "pre_model"))
    post = PhonoP2CPostModel(PostModelConfig.from_pretrained(root / "post_model"))
    for name, module in (("pre_model", pre), ("post_model", post)):
        module.load_state_dict(load_file(root / name / "model.safetensors"), strict=True)
    if not torch.equal(post.logits_mask, tok.create_possibility_map()):
        raise ValueError("Checkpoint pinyin mask differs from dataset vocabulary")
    model = PhonoP2CTrainWrapper(pre, post, torch.nn.CrossEntropyLoss(), 0.0)
    if pre.config.split_embeddings:
        emb = load_file(root / "embeddings.safetensors")
        model.text_embed.load_state_dict({"weight": emb["text"]})
        model.pinyin_embed.load_state_dict({"weight": emb["pinyin"]})
    return model.eval()


class Examples:
    def __init__(self, source, index, dataset, epoch):
        self.source, self.index, self.dataset, self.epoch = source, index, dataset, epoch
        self.syllables = index.tokenizer.pinyin_tokens

    def __getitem__(self, i):
        row = self.source[int(i)]
        tok, cfg = self.index.tokenizer, self.dataset
        rng = random.Random(seed(cfg["shuffle"]["seed"], self.epoch, row["id"]))
        x, y, p = training_input(decode(row, tok, self.syllables), tok, cfg["online_policy"],
                                 cfg["augmentation"], self.epoch, rng)
        hits = self.index.recall(x, p)
        flags = [tok.is_pinyin_initial(s) for s in p]
        labels = classify(hits, tok.encode_context(y), flags, self.index.lengths, cfg["term_retrieval"])
        spans = [(idx, mode, good, hit.start, size)
                 for hit, (idx, mode, good, size, _) in zip(hits, labels)]
        return encode_example(tok, x, y, p), spans


def pack(rows):
    items, spans = zip(*rows)
    prefix = np.array([r["prefix_lengths"] for r in items])
    offsets = np.cumsum([0] + [len(r["target_ids"]) for r in items])
    hits = [(idx, mode, good, base + start, size)
            for base, group in zip(offsets, spans) for idx, mode, good, start, size in group]
    batch = [np.concatenate([r[key] for r in items]) for key in
             ("prefix_ids", "suffix_ids", "postfix_ids", "uncond_target_ids", "target_ids")]
    return (*batch, prefix, offsets, np.asarray(hits, dtype=np.int64).reshape(-1, 5))


@torch.no_grad()
def predict(model, batch, device):
    prefix, suffix, sounds, uncond, target, lengths, offsets = batch
    pl = np.maximum(lengths, 1)
    sl = np.diff(offsets)
    full = lengths + sl
    inputs = (prefix, np.cumsum(np.r_[0, pl]), suffix, offsets, sounds, uncond, target, lengths)
    tensors = [torch.as_tensor(a, device=device) for a in inputs]
    bounds = [int(f(x)) for x in (pl, sl, full) for f in (np.min, np.max)]
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = model(*tensors, *bounds).conditional_logits
    y = tensors[6]
    top = logits.topk(3, dim=1).indices
    nll = torch.nn.functional.cross_entropy(logits.float(), y, reduction="none")
    return torch.stack((top[:, 0] != y, (top != y[:, None]).all(1), nll), 1).cpu().numpy()


def accumulate(counts, hits, scores, cap):
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite teacher scores")
    idx, mode, good, start, size = hits.T
    np.add.at(counts[:, :, :2], (idx, mode), np.column_stack((np.ones(len(idx)), size)))
    # Only exact remaining spans earn credit. Overlapping terms each get their own evidence.
    idx, mode, _, start, size = hits[good.astype(bool)].T
    values = np.column_stack((scores, np.minimum(scores[:, 2], cap)))
    sums = np.vstack((np.zeros(4), values.cumsum(axis=0, dtype=np.float64)))
    totals = sums[start + size] - sums[start]
    np.add.at(counts[:, :, 2:], (idx, mode), np.column_stack((np.ones(len(idx)), size, totals)))


def save(path, counts, directory, tok):
    words, readings = zip(*((w, p) for w, p, _, _ in encoded_terms(directory, tok)))
    cols = dict(term_id=np.arange(len(words)), word=words, pinyin=readings)
    for j, field in enumerate(FIELDS):
        values = counts[:, :, j]
        if field not in ("nll", "capped_nll"):
            values = values.astype(np.int64)
        cols[field] = values.sum(1)
        for m, mode in enumerate(MODES):
            cols[f"{mode}_{field}"] = values[:, m]
    pq.write_table(pa.table(cols), path, compression="zstd")


def sample_ids(total, size, seed_value, part):
    """Disjoint equal-size draws. Part zero matches dict_statistics."""
    if part < 0 or (part + 1) * size > total:
        raise ValueError("Sample part exceeds training pool")
    rng = np.random.default_rng(seed_value)
    ids = rng.choice(total, size, replace=False)
    if part:
        available = np.ones(total, dtype=bool)
        for _ in range(part):
            available[ids] = False
            ids = rng.choice(np.flatnonzero(available), size, replace=False)
    return np.sort(ids)


def run_dict_experience(cfg):
    start = time.monotonic()
    task = OmegaConf.to_container(cfg.task, resolve=True)
    dataset = OmegaConf.to_container(cfg.dataset, resolve=True)
    root = Path(task["checkpoint"])
    check_checkpoint(root)
    out = Path(task["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(out)
    base = Path(dataset["dataset_dir"])
    source = Shards(base / "train")
    sampling = task["sampling"]
    n = sampling["num_samples"]
    if not 0 < n <= len(source) or not 0 < task["nll_cap"] < float("inf"):
        raise ValueError("Invalid sample size or NLL cap")
    ids = sample_ids(len(source), n, sampling["seed"], sampling["part"])
    tok = P2CTokenizer.from_config(dataset["vocabs_config"])
    tok.load_character_pinyin_frequency(base / "frequency.json")
    model = load_teacher(root, tok)
    directory = Path(dataset["dict_dir"])
    index = TermDictionary(directory, tok, **dataset["term_retrieval"])
    policy = dict(dataset["online_policy"], max_target_len=source.shards[0]["max_target_len"])
    examples = Examples(source, index, dict(dataset, online_policy=policy), sampling["epoch"])
    workers = task["processing"]["num_workers"]
    loader = torch.utils.data.DataLoader(examples, sampler=ids, batch_size=task["batch_size"],
                                        collate_fn=pack, num_workers=workers,
                                        multiprocessing_context="fork" if workers else None)
    batches = iter(loader)  # Share the read-only dictionary before initializing CUDA.
    device = torch.device(cfg.system.device)
    model.to(device)
    counts = np.zeros((index.size, len(MODES), len(FIELDS)), dtype=np.float64)
    seen = tokens = 0
    errors = np.zeros(3)
    for i, (*batch, hits) in enumerate(batches):
        scores = predict(model, batch, device)
        accumulate(counts, hits, scores, task["nll_cap"])
        errors += scores.sum(0, dtype=np.float64)
        seen += len(batch[-2])
        tokens += len(scores)
        if i % 50 == 0:
            print(f"samples={seen}/{n} elapsed={time.monotonic()-start:.1f}s", flush=True)
    if seen != n:
        raise RuntimeError("Sample count mismatch")
    files = [base/"train/index.json", base/"frequency.json", directory/"dict.csv",
             Path(dataset["vocabs_config"]), *root.glob("*_model/config.json"),
             *root.glob("*_model/*.safetensors"), *root.glob("*.safetensors")]
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        save(Path(tmp)/"stats.parquet", counts, directory, tok)
        meta = dict(task=task, dataset=dataset, device=str(device), samples=seen, tokens=tokens,
                    teacher=dict(zip(("top1_errors", "top3_errors", "nll"), errors)),
                    totals=dict(zip(FIELDS, counts.sum((0, 1)))), elapsed_seconds=time.monotonic()-start,
                    sha256={str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
        (Path(tmp)/"metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        for name in ("stats.parquet", "metadata.json"):
            (Path(tmp)/name).replace(out/name)
    print(meta["totals"])
