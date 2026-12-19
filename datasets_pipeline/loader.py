"""Deterministic, source-weighted Arrow input, with per-window stratification."""

from collections import defaultdict
from pathlib import Path
import random

import numpy as np
import torch

from .dataset import encode_example, training_input
from .storage import Shards, seed


def decode(row, tok, syllables):
    text = tok.ids_to_context_text(row["text"])
    # Zero marks non-target positions. Full pinyin IDs are stored shifted by one.
    return dict(
        text_list=list(text),
        labels=[int(i != 0) for i in row["pinyin"]],
        pinyin_list=[syllables[i - 1] for i in row["pinyin"] if i],
    )


class Evaluation:
    def __init__(self, root, tok, dictionary=None):
        self.data = Shards(root)
        self.tok, self.dictionary = tok, dictionary
        self.syllables = tok.pinyin_tokens

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        row = self.data[i]
        x = self.tok.ids_to_context_text(row.pop("prefix"))
        y = self.tok.ids_to_text(row.pop("target"))
        sounds = [self.syllables[j] for j in row.pop("pinyin")]
        return dict(encode_example(self.tok, x, y, sounds, self.dictionary), meta=row)


def proportions(groups, weights, power):
    # Each entry is (source, industry, available samples, estimated target chars).
    totals = defaultdict(float)
    for src, _, _, chars in groups:
        totals[src] += chars**power
    if set(weights) != set(totals) or min(weights.values()) <= 0:
        raise ValueError(f"Expected positive source weights for {sorted(totals)}")
    fractions = np.array(
        [weights[src] * chars**power / totals[src] * n / chars for src, _, n, chars in groups]
    )
    return fractions / fractions.sum()


def quotas(n, fractions):
    exact = n * fractions
    counts = np.floor(exact).astype(np.int64)
    counts[np.argsort(counts - exact)[: n - counts.sum()]] += 1
    return counts


def balance(keys, width, rng):
    order = np.lexsort(np.asarray(keys).T[::-1]).reshape(-1, width)
    # Each group of similar examples contributes exactly one row to each step.
    return rng.permuted(rng.permuted(order, axis=1).T, axis=1)


class Training(torch.utils.data.IterableDataset):
    """One deterministic permutation per domain. Workers own disjoint windows."""

    def __init__(self, cfg, tok, dictionary, batch_size, rank=0, world=1):
        self.data = Shards(Path(cfg["dataset_dir"]) / "train")
        self.tok, self.dictionary = tok, dictionary
        self.syllables = tok.pinyin_tokens
        self.policy, self.aug = cfg["online_policy"], cfg["augmentation"]
        self.cfg = cfg["shuffle"]
        self.rank, self.world = rank, world
        if batch_size % world:
            raise ValueError("Global batch size must be divisible by world size")
        self.batch = batch_size // world
        self.width = self.cfg["window_batches"]
        groups = {}
        for s in self.data.shards:
            key = s["source"], s["industry"]
            n, chars = groups.get(key, (0, 0))
            groups[key] = n + s["samples"], chars + s["target_chars"]
        self.groups = [(*k, *v) for k, v in groups.items()]
        prob = {(s["source"], s["industry"]): s["probability"] for s in self.data.shards}
        # Undo offline document thinning when estimating industry weights.
        estimates = [(s, d, n / prob[s, d], c / prob[s, d]) for s, d, n, c in self.groups]
        self.fractions = proportions(estimates, self.cfg["weights"], self.cfg["industry_power"])
        self.size = np.array([g[2] for g in self.groups])
        self.window = batch_size * self.width
        self.windows = min(
            self.cfg["max_steps"] // self.width, int(np.min(self.size / self.fractions) // self.window)
        )
        if not self.windows:
            raise ValueError("Insufficient samples for one window. Reduce batch size or window_batches.")
        self.counts = quotas(self.windows * self.window, self.fractions)
        self.offsets = np.zeros_like(self.counts)
        self.observed = np.zeros_like(self.counts)
        lengths = np.array([c / n for _, _, n, c in self.groups])
        self.goal = self.fractions * lengths
        self.goal /= self.goal.sum()
        self.policy = dict(self.policy, max_target_len=self.data.shards[0]["max_target_len"])

    def __len__(self):
        return self.windows * self.width

    def record(self, target_counts):
        self.observed += target_counts

    def finish_epoch(self):
        """Carry unused indices forward and correct quotas for actual target lengths."""
        self.offsets = (self.offsets + self.counts) % self.size
        predicted = self.observed / np.maximum(1, self.counts)
        mean = np.array([c / n for _, _, n, c in self.groups])
        fractions = self.goal / np.where(predicted > 0, predicted, mean)
        budget = self.counts.sum()
        proposal = quotas(budget, fractions / fractions.sum())
        # Redistribute overflow without duplicating rows of capacity-limited sources.
        self.counts = np.minimum(proposal, self.size)
        while self.counts.sum() < budget:
            available = fractions * (self.counts < self.size)
            extra = quotas(budget - self.counts.sum(), available / available.sum())
            self.counts = np.minimum(self.counts + extra, self.size)
        self.observed.fill(0)

    def set_epoch(self, epoch, skip=0):
        # Spread each domain's remainder cyclically. Unlike independent rounded
        # cumulative quotas this never takes a negative number from small pools.
        base, extra = np.divmod(self.counts, self.windows)
        start = np.cumsum(extra) - extra
        bonus = (np.arange(self.windows)[:, None] - start) % self.windows < extra
        self.bounds = np.vstack([np.zeros_like(base), np.cumsum(base + bonus, axis=0)])
        self.epoch, self.skip = epoch, skip
        self.orders = []
        offset = 0
        for j, (size, count) in enumerate(zip(self.size, self.counts)):
            order = np.arange(offset, offset + size, dtype=np.int64)
            np.random.default_rng(seed(self.cfg["seed"], j)).shuffle(order)
            start = int(self.offsets[j])
            chosen = order.take(np.arange(start, start + count), mode="wrap")
            np.random.default_rng(seed(self.cfg["seed"], epoch, j)).shuffle(chosen)
            self.orders.append(chosen)
            offset += size

    def _window(self, w):
        rng = np.random.default_rng(seed(self.cfg["seed"], self.epoch, w))
        rows, keys = [], []
        for j, (a, b) in enumerate(zip(self.bounds[w], self.bounds[w + 1])):
            for index in self.orders[j][a:b]:
                rows.append((int(index), j))
        rng.shuffle(rows)
        examples = []
        for idx, j in rows[self.rank :: self.world]:
            row = self.data[idx]
            x, y, p = training_input(
                decode(row, self.tok, self.syllables),
                self.tok,
                self.policy,
                self.aug,
                self.epoch,
                random.Random(seed(self.cfg["seed"], self.epoch, row["id"])),
            )
            ab = sum(map(self.tok.is_pinyin_initial, p))
            keys.append((j, len(y), ab, len(x)))
            examples.append((x, y, p))
        order = (
            balance(keys, self.width, rng)
            if self.cfg["balanced"]
            else np.arange(len(rows) // self.world).reshape(self.width, -1)
        )
        for indices in order:
            yield indices, examples, keys

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        workers = min(info.num_workers, self.windows) if info else 1
        worker = info.id if info else 0
        if worker >= workers:
            return
        # DataLoader interleaves workers. Rotate the first lane when resuming.
        last = self.windows % workers
        remaining = (self.windows - last) * self.width
        if last and self.skip >= remaining:
            workers = last
            if worker >= last:
                return
            lane = (worker + self.skip - remaining) % last
            first_window = self.windows - last
        else:
            lane = (worker + self.skip) % workers
            first_window = 0
        for first in range(first_window, self.windows, workers):
            active = min(workers, self.windows - first)
            if lane >= active:
                continue
            base = first * self.width + lane
            if base + (self.width - 1) * active < self.skip:
                continue
            for k, (indices, examples, keys) in enumerate(self._window(first + lane)):
                if base + k * active < self.skip:
                    continue
                batch = []
                for i in indices:
                    item = encode_example(self.tok, *examples[i], self.dictionary)
                    item["meta"] = keys[i]
                    batch.append(item)
                yield batch
