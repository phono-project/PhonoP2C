"""Build fixed development/test inputs. Gold spans are independent of retrieval."""

from collections import defaultdict

import numpy as np
import json
import random

from .dataset import _select_suffix
from .loader import proportions, quotas
from .pinyin import augment_pinyin_sequence
from .storage import eval_schema, seed, write_shards


def matches(text, words, widths):
    for width in widths:
        for start in range(len(text) - width + 1):
            word = text[start : start + width]
            if word in words:
                yield word, start


def classify(x, y, sounds, spans, index, freq, chars, cfg):
    tok = index.tokenizer
    hits = index.recall(x, sounds)
    target = tok.encode_context(y)
    correct = [h for h in hits if h.char_ids == target[h.start : h.start + len(h.char_ids)]]
    # In particular, retain gold spans even if no candidate survived.
    gold = next(iter(spans), ("", 0))
    if not hits:
        return "empty", gold
    if not correct:
        return "wrong", gold
    for word, start in spans:
        if start < 0:
            return "boundary", (word, start)
    for h in correct:
        if any(
            o.start == h.start
            and len(o.char_ids) == len(h.char_ids)
            and o.char_ids != h.char_ids
            and o.pinyin_ids == h.pinyin_ids
            for o in hits
        ):
            return "homophone", (y[h.start : h.start + len(h.char_ids)], h.start)
    for word, start in spans:
        rate = 1e8 * freq[word] / max(1, chars)
        if len(word) >= cfg["min_term_length"] and rate <= cfg["rare_per_100m"]:
            return "rare", (word, start)
    for word, start in spans:
        if 1e8 * freq[word] >= cfg["common_per_100m"] * chars:
            return "common", (word, start)
    return None, gold


class EvaluationPool:
    """Stage candidates on disk and keep only selected inputs in memory."""

    def __init__(self, corpus, cfg, tok, words, external):
        self.db = corpus.db
        self.cfg = cfg["validation"]
        if self.cfg["heteronym_confusion"] != 0:
            raise ValueError("V3 evaluation requires clean pronunciations")
        self.policy = dict(self.cfg, max_target_len=cfg["sampling"]["max_target_len"])
        self.seed, self.tok = cfg["seed"], tok
        self.external = external - words
        self.words = words | self.external
        self.widths = sorted(set(map(len, self.words)), reverse=True)
        self.db.execute("CREATE TABLE examples(split, src, industry, gid, sid, x, y, py, prob)")
        self.vocab = defaultdict(set)
        self.long = set()
        self.reserved = {}
        self.groups = set()
        self.general_words = set()
        self.seen = set()
        self.selected = defaultdict(list)
        self.limits = {}
        for split, scale in (("val", 1), ("test", self.cfg["test_scale"])):
            self.limits[split] = {
                k: round(v * scale)
                for k, v in dict(
                    general=self.cfg["general"], **self.cfg["retrieval"], **self.cfg["generalization"]
                ).items()
            }

    def add(self, split, src, domain, prob, gid, items):
        for sid, row in items:
            text = "".join(row["text_list"])
            if len(text) >= 32:
                self.long.add(seed(text))
            for w, _ in matches(text, self.words, self.widths):
                self.vocab[split].add(w)

            rng = random.Random(seed(self.seed, sid, "val"))
            x, y, py = _select_suffix(
                row["text_list"], row["pinyin_list"], row["labels"], self.policy, 0, rng
            )
            p = augment_pinyin_sequence(py, self.cfg, random.Random(seed(self.seed, sid >> 1, "abbr")))
            key = seed(x, y, tuple(p))
            if key in self.seen:
                continue
            self.seen.add(key)
            self.db.execute(
                "INSERT INTO examples VALUES(?,?,?,?,?,?,?,?,?)",
                (split, src, domain, str(gid), sid >> 1, x, y, " ".join(py), prob),
            )

    def candidates(self, split, group=None):
        sql = "SELECT src,industry,gid,sid,x,y,py FROM examples WHERE split=?"
        args = [split]
        if group:
            sql += " AND src=? AND industry=?"
            args.extend(group)
        for src, domain, gid, sid, x, y, py in self.db.execute(sql + " ORDER BY sid", args):
            if gid in self.groups:
                continue
            py = py.split()
            p = augment_pinyin_sequence(py, self.cfg, random.Random(seed(self.seed, sid, "abbr")))
            yield dict(
                source=src,
                industry=domain,
                group=int(gid),
                id=sid,
                prefix=self.tok.encode_context(x),
                target=self.tok.encode_chinese(y),
                full=self.tok.encode_pinyin(py),
                pinyin=self.tok.encode_pinyin(p),
            ), x, y, p

    def take(self, split, row, bucket, span=("", 0), count=0):
        if bucket != "general":
            self.groups.add(str(row["group"]))
        self.limits[split][bucket] -= 1
        word, start = span
        row.update(
            start=start,
            end=start + len(word),
            frequency=count,
            reserved=False,
            bucket=bucket,
            beam=False,
            references=[],
        )
        self.selected[split].append(row)

    def general(self, split):
        self.db.execute("CREATE INDEX IF NOT EXISTS by_domain ON examples(split,src,industry,sid)")
        self.db.execute("CREATE INDEX IF NOT EXISTS by_split ON examples(split,sid)")
        groups = self.db.execute(
            "SELECT src,industry,count(*),sum(length(y)),prob FROM examples "
            "WHERE split=? GROUP BY src,industry",
            (split,),
        ).fetchall()
        if not groups or not self.limits[split]["general"]:
            return
        weights = {g[0]: self.cfg["weights"][g[0]] for g in groups}
        frac = proportions(
            [(s, d, n / prob, c / prob) for s, d, n, c, prob in groups], weights, self.cfg["industry_power"]
        )
        for (src, dom, *_), count in zip(groups, quotas(self.limits[split]["general"], frac)):
            if not count:
                continue
            # Multiple utterances may share a group, but never cross suites.
            used = set()
            for row, _, _, _ in self.candidates(split, (src, dom)):
                used.add(str(row["group"]))
                self.take(split, row, "general")
                text = self.tok.ids_to_context_text(row["prefix"]) + self.tok.ids_to_text(row["target"])
                self.general_words.update(w for w, _ in matches(text, self.words, self.widths))
                count -= 1
                if count == 0:
                    break
            self.groups.update(used)

    def reserve(self, split, pre_counts):
        other = "test" if split == "val" else "val"
        for row, _, y, _ in self.candidates(split):
            if not any(self.limits[split][k] for k in self.cfg["generalization"]):
                break
            for word, start in matches(y, self.words, self.widths):
                if (
                    len(word) < self.cfg["min_term_length"]
                    or word in self.vocab[other]
                    or word in self.general_words
                ):
                    continue
                bucket = "oov" if word in self.external else "in_vocab"
                if (
                    not self.limits[split][bucket]
                    or word in self.reserved
                    or pre_counts[word] > self.cfg["max_reserve_occurrences"]
                ):
                    continue
                self.take(split, row, bucket, (word, start))
                row["reserved"] = bool(pre_counts[word])
                self.reserved[word] = split
                break

    def finish(self, root, split, index, freq, chars, limit):
        for row, x, y, p in self.candidates(split):
            if not any(self.limits[split][k] for k in self.cfg["retrieval"]):
                break
            spans = [
                (w, i - len(x))
                for w, i in matches(x + y, self.words, self.widths)
                if i + len(w) > len(x) and w not in self.external
            ]
            bucket, span = classify(x, y, p, spans, index, freq, chars, self.cfg)
            if self.limits[split].get(bucket, 0):
                self.take(split, row, bucket, span, freq[span[0]])
        suites = defaultdict(list)
        refs = defaultdict(set)
        for row in self.selected.pop(split, []):
            b = row["bucket"]
            suite = (
                "general"
                if b == "general"
                else ("retrieval" if b in self.cfg["retrieval"] else "generalization")
            )
            suites[suite].append(row)
            refs[tuple(row["prefix"]), tuple(row["pinyin"])].add(tuple(row["target"]))
        for suite, rows in suites.items():
            directory = root / split / suite
            bins = defaultdict(list)
            for row in rows:
                row["references"] = sorted(refs[tuple(row["prefix"]), tuple(row["pinyin"])])
                bins[row["bucket"], row["source"], row["industry"]].append(row)
            fraction = self.cfg["beam_fraction"]
            counts = quotas(
                round(len(rows) * fraction), np.array([len(v) / len(rows) for v in bins.values()])
            )
            for group, count in zip(bins.values(), counts):
                for row in sorted(group, key=lambda r: seed(self.seed, "beam", r["id"]))[:count]:
                    row["beam"] = True
            shards = list(write_shards(directory, rows, limit, eval_schema))
            (directory / "index.json").write_text(json.dumps({"shards": shards}))
        return {suite: len(rows) for suite, rows in suites.items()}
