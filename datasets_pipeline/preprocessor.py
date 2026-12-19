"""Offline corpus construction. Only the training pool contributes statistics."""

import hashlib
import json
import logging
import random
import re
import unicodedata
from collections import Counter, defaultdict
from contextlib import closing, nullcontext
from multiprocessing import get_context
from itertools import batched
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
import jieba
import zhconv_rs
from omegaconf import OmegaConf
from pypinyin import pinyin, Style
from tokenizer import P2CTokenizer

from .constants import CHINESE_LABEL, NON_CHINESE_LABEL, PAUSE_LABEL, PAUSE_PUNCT, _PAUSE_SET
from .corpus import Corpus, records
from .dataset import _select_suffix
from .evaluation import EvaluationPool, matches
from .storage import seed, train_schema, write_shards
from dicts_pipeline.term_retrieval import TermDictionary, encoded_terms

jieba.setLogLevel(logging.WARNING)


def _chinese_char_ratio(text: str) -> float:
    return sum(1 for ch in text if re.match(r"[\u4e00-\u9fff]", ch)) / len(text) if text else 0


def _clean_emoji(text: str) -> str:
    return re.sub(r"\[[^\]]+\]", "", text)


def _remove_segmentation_spaces(segmented_text):
    return re.sub(r"(?<=[\u4e00-\u9fff])[ \t]+(?=[\u4e00-\u9fff])", "", segmented_text)


@lru_cache(maxsize=65536)
def word_to_pinyin_nested(word: str) -> tuple[str, list[list[str]]]:
    """Convert a Chinese *word* into (clean_word, nested_pinyin).

    ``nested_pinyin`` has exactly one entry per character in ``clean_word``;
    each entry is the list of possible readings for that character with the
    most-likely reading placed first (multi-pronunciation info retained).
    Characters with no obtainable pinyin are dropped from ``clean_word`` so
    the character sequence and pinyin sequence stay aligned.
    """
    best_matrix = pinyin(
        word, heteronym=False, strict=False, errors="ignore", style=Style.NORMAL, v_to_u=False
    )
    best_flat = [item for sub in best_matrix for item in sub]

    clean_chars: list[str] = []
    nested: list[list[str]] = []
    best_idx = 0

    for ch in word:
        all_matrix = pinyin(
            ch, heteronym=True, strict=False, errors="ignore", style=Style.NORMAL, v_to_u=False
        )
        sounds = []
        if all_matrix and all_matrix[0]:
            sounds = [s for s in all_matrix[0] if s != "ê"]
        if not sounds:
            continue  # drop char with no pinyin (keeps alignment)

        best = best_flat[best_idx] if best_idx < len(best_flat) else sounds[0]
        best_idx += 1

        if best in sounds and sounds[0] != best:
            sounds = [best] + [s for s in sounds if s != best]

        clean_chars.append(ch)
        nested.append(sounds)

    return "".join(clean_chars), nested


# ── Text normalization & segmentation ─────────────────────────────────────────
def preprocess_text(raw_text: str, tokenizer) -> str:
    """t2s -> NFKC -> context-vocab filter."""
    if not raw_text:
        return ""
    text = _clean_emoji(raw_text)
    text = _remove_segmentation_spaces(text)
    text = zhconv_rs.zhconv(text, "zh-hans")
    text = unicodedata.normalize("NFKC", text)
    text = tokenizer.filter_text(text, allow_characters=PAUSE_PUNCT, vocab="context")
    return text


def _char_category(ch: str, tokenizer) -> int:
    if ch in _PAUSE_SET:
        return PAUSE_LABEL
    if tokenizer.is_chinese(ch):
        return CHINESE_LABEL
    return NON_CHINESE_LABEL


def segment_text(
    text: str, tokenizer, max_non_chinese_len: int = 16, mode: str = "word", min_chinese_ratio: float = 0.5
):
    """Split *text* into (segments, labels, seg_pinyin).

    Rules:
      - consecutive pause punctuation -> one PAUSE segment (first char kept)
      - consecutive Chinese chars -> jieba words; each word becomes one
        CHINESE segment (``mode="word"``) or is split into single characters
        (``mode="char"``)
      - consecutive non-Chinese chars -> one NON_CHINESE segment, dropped if
        longer than ``max_non_chinese_len``

    ``seg_pinyin`` is aligned with ``segs``: the nested per-character readings
    for Chinese segments, ``None`` for the others.  In character mode the
    Chinese run is still handed to jieba/pypinyin as a whole so word context
    disambiguates pronunciation; only afterwards is it split into characters.
    """
    segs: list[str] = []
    labels: list[int] = []
    seg_pinyin: list = []

    if not text:
        return segs, labels, seg_pinyin

    if _chinese_char_ratio(text) < min_chinese_ratio:
        return segs, labels, seg_pinyin  # drop segments with too few Chinese characters

    # Group text into maximal runs of the same category.
    runs: list[tuple[int, str]] = []
    cur_cat = _char_category(text[0], tokenizer)
    cur_buf = [text[0]]
    for ch in text[1:]:
        cat = _char_category(ch, tokenizer)
        if cat == cur_cat:
            cur_buf.append(ch)
        else:
            runs.append((cur_cat, "".join(cur_buf)))
            cur_cat = cat
            cur_buf = [ch]
    runs.append((cur_cat, "".join(cur_buf)))

    for cat, run in runs:
        if cat == PAUSE_LABEL:
            segs.append(run[0])  # normalize the run to a single symbol
            labels.append(PAUSE_LABEL)
            seg_pinyin.append(None)
        elif cat == CHINESE_LABEL:
            # jieba detects words on the whole run first — even in char mode —
            # for accurate pronunciation detection.
            for word in jieba.lcut(run):
                if not word:
                    continue
                clean_word, nested = word_to_pinyin_nested(word)
                if not clean_word:
                    continue
                if mode == "word":
                    segs.append(clean_word)
                    labels.append(CHINESE_LABEL)
                    seg_pinyin.append(nested)
                else:  # char mode: one segment per character
                    for ch, sounds in zip(clean_word, nested):
                        segs.append(ch)
                        labels.append(CHINESE_LABEL)
                        seg_pinyin.append([sounds])
        else:  # NON_CHINESE_LABEL
            if len(run) <= max_non_chinese_len:
                segs.append(run)
                labels.append(NON_CHINESE_LABEL)
                seg_pinyin.append(None)

    return segs, labels, seg_pinyin


def build_samples(segs, labels, seg_pinyin, sampling_cfg: dict, rng=random):
    """Slice aligned segments at pauses, splitting long uninterrupted runs."""
    trunc_min = sampling_cfg["truncation_len_min"]
    trunc_max = sampling_cfg["truncation_len_max"]
    max_text_len = sampling_cfg["max_text_len"]
    ban_text_len = sampling_cfg["ban_text_len"]

    n = len(segs)
    i = 0
    while i < n:
        trunc_len = rng.randint(trunc_min, trunc_max)

        # 1. accumulate until the total length reaches trunc_len
        j = i
        total = 0
        while j < n and total < trunc_len:
            total += len(segs[j])
            j += 1

        if total > ban_text_len:
            i = j
            continue

        exceeded = False

        # 2. keep going until a PAUSE segment preceded by a CHINESE segment.
        while j < n:
            total += len(segs[j])
            if total > max_text_len:
                exceeded = True
                if total > ban_text_len:
                    # The next iteration continues from j without losing text.
                    break
            if exceeded:
                if labels[j] != CHINESE_LABEL and j - 1 >= i and labels[j - 1] == CHINESE_LABEL:
                    break
            else:
                if labels[j] == PAUSE_LABEL and j - 1 >= i and labels[j - 1] == CHINESE_LABEL:
                    break
            j += 1

        _emit = _make_sample(segs[i:j], labels[i:j], seg_pinyin[i:j], sampling_cfg["min_chinese_ratio"])
        if _emit is not None:
            yield _emit

        # skip the pause segment (if we stopped on one)
        i = j + 1 if (j < n and labels[j] == PAUSE_LABEL) else j


def _make_sample(sample_segs, sample_labels, sample_pinyin, min_chinese_ratio):
    """Pack a sample with the FLAT per-character pinyin list."""
    if not sample_segs:
        return None

    text_list: list[str] = []
    out_labels: list[int] = []
    pinyin_flat: list[str] = []

    has_chinese = False
    for seg, lab, py in zip(sample_segs, sample_labels, sample_pinyin):
        if lab == CHINESE_LABEL:
            text_list.append(seg)
            out_labels.append(CHINESE_LABEL)
            for sounds in py:
                pinyin_flat.append(sounds[0] if sounds else "")
            has_chinese = True
        else:
            text_list.append(seg)
            out_labels.append(lab)

    if not has_chinese:
        return None

    final_text = "".join(text_list)
    if _chinese_char_ratio(final_text) < min_chinese_ratio:
        return None  # drop segments with too few Chinese characters

    return {
        "text_list": text_list,
        "pinyin_list": pinyin_flat,
        "labels": out_labels,
    }


def process_raw_text(raw_text, tokenizer, sampling_cfg, max_non_chinese_len, mode="char", rng=random):
    text = preprocess_text(raw_text, tokenizer)
    rows = []
    # Treat discarded noise as a hard break instead of joining unrelated words.
    for part in re.split(r"[^\u4e00-\u9fff\n]{%d,}|\n+" % (max_non_chinese_len + 1), text):
        if len(part) <= 1:
            continue
        segs, labels, py = segment_text(
            part, tokenizer, max_non_chinese_len, mode, sampling_cfg["min_chinese_ratio"]
        )
        rows.extend(build_samples(segs, labels, py, sampling_cfg, rng))
    return rows


def annotate(record):
    gid, text = record
    cfg, tok = _settings
    sampling = cfg["sampling"]
    rng = random.Random(seed(cfg["seed"], gid))
    rows = [
        row
        for part in text.splitlines()
        for row in process_raw_text(part, tok, sampling, sampling["max_non_chinese_seg_len"], rng=rng)
    ]
    items = []
    for i, row in enumerate(rows):
        sounds = row["pinyin_list"]
        if tok.encode_pinyin_exact(sounds) is None:
            continue
        # One segment per character, including non-Chinese context runs.
        chars, labels = row["text_list"], row["labels"]
        row["text_list"] = list("".join(chars))
        row["labels"] = [lab for seg, lab in zip(chars, labels) for _ in seg]
        if len(tok.encode_context("".join(chars))) == len(row["labels"]):
            items.append((seed(gid, i), row))
    return gid, items


def encode_train(gid, sid, row, tok):
    encoded = iter(tok.encode_pinyin_exact(row["pinyin_list"]))
    return dict(
        id=sid,
        group=gid,
        text=tok.encode_context("".join(row["text_list"])),
        pinyin=[next(encoded) + 1 if lab == CHINESE_LABEL else 0 for lab in row["labels"]],
    )


def construct(cfg, dataset, corpus, root, tok):
    global _settings
    _settings = cfg, tok
    words = {w for w, *_ in encoded_terms(cfg["reference_dict"], tok)}
    external = set()
    if cfg["external_terms"] == "jieba":
        with jieba.get_dict_file() as source:
            for line in source:
                word, _, tag = line.decode().split()
                if tag.startswith("n") and cfg["validation"]["min_term_length"] <= len(word) <= 8:
                    external.add(word)
    elif cfg["external_terms"]:
        external = {w.strip() for w in Path(cfg["external_terms"]).read_text().splitlines() if w.strip()}
    # OOV is relative to the original dictionary, never the pruned vocabulary.
    pool = EvaluationPool(corpus, cfg, tok, words, external)
    del words, external
    freq = defaultdict(Counter)
    lengths = cfg["sampling"]
    if not (
        1 <= lengths["max_target_len"] <= 32
        and 1
        <= lengths["truncation_len_min"]
        <= lengths["truncation_len_max"]
        <= lengths["max_text_len"]
        <= lengths["ban_text_len"]
        < 128
    ):
        raise ValueError("Invalid target or sample length limits")
    policy = dict(dataset["online_policy"], max_target_len=lengths["max_target_len"])
    stats = Counter()
    shards = []
    counts = Counter()

    with get_context("fork").Pool(cfg["workers"]) if cfg["workers"] > 1 else nullcontext() as workers:

        def process(rows):
            for chunk in batched(rows, 1024):
                yield from workers.imap(annotate, chunk, chunksize=8) if workers else map(annotate, chunk)

        for split in ("val", "test"):
            for src, dom, prob in corpus.groups(split):
                for gid, items in process(corpus.rows(split, src, dom)):
                    pool.add(split, src, dom, prob, gid, items)
            pool.general(split)
        # Count only possible reference spans. Check full records before cutting.
        possible = pool.vocab["val"] | pool.vocab["test"]
        widths = sorted(set(map(len, possible)))
        reserve_widths = [n for n in widths if n >= cfg["validation"]["min_term_length"]]
        pre = Counter()
        for src, dom, _ in corpus.groups("train"):
            for _, text in corpus.rows("train", src, dom):
                pre.update(w for w, _ in matches(text, possible, reserve_widths))
        for split in ("val", "test"):
            pool.reserve(split, pre)
        blocked = set(pool.reserved)
        del pre
        pool.vocab.clear()
        pool.seen.clear()
        banned_widths = sorted(set(map(len, blocked)))

        def eligible(src, dom):
            for gid, text in corpus.rows("train", src, dom):
                if next(matches(text, blocked, banned_widths), None):
                    stats["excluded_groups"] += 1
                    continue
                yield gid, text

        def training_rows(src, dom):
            for gid, items in process(eligible(src, dom)):
                for sid, row in items:
                    text = "".join(row["text_list"])
                    if seed(text) in pool.long:
                        stats["duplicate_samples"] += 1
                        continue
                    if next(matches(text, blocked, banned_widths), None):
                        stats["excluded_samples"] += 1
                        continue
                    counts.update(w for w, _ in matches(text, possible, widths))
                    packed = encode_train(gid, sid, row, tok)
                    for ch, py in zip(text, packed["pinyin"]):
                        if py:
                            freq[ch][syllables[py - 1]] += 1
                    stats["train_chars"] += len(row["pinyin_list"])
                    _, y, _ = _select_suffix(
                        row["text_list"],
                        row["pinyin_list"],
                        row["labels"],
                        policy,
                        0,
                        random.Random(seed(dataset["shuffle"]["seed"], 0, sid)),
                    )
                    stats["target_chars"] += len(y)
                    yield packed

        syllables = tok.pinyin_tokens
        for src, dom, prob in corpus.groups("train"):
            previous = stats["target_chars"]
            for shard in write_shards(
                root / "train",
                training_rows(src, dom),
                cfg["shard_bytes"],
                train_schema,
                source=src,
                industry=dom,
                probability=prob,
                max_target_len=lengths["max_target_len"],
            ):
                shard["target_chars"] = stats["target_chars"] - previous
                previous = stats["target_chars"]
                shards.append(shard)
    if not shards:
        raise ValueError("No usable training samples")
    (root / "train/index.json").write_text(json.dumps(dict(shards=shards), indent=2))
    normalized = {c: {p: n / sum(v.values()) for p, n in v.items()} for c, v in freq.items()}
    (root / "frequency.json").write_text(json.dumps(normalized, ensure_ascii=False))
    tok.load_character_pinyin_frequency(root / "frequency.json")
    if any(counts[w] for w in blocked):
        raise ValueError("Reserved term in training data")
    index = TermDictionary(cfg["reference_dict"], tok, **dataset["term_retrieval"])
    report = dict(training=stats, train_rows=sum(s["samples"] for s in shards), shortages=pool.limits)
    for split in ("val", "test"):
        report[split] = pool.finish(root, split, index, counts, stats["train_chars"], cfg["shard_bytes"])
    (root / "reserved.json").write_text(json.dumps(pool.reserved, ensure_ascii=False))
    (root / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report


def run_preprocess(config):
    cfg = OmegaConf.to_container(config.preprocess, resolve=True)
    dataset = OmegaConf.to_container(config.dataset, resolve=True)
    root = Path(dataset["dataset_dir"])
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {root}")
    tok = P2CTokenizer.from_config(dataset["vocabs_config"])
    if tok.context_vocab_size > 65536 or tok.pinyin_vocab_size >= 65536 or tok.chinese_vocab_size > 65536:
        raise ValueError("V3 token IDs must fit uint16")
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        vocab = Path(dataset["vocabs_config"])
        files = [vocab, Path(cfg["reference_dict"]) / "dict.csv"]
        files += [
            vocab.parent / path
            for key, path in yaml.safe_load(vocab.read_text())["vocabs"].items()
            if key.endswith("_vocab")
        ]
        if cfg["external_terms"] == "jieba":
            files.append(Path(jieba.__file__).parent / "dict.txt")
        elif cfg["external_terms"]:
            files.append(Path(cfg["external_terms"]))
        hashes = {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
        corpus = Corpus(stage / "groups.db", cfg)
        with closing(corpus.db):
            for src, domain, gid, parts, prob in records(cfg, hashes):
                clean = [preprocess_text(s, tok) for s in parts if s]
                corpus.add(src, domain, gid, [s for s in clean if s], prob)
            corpus.freeze()
            report = construct(cfg, dataset, corpus, stage, tok)
        (stage / "groups.db").unlink()
        hashes["frequency.json"] = hashlib.sha256((stage / "frequency.json").read_bytes()).hexdigest()
        (stage / "sha256.json").write_text(json.dumps(hashes, indent=2))
        (stage / "config.json").write_text(json.dumps(dict(preprocess=cfg, dataset=dataset), indent=2))
        for path in stage.iterdir():
            path.rename(root / path.name)
    return report
