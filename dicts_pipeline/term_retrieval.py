"""A read-only dictionary index over character and full pinyin sequences."""

from array import array
import csv
from pathlib import Path
from typing import NamedTuple

import numpy as np


class TermHit(NamedTuple):
    term_id: int
    char_ids: list[int]
    pinyin_ids: list[int]
    start: int


def encoded_terms(directory, tokenizer):
    """Yield usable CSV rows in the exact order defining term IDs."""
    with (Path(directory) / "dict.csv").open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != ["word", "pinyin"]:
            raise ValueError("dict.csv must have word,pinyin columns")
        for row in reader:
            word = row["word"]
            sounds = row["pinyin"].split()
            if len(word) != len(sounds) or len(word) < 2:
                continue
            chars = tokenizer.encode_context(word)
            phonetics = tokenizer.encode_pinyin_exact(sounds)
            if len(chars) != len(word) or phonetics is None:
                continue
            yield word, row["pinyin"], chars, phonetics


class TermDictionary:
    def __init__(self, directory, tokenizer, *, max_terms, max_sequence_length,
                 order, abbreviation_max_word_length):
        if type(max_terms) is not int or max_terms < 1:
            raise ValueError("term_retrieval.max_terms must be a positive integer")
        if type(max_sequence_length) is not int or max_sequence_length < 2:
            raise ValueError("term_retrieval.max_sequence_length must include at least one real token and the dummy")
        if order != "length_desc":
            raise ValueError("term_retrieval.order must be length_desc")
        if type(abbreviation_max_word_length) is not int or abbreviation_max_word_length < 0:
            raise ValueError("term_retrieval.abbreviation_max_word_length must be a nonnegative integer")
        self.max_terms = max_terms
        self.max_sequence_length = max_sequence_length
        self.abbreviation_max_word_length = abbreviation_max_word_length
        self.tokenizer = tokenizer
        self.groups = {}
        term_count = 0
        by_length = {}
        exclusions = Path(directory) / "disabled_full.csv"
        disabled = set()
        if exclusions.exists():
            with exclusions.open(encoding="utf-8-sig", newline="") as stream:
                disabled = {(row["word"], row["pinyin"]) for row in csv.DictReader(stream)}
        blocked = []
        for word, reading, chars, phonetics in encoded_terms(directory, tokenizer):
            if disabled and (word, reading) in disabled:
                blocked.append(term_count)
            char_data, py_data, ids = by_length.setdefault(
                len(word), (array("i"), array("i"), array("i"))
            )
            char_data.extend(chars)
            py_data.extend(phonetics)
            ids.append(term_count)
            term_count += 1
        self.size = term_count
        self.lengths = np.empty(term_count, dtype=np.int32)
        if not term_count:
            raise ValueError("dict.csv contains no encodable terms")
        self.disabled_full_count = len(blocked)
        allowed_full = np.ones(term_count, dtype=bool)
        allowed_full[blocked] = False
        first_letters = np.array(
            [ord(py[0]) if py else 0 for py in tokenizer.pinyin_tokens], dtype=np.int32
        )
        for width, (char_data, py_data, ids) in by_length.items():
            self.lengths[np.frombuffer(ids, dtype=np.int32)] = width
            chars = np.frombuffer(char_data, dtype=np.int32).reshape(-1, width)
            py = np.frombuffer(py_data, dtype=np.int32).reshape(-1, width)
            signature = self._hash_rows(first_letters[py])
            full_signature = self._hash_rows(py)
            full_order = np.argsort(full_signature, kind="stable")
            if blocked:
                full_order = full_order[allowed_full[np.frombuffer(ids, dtype=np.int32)[full_order]]]
            order = np.argsort(signature, kind="stable")
            first_char_order = np.argsort(chars[:, 0], kind="stable")
            self.groups[width] = (
                chars, py, np.frombuffer(ids, dtype=np.int32), order, signature[order],
                first_char_order, chars[first_char_order, 0], full_order, full_signature[full_order],
            )

    @staticmethod
    def _hash_rows(rows):
        result = np.zeros(rows.shape[0], dtype=np.uint64)
        for col in rows.T:
            result = result * np.uint64(131) + col.astype(np.uint64)
        return result

    def recall(self, prefix, sounds):
        tokenizer = self.tokenizer
        prefixes = [tokenizer.is_pinyin_initial(sound) for sound in sounds]
        accepted = [tokenizer.retrieval_pinyin_ids(sound) for sound in sounds]
        if not sounds:
            return []
        # Position zero is the start of the pinyin region. Context matches only
        # constrain retrieval; only the uncommitted characters become features.
        tail = prefix[-(max(self.groups) - 1):]
        hits = []
        remaining = self.max_sequence_length - 1
        for width in sorted(self.groups, reverse=True):
            chars, py, ids, order, signatures, text_order, first_chars, full_order, full_keys = self.groups[width]
            for start in range(-min(len(tail), width - 1), len(sounds) - width + 1):
                stop = start + width
                pstart = max(start, 0)
                has_initials = any(prefixes[pstart:stop])
                if (width <= self.abbreviation_max_word_length and has_initials) or not all(accepted[pstart:stop]):
                    continue
                overlap = pstart - start
                if overlap:
                    text = tokenizer.encode_context(tail[start:])
                    if len(text) != overlap:
                        continue
                    # Match the index dtype so NumPy need not promote the entire array per lookup.
                    first = np.int32(text[0])
                    lo = first_chars.searchsorted(first, "left")
                    hi = first_chars.searchsorted(first, "right")
                    candidates = text_order[lo:hi]
                    candidates = candidates[(chars[candidates, :overlap] == text).all(axis=1)]
                else:
                    key = 0
                    values = ((ord(sound[0]) for sound in sounds[pstart:stop]) if has_initials
                              else (allowed[0] for allowed in accepted[pstart:stop]))
                    for value in values:
                        key = (key * 131 + value) & ((1 << 64) - 1)
                    keys, indices = (signatures, order) if has_initials else (full_keys, full_order)
                    key = np.uint64(key)
                    lo, hi = keys.searchsorted(key, "left"), keys.searchsorted(key, "right")
                    candidates = indices[lo:hi]
                for col, allowed in enumerate(accepted[pstart:stop], overlap):
                    values = py[candidates, col]
                    mask = values == allowed[0] if len(allowed) == 1 else np.isin(values, allowed)
                    candidates = candidates[mask]
                    if not candidates.size:
                        break
                for idx in candidates:
                    tokens = width - overlap
                    if len(hits) == self.max_terms or remaining < tokens:
                        return hits
                    remaining -= tokens
                    hits.append(TermHit(int(ids[idx]), chars[idx, overlap:].tolist(),
                                        py[idx, overlap:].tolist(), pstart))
        return hits
