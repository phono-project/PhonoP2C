"""Shared sampling, training and static evaluation transforms, NJT packing."""
import hashlib
import math
import random

import torch


from datasets_pipeline.constants import CHINESE_LABEL
from datasets_pipeline.pinyin import augment_pinyin_sequence, sample_pinyin_list
from datasets_pipeline.segments import chinese_segment_char_prefixes, select_span

# helpers
PHI = (1.0 + math.sqrt(5.0)) / 2.0


def _compute_base_seed_norm(text: str) -> float:
    h = hashlib.md5(text.encode("utf-8")).digest()
    val = int.from_bytes(h[:8], "big")
    return val / float(2**64)


def _pick_golden_choice(count_chinese: int, text: str, epoch: int) -> int:
    """Return a 1-indexed choice in [1, count_chinese] via a golden sequence."""
    if count_chinese <= 1:
        return 1
    base = _compute_base_seed_norm(text)
    relative = (base + float(epoch or 0) * PHI) % 1.0
    idx = int(relative * count_chinese)
    return min(idx, count_chinese - 1) + 1


def _select_suffix(text_list, pinyin_list, labels, online_cfg, epoch, rng=random):
    """Choose (prefix_text, suffix_text, pinyin_slice) for one sample.

    prefix = segments[0:sel] unless context is disabled; suffix = segments[sel:end] (consecutive Chinese).
    The flat pinyin slice is derived from the Chinese-segment character
    offsets, so it works for both character- and word-level segmentation.
    """
    strategy = online_cfg.get("strategy", "random")
    no_context_prob = online_cfg.get("no_context_prob", 0.0)
    forward_prob = online_cfg.get("forward_prob", 0.5)

    count_chinese = sum(1 for lab in labels if lab == CHINESE_LABEL)
    if strategy == "golden-sequence":
        k = _pick_golden_choice(count_chinese, "".join(text_list), epoch)
    else:  # "random"
        k = rng.randint(1, count_chinese)

    if rng.random() < no_context_prob:
        direction = "bidirectional"
        sel, end, _ = select_span(labels, k, direction)
        prefix_text = ""
    else:
        direction = "forward" if rng.random() < forward_prob else "backward"
        sel, end, _ = select_span(labels, k, direction)
        prefix_text = "".join(text_list[:sel])

    limit = online_cfg.get("max_target_len", 32)
    if end - sel > limit:
        anchor = [i for i, label in enumerate(labels) if label == CHINESE_LABEL][k-1]
        if direction == "forward":
            sel = end - limit
            prefix_text = "".join(text_list[:sel])
        else:
            sel += (anchor - sel) // limit * limit
            end = min(end, sel + limit)
    suffix_text = "".join(text_list[sel:end])

    char_prefix = chinese_segment_char_prefixes(text_list, labels)
    char_off = char_prefix[sel]
    num_chars = char_prefix[end] - char_prefix[sel]
    pinyin_slice = pinyin_list[char_off : char_off + num_chars]

    assert len(pinyin_slice) == len(suffix_text), (
        f"pinyin/text misalignment: {len(pinyin_slice)} vs {len(suffix_text)}"
    )
    return prefix_text, suffix_text, pinyin_slice


def _build_two_phase(tokenizer, prefix_text, suffix_text):
    """Split a decoded sequence into the two training-phase inputs.

    Returns ``(full_prefix_ids, prefix_ids, suffix_ids, uncond_target_ids,
    prefix_len)``:

    * ``full_prefix_ids``: ``[BOS] + ctx(prefix)`` (used by beam search);
    * ``prefix_ids``: pass-1 (unconditional) input ``[BOS] + ctx(prefix)[:-1]``
      (physically padded to length 1 with BOS when the prefix is empty);
    * ``suffix_ids``: pass-2 (conditional) input ``last_ctx + ctx(suffix)[:-1]``;
    * ``uncond_target_ids``: chinese-vocab ids of the prefix chars (-100 for
      non-Chinese), padded to the physical prefix length;
    * ``prefix_len``: the *logical* prefix length (``len(prefix_text)``).
    """
    bos = tokenizer.spec_tokens.bos_token
    ctx_prefix = tokenizer.encode_context(prefix_text)
    ctx_suffix = tokenizer.encode_context(suffix_text)

    full_prefix = [bos] + ctx_prefix
    prefix_ids = full_prefix[:-1]
    suffix_ids = full_prefix[-1:] + ctx_suffix[:-1]

    uncond_target_ids = tokenizer.encode_chinese_with_ignore(prefix_text)
    if not prefix_ids:
        prefix_ids = [bos]
        uncond_target_ids = [-100]

    return full_prefix, prefix_ids, suffix_ids, uncond_target_ids, len(prefix_text)


def training_input(row, tokenizer, policy, aug, epoch, rng):
    sounds = row["pinyin_list"]
    x, y, p = _select_suffix(row["text_list"], sounds, row["labels"], policy, epoch, rng)
    p = sample_pinyin_list(p, y, tokenizer, aug.get("heteronym_confusion", 0), rng)
    return x, y, augment_pinyin_sequence(p, aug, rng)


def encode_example(tokenizer, x, y, sounds, dictionary=None):
    full, prefix, suffix, uncond, length = _build_two_phase(tokenizer, x, y)
    item = dict(full_prefix_ids=full, prefix_ids=prefix, suffix_ids=suffix,
                uncond_target_ids=uncond, prefix_lengths=length,
                postfix_ids=tokenizer.encode_pinyin(sounds), target_ids=tokenizer.encode_chinese(y))
    if dictionary is not None:
        item["retrieval_terms"] = dictionary.recall(x, sounds)
    return item


# Collate functions
def make_collate_fn(include_term_hits=False):
    """NJT collate for efficient training.

    Returns:
        full_prefix_ids_njt:      nested jagged tensor of [BOS] + context
        prefix_ids_njt:           nested jagged tensor of pass-1 prefix ids
        suffix_ids_njt:           nested jagged tensor of pass-2 suffix ids
        uncond_target_ids_njt:    nested jagged tensor of unconditional targets
        postfix_ids_njt:          nested jagged tensor of postfix (pinyin) ids
        target_ids_njt:           nested jagged tensor of target (Chinese) ids
        prefix_lengths:           [B] logical prefix lengths
    """
    def collate_fn(batch):
        full_prefix_list = [item["full_prefix_ids"] for item in batch]
        prefix_ids_list = [item["prefix_ids"] for item in batch]
        suffix_ids_list = [item["suffix_ids"] for item in batch]
        uncond_target_list = [item["uncond_target_ids"] for item in batch]
        postfix_ids_list = [item["postfix_ids"] for item in batch]
        targets_ids_list = [item["target_ids"] for item in batch]
        prefix_lengths = torch.tensor([item["prefix_lengths"] for item in batch], dtype=torch.long)

        def _to_njt(id_lists):
            tensor_list = [torch.tensor(ids, dtype=torch.long) for ids in id_lists]
            return torch.nested.nested_tensor(tensor_list, layout=torch.jagged)

        result = {
            "full_prefix_ids_njt": _to_njt(full_prefix_list),
            "prefix_ids_njt": _to_njt(prefix_ids_list),
            "suffix_ids_njt": _to_njt(suffix_ids_list),
            "uncond_target_ids_njt": _to_njt(uncond_target_list),
            "postfix_ids_njt": _to_njt(postfix_ids_list),
            "target_ids_njt": _to_njt(targets_ids_list),
            "prefix_lengths": prefix_lengths,
        }

        if "meta" in batch[0]:
            result["meta"] = [item["meta"] for item in batch]
        if "retrieval_terms" in batch[0]:
            hits = [sample["retrieval_terms"] for sample in batch]
            result.update(collate_terms(hits))
            if include_term_hits:
                result["retrieval_terms"] = hits
        return result

    return collate_fn


def collate_terms(samples):
    char_ids = []
    pinyin_ids = []
    positions = []
    # Two partitions of the same flat tokens. Each dummy is a word of its own.
    word_offsets = [0]
    sample_offsets = [0]
    term_ids = []
    for hits in samples:
        char_ids.append(0)
        pinyin_ids.append(0)
        positions.append(0)
        word_offsets.append(len(char_ids))
        for term_id, chars, sounds, start in hits:
            char_ids.extend(chars)
            pinyin_ids.extend(sounds)
            positions.extend(range(start + 1, start + len(chars) + 1))
            word_offsets.append(len(char_ids))
            term_ids.append(term_id)
        sample_offsets.append(len(char_ids))
    return {key: torch.tensor(values, dtype=torch.long) for key, values in (
        ("term_char_ids", char_ids), ("term_pinyin_ids", pinyin_ids),
        ("term_positions", positions), ("term_word_offsets", word_offsets),
        ("term_sample_offsets", sample_offsets), ("term_ids", term_ids),
    )}


def term_model_inputs(batch, device):
    names = ("term_char_ids", "term_pinyin_ids", "term_positions", "term_sample_offsets", "term_word_offsets")
    samples = batch["term_sample_offsets"].diff()
    words = batch["term_word_offsets"]
    # FlashAttention has a CUDA grid limit on sequence count and substantial
    # per-sequence backward workspace. Cut only at whole word boundaries.
    block = 8192
    chunks = tuple((i, min(i + block, len(words) - 1), int(words[i]), int(words[min(i + block, len(words) - 1)]))
                   for i in range(0, len(words) - 1, block))
    return (*(batch[name].to(device) for name in names), int(samples.min()), int(samples.max()),
            int(words.diff().max()), chunks)
