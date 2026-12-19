"""Frozen Span3 filtering on the two packed word and sample partitions."""

import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .term_router import RelevanceRouter, encode_span3


def span_inputs(batch, lengths, offsets):
    """Construct router inputs without reference text or per-hit Python objects."""
    words = batch["term_word_offsets"].numpy()
    samples = batch["term_sample_offsets"].numpy()
    dummy = np.searchsorted(words, samples)
    real = np.ones(len(words) - 1, dtype=bool)
    real[dummy[:-1]] = False
    sizes = np.diff(words)[real]
    group = np.repeat(np.arange(len(samples) - 1), np.diff(dummy) - 1)
    positions = batch["term_positions"].numpy()
    start = offsets[group] + positions[words[:-1][real]] - 1
    # Flat starts are unique across samples. Count alternatives after dictionary limits.
    key = start * (int(np.max(sizes, initial=0)) + 1) + sizes
    _, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
    committed = lengths[batch["term_ids"].numpy()] - sizes
    features = encode_span3(np.column_stack((sizes, committed, counts[inverse])))
    owners = np.repeat(np.arange(len(sizes)), sizes)
    local = np.arange(len(owners)) - (sizes.cumsum() - sizes)[owners]
    weights = 2 * (local + 1) / (sizes * (sizes + 1))[owners]
    chars = batch["term_char_ids"].numpy()[words[:-1][real][owners] + local]
    return (start[owners] + local, chars, owners, weights.astype(np.float32), features), dummy


def filter_words(batch, dummy, keep):
    """Compact term tokens, preserving positions and one dummy per sample."""
    sizes = np.diff(batch["term_word_offsets"].numpy())
    selected = np.insert(keep, dummy[:-1] - np.arange(len(dummy) - 1), True)
    tokens = np.repeat(selected, sizes)
    offsets = np.r_[0, (sizes * selected).cumsum()]
    batch["term_sample_offsets"] = torch.from_numpy(offsets[dummy])
    batch["term_word_offsets"] = torch.from_numpy(np.r_[0, sizes[selected].cumsum()])
    for key in ("term_positions", "term_char_ids", "term_pinyin_ids"):
        batch[key] = torch.from_numpy(batch[key].numpy()[tokens])
    batch["term_ids"] = torch.from_numpy(batch["term_ids"].numpy()[keep])
    if "retrieval_terms" in batch:
        masks = np.split(keep, dummy[1:-1] - np.arange(1, len(dummy) - 1))
        batch["retrieval_terms"] = [
            [hit for hit, ok in zip(hits, mask, strict=True) if ok]
            for hits, mask in zip(batch["retrieval_terms"], masks, strict=True)
        ]


class FrozenSpan3:
    def __init__(self, wrapper, config, source):
        root = Path(config.checkpoint)
        self.metadata = json.loads((root / "config.json").read_text())
        task = self.metadata["task"]
        if not task.get("span3") or Path(task["checkpoint"]).resolve() != Path(source).resolve():
            raise ValueError("Span3 must be calibrated on the frozen source checkpoint")
        self.thresholds = json.loads((root / "thresholds.json").read_text())
        self.threshold = self.thresholds[str(config.target_cut)]
        if not np.isfinite(self.threshold):
            raise ValueError("Invalid Span3 threshold")
        self.router = RelevanceRouter(wrapper.text_embed.embedding_dim, span3=True)
        self.router.load_state_dict(load_file(root / "router.safetensors"))
        self.router.to(wrapper.text_embed.weight.device).requires_grad_(False).eval()
        self.frozen = (wrapper.post_model, wrapper.text_embed, wrapper.pinyin_embed)
        for module in self.frozen:
            module.requires_grad_(False).eval()

    def save(self, path):
        root = Path(path) / "router"
        root.mkdir(exist_ok=True)
        save_file(self.router.state_dict(), root / "router.safetensors")
        (root / "thresholds.json").write_text(json.dumps(self.thresholds, indent=2))
        (root / "config.json").write_text(json.dumps(self.metadata, indent=2))

    @torch.no_grad()
    def route(self, batch, lengths, sounds, offsets, min_len, max_len):
        post, text, pinyin = self.frozen
        device = sounds.device
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            hidden = post.encode_hidden(pinyin(sounds), offsets, min_len, max_len)
        if batch["term_ids"].numel():
            inputs, dummy = span_inputs(batch, lengths, offsets.cpu().numpy())
            with torch.autocast(device.type, enabled=False):
                scores = self.router(
                    hidden.float(), text.weight.float(), *(torch.as_tensor(x, device=device) for x in inputs)
                )
            filter_words(batch, dummy, (scores >= self.threshold).cpu().numpy())
        return hidden
