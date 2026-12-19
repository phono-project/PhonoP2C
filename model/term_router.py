"""Score retrieved words before term encoding. Each span excludes committed characters."""

from collections import Counter

import numpy as np
import torch
from torch import nn


class RelevanceRouter(nn.Module):
    def __init__(self, width, *, span_only=False):
        super().__init__()
        self.query = nn.Sequential(nn.Linear(width, 64), nn.LayerNorm(64))
        self.key = nn.Sequential(nn.Linear(width, 64), nn.LayerNorm(64))
        aux_dim = 2 if span_only else 16
        self.head = nn.Sequential(nn.Linear(192 + aux_dim, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, hidden, embeddings, positions, chars, owners, weights, features):
        # Project each input position and each vocabulary entry only once.
        def pool(values):
            out = values.new_zeros((len(features), 64))
            return out.index_add_(0, owners, values * weights[:, None])

        q = pool(self.query(hidden)[positions])
        k = pool(self.key(embeddings)[chars])
        return self.head(torch.cat((q, k, q * k, features), -1)).flatten()


def pack(rows, index, stats):
    """Flatten jagged spans. Reference text is used only for binary labels."""
    tok = index.tokenizer
    # With no priors, use only uncommitted length and same-span hit count.
    if stats is not None:
        syllables = tok.pinyin_tokens
    sounds, offsets, positions, chars, features, labels, ids, sizes = [], [0], [], [], [], [], [], []
    for row in rows:
        p = row["postfix_ids"]
        if stats is not None:
            initial = [tok.is_pinyin_initial(syllables[i]) for i in p]
        y = tok.encode_context(tok.ids_to_text(row["target_ids"]))
        hits = row["retrieval_terms"]
        counts = Counter((h.start, len(h.char_ids)) for h in hits)
        for hit in hits:
            a, n = hit.start, len(hit.char_ids)
            b = a + n
            ambiguity = counts[a, n]
            if stats is None:
                features.append((n / 4, ambiguity / 16))
            else:
                width = int(index.lengths[hit.term_id])
                ab = sum(initial[a:b])
                features.append(
                    (
                        n / 4,
                        width / 4,
                        (width - n) / 4,
                        width > n,
                        ab / n,
                        ab == n,
                        ab == 0,
                        a == 0,
                        b == len(p),
                        len(p) / 16,
                        len(hits) / 64,
                        ambiguity / 16,
                        ambiguity == 1,
                    )
                )
                ids.append(hit.term_id)
            positions.extend(range(len(sounds) + a, len(sounds) + b))
            chars.extend(hit.char_ids)
            sizes.append(n)
            labels.append(y[a:b] == hit.char_ids)
        sounds.extend(p)
        offsets.append(len(sounds))
    sizes = np.asarray(sizes, dtype=np.int64)
    owners = np.repeat(np.arange(len(sizes)), sizes)
    # Linearly increasing position weights distinguish reversed words.
    local = np.arange(1, len(chars) + 1) - (sizes.cumsum() - sizes)[owners]
    weights = 2 * local / (sizes * (sizes + 1))[owners]
    if stats is None:
        features = np.asarray(features, np.float32).reshape(-1, 2)
    else:
        features = np.column_stack((np.asarray(features, np.float32).reshape(-1, 13), stats[ids]))
    return (
        np.asarray(sounds),
        np.asarray(offsets),
        np.asarray(positions, np.int64),
        np.asarray(chars, np.int64),
        owners,
        weights.astype(np.float32),
        features,
        np.asarray(labels, np.float32),
        sizes,
    )


def score(model, router, batch):
    device = model.text_embed.weight.device
    sounds, offsets, *inputs = [torch.as_tensor(x, device=device) for x in batch[:-2]]
    lengths = np.diff(batch[1])
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        hidden = model.post_model.encode_hidden(
            model.pinyin_embed(sounds), offsets, int(lengths.min()), int(lengths.max())
        )
    return router(hidden.float(), model.text_embed.weight.detach().float(), *inputs)


def thresholds(scores, sizes, cuts):
    """Token-weighted quantiles. Equal scores always get the same decision."""
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Missing or invalid calibration scores")
    order = np.argsort(scores)
    cumulative = sizes[order].cumsum()
    return {float(cut): float(scores[order[cumulative.searchsorted(cut * cumulative[-1])]]) for cut in cuts}
