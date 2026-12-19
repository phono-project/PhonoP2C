"""Two-pass training wrapper with internal loss computation.

The wrapper packs the whole (NJT) forward pass — unconditional decoder pass,
pinyin encoder pass, and conditional cross-attended decoder pass — and
computes the two losses (unconditional / conditional) plus their total
*internally*.  Keeping the loss inside the compiled region lets ``torch.compile``
fuse the target-logit gather and loss reduction with the decoder output, so
the full-sequence logits never need to be materialized as a dense tensor.

Because it bundles a loss function (and is therefore no longer a pure model),
it lives in its own module rather than in ``model.model``.
"""

from typing import NamedTuple

import torch
import torch.nn as nn

from model.model import TermMemory


class TrainOutput(NamedTuple):
    """Result of one wrapper forward step.

    ``conditional_logits`` are the flat ``[total_suffix, chinese_vocab]``
    conditional logits, kept for metrics.
    """

    loss: torch.Tensor
    unconditional_loss: torch.Tensor | None
    conditional_loss: torch.Tensor
    conditional_logits: torch.Tensor
    rvq_loss: torch.Tensor | None = None


class PhonoP2CTrainWrapper(nn.Module):
    """Wrap the two-pass forward pass and compute the joint loss internally.

    Pass 1 (unconditional): prefix input -> unconditional logits + cached
    self-attn K/V.
    Pass 2 (conditional): pinyin encoder -> hidden + mask, then the suffix
    input -> cross-attended, masked conditional logits.

    ``loss_fn`` maps ``(logits, targets)`` to a scalar; it is applied to both
    passes and the results are summed.  torch.compile is applied to this
    wrapper; the pre and post models stay individually saveable.
    """

    def __init__(self, pre_model, post_model, loss_fn, unconditional_loss_lambda=1.0, terms_model=None):
        super().__init__()
        self.pre_model = pre_model
        self.post_model = post_model
        self.terms_model = terms_model
        self.text_embed = None
        self.pinyin_embed = None
        if pre_model.config.split_embeddings:
            width = pre_model.config.model_dim
            self.text_embed = nn.Embedding(pre_model.config.vocab_size, width)
            self.pinyin_embed = nn.Embedding(post_model.config.vocab_size, width)
            nn.init.normal_(self.text_embed.weight, std=0.02)
            nn.init.normal_(self.pinyin_embed.weight, std=0.02)
        self.loss_fn = loss_fn
        self.unconditional_loss_lambda = unconditional_loss_lambda

    def _loss(self, logits, targets):
        # Guard the all-ignored case (e.g. a batch of empty prefixes) that
        # plain CrossEntropyLoss would turn into a NaN mean.
        if targets.numel() == 0 or bool((targets == -100).all()):
            return logits.sum() * 0.0
        return self.loss_fn(logits, targets)

    @torch.compiler.disable(recursive=False)
    def _encode_words(self, features, words, max_word, chunks):
        # Keep the variable-length loop outside Dynamo. The encoder itself
        # is compiled once for dynamic chunk sizes.
        parts = [self.terms_model(features[start:end], words[i:j+1] - start, 1, max_word, defer_rvq=True)
                 for i, j, start, end in chunks]
        return tuple(tuple(torch.cat(items, dim=0) for items in zip(*slot)) for slot in zip(*parts))

    def _term_memory(self, term_inputs):
        return self._term_memory_with_loss(term_inputs)[0]

    def _term_memory_with_loss(self, term_inputs):
        chars, pinyin, positions, samples, words, min_sample, max_sample, max_word, chunks = term_inputs
        dummy_indices = samples[:-1]
        features = torch.cat((self.text_embed(chars), self.pinyin_embed(pinyin)), dim=-1)
        features = features.index_fill(0, dummy_indices, 0)
        projected = self._encode_words(features, words, max_word, chunks)
        # Update EMA once per complete batch, after reassembling the word chunks.
        aux = None
        if self.terms_model.rvq is not None:
            ((k, v),) = projected
            quantized, aux = self.terms_model.rvq(k, v, dummy_indices)
            kv = (quantized,)
        else:
            kv = tuple((k.index_fill(0, dummy_indices, 0), v.index_fill(0, dummy_indices, 0))
                       for k, v in projected)
        # Word-local RoPE above. Cross attention sees the original sample coordinates.
        return TermMemory(kv, positions, samples, min_sample, max_sample), aux

    def prepare_decode(self, pinyin, term_inputs):
        pinyin_kv = self.post_model(self.pinyin_embed(pinyin))
        if self.terms_model is None:
            return pinyin_kv, self.post_model.logits_mask[pinyin], None
        terms = self._term_memory(term_inputs)
        keys = torch.arange(terms.max_seqlen, device=pinyin.device)
        mask = keys[None, :] < (terms.offsets[1:] - terms.offsets[:-1])[:, None]
        indices = (terms.offsets[:-1, None] + keys).masked_fill(~mask, 0)
        kv = tuple((k[indices], v[indices]) for k, v in terms.kv)
        return pinyin_kv, self.post_model.logits_mask[pinyin], TermMemory(
            kv, terms.positions[indices], mask=mask
        )

    def forward(self, flat_prefix_ids, prefix_offsets, flat_suffix_ids, suffix_offsets,
                flat_postfix_ids, flat_uncond_target, flat_target_ids, prefix_lens,
                min_sl_prefix, max_sl_prefix, min_sl_suffix, max_sl_suffix,
                min_sl_full, max_sl_full, term_inputs=None, frozen_post_hidden=None):
        prefix = flat_prefix_ids if self.text_embed is None else self.text_embed(flat_prefix_ids)
        suffix = flat_suffix_ids if self.text_embed is None else self.text_embed(flat_suffix_ids)
        # Pass 1: unconditional decoder forward over the (padded) prefix.
        logits_uncond, past_kv = self.pre_model(
            prefix, offsets=prefix_offsets,
            min_seqlen=min_sl_prefix, max_seqlen=max_sl_prefix,
        )

        pinyin_kv = None
        term_memory = None
        rvq_loss = None
        post_hidden = None
        if self.text_embed is None:
            post_hidden, post_mask = self.post_model(
                flat_postfix_ids, input_offsets=suffix_offsets,
                min_seqlen=min_sl_suffix, max_seqlen=max_sl_suffix,
            )
        else:
            if frozen_post_hidden is not None:
                pinyin_kv = self.post_model.project_cross_kv(frozen_post_hidden)
            else:
                pinyin_kv = self.post_model(
                    self.pinyin_embed(flat_postfix_ids), input_offsets=suffix_offsets,
                    min_seqlen=min_sl_suffix, max_seqlen=max_sl_suffix,
                )
            post_mask = self.post_model.logits_mask[flat_postfix_ids]
            if self.terms_model is not None:
                term_memory, rvq_loss = self._term_memory_with_loss(term_inputs)

        logits_cond, _ = self.pre_model(
            suffix, offsets=suffix_offsets,
            min_seqlen=min_sl_suffix, max_seqlen=max_sl_suffix,
            past_kv=past_kv, prefix_lens=prefix_lens,
            min_seqlen_full=min_sl_full, max_seqlen_full=max_sl_full,
            post_hidden=post_hidden, cross_kv=pinyin_kv, logits_mask=post_mask, term_memory=term_memory,
        )

        flat_uncond = logits_uncond.values()
        flat_cond = logits_cond.values()

        if self.unconditional_loss_lambda == 0.0:
            # Unconditional loss disabled: skip it entirely (and do not
            # produce a value for logging) so only the conditional loss
            # drives training.
            loss_uncond = None
        else:
            loss_uncond = self._loss(flat_uncond, flat_uncond_target)

        loss_cond = self._loss(flat_cond, flat_target_ids)
        loss = loss_cond if loss_uncond is None else \
            self.unconditional_loss_lambda * loss_uncond + loss_cond

        if rvq_loss is not None:
            loss = loss + rvq_loss
        return TrainOutput(loss, loss_uncond, loss_cond, flat_cond, rvq_loss)
