from types import SimpleNamespace

import numpy as np
import pytest
import torch

from datasets_pipeline.dataset import encode_example
from dicts_pipeline.term_retrieval import TermDictionary
from model.term_router import RelevanceRouter, pack, score, thresholds
from tasks.term_router import measure, metrics


@pytest.fixture()
def example(tmp_path, tokenizer):
    (tmp_path / "dict.csv").write_text(
        "word,pinyin\n中国人民,zhong guo ren min\n人民,ren min\n人名,ren ming\n仁民,ren min\n"
    )
    index = TermDictionary(
        tmp_path,
        tokenizer,
        max_terms=64,
        max_sequence_length=256,
        order="length_desc",
        abbreviation_max_word_length=3,
    )
    row = encode_example(tokenizer, "中国", "人民", ["ren", "min"], index)
    row["meta"] = dict(start=-2, end=2)
    return index, row, np.zeros((index.size, 3), np.float32)


def test_references_only_affect_labels(example, tokenizer):
    index, row, stats = example
    empty = encode_example(tokenizer, "", "我", ["wo"], index)
    batch = pack([empty, row], index, stats)
    assert batch[-2].tolist() == [1, 1, 0]
    assert batch[2].tolist() == [1, 2] * 3
    np.testing.assert_allclose(batch[5], [1 / 3, 2 / 3] * 3)
    other = pack([empty, dict(row, target_ids=tokenizer.encode_chinese("仁民"))], index, stats)
    for a, b in zip(batch[:-2], other[:-2]):
        np.testing.assert_array_equal(a, b)
    assert other[-2].tolist() == [0, 0, 1]
    assert pack([empty], index, stats)[6].shape == (0, 16)


@pytest.mark.parametrize("span_only,span3", [(False, False), (True, False), (True, True)])
def test_router_gradients(example, span_only, span3):
    index, row, stats = example
    model = SimpleNamespace(
        text_embed=torch.nn.Embedding(20000, 16),
        pinyin_embed=torch.nn.Embedding(2000, 16),
        post_model=SimpleNamespace(encode_hidden=lambda x, *args: x),
    )
    router = RelevanceRouter(16, span_only=span_only, span3=span3)
    if span_only:
        stats = None
    logits = score(model, router, pack([row], index, stats, span3=span3))
    assert logits.shape == (3,)
    logits.sum().backward()
    assert all(p.grad is not None for p in router.parameters())
    assert model.text_embed.weight.grad is model.pinyin_embed.weight.grad is None


def test_token_threshold_and_paired_metrics(example):
    index, row, stats = example
    levels = thresholds(np.array([2.0, -1.0, 0.0]), np.array([8, 1, 1]), [0.5])
    assert levels == {0.5: 2.0}
    y = row["target_ids"]
    c = measure(row, [[0, 0], y], [y], np.array([False, True, False]), pack([row], index, stats)[-2], index)
    result = metrics(c)
    assert result["positive_retention"] == 0.5
    assert result["term_retention"] == 0
    assert result["token_cut"] == pytest.approx(2 / 3)
    assert result["term_loss_pp"] == result["loss1_pp"] == 100
    assert result["loss3_pp"] == 0


def test_span_only_features(example, tokenizer):
    index, row, stats = example
    empty = encode_example(tokenizer, "", "我", ["wo"], index)
    # Both the boundary and ordinary words compete over the same two characters.
    small = pack([empty, row], index, None)
    full = pack([empty, row], index, stats)
    np.testing.assert_array_equal(small[6], full[6][:, [0, 11]])
    np.testing.assert_array_equal(small[6], [[2 / 4, 3 / 16]] * 3)
    assert pack([empty], index, None)[6].shape == (0, 2)
    one = dict(row, retrieval_terms=row["retrieval_terms"][:1])
    np.testing.assert_array_equal(pack([one], index, None)[6], [[2 / 4, 1 / 16]])


def test_router_dashboard():
    from unittest.mock import Mock
    from tasks.term_router import define_router_curves, log_router_metrics, router_curve

    run = Mock()
    define_router_curves(run)
    log_router_metrics(run, {"router/parameters": 72673})
    run.log.assert_not_called()
    train = {"train/loss": 0.42, "train/step": 100, "train/lr": 0.002, "train/positive_fraction": 0.2}
    log_router_metrics(run, train)
    run.log.assert_called_once_with(train, step=100)
    report = {
        "0.4": {"all": {"metrics": {"token_cut": 0.401}}, "bucket/rare": {}},
        "0.0": {"all": {"metrics": {"token_cut": 0.0}}},
    }
    for suite in ("general", "retrieval", "generalization", "extended"):
        axis = f"{suite}/target_cut"
        run.define_metric.assert_any_call(f"{suite}/*", step_metric=axis)
        points = list(router_curve(suite, report))
        assert points == [{axis: 0.0, f"{suite}/token_cut": 0.0}, {axis: 0.4, f"{suite}/token_cut": 0.401}]
        for point in points:
            log_router_metrics(run, point)
            run.log.assert_called_with(point)
    assert run.log.call_count == 9


def test_span3_thermometers(example, tokenizer):
    from model.term_router import encode_span3

    index, row, _ = example
    features = pack([row], index, None, span3=True)[6]
    assert features.shape == (3, 17)
    assert features.dtype == np.float32
    # Same uncommitted span, but only the first term overlaps the prefix.
    np.testing.assert_array_equal(features[:, :6], [[1, 1, 0, 0, 0, 0]] * 3)
    np.testing.assert_array_equal(features[:, 6:12].sum(1), [2, 0, 0])
    np.testing.assert_array_equal(features[:, 12:], [[1, 0, 0, 0, 0]] * 3)
    empty = encode_example(tokenizer, "", "我", ["wo"], index)
    assert pack([empty], index, None, span3=True)[6].shape == (0, 17)
    for n in range(1, 65):
        bits = encode_span3([(n, n - 1, n)])[0]
        assert bits[:6].sum() == min(n, 6)
        assert bits[6:12].sum() == min(n - 1, 6)
        assert bits[12:].sum() == min(n.bit_length() - 1, 5)


def test_packed_span3_matches_offline_scoring_and_filtering(example, tokenizer):
    from datasets_pipeline.dataset import collate_terms
    from model.frozen_router import filter_words, span_inputs

    index, row, _ = example
    empty = encode_example(tokenizer, "", "我", ["wo"], index)
    longer = encode_example(tokenizer, "", "中国人民", ["zhong", "guo", "ren", "min"], index)
    rows = [empty, row, empty, empty, longer, empty]
    hits = [r["retrieval_terms"] for r in rows]
    ref = pack(rows, index, None, span3=True)
    inputs, dummy = span_inputs(collate_terms(hits), index.lengths, ref[1])
    for actual, expected in zip(inputs, ref[2:7], strict=True):
        np.testing.assert_array_equal(actual, expected)
    for mode in ("all", "none", "alternating"):
        batch = dict(collate_terms(hits), retrieval_terms=hits)
        keep = np.arange(len(batch["term_ids"])) % 2 == 0
        if mode != "alternating":
            keep.fill(mode == "all")
        decisions = iter(keep)
        expected = [[h for h in group if next(decisions)] for group in hits]
        filter_words(batch, dummy, keep)
        assert batch["retrieval_terms"] == expected
        for k, v in collate_terms(expected).items():
            assert torch.equal(batch[k], v), k


def test_frozen_span3_threshold_and_checkpoint(example, tmp_path):
    import json
    from safetensors.torch import save_file
    from datasets_pipeline.dataset import collate_terms
    from model.frozen_router import FrozenSpan3

    index, row, _ = example
    post = torch.nn.Identity()
    post.encode_hidden = lambda x, *args: x
    wrapper = SimpleNamespace(
        post_model=post, text_embed=torch.nn.Embedding(20000, 16), pinyin_embed=torch.nn.Embedding(2000, 16)
    )
    router = RelevanceRouter(16, span3=True)
    with torch.no_grad():
        router.head[-1].weight.zero_()
        router.head[-1].bias.fill_(1)
    save_file(router.state_dict(), tmp_path / "router.safetensors")
    (tmp_path / "config.json").write_text(json.dumps({"task": {"span3": True, "checkpoint": str(tmp_path)}}))
    (tmp_path / "thresholds.json").write_text('{"0.6": 1.0}')
    cfg = SimpleNamespace(checkpoint=tmp_path, target_cut=0.6)
    with pytest.raises(ValueError):
        FrozenSpan3(wrapper, cfg, tmp_path / "other")
    routing = FrozenSpan3(wrapper, cfg, tmp_path)
    for module in (*routing.frozen, routing.router):
        assert not module.training and not any(p.requires_grad for p in module.parameters())
    for threshold, size in ((1.0, 3), (1.1, 0)):
        routing.threshold = threshold
        batch = collate_terms([row["retrieval_terms"]])
        hidden = routing.route(
            batch, index.lengths, torch.tensor(row["postfix_ids"]), torch.tensor([0, 2]), 2, 2
        )
        assert not hidden.requires_grad
        assert len(batch["term_ids"]) == size
    routing.save(tmp_path)
    assert (tmp_path / "router/router.safetensors").exists()
