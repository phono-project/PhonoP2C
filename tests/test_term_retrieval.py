from copy import deepcopy

import torch

from datasets_pipeline.dataset import collate_terms, term_model_inputs
from datasets_pipeline.term_retrieval import TermDictionary, TermHit
from loss import get_loss_fn
from model.attn import MHCALayer
from model.beam_search import beam_search_batch
from model.config import build_configs_from_dict, build_terms_config
from model.model import PhonoP2CPostModel, PhonoP2CPreModel
from model.wrapper import PhonoP2CTrainWrapper


def test_recall_rules_and_two_limits(tmp_path, tokenizer):
    (tmp_path / "dict.csv").write_text(
        "word,pinyin\n"
        "中国,zhong guo\n"
        "中国人,zhong guo ren\n"
        "中国人民,zhong guo ren min\n"
        "中央人民,zhong yang ren min\n",
        encoding="utf-8",
    )

    def dictionary(words=64, tokens=256):
        return TermDictionary(tmp_path, tokenizer, max_terms=words, max_sequence_length=tokens,
                              order="length_desc", abbreviation_max_word_length=3)

    index = dictionary()
    assert index.recall("", ["z", "g", "r"]) == []
    assert index.recall("", ["zhang", "guo"]) == []
    assert [hit.term_id for hit in index.recall("", ["z", "g", "r", "m"])] == [2]
    full = index.recall("", ["zhong", "guo", "ren", "min"])
    assert [hit.term_id for hit in full] == [2, 1, 0]
    assert [hit.term_id for hit in dictionary(words=1).recall("", ["zhong", "guo", "ren", "min"])] == [2]
    assert [hit.term_id for hit in dictionary(tokens=5).recall("", ["zhong", "guo", "ren", "min"])] == [2]

    boundary = index.recall("中国", ["ren", "min"])
    assert [hit.term_id for hit in boundary] == [2, 1]
    assert boundary[0].char_ids == tokenizer.encode_context("人民")
    assert boundary[0].pinyin_ids == tokenizer.encode_pinyin_exact(["ren", "min"])
    assert not index.recall("忠国", ["ren", "min"])
    batch = collate_terms([boundary[:1], []])
    assert batch["term_sample_offsets"].tolist() == [0, 3, 4]
    assert batch["term_word_offsets"].tolist() == [0, 1, 3, 4]
    assert batch["term_positions"].tolist() == [0, 1, 2, 0]
    assert batch["term_ids"].tolist() == [2]


def test_zero_kv_slot_has_softmax1_semantics():
    attn = MHCALayer(4, 4, 1, 1000.0, project_encoder=False).double()
    with torch.no_grad():
        attn.q_proj.weight.copy_(torch.eye(4))
        attn.out_proj.weight.copy_(torch.eye(4))
    q = torch.randn(1, 1, 4, dtype=torch.float64)
    k = torch.randn(1, 2, 1, 4, dtype=torch.float64)
    v = torch.randn_like(k)
    zero = torch.zeros_like(k[:, :1])
    kv = tuple(torch.cat([x, zero], dim=1) for x in (k, v))
    e = ((q[:, :, None, :] * k.transpose(1, 2)).sum(dim=-1) / 2).exp()
    expected = (e[:, :, :, None] * v.transpose(1, 2)).sum(dim=2) / (1 + e.sum(dim=-1, keepdim=True))
    output = attn(q, cross_kv=kv, kv_position_ids=torch.zeros(1, 3, dtype=torch.long))
    torch.testing.assert_close(output, expected)
    no_terms = attn(q, cross_kv=(zero, zero), kv_position_ids=torch.zeros(1, 1, dtype=torch.long))
    torch.testing.assert_close(no_terms, torch.zeros_like(q))


def test_terms_training_and_beam_paths(tiny_cfg_dict, tiny_vocab_sizes):
    cfg = deepcopy(tiny_cfg_dict)
    cfg["pre_model"]["layers"] = [{}, {"self_kv": False, "term_mhca": True}]
    cfg["pre_model"]["attn_config"] = {"term_mhca_heads": 2, "term_mhca_attn_dim": 16}
    cfg["terms_model"] = {"layers": [{}, {}], "attn_dim": 16, "mhsa_heads": 2, "ffn_common_dim": 32}
    cfg["pre_model"]["zero_init_term_output"] = True
    pre_cfg, post_cfg = build_configs_from_dict(cfg, tiny_vocab_sizes)
    pre = PhonoP2CPreModel(pre_cfg)
    post = PhonoP2CPostModel(post_cfg)
    terms = PhonoP2CPostModel(build_terms_config(cfg, pre_cfg))
    wrapper = PhonoP2CTrainWrapper(pre, post, get_loss_fn("ce"), terms_model=terms)
    data = collate_terms([[TermHit(9, [10, 11], [30, 31], 0)], []])
    term_inputs = term_model_inputs(data, torch.device("cpu"))
    term_memory = wrapper._term_memory(term_inputs)
    for kv in term_memory.kv:
        assert all(t[data["term_sample_offsets"][:-1]].count_nonzero() == 0 for t in kv)
    # A second word at the same input position must not change the first word.
    mixed = collate_terms([[TermHit(9, [10, 11], [30, 31], 0),
                            TermHit(8, [10, 12], [30, 31], 0)], []])
    assert mixed["term_word_offsets"].tolist() == [0, 1, 3, 5, 6]
    mixed_inputs = term_model_inputs(mixed, torch.device("cpu"))
    other = wrapper._term_memory(mixed_inputs)
    split = wrapper._term_memory((*mixed_inputs[:-1], ((0, 2, 0, 3), (2, 4, 3, 6))))
    torch.testing.assert_close(split.kv, other.kv)
    assert other.offsets.tolist() == [0, 5, 6]
    assert other.positions.tolist() == [0, 1, 2, 1, 2, 0]
    for old, new in zip(term_memory.kv[0], other.kv[0]):
        torch.testing.assert_close(old[1:3], new[1:3])
        assert not torch.allclose(new[1], new[3])
    assert pre.layers[0]["mhca"].kv_proj is None
    assert post.embed is None and len(post.cross_kv_proj) == 2
    pre.gradient_checkpointing = True
    inputs = (
        torch.tensor([0, 0]), torch.tensor([0, 1, 2]),
        torch.tensor([1, 10, 2]), torch.tensor([0, 2, 3]),
        torch.tensor([30, 31, 32]), torch.tensor([1, -100]), torch.tensor([10, 11, 12]),
        torch.tensor([1, 0]), 1, 1, 1, 2, 1, 3,
    )
    proj = pre.layers[1]["term_mhca"].out_proj.weight
    assert proj.count_nonzero() == 0
    assert pre.layers[0]["mhca"].out_proj.weight.count_nonzero() > 0
    wrapper(*inputs, term_inputs=term_inputs).loss.backward()
    assert proj.grad.count_nonzero() > 0
    assert terms.cross_kv_proj[0].weight.grad.count_nonzero() == 0
    with torch.no_grad():
        proj.add_(proj.grad, alpha=-0.1)
    wrapper.zero_grad()
    wrapper(*inputs, term_inputs=term_inputs).loss.backward()
    assert terms.cross_kv_proj[0].weight.grad.count_nonzero() > 0
    assert post.cross_kv_proj[0].weight.grad.count_nonzero() > 0
    assert wrapper.text_embed.weight.grad is not None
    assert wrapper.pinyin_embed.weight.grad is not None
    scores, ids = beam_search_batch(
        pre, post, [[0, 1], [0, 2]], [[30, 31], [32, 33]],
        retrieval_model=wrapper, term_inputs=term_inputs,
    )
    assert scores.isfinite().all()
    assert ids.shape == (2, 3, 2)


def test_no_term_layers_keep_beta_pinyin_path(tiny_cfg_dict, tiny_vocab_sizes):
    cfg = deepcopy(tiny_cfg_dict)
    cfg["terms_model"] = {"layers": [{}, {}]}
    cfg["pre_model"]["layers"] = [{}, {"term_mhca": False, "pinyin_mhca": False}]
    pc, oc = build_configs_from_dict(cfg, tiny_vocab_sizes)
    assert build_terms_config(cfg, pc) is None
    pre, post = PhonoP2CPreModel(pc), PhonoP2CPostModel(oc)
    assert all("term_mhca" not in layer for layer in pre.layers)
    assert len(post.cross_kv_proj) == 1 and pre.layers[0]["mhca"].kv_proj is None
    wrapper = PhonoP2CTrainWrapper(pre, post, get_loss_fn("ce"))
    out = wrapper(
        torch.tensor([0, 0]), torch.tensor([0, 1, 2]),
        torch.tensor([1, 10, 2]), torch.tensor([0, 2, 3]),
        torch.tensor([30, 31, 32]), torch.tensor([1, -100]), torch.tensor([10, 11, 12]),
        torch.tensor([1, 0]), 1, 1, 1, 2, 1, 3,
    )
    out.loss.backward()
    for param in (wrapper.text_embed.weight, wrapper.pinyin_embed.weight, post.cross_kv_proj[0].weight):
        assert param.grad.count_nonzero() > 0
    scores, ids = beam_search_batch(pre, post, [[0, 1], [0, 2]], [[30, 31], [32, 33]],
                                    retrieval_model=wrapper)
    assert scores.isfinite().all() and ids.shape == (2, 3, 2)


def test_pinyin_required_even_with_terms(tiny_cfg_dict, tiny_vocab_sizes):
    import pytest

    cfg = deepcopy(tiny_cfg_dict)
    cfg["terms_model"] = {"layers": [{}]}
    cfg["pre_model"]["layers"] = [{"term_mhca": True, "pinyin_mhca": False}]
    cfg["pre_model"].pop("mhsa_layers")
    with pytest.raises(ValueError, match="pinyin_mhca"):
        build_configs_from_dict(cfg, tiny_vocab_sizes)
