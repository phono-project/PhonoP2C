from copy import deepcopy

import pytest
import torch

from datasets_pipeline.dataset import collate_terms, term_model_inputs
from dicts_pipeline.term_retrieval import TermHit
from loss import get_loss_fn
from model.beam_search import beam_search_batch
from model.config import build_configs_from_dict, build_terms_config
from model.model import PhonoP2CPostModel, PhonoP2CPreModel
from model.rvq import ResidualQuantizer, TermRVQ
from model.wrapper import PhonoP2CTrainWrapper

CONFIG = dict(codebook_sizes=[8] * 8, decay=0.98, commitment_weight=0.01)


def test_residual_assignment_and_packing():
    book = ResidualQuantizer(1, [2, 2], 0.9, 0.1)
    book.centers[:, 0] = torch.tensor([0.0, 10.0, -2.0, 2.0])
    x = torch.tensor([[8.1], [0.8]])
    indices = book.encode(x)
    assert indices.tolist() == [[1, 0], [0, 1]]
    assert book.decode(indices).tolist() == [[8.0], [2.0]]
    q = ResidualQuantizer(64, **CONFIG)
    codes = torch.randint(8, (512, 8))
    codes[0].fill_(7)
    packed = q.pack_codes(codes)
    assert packed.dtype == torch.uint8 and packed.shape == (512, 3)
    assert packed[0].tolist() == [255] * 3
    assert torch.equal(q.unpack_codes(packed), codes)
    with pytest.raises(ValueError):
        ResidualQuantizer(1, [3], 0.9, 0.1)


def test_independent_books_ema_ste_and_dummy():
    torch.manual_seed(123)
    q = TermRVQ(64, **CONFIG)
    k = torch.randn(129, 4, 16, requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    dummy = torch.tensor([0])
    (a, b), loss = q(k, v, dummy)
    assert q.key.centers.data_ptr() != q.value.centers.data_ptr()
    assert not torch.equal(q.key.centers, q.value.centers)
    for book in (q.key, q.value):
        assert book.initialized and book.bits == 24
        torch.testing.assert_close(book.ema_count.view(8, 8).sum(1), torch.full((8,), 128 * 0.02))
    assert not a[0].any() and not b[0].any()
    expected = ((k - a.detach())[1:].square().mean() + (v - b.detach())[1:].square().mean()) * 0.005
    torch.testing.assert_close(loss, expected)
    (a.sum() + b.sum()).backward()
    for t in (k, v):
        assert not t.grad[0].any() and t.grad[1:].eq(1).all()
    before = deepcopy(q.state_dict())
    (a, b), loss = q(k, v, torch.arange(len(k)))
    assert not a.any() and not b.any() and loss.item() == 0
    q.eval()
    (a, b), _ = q(k, v, dummy)
    (other, _), _ = q(k, v + 100, dummy)
    torch.testing.assert_close(a, other)
    for book, x, y in [(q.key, k, a), (q.value, v, b)]:
        codes = book.encode(x[1:].flatten(1))
        restored = book.decode(book.unpack_codes(book.pack_codes(codes)))
        torch.testing.assert_close(y[1:].flatten(1), restored)
    for key, value in q.state_dict().items():
        assert torch.equal(value, before[key])


def test_bundled_kv_shared_indices_and_packing():
    torch.manual_seed(42)
    q = TermRVQ(64, **dict(CONFIG, bundled_kv=True, codebook_sizes=[64] * 8))
    assert q.joint.centers.shape == (512, 128) and q.joint.bits == 48
    k, v = torch.randn(2, 257, 4, 16, requires_grad=True).unbind()
    dummy = torch.tensor([0])
    (a, b), loss = q(k, v, dummy)
    assert not a[0].any() and not b[0].any()
    torch.testing.assert_close(q.joint.ema_count.view(8, 64).sum(1), torch.full((8,), 256 * 0.02))
    expected = ((k - a.detach())[1:].square().mean() + (v - b.detach())[1:].square().mean()) * 0.005
    torch.testing.assert_close(loss, expected)
    for grad in torch.autograd.grad(a.sum() + b.sum(), (k, v)):
        assert not grad[0].any() and grad[1:].eq(1).all()
    q.eval()
    (a, b), _ = q(k, v, dummy)
    codes = q.joint.encode(torch.cat([k.flatten(1), v.flatten(1)], 1)[1:])
    packed = q.joint.pack_codes(codes)
    assert packed.shape == (256, 6) and packed.dtype == torch.uint8
    assert q.joint.pack_codes(torch.full((8,), 63)).tolist() == [255] * 6
    assert torch.equal(codes, q.joint.unpack_codes(packed))
    torch.testing.assert_close(q.joint.decode(codes), torch.cat([a.flatten(1), b.flatten(1)], 1)[1:])


def test_v_refine_residual_ste_and_packing():
    torch.manual_seed(96)
    config = dict(CONFIG, codebook_sizes=[64] * 12, v_refine_sizes=[64] * 4)
    with pytest.raises(ValueError):
        TermRVQ(64, **config)
    rvq = TermRVQ(64, bundled_kv=True, **config)
    q = rvq.joint
    assert q.bits == 96 and q.v_refine.bits == 24
    k, v = torch.randn(2, 257, 4, 16, requires_grad=True).unbind()
    dummy = torch.tensor([0])
    (a, b), loss = rvq(k, v, dummy)
    assert not a[0].any() and not b[0].any()
    for book in (q, q.v_refine):
        assert book.initialized
        counts = book.ema_count.view(-1, 64).sum(1)
        torch.testing.assert_close(counts, torch.full_like(counts, 256 * 0.02))
    x = torch.cat([k.flatten(1), v.flatten(1)], 1)[1:]
    y = torch.cat([a.flatten(1), b.flatten(1)], 1)[1:]
    torch.testing.assert_close(loss, (x - y.detach()).square().mean() * 0.01)
    for grad in torch.autograd.grad(y.sum(), (k, v)):
        assert not grad[0].any() and grad[1:].eq(1).all()
    rvq.eval()
    before = deepcopy(q.state_dict())
    codes = q.encode(x)
    assert codes.shape == (256, 16)
    packed = q.pack_codes(codes)
    assert packed.dtype == torch.uint8 and packed.shape == (256, 12)
    assert torch.equal(q.unpack_codes(packed), codes)
    expected = sum(int(c) << (6 * i) for i, c in enumerate(codes[0]))
    assert bytes(packed[0].tolist()) == expected.to_bytes(12, "little")
    main = sum(book[i] for book, i in zip(q.centers.split(64), codes[:, :12].T, strict=True))
    delta_ids = q.v_refine.encode(x[:, 64:] - main[:, 64:])
    assert torch.equal(delta_ids, codes[:, 12:])
    restored = q.decode(q.unpack_codes(packed))
    torch.testing.assert_close(restored[:, :64], main[:, :64])
    torch.testing.assert_close(restored[:, 64:], main[:, 64:] + q.v_refine.decode(delta_ids))
    (a, b), _ = rvq(k, v, dummy)
    torch.testing.assert_close(restored, torch.cat([a.flatten(1), b.flatten(1)], 1)[1:])
    for name, value in q.state_dict().items():
        assert torch.equal(value, before[name])


@pytest.mark.parametrize("bundled_kv,refine", [(False, None), (True, None), (True, [2, 2])])
def test_rvq_train_decode_reload(bundled_kv, refine, tmp_path, tiny_cfg_dict, tiny_vocab_sizes):
    cfg = deepcopy(tiny_cfg_dict)
    cfg["pre_model"]["layers"] = [{}, {"self_kv": False, "term_mhca": True}]
    cfg["pre_model"]["attn_config"] = {"term_mhca_heads": 2, "term_mhca_attn_dim": 16}
    cfg["terms_model"] = dict(
        layers=[{}], attn_dim=16, mhsa_heads=2, ffn_common_dim=32,
        rvq=dict(CONFIG, bundled_kv=bundled_kv, codebook_sizes=[2, 2], v_refine_sizes=refine)
    )
    pc, oc = build_configs_from_dict(cfg, tiny_vocab_sizes)
    pre, post = PhonoP2CPreModel(pc), PhonoP2CPostModel(oc)
    terms = PhonoP2CPostModel(build_terms_config(cfg, pc))
    wrapper = PhonoP2CTrainWrapper(pre, post, get_loss_fn("ce"), terms_model=terms)
    hits = [TermHit(i, [10 + i, 11 + i], [30, 31], 0) for i in range(12)]
    inputs = term_model_inputs(collate_terms([hits, []]), torch.device("cpu"))
    args = (
        torch.tensor([0, 0]),
        torch.tensor([0, 1, 2]),
        torch.tensor([1, 10, 2]),
        torch.tensor([0, 2, 3]),
        torch.tensor([30, 31, 32]),
        torch.tensor([1, -100]),
        torch.tensor([10, 11, 12]),
        torch.tensor([1, 0]),
        1,
        1,
        1,
        2,
        1,
        3,
    )
    out = wrapper(*args, term_inputs=inputs)
    assert out.rvq_loss > 0
    torch.testing.assert_close(out.loss, out.conditional_loss + out.unconditional_loss + out.rvq_loss)
    out.loss.backward()
    assert terms.cross_kv_proj[0].weight.grad.abs().sum() > 0
    wrapper.eval()
    mem = wrapper._term_memory(inputs)
    other = wrapper._term_memory((*inputs[:-1], ((0, 2, 0, 3), (2, 14, 3, 26))))
    torch.testing.assert_close(mem.kv, other.kv)
    _, _, decoded = wrapper.prepare_decode(torch.tensor([[30, 31], [32, 33]]), inputs)
    for x, y in zip(mem.kv[0], decoded.kv[0]):
        torch.testing.assert_close(x[:25], y[0])
        assert not y[1].any()
    scores, ids = beam_search_batch(
        pre, post, [[0, 1], [0, 2]], [[30, 31], [32, 33]], retrieval_model=wrapper, term_inputs=inputs
    )
    assert scores.isfinite().all() and ids.shape == (2, 3, 2)
    terms.save_pretrained(tmp_path)
    wrapper.terms_model = PhonoP2CPostModel.from_pretrained(tmp_path)
    torch.testing.assert_close(wrapper._term_memory(inputs).kv, mem.kv)
    for key, value in terms.rvq.state_dict().items():
        assert torch.equal(value, wrapper.terms_model.rvq.state_dict()[key])
