"""ET adapters reuse training modules. Only attention layout changes for dense KV."""

import torch
from torch.export import Dim

from .task import lower_and_save, prepare_exported


def pair(x, d):
    return x[..., :d], x[..., d:]


def rotate(x, r, heads):
    d = x.shape[-1] // heads
    a, b = pair(x.reshape(-1, heads, d), d // 2)
    c, s = pair(r.reshape(-1, 1, d), d // 2)
    return torch.cat((a * c - b * s, b * c + a * s), -1).reshape(-1, heads * d)


def attention(q, kv, heads, mask=None):
    width = q.shape[-1]
    d = width // heads
    k, v = pair(kv, width)

    def split(x):
        return x.reshape(-1, heads, d).transpose(0, 1)

    a = torch.bmm(split(q), split(k).transpose(1, 2)) * (d**-0.5)
    if mask is not None:
        a = a + mask
    return torch.bmm(a.softmax(-1), split(v)).transpose(0, 1).reshape(-1, width)


def self_attention(layer, x, r, past, mask):
    h, d = layer.num_heads, layer.head_dim
    q = rotate(layer.q_proj(x), r, h)
    raw = layer.kv_proj(x)
    k, v = pair(raw, h * d)
    now = torch.cat((rotate(k, r, h), v), 1)
    if past is None:
        return layer.out_proj(attention(q, now, h)), raw
    if mask is not None:
        # Every new query attends all cached tokens and its own causal prefix.
        mask = torch.cat((mask.new_zeros((x.size(0), past.size(0))), mask), 1)
        y = attention(q, torch.cat((past, now), 0), h, mask)
    else:
        lanes = x.size(0)
        k, v = pair(torch.cat((past, now.unsqueeze(1)), 1), h * d)
        k = k.reshape(lanes, -1, h, d).permute(0, 2, 3, 1).reshape(lanes * h, d, -1)
        v = v.reshape(lanes, -1, h, d).permute(0, 2, 1, 3).reshape(lanes * h, -1, d)
        a = torch.bmm(q.reshape(lanes * h, 1, d), k) * (d**-0.5)
        y = torch.bmm(a.softmax(-1), v).reshape(lanes, h * d)
    return layer.out_proj(y), raw


class Backbone(torch.nn.Module):
    def __init__(self, net, mode):
        super().__init__()
        self.net = net
        self.mode = mode

    def forward(self, x, r, hist=None, mask=None, py=None, term=None, rp=None, rt=None):
        post = self.mode == "post"
        out = []
        for i, layer in enumerate(self.net.layers):
            if "mhsa" in layer:
                past = None if post else hist[len(out)]
                y, raw = self_attention(layer["mhsa"], layer["norm1"](x), r, past, mask)
                x = x + y
                if not post:
                    out.append(raw)
            if self.mode == "step":
                for name, norm in (("mhca", "norm2"), ("term_mhca", "term_norm")):
                    if name not in layer:
                        continue
                    m = layer[name]
                    isterm = name == "term_mhca"
                    kv = term if isterm else py[self.net.cross_kv_slots[i]]
                    q = rotate(
                        m.q_proj(layer[norm](x)), rt if isterm else rp, m.num_heads
                    )
                    x = x + m.out_proj(attention(q, kv, m.num_heads))
            if "ffn" in layer:
                x = x + layer["ffn"](layer["norm2" if post else "norm3"](x))
        if post:
            x = self.net.final_norm(x)
            for proj in self.net.cross_kv_proj:
                # Native code rotates projected K in the decoder's rotary basis.
                out.append(proj(x))
        if self.mode == "step":
            out.append(self.net.final_norm(x))
        return tuple(out)


def graph(net, mode, plan):
    g = Backbone(net, mode).eval()
    post = mode == "post"
    step = mode == "step"
    limit = plan["max_pinyin"] if post else plan["max_context"]
    n = Dim("length", min=1, max=limit)
    b = plan["lanes"] if step else min(5, limit)
    width = plan["post_dim" if post else "model_dim"]
    d = plan["post_head" if post else "self_head"]
    args = {"x": torch.randn(b, width), "r": torch.randn(1 if step else b, d)}
    ds = {"x": None if step else {0: n}, "r": None if step else {0: n}}
    if not post:
        prefix = Dim("history", min=0, max=limit)
        layers = len(net.self_kv_slots)
        kv = 2 * net.config.attn_dim
        if step:
            args.update(
                hist=torch.randn(layers, b, 4, kv),
                py=torch.randn(
                    len(net.cross_kv_slots),
                    min(4, plan["max_pinyin"]),
                    2 * net.config.mhca_attn_dim,
                ),
                term=torch.randn(4, 2 * net.config.term_mhca_attn_dim),
                rp=torch.randn(1, plan["cross_head"]),
                rt=torch.randn(1, plan["term_head"]),
            )
            ds.update(
                hist={2: prefix},
                py={1: Dim("pinyin", min=1, max=plan["max_pinyin"])},
                term={0: Dim("memory", min=1, max=plan["max_tokens"])},
                rp=None,
                rt=None,
            )
        else:
            args.update(hist=torch.randn(layers, 4, kv), mask=torch.randn(b, b))
            ds.update(hist={1: prefix}, mask={0: n, 1: n})
    ep = torch.export.export(g, (), kwargs=args, dynamic_shapes=ds, strict=True)
    if plan["precision"] == "f32":
        return ep
    return prepare_exported(ep.module(), args, ds)


class Term(torch.nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        from model.model import PhonoP2CPostModel

        self.net = PhonoP2CPostModel.from_pretrained(checkpoint / "terms_model").eval()

    def forward(self, features):
        return self.net.cross_kv_proj[0](
            self.net.encode_hidden(features.unsqueeze(0))
        ).squeeze(0)


def export_graphs(checkpoint, bins, plan):
    from model.model import PhonoP2CPostModel, PhonoP2CPreModel

    pre = PhonoP2CPreModel.from_pretrained(checkpoint / "pre_model").eval()
    post = PhonoP2CPostModel.from_pretrained(checkpoint / "post_model").eval()
    torch.set_num_threads(1)
    torch._dynamo.config.specialize_float = True
    term = Term(checkpoint).eval()
    ep = torch.export.export(
        term,
        (
            torch.randn(
                min(4, plan["max_length"]), plan["model_dim"] + plan["post_dim"]
            ),
        ),
        dynamic_shapes=({0: Dim("length", min=1, max=plan["max_length"])},),
    )
    lower_and_save({"forward": ep}, bins / "term_encoder.pte", False)
    lower_and_save(
        {"forward": graph(post, "post", plan)}, bins / "post_model.pte", False
    )
    lower_and_save(
        {m: graph(pre, m, plan) for m in ("fill", "step")},
        bins / "pre_model.pte",
        False,
    )


def operators(bins, path):
    from .task import _collect_ops_metadata, _dump_ops_manifest

    ops = set()
    metadata = {}
    for name in ("pre_model", "post_model", "term_encoder"):
        names, keys = _collect_ops_metadata(bins / (name + ".pte"))
        ops.update(names)
        for op, items in keys.items():
            metadata[op] = sorted(set(metadata.get(op, [])).union(items))
    _dump_ops_manifest(sorted(ops), metadata, "retrieval", path)


def validate_programs(bins, p):
    from executorch.runtime import Runtime

    n, y, b, w = p["max_context"], p["max_pinyin"], p["lanes"], p["model_dim"]
    s, a, t = p["self_head"], p["post_head"], p["term_head"]
    l, c = len(p["cache"]["self"]), len(p["cache"]["pinyin"])
    d, k, v = [2 * p[j + "_width"] for j in ("self", "cross", "term")]
    m = p["max_length"]
    expected = {
        "pre_model": {
            "fill": ([(n, w), (n, s), (l, n, d), (n, n)], [(n, d)] * l),
            "step": (
                [
                    (b, w),
                    (1, s),
                    (l, b, n, d),
                    (c, y, k),
                    (p["max_tokens"], v),
                    (1, p["cross_head"]),
                    (1, t),
                ],
                [(b, d)] * l + [(b, w)],
            ),
        },
        "post_model": {"forward": ([(y, p["post_dim"]), (y, a)], [(y, k)] * c)},
        "term_encoder": {"forward": ([(m, w + p["post_dim"])], [(m, v)])},
        "pinyin_segment": {"forward": ([(1, 512)], [(1, 511)])},
    }
    for name, methods in expected.items():
        prog = Runtime.get().load_program(str(bins / (name + ".pte")))
        if set(prog.method_names) != set(methods):
            raise ValueError(name)
        for method, shapes in methods.items():
            meta = prog.load_method(method).metadata
            actual = (
                [
                    tuple(meta.input_tensor_meta(i).sizes())
                    for i in range(meta.num_inputs())
                ],
                [
                    tuple(meta.output_tensor_meta(i).sizes())
                    for i in range(meta.num_outputs())
                ],
            )
            if actual != shapes:
                raise ValueError((name, method, actual, shapes))
