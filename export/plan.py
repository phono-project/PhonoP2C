"""Contract 2: cache unrotated self K, consume rotated attention windows."""

import json


def check_checkpoint(p, options=None):
    def read(name):
        cfg = json.loads((p / (name + "_model/config.json")).read_text())
        if not cfg["layers"]:
            raise ValueError(name)
        return cfg

    pre = read("pre")
    post = read("post")
    term = read("terms")

    def layers(flag):
        return [i for i, l in enumerate(pre["layers"]) if l[flag]]

    cache = {
        "self": layers("self_kv"),
        "pinyin": layers("pinyin_mhca"),
        "term": layers("term_mhca"),
        "keys": "pre-rope",
    }
    if (
        not pre["split_embeddings"]
        or not cache["self"]
        or not cache["pinyin"]
        or len(cache["term"]) != 1
        or post["cross_kv_slots"] != len(cache["pinyin"])
        or term["cross_kv_slots"] != 1
    ):
        raise ValueError("incompatible memory slots")

    def head(width, count):
        if width <= 0 or count <= 0 or width % (2 * count):
            raise ValueError("invalid rotary head")
        return width // count

    def cross(src, prefix):
        width = pre[prefix + "_attn_dim"]
        heads = pre[prefix + "_heads"]
        if (width, heads) != (src["cross_kv_dim"], src["cross_kv_heads"]):
            raise ValueError(prefix)
        return head(width, heads)

    if term["input_dim"] != pre["model_dim"] + post["model_dim"]:
        raise ValueError("embedding width")
    if (
        min(post["rope_theta"], pre["rope_theta"]) <= 0
        or pre["max_seqlen"] < post["max_seqlen"] + 3
        or post["max_seqlen"] < 2
        or post["proj_size"] != pre["proj_size"]
    ):
        raise ValueError("invalid windows or projection")
    q = term["rvq"]
    if not q:
        raise ValueError("expected term quantizer")
    joint = q["codebook_sizes"]
    extra = q.get("v_refine_sizes") or []
    if (
        not q["bundled_kv"]
        or not joint
        or any(k < 2 or k >= 2**30 or k & (k - 1) for k in joint + extra)
    ):
        raise ValueError("expected bundled power-of-two RVQ")
    opts = {
        "lanes": 3,
        "max_length": min(8, term["max_seqlen"]),
        "max_tokens": 256,
        "max_hits": 64,
        "abbreviation_limit": 3,
        "precision": "w8a8",
    }
    for k, v in (options or {}).items():
        if k not in opts:
            raise ValueError(k)
        opts[k] = v
    if any(
        type(v) is not int or v < 0 or v >= 2**31
        for k, v in opts.items()
        if k != "precision"
    ):
        raise ValueError("deployment integer")
    if (
        opts["precision"] not in ("f32", "w8a8")
        or not 1 <= opts["lanes"] <= 64
        or not 2 <= opts["max_length"] <= term["max_seqlen"]
        or opts["max_tokens"] < 4
        or opts["max_hits"] < 1
    ):
        raise ValueError("deployment options")
    return dict(
        **opts,
        model_dim=pre["model_dim"],
        post_dim=post["model_dim"],
        self_head=head(pre["attn_dim"], pre["mhsa_heads"]),
        post_head=head(post["attn_dim"], post["mhsa_heads"]),
        post_theta=post["rope_theta"],
        cross_head=cross(post, "mhca"),
        term_head=cross(term, "term_mhca"),
        self_width=pre["attn_dim"],
        cross_width=post["cross_kv_dim"],
        term_width=term["cross_kv_dim"],
        depth=len(pre["layers"]),
        theta=pre["rope_theta"],
        max_context=pre["max_seqlen"],
        max_pinyin=post["max_seqlen"],
        text=pre["vocab_size"],
        pinyin=post["vocab_size"],
        chinese=pre["proj_size"],
        cache=cache,
        joint=joint,
        extra=extra,
    )
