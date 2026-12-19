"""Model configuration for the new-standard encoder-decoder PhonoP2C.

Architecture overview
---------------------
    PhonoP2CPreModel  (causal decoder)
        Reads the Chinese sequence (context prefix + target, teacher-forced
        during training), performs causal self-attention and — in the second
        pass — cross-attention over the pinyin encoder's hidden states.
        Produces logits over the *chinese* vocabulary via ``lm_proj``.

    PhonoP2CPostModel (bidirectional encoder)
        Encodes the pinyin sequence and yields its hidden states plus a
        per-position logits mask (pinyin -> possible Chinese chars).  It does
        not output logits.

"""

from transformers import PretrainedConfig


def _resolve_layers(layers, mhsa_layers, default_count, ffn_common_dim, block_type):
    if type(ffn_common_dim) is not int or ffn_common_dim <= 0:
        raise ValueError("ffn_common_dim must be a positive integer")
    if mhsa_layers is not None and (type(mhsa_layers) is not int or mhsa_layers <= 0):
        raise ValueError("mhsa_layers must be a positive integer")
    if layers is None:
        layers = [{} for _ in range(mhsa_layers or default_count)]
    if not isinstance(layers, list) or not layers:
        raise ValueError("layers must be a non-empty list of model blocks")
    if mhsa_layers is not None and mhsa_layers != len(layers):
        raise ValueError("mhsa_layers must match the number of entries in layers")

    resolved = []
    for idx, layer in enumerate(layers):
        if not isinstance(layer, dict):
            raise ValueError(f"layers[{idx}] must be a mapping")
        kind = layer.get("type", block_type)
        conv = block_type == "mhsa" and kind == "convnext_v2_1d"
        if kind != block_type and not conv:
            raise ValueError(f"layers[{idx}].type {kind!r} is unsupported")
        allowed = {"type", "ffn_dim"}
        if kind == "decoder":
            allowed.update(("self_kv", "pinyin_mhca", "term_mhca", "ffn"))
        if conv:
            allowed.update(("kernel_size", "kernel_sizes"))
        if layer.keys() - allowed:
            raise ValueError(f"layers[{idx}] has unsupported keys: {sorted(layer.keys() - allowed)}")
        ffn_dim = layer.get("ffn_dim", ffn_common_dim)
        if type(ffn_dim) is not int or ffn_dim <= 0:
            raise ValueError(f"layers[{idx}].ffn_dim must be a positive integer")
        block = {"type": kind, "ffn_dim": ffn_dim}
        if kind == "decoder":
            for key in ("self_kv", "pinyin_mhca", "term_mhca", "ffn"):
                value = layer.get(key, key != "term_mhca")
                if type(value) is not bool:
                    raise ValueError(f"layers[{idx}].{key} must be a boolean")
                block[key] = value
        if conv:
            if "kernel_size" in layer and "kernel_sizes" in layer:
                raise ValueError(f"layers[{idx}] must specify only one of kernel_size and kernel_sizes")
            kernels = layer.get("kernel_sizes", [layer.get("kernel_size", 3)])
            if not isinstance(kernels, list) or not kernels or any(
                type(k) is not int or k <= 0 or k % 2 == 0 for k in kernels
            ):
                raise ValueError(f"layers[{idx}] kernel sizes must be positive odd integers")
            block["kernel_sizes"] = list(kernels)
        resolved.append(block)
    return resolved


class PreModelConfig(PretrainedConfig):
    """Configuration for PhonoP2CPreModel (causal decoder)."""
    model_type = "phono_p2c_pre"

    def __init__(
        self,
        model_dim: int = 768,
        attn_dim: int = 256,
        rope_theta: float = 1000.0,
        max_seqlen: int = 128,
        mhsa_layers: int | None = None,
        mhsa_heads: int = 4,
        ffn_common_dim: int = 4096,
        vocab_size: int = 10000,
        proj_size: int = 10000,
        mhca_heads: int = 4,
        mhca_attn_dim: int = 256,
        layers: list[dict] | None = None,
        split_embeddings: bool = False,
        term_mhca_heads: int = 4,
        term_mhca_attn_dim: int = 256,
        zero_init_term_output: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.model_dim = model_dim
        self.attn_dim = attn_dim
        self.rope_theta = rope_theta
        self.max_seqlen = max_seqlen
        self.layers = _resolve_layers(layers, mhsa_layers, 8, ffn_common_dim, "decoder")
        self.mhsa_layers = len(self.layers)
        if not self.self_kv_layers or not self.cross_kv_layers:
            raise ValueError("decoder requires at least one self_kv layer and one pinyin_mhca layer")
        self.mhsa_heads = mhsa_heads
        self.ffn_common_dim = ffn_common_dim
        # vocab_size: decoder input embedding (context vocab).
        self.vocab_size = vocab_size
        # proj_size: decoder output logits (chinese vocab).
        self.proj_size = proj_size
        # Cross-attention over the post (encoder) hidden states.
        self.mhca_heads = mhca_heads
        self.mhca_attn_dim = mhca_attn_dim
        self.split_embeddings = split_embeddings
        self.zero_init_term_output = zero_init_term_output
        self.term_mhca_heads = term_mhca_heads
        self.term_mhca_attn_dim = term_mhca_attn_dim
        if self.term_kv_layers and not split_embeddings:
            raise ValueError("term_mhca requires a terms_model")

    @property
    def term_kv_layers(self):
        return tuple(index for index, layer in enumerate(self.layers) if layer["term_mhca"])


    @property
    def self_kv_layers(self):
        return tuple(index for index, layer in enumerate(self.layers) if layer["self_kv"])

    @property
    def cross_kv_layers(self):
        return tuple(index for index, layer in enumerate(self.layers) if layer["pinyin_mhca"])


class PostModelConfig(PretrainedConfig):
    """Configuration for PhonoP2CPostModel (bidirectional pinyin encoder)."""
    model_type = "phono_p2c_post"

    def __init__(
        self,
        model_dim: int = 768,
        attn_dim: int = 256,
        rope_theta: float = 1000.0,
        max_seqlen: int = 32,
        mhsa_layers: int | None = None,
        mhsa_heads: int = 4,
        use_moe_ffn: bool = False,
        ffn_common_dim: int = 4096,
        ffn_num_experts: int = 0,
        ffn_choice: int = 0,
        ffn_expert_dim: int = 0,
        vocab_size: int = 500,
        proj_size: int = 10000,
        layers: list[dict] | None = None,
        input_dim: int | None = None,
        cross_kv_slots: int = 0,
        cross_kv_heads: int = 4,
        cross_kv_dim: int = 256,
        rvq: dict | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.model_dim = model_dim
        self.attn_dim = attn_dim
        self.input_dim = input_dim
        self.rvq = rvq
        if rvq is not None and (cross_kv_slots != 1 or input_dim is None):
            raise ValueError("Term RVQ requires one projected K/V slot")
        self.cross_kv_slots = cross_kv_slots
        self.cross_kv_heads = cross_kv_heads
        self.cross_kv_dim = cross_kv_dim
        if cross_kv_slots and (cross_kv_heads <= 0 or cross_kv_dim <= 0 or cross_kv_dim % cross_kv_heads):
            raise ValueError("cross KV width must be divisible by the number of heads")
        self.rope_theta = rope_theta
        self.max_seqlen = max_seqlen
        self.layers = _resolve_layers(layers, mhsa_layers, 12, ffn_common_dim, "mhsa")
        for block in self.layers:
            if block["type"] == "convnext_v2_1d":
                if len(block["kernel_sizes"]) > model_dim:
                    raise ValueError("each convolution kernel must receive at least one channel")
                if use_moe_ffn:
                    raise ValueError("convnext_v2_1d cannot be combined with use_moe_ffn")
        self.mhsa_layers = len(self.layers)
        self.mhsa_heads = mhsa_heads
        self.use_moe_ffn = use_moe_ffn
        self.ffn_common_dim = ffn_common_dim
        self.ffn_num_experts = ffn_num_experts
        self.ffn_choice = ffn_choice
        self.ffn_expert_dim = ffn_expert_dim
        # vocab_size: encoder input embedding (pinyin vocab).
        self.vocab_size = vocab_size
        # proj_size: chinese vocab size; shapes the logits mask buffer
        # (pinyin_vocab, chinese_vocab) returned alongside the hidden states.
        self.proj_size = proj_size


def _attention_settings(model_cfg, allowed, label):
    settings = {key: model_cfg[key] for key in allowed if key in model_cfg}
    if "attn_config" in model_cfg:
        nested = model_cfg["attn_config"]
        if not isinstance(nested, dict) or nested.keys() - allowed:
            raise ValueError(f"{label}.attn_config accepts only {', '.join(sorted(allowed))}")
        for key in settings.keys() & nested.keys():
            if settings[key] != nested[key]:
                raise ValueError(f"{label}.{key} conflicts with {label}.attn_config.{key}")
        settings.update(nested)
    return settings


def build_configs_from_dict(d: dict, vocab_sizes: dict) -> tuple[PreModelConfig, PostModelConfig]:
    common = d.get("common", {})
    pre_d = d.get("pre_model", {})
    post_d = d.get("post_model", {})
    self_keys = {"attn_dim", "mhsa_heads"}
    pre_attn = _attention_settings(pre_d, self_keys | {"mhca_heads", "mhca_attn_dim", "term_mhca_heads", "term_mhca_attn_dim"}, "pre_model")
    post_attn = _attention_settings(post_d, self_keys, "post_model")

    pre_cfg = PreModelConfig(
        model_dim=common.get("model_dim", 768),
        attn_dim=pre_attn.get("attn_dim", common.get("model_dim", 768)),
        rope_theta=common.get("rope_theta", 1000.0),
        max_seqlen=pre_d.get("max_seqlen", 128),
        mhsa_layers=pre_d.get("mhsa_layers"),
        layers=pre_d.get("layers"),
        mhsa_heads=pre_attn.get("mhsa_heads", 4),
        ffn_common_dim=pre_d.get("ffn_common_dim", 4096),
        vocab_size=vocab_sizes["context"],
        proj_size=vocab_sizes["chinese"],
        mhca_heads=pre_attn.get("mhca_heads", post_attn.get("mhsa_heads", 4)),
        mhca_attn_dim=pre_attn.get("mhca_attn_dim", common.get("model_dim", 768)),
        split_embeddings=d.get("terms_model") is not None,
        zero_init_term_output=pre_d.get("zero_init_term_output", False),
        term_mhca_heads=pre_attn.get("term_mhca_heads", 4),
        term_mhca_attn_dim=pre_attn.get("term_mhca_attn_dim", 256),
    )
    post_cfg = PostModelConfig(
        model_dim=common.get("model_dim", 768),
        attn_dim=post_attn.get("attn_dim", common.get("model_dim", 768)),
        rope_theta=common.get("rope_theta", 1000.0),
        max_seqlen=post_d.get("max_seqlen", 32),
        mhsa_layers=post_d.get("mhsa_layers"),
        layers=post_d.get("layers"),
        mhsa_heads=post_attn.get("mhsa_heads", 4),
        use_moe_ffn=post_d.get("use_moe_ffn", False),
        ffn_common_dim=post_d.get("ffn_common_dim", 4096),
        ffn_num_experts=post_d.get("ffn_num_experts", 0),
        ffn_choice=post_d.get("ffn_choice", 0),
        ffn_expert_dim=post_d.get("ffn_expert_dim", 0),
        vocab_size=vocab_sizes["pinyin"],
        proj_size=vocab_sizes["chinese"],
        input_dim=pre_cfg.model_dim if pre_cfg.split_embeddings else None,
        cross_kv_slots=len(pre_cfg.cross_kv_layers) if pre_cfg.split_embeddings else 0,
        cross_kv_heads=pre_cfg.mhca_heads,
        cross_kv_dim=pre_cfg.mhca_attn_dim,
    )
    return pre_cfg, post_cfg


def build_terms_config(model_config, pre_cfg):
    if not pre_cfg.term_kv_layers:
        return None
    spec = model_config["terms_model"]
    attn = _attention_settings(spec, {"attn_dim", "mhsa_heads"}, "terms_model")
    return PostModelConfig(
        model_dim=spec.get("model_dim", pre_cfg.model_dim),
        input_dim=2 * pre_cfg.model_dim,
        attn_dim=attn.get("attn_dim", 256),
        mhsa_heads=attn.get("mhsa_heads", 4),
        rope_theta=pre_cfg.rope_theta,
        max_seqlen=spec.get("max_seqlen", 32),
        layers=spec["layers"],
        ffn_common_dim=spec.get("ffn_common_dim", 1536),
        vocab_size=1,
        proj_size=1,
        rvq=spec.get("rvq"),
        cross_kv_slots=len(pre_cfg.term_kv_layers),
        cross_kv_heads=pre_cfg.term_mhca_heads,
        cross_kv_dim=pre_cfg.term_mhca_attn_dim,
    )
