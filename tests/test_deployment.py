"""Opt-in cross-repository export and ABI test. See docs/en-us/export.md."""

import ctypes as c
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from export.package import generate
from export.verify import verify


class Result(c.Structure):
    _fields_ = [
        ("status", c.c_int),
        ("beams", c.c_void_p),
        ("count", c.c_int),
        ("current", c.c_int),
        ("history", c.c_int),
    ]


def exercise(core, model, dictionary, ctx_id, py_id):
    api = c.CDLL(str(core))
    api.phono_last_error_message.restype = c.c_char_p
    api.phono_context_manager_get_by_id.restype = c.c_void_p
    engine, manager = c.c_void_p(), c.c_void_p()

    def config(**kwargs):
        return json.dumps(dict(schema_version="1.0", **kwargs)).encode()

    assert not api.phono_engine_create(
        bytes(model), config(dictionaries=[str(dictionary)]), c.byref(engine)
    ), api.phono_last_error_message()
    api.phono_engine_info_json.restype = c.c_void_p
    info = c.c_void_p(api.phono_engine_info_json(engine))
    assert json.loads(c.string_at(info))["dictionary_entries"] == 2
    api.phono_free(info)
    assert not api.phono_context_manager_create(engine, config(), 1, c.byref(manager))
    ctx = c.c_void_p(api.phono_context_manager_get_by_id(manager, 0))
    for beam in [1, 3, 5]:
        session = c.c_void_p()
        assert not api.phono_session_create(
            engine, config(beam_size=beam), c.byref(session)
        )
        assert not api.phono_session_fill(session, ctx, (c.c_int * 1)(ctx_id), 1)
        result = Result()
        assert not api.phono_session_generate(
            session,
            ctx,
            (c.c_int * 3)(py_id, py_id, py_id),
            3,
            None,
            0,
            None,
            None,
            c.byref(result),
        )
        assert result.count == beam
        api.phono_generate_result_free(c.byref(result))
        api.phono_session_destroy(session)
    api.phono_context_manager_destroy(manager)
    api.phono_engine_destroy(engine)


@pytest.mark.skipif(
    not {"PHONO_CORE", "PHONO_SEGMENT"} <= os.environ.keys(),
    reason="requires built SDK and segmenter",
)
def test_alternative_package(tmp_path):
    import torch
    from safetensors.torch import save_file

    from model.model import PhonoP2CPostModel, PhonoP2CPreModel

    torch.manual_seed(123)
    core = Path(os.environ["PHONO_CORE"]).resolve()
    vocabs = tmp_path / "vocabs"
    shutil.copytree("vocabs", vocabs)

    def expand(name, new):
        path = vocabs / (name + "_vocab.txt")
        values = path.read_text(encoding="utf8").splitlines() + new
        path.write_text("\n".join(values) + "\n", encoding="utf8")
        return len(values)

    chars = [chr(0xF0000 + i) for i in range(58000)]
    text = expand("context", chars) + 1
    rows = expand("chinese", chars[-2:])
    py = expand(
        "pinyin", ["zzz" + chr(97 + i // 26) + chr(97 + i % 26) for i in range(90)]
    )
    ck = tmp_path / "ck"
    for name in ("pre", "post", "terms"):
        cfg = {}
        cls = PhonoP2CPreModel if name == "pre" else PhonoP2CPostModel
        cfg.update(
            model_dim={"pre": 72, "post": 48, "terms": 32}[name],
            attn_dim=32,
            mhsa_heads=2,
            rope_theta=2000.0,
            max_seqlen=48 if name == "pre" else 16,
            ffn_common_dim=96,
        )
        if name == "pre":
            cfg.update(
                split_embeddings=True,
                vocab_size=text,
                proj_size=rows,
                mhca_attn_dim=32,
                mhca_heads=2,
                term_mhca_attn_dim=24,
                term_mhca_heads=3,
            )
            cfg["layers"] = [{"pinyin_mhca": False}, {"term_mhca": True}]
        elif name == "post":
            cfg.update(attn_dim=48, rope_theta=3000.0)
            cfg.update(vocab_size=py, proj_size=rows, cross_kv_dim=32, cross_kv_heads=2)
            cfg.update(cross_kv_slots=1, mhsa_layers=1)
        else:
            cfg.update(
                input_dim=120,
                cross_kv_dim=24,
                cross_kv_heads=3,
                cross_kv_slots=1,
                vocab_size=1,
                proj_size=1,
                mhsa_layers=2,
                rvq={
                    "bundled_kv": True,
                    "decay": 0.98,
                    "commitment_weight": 0.01,
                    "codebook_sizes": [8, 16, 32],
                    "v_refine_sizes": [4],
                },
            )
        net = cls(cls.config_class.from_dict(cfg))
        if name == "terms":
            for q in [net.rvq.joint, net.rvq.joint.v_refine]:
                q.centers.normal_(std=0.05)
                q.initialized.fill_(True)
        if name == "post":
            net.logits_mask.zero_()
            net.logits_mask[:, -12:] = True
        net.save_pretrained(ck / (name + "_model"))
    save_file(
        {"text": torch.randn(text, 72), "pinyin": torch.randn(py, 48)},
        ck / "embeddings.safetensors",
    )
    model = tmp_path / "model"
    meta = tmp_path / "metadata.json"
    meta.write_text(
        json.dumps(
            {
                "name": "fixture",
                "id": "test",
                "revision": 1,
                "languages": ["zh-CN"],
                "author": "test",
                "license": "NOASSERTION",
                "description": "",
                "sources": [],
            }
        )
    )
    generate(
        SimpleNamespace(
            kind="model",
            metadata=meta,
            output=model,
            vocabs=vocabs,
            checkpoint=ck,
            segment_package=Path(os.environ["PHONO_SEGMENT"]),
            options={
                "lanes": 2,
                "max_length": 11,
                "max_hits": 9,
                "max_tokens": 41,
                "abbreviation_limit": 1,
                "precision": "f32",
            },
        )
    )
    dictionary = tmp_path / "dictionary"
    source = tmp_path / "test.csv"
    source.write_text(
        "word,pinyin\n"
        + chars[-1] * 3
        + ",zzzdl zzzdl zzzdl\n"
        + chars[-1] * 11
        + ","
        + " ".join(["zzzdl"] * 11)
        + "\n",
        encoding="utf8",
    )
    generate(
        SimpleNamespace(
            kind="dictionary",
            metadata=meta,
            output=dictionary,
            csv=source,
            model=model,
            core=core,
            workers=1,
        )
    )
    verify(
        SimpleNamespace(
            model=model,
            checkpoint=ck,
            core=core,
            vocabs=vocabs,
            dictionary=dictionary,
            samples=2,
        )
    )
    exercise(core, model, dictionary, text - 2, py - 1)
    # A manifest declaring a different graph batch must be rejected even with intact files.
    path = model / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["model"]["runtime"]["lanes"] += 1
    path.write_text(json.dumps(manifest))
    handle = c.c_void_p()
    assert (
        c.CDLL(str(core)).phono_engine_create(
            bytes(model), b'{"schema_version":"1.0"}', c.byref(handle)
        )
        != 0
    )
    assert not handle.value


def test_prefill_returns_raw_keys_and_accepts_rotated_prefix():
    import torch

    from export.graphs import Backbone, rotate
    from model.model import PhonoP2CPreModel

    torch.manual_seed(12)
    cfg = PhonoP2CPreModel.config_class(
        model_dim=32,
        attn_dim=24,
        mhsa_heads=3,
        ffn_common_dim=64,
        mhsa_layers=2,
        vocab_size=32,
        proj_size=16,
        split_embeddings=True,
    )
    net = PhonoP2CPreModel(cfg).eval()
    graph = Backbone(net, "fill").eval()
    x = torch.randn(6, cfg.model_dim)
    angles = torch.randn(6, 4)
    pos = torch.cat([angles.cos(), angles.sin()], dim=1)
    mask = torch.full((6, 6), -torch.inf).triu(1)
    empty = torch.empty(2, 0, 48)
    full = graph(x, pos, empty, mask)
    first = net.layers[0]
    torch.testing.assert_close(full[0], first["mhsa"].kv_proj(first["norm1"](x)))
    # Reposition the prefix in a temporary buffer exactly as the native reader does.
    prefix = graph(x[:4], pos[:4], empty, mask[:4, :4])
    history = torch.stack(
        [
            torch.cat((rotate(k, pos[:4], 3), v), dim=-1)
            for k, v in (kv.chunk(2, dim=-1) for kv in prefix)
        ]
    )
    suffix = graph(x[4:], pos[4:], history, mask[4:, 4:])
    for expected, actual in zip(full, suffix, strict=True):
        torch.testing.assert_close(expected[4:], actual)
