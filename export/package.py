"""Build unpacked Phono resources. Archive separately with Python 3.14+."""

import argparse
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path

from .plan import check_checkpoint

NORMALIZATION = "phono-full-pinyin-v1"
ALGORITHM = "bundled-kv-vrefine-v1"
BOUND = (
    "bins/term_encoder.pte",
    "bins/embeddings/text.f32le",
    "bins/embeddings/pinyin.f32le",
    "bins/rvq/joint.f32le",
    "bins/rvq/v_refine.f32le",
    "vocabs/context_vocab.txt",
    "vocabs/pinyin_vocab.txt",
)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def finish(root, kind, metadata, section, requires):
    files = []
    for p in sorted(root.rglob("*")):
        if p.is_file():
            path = p.relative_to(root).as_posix()
            files.append(
                {
                    "path": path,
                    "role": p.stem,
                    "size": p.stat().st_size,
                    "sha256": sha(p),
                }
            )
    obj = dict(
        kind=kind,
        format_version="3.0" if kind == "model" else "1.0",
        **metadata,
        requires=requires,
        provides=requires,
        files=files,
    )
    obj[kind] = section
    (root / "manifest.json").write_text(
        json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


def model(root, checkpoint, vocabs, segment, meta, plan):
    import numpy as np
    from safetensors.numpy import load_file

    from tokenizer import P2CTokenizer

    bins = root / "bins"
    tok = P2CTokenizer.from_config(str(vocabs / "config.yaml"))
    if tok.spec_tokens.bos_token != plan["text"] - 1:
        raise ValueError("BOS")
    exceptions = vocabs / "reading_exceptions.json"
    readings = (
        json.loads(exceptions.read_text(encoding="utf8")) if exceptions.exists() else {}
    )
    if not isinstance(readings, dict) or any(
        not isinstance(chars, list)
        or any(not isinstance(ch, str) or len(ch) != 1 for ch in chars)
        for chars in readings.values()
    ):
        raise ValueError("reading exceptions")
    initials = [i for i, v in enumerate(tok.pinyin_tokens) if tok.is_pinyin_initial(v)]
    (root / "vocabs").mkdir()
    for name in ("chinese", "context", "pinyin", "pinyin_char"):
        p = (segment / "vocabs" if name == "pinyin_char" else vocabs) / (
            name + "_vocab.txt"
        )
        tokens = p.read_text(encoding="utf8").splitlines()
        expected = {
            "chinese": plan["chinese"],
            "context": plan["text"] - 1,
            "pinyin": plan["pinyin"],
        }
        if (
            not tokens
            or "" in tokens
            or len(tokens) != len(set(tokens))
            or len(tokens) != expected.get(name, len(tokens))
        ):
            raise ValueError("incompatible vocabulary " + name)
        shutil.copyfile(p, root / "vocabs" / p.name)
    segment_config = json.loads((segment / "config.json").read_text(encoding="utf8"))[
        "segmenter"
    ]
    if any(
        segment_config.get(k) != v
        for k, v in {
            "layout": "BHWC",
            "method": "forward",
            "min_input_chars": 3,
            "max_input_chars": 512,
            "quantization": "none",
        }.items()
    ):
        raise ValueError("incompatible segmenter")
    shutil.copyfile(segment / "bins/pinyin_segment.pte", bins / "pinyin_segment.pte")
    from .graphs import validate_programs

    validate_programs(bins, plan)
    arrays = {}

    def save(name, data, shape, dtype="<f4"):
        a = np.asarray(data, dtype=dtype)
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(name)
        path = "bins/" + name
        (root / path).parent.mkdir(exist_ok=True)
        a.tofile(root / path)
        arrays[name.split("/")[-1].split(".")[0]] = {
            "path": path,
            "shape": shape,
            "dtype": dtype,
        }

    e = load_file(checkpoint / "embeddings.safetensors")
    for name, width in (("text", plan["model_dim"]), ("pinyin", plan["post_dim"])):
        save(f"embeddings/{name}.f32le", e[name], (plan[name], width))
    rows = plan["chinese"]
    w = load_file(checkpoint / "pre_model/model.safetensors")["lm_proj.weight"]
    s = np.abs(w).max(axis=1) / 127
    s[s == 0] = 1
    save("lm_head/scales.f32le", s, (rows,))
    save("lm_head/weight.i8", np.rint(w / s[:, None]), (rows, plan["model_dim"]), "i1")
    mask = load_file(checkpoint / "post_model/model.safetensors")["logits_mask"]
    if mask.shape != (plan["pinyin"], rows):
        raise ValueError("candidate mask dimensions")
    save(
        "lm_head/candidates.u8",
        np.packbits(mask, axis=1, bitorder="little"),
        (plan["pinyin"], (rows + 7) // 8),
        "u1",
    )
    t = load_file(checkpoint / "terms_model/model.safetensors")
    for k, p, mult in (("joint", "", 2), ("extra", "v_refine.", 1)):
        width = plan["term_width"] * mult
        data = t["rvq.joint." + p + "centers"] if plan[k] else np.empty((0, width))
        save(
            "rvq/" + ("joint" if k == "joint" else "v_refine") + ".f32le",
            data,
            (sum(plan[k]), width),
        )
    bits = sum(v.bit_length() - 1 for v in plan["joint"] + plan["extra"])
    codec = {
        "algorithm": ALGORITHM,
        "packing": "lsb-first",
        "bytes_per_token": (bits + 7) // 8,
        "joint": plan["joint"],
        "extra": plan["extra"],
        "width": plan["term_width"],
        "initials": initials,
        "reading_exceptions": readings,
    }
    identity = "\n".join(
        [
            NORMALIZATION,
            json.dumps(
                codec, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            ),
            *(sha(root / p) for p in BOUND),
        ]
    )
    codec["encoding_id"] = hashlib.sha256(identity.encode()).hexdigest()
    section = {
        "runtime": dict(
            backend="executorch-xnnpack",
            lm_head="dynamic-w8a8-row",
            **{k: v for k, v in plan.items() if k not in ("cache", "joint", "extra")},
        ),
        "programs": {
            name: {
                "path": f"bins/{name}.pte",
                "contract": "2.0",
                "methods": ["fill", "step"] if name == "pre_model" else ["forward"],
            }
            for name in ("pre_model", "post_model", "term_encoder", "pinyin_segment")
        },
        "vocabs": {
            "normalization": NORMALIZATION,
            "bos": tok.spec_tokens.bos_token,
            "paths": {
                n: f"vocabs/{n}_vocab.txt"
                for n in ("chinese", "context", "pinyin", "pinyin_char")
            },
        },
        "cache": plan["cache"],
        "term_memory": {"boundary": "B"},
        "term_codec": codec,
        "tensors": arrays,
    }
    finish(root, "model", meta, section, ["retrieval-v2", "dynamic-w8a8-row"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--metadata", type=Path, required=True)
    sub = parser.add_subparsers(dest="kind", required=True)
    m = sub.add_parser("model")
    m.add_argument("--options", type=json.loads, default={})
    m.add_argument("checkpoint", type=Path)
    m.add_argument("segment_package", type=Path)
    m.add_argument("--vocabs", type=Path, default=Path("vocabs"))
    d = sub.add_parser("dictionary")
    d.add_argument("csv", type=Path)
    d.add_argument("--model", type=Path)
    d.add_argument("--core", type=Path)
    d.add_argument("--workers", type=int, default=1)
    generate(parser.parse_args())


def generate(args):
    meta = json.loads(args.metadata.read_text(encoding="utf8"))
    if (
        set(meta)
        != {
            "name",
            "id",
            "revision",
            "languages",
            "author",
            "description",
            "sources",
            "license",
        }
        or not re.fullmatch("[a-z0-9-]+", meta["id"])
        or type(meta["revision"]) != int
        or meta["revision"] < 1
    ):
        raise ValueError("invalid metadata")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        root = Path(tmp) / "package"
        root.mkdir()
        assemble(args, root, meta)
        root.rename(args.output)


def assemble(args, root, meta):
    if args.kind == "model":
        from .graphs import export_graphs, operators

        plan = check_checkpoint(args.checkpoint, getattr(args, "options", {}))
        (root / "bins").mkdir()
        export_graphs(args.checkpoint, root / "bins", plan)
        operators(root / "bins", args.output.with_name(args.output.name + "_ops.yaml"))
        model(root, args.checkpoint, args.vocabs, args.segment_package, meta, plan)
    else:
        from .dictionary import build

        build(root, args, meta)


if __name__ == "__main__":
    main()
