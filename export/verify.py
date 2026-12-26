"""Compare the deployed encoder, SQLite snapshot and original PyTorch checkpoint."""

import argparse
import json
import sqlite3
from pathlib import Path

from .dictionary import Encoder


def verify(args):
    import torch
    from executorch.runtime import Runtime
    from safetensors.torch import load_file

    from tokenizer import P2CTokenizer

    from .graphs import Term

    torch.set_num_threads(1)
    tok = P2CTokenizer.from_config(str(args.vocabs / "config.yaml"))
    meta = json.loads((args.model / "manifest.json").read_text(encoding="utf8"))
    identity = meta["model"]["term_codec"]["encoding_id"]
    stride = meta["model"]["term_codec"]["bytes_per_token"]
    api = Encoder(args.core, args.model, identity)
    prog = Runtime.get().load_program(str(args.model / "bins/term_encoder.pte"))
    method = prog.load_method("forward")
    t = Term(args.checkpoint).eval()
    q = t.net.rvq.joint
    e = load_file(args.checkpoint / "embeddings.safetensors")
    counts = {
        "words": 0,
        "tokens": 0,
        "storage_mismatches": 0,
        "torch_token_mismatches": 0,
        "torch_word_mismatches": 0,
    }
    error = norm = 0.0
    with (
        torch.no_grad(),
        sqlite3.connect(
            (args.dictionary / "dictionary.sqlite3").resolve().as_uri() + "?mode=ro",
            uri=True,
        ) as db,
    ):
        for word, reading, stored in db.execute(
            "select surface,reading,codes from entry where codes is not null order by id limit ?",
            (args.samples,),
        ):
            ids = tok.encode_context(word)
            py = tok.encode_pinyin_exact(reading.split())
            x = torch.cat((e["text"][ids], e["pinyin"][py]), -1)
            ref = t(x)
            et = method.execute([x])[0]
            error += (ref - et).square().sum().item()
            norm += ref.square().sum().item()
            encoded = api.encode(word, reading)
            counts["storage_mismatches"] += encoded != stored
            target = bytearray()
            for row in q.encode(ref).tolist():
                value = offset = 0
                for index, size in zip(row, q.code_sizes, strict=True):
                    value |= index << offset
                    offset += size.bit_length() - 1
                target.extend(value.to_bytes(stride, "little"))
            counts["torch_word_mismatches"] += encoded != target
            counts["torch_token_mismatches"] += sum(
                encoded[i : i + stride] != target[i : i + stride]
                for i in range(0, len(target), stride)
            )
            counts["words"] += 1
            counts["tokens"] += len(ids)
    if not counts["tokens"]:
        raise ValueError("no encoded rows")
    counts["relative_kv_l2"] = (error / norm) ** 0.5
    print(json.dumps(counts))
    if (
        counts["storage_mismatches"]
        or not counts["relative_kv_l2"] < 1e-4
        or counts["torch_token_mismatches"] > counts["tokens"] * 0.001
    ):
        raise ValueError("encoder verification failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "model", "dictionary", "core"):
        p.add_argument(name, type=Path)
    p.add_argument("--vocabs", type=Path, default=Path("vocabs"))
    p.add_argument("--samples", type=int, default=4096)
    verify(p.parse_args())
