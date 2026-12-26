"""Create and verify a Phono ZIP (method 93). Requires Python 3.14+."""

import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path


def build(root: Path, destination: Path):
    manifest = root / "manifest.json"
    if manifest.is_symlink():
        raise ValueError("linked manifest")
    data = manifest.read_bytes()
    info = json.loads(data)
    kind = info["kind"]
    if (kind, info["format_version"]) not in (("model", "3.0"), ("dictionary", "1.0")):
        raise ValueError("package format")
    if (
        not re.fullmatch("[a-z0-9-]+", info["id"])
        or type(info["revision"]) != int
        or info["revision"] < 1
    ):
        raise ValueError("package identity")
    files = {"manifest.json": (len(data), hashlib.sha256(data).hexdigest())}
    for f in info["files"]:
        name = f["path"]
        if (
            name in files
            or not re.fullmatch(
                "[a-z0-9_-][a-z0-9_.-]*(/[a-z0-9_-][a-z0-9_.-]*)*", name
            )
            or any(p.endswith(".") for p in name.split("/"))
        ):
            raise ValueError("invalid path")
        files[name] = (f["size"], f["sha256"])
    for p in root.rglob("*"):
        if p.is_symlink() or not (
            p.is_dir() or (p.is_file() and p.relative_to(root).as_posix() in files)
        ):
            raise ValueError("unexpected member")
    target = (
        destination
        / f"phono-{'dict' if kind == 'dictionary' else 'model'}-{info['id']}-{info['revision']}.zip"
    )
    with target.open("xb") as stream:
        try:
            with zipfile.ZipFile(
                stream, "w", compression=zipfile.ZIP_ZSTANDARD, compresslevel=3
            ) as z:
                z.writestr("manifest.json", data, compress_type=zipfile.ZIP_STORED)
                for name in sorted(files.keys() - {"manifest.json"}):
                    z.write(root / name, name)
            stream.close()
            with zipfile.ZipFile(target) as z:
                for name, (size, digest) in files.items():
                    with z.open(name) as f:
                        if (
                            z.getinfo(name).file_size != size
                            or hashlib.file_digest(f, "sha256").hexdigest() != digest
                        ):
                            raise ValueError(f"content mismatch: {name}")
        except BaseException:
            stream.close()
            target.unlink()
            raise
    with target.open("rb") as stream:
        return {
            "path": target.name,
            "size": target.stat().st_size,
            "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
            "kind": kind,
            "id": info["id"],
            "revision": info["revision"],
            "format_version": info["format_version"],
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.directory, args.destination)))
