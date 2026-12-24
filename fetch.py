"""Fetch or verify one pinned evaluation set or the training corpus."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def check(path, digest):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {path}")


def obtain(root, corpus=False, offline=False):
    if corpus:
        spec = json.loads((HERE / "manifest.json").read_text())
        assets = [dict(row, source=spec["repository"], revision=spec["revision"]) for row in spec["files"]]
    else:
        assets = json.loads((HERE / "assets.json").read_text())
    for row in assets:
        path = root / row["path"]
        if not path.exists() and not offline:
            from huggingface_hub import hf_hub_download
            data = corpus or row["path"].startswith(("wit/", "stsb/", "flickr/"))
            subdir, name = ("", row["path"]) if corpus else row["path"].split("/", 1)
            hf_hub_download(row["source"], name, repo_type="dataset" if data else "model",
                            revision=row["revision"], local_dir=root / subdir)
        check(path, row["sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--corpus", action="store_true", help="527 GB of training shards")
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    obtain(args.root, args.corpus, args.offline)
