"""Cache pinned assets for the reference trainer."""
import json
from pathlib import Path
import sys

from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fetch import check


def verified_bert(root):
    """The upstream encoder resolves its hard-coded BERT name in the working directory."""
    folder = (root / "bert").resolve(strict=True)
    assets = json.loads((HERE.parent / "assets.json").read_text())
    expected = {Path(item["path"]).name: item["sha256"] for item in assets
                if item["path"].startswith("bert/")}
    for name, digest in expected.items():
        if name != "model.safetensors":
            check(folder / name, digest)
    extra = {p.name for p in folder.iterdir() if not p.name.startswith(".")} - expected.keys()
    if extra:
        raise ValueError(f"Unverified BERT files in {folder}: {sorted(extra)}")
    if Path("bert-base-uncased").resolve() != folder:
        raise ValueError(f"Run training/prepare.py from the repository root. bert-base-uncased must point to {folder}")
    return folder


if __name__ == "__main__":
    root = Path(sys.argv[1])
    row = json.loads((HERE / "flickr.json").read_text())
    hf_hub_download(row["source"], Path(row["path"]).name, revision=row["revision"],
                    repo_type="dataset", local_dir=root / "flickr")
    check(root / row["path"], row["sha256"])
    alias = Path("bert-base-uncased")
    if not alias.exists() and not alias.is_symlink():
        alias.symlink_to((root / "bert").resolve(strict=True), target_is_directory=True)
    verified_bert(root)
