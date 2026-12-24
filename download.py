"""Download a single snapshot from a model repository and verify it."""
import argparse
import json
from pathlib import Path

from huggingface_hub import hf_hub_download, model_info

from fetch import HERE, check


def download(repo, arm, root, epoch, revision):
    rows = json.loads((HERE / "results/weights.json").read_text())
    row = next((r for r in rows if r["method"] == arm and r["epoch"] == epoch), None)
    if row is None:
        raise ValueError(f"No snapshot at {arm} epoch {epoch}")
    commit = model_info(repo, revision=revision).sha
    weights = Path(row["path"]).relative_to(arm)
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "vocab.txt", str(weights)):
        hf_hub_download(repo, name, revision=commit, local_dir=root)
    check(root / weights, row["sha256"])
    for item in json.loads((HERE / "assets.json").read_text()):
        path = Path(item["path"])
        if path.parent == Path("bert") and path.name in ("tokenizer.json", "tokenizer_config.json", "vocab.txt"):
            check(root / path.name, item["sha256"])
    check(root / "config.json", row["config_sha256"])
    print(repo, commit, root, epoch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo")
    parser.add_argument("arm", choices=["G", "B", "N"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--epoch", type=int, default=90)
    parser.add_argument("--revision")
    args = parser.parse_args()
    download(args.repo, args.arm, args.output, args.epoch, args.revision)
