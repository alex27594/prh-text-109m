"""Export a trusted local training checkpoint or adapt public weights for the upstream evaluator."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import torch
from safetensors.torch import load_file, save_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="checkout of prh-proof")
    parser.add_argument("arm", choices=["G", "B", "N"])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--to-upstream", action="store_true")
    args = parser.parse_args()
    causal = args.arm == "N"
    path = args.folder / "model.safetensors"
    if args.to_upstream:
        # Only for evaluation. No head or training state is reconstructed.
        config = json.loads((args.folder / "config.json").read_text())
        if config.get("is_decoder") is not causal:
            parser.error(f"{args.arm} requires is_decoder={causal} in {args.folder}/config.json")
        prefix = "backbone.bert." if causal else "model.backbone.bert."
        weights = {prefix + k: v for k, v in load_file(path).items()}
        with args.checkpoint.open("xb") as f:
            torch.save({"hyper_parameters": {"modality": "text"}, "state_dict": weights}, f)
        return
    sys.path.insert(0, str(args.source.resolve()))
    from prh.models import TextEncoder
    if path.exists():
        raise FileExistsError(path)
    model = TextEncoder.from_checkpoint(args.checkpoint.resolve(strict=True), 0).eval()
    if model.causal is not causal or model.bert.config.is_decoder is not causal:
        parser.error(f"Checkpoint attention mode does not match {args.arm}")
    assert sum(x.numel() for x in model.bert.parameters()) == 108891648
    state = model.bert.state_dict()
    assert all(x.dtype == torch.float32 and torch.isfinite(x).all() for x in state.values())
    args.folder.mkdir(parents=True, exist_ok=True)
    model.bert.config._name_or_path = ""
    model.bert.config.architectures = ["BertModel"]
    model.bert.config.save_pretrained(args.folder)
    save_file(state, path, metadata={"format": "pt"})
    verify = load_file(path)
    assert state.keys() == verify.keys() and all(torch.equal(x, verify[k]) for k, x in state.items())
    if args.tokenizer:
        for name in ["vocab.txt", "tokenizer.json", "tokenizer_config.json"]:
            shutil.copyfile(args.tokenizer / name, args.folder / name)
    with path.open("rb") as f:
        print(hashlib.file_digest(f, "sha256").hexdigest(), path)


if __name__ == "__main__":
    main()
