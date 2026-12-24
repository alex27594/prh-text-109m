"""Verify local checkpoint hashes, pooling and causal attention on CPU."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from encode import encode, load

ROOT = Path(__file__).resolve().parent / "results"
CASES = ["A running dog.", "Two boats near the river.", "a long sentence " * 25, ""]


@torch.inference_mode()
def check(folder, arm, all_epochs):
    for entry in json.loads((ROOT / "weights.json").read_text()):
        if entry["method"] != arm or (entry["epoch"] != 90 and not all_epochs):
            continue
        file = folder / Path(entry["path"]).relative_to(arm)
        with file.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
                raise ValueError(f"Wrong weights for {arm} at epoch {entry['epoch']}")
    pair = load(folder)
    model, tokenizer = pair
    assert sum(p.numel() for p in model.parameters()) == 108891648
    assert model.config.is_decoder == (arm == "N")
    expected = load_file(ROOT / f"{arm}-vectors.safetensors")
    tok = tokenizer(CASES, padding="max_length", truncation=True, max_length=64, return_tensors="pt")
    hidden = model(**tok).last_hidden_state
    errors = {}
    for name, output in (("first", hidden[:, 0]), ("mean", encode(pair, CASES, mean=True)),
                         ("native", encode(pair, CASES))):
        key = ("mean" if arm == "N" else "first") if name == "native" else name
        assert output.shape == (len(CASES), 768) and torch.isfinite(output).all()
        errors[name] = (expected[key]-output).abs().max().item()
    if arm == "N":
        ids = torch.tensor([[101, 1037, 3899, 102], [101, 1037, 4937, 102]])
        h = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).last_hidden_state
        errors["prefix"] = (h[0, :2] - h[1, :2]).abs().max().item()
        assert not torch.equal(h[0, 2:], h[1, 2:])
    if max(errors.values()) > 1e-4:
        raise ValueError(errors)
    print(arm, errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("arm", choices=["G", "B", "N"])
    parser.add_argument("--all-epochs", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    check(args.model, args.arm, args.all_epochs)
