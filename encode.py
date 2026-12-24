"""Load a frozen text encoder from a local model directory."""
import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer, BertConfig, BertModel


def load(folder, epoch=90, reference=False):
    folder = Path(folder)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    config = BertConfig.from_pretrained(folder, local_files_only=True)
    model = BertModel(config, add_pooling_layer=False)
    path = folder if epoch == 90 else folder / "epochs" / f"{epoch:02d}"
    state = load_file(path / "model.safetensors")
    if reference:
        state = {k[5:].replace(".gamma", ".weight").replace(".beta", ".bias"): v
                 for k, v in state.items() if k.startswith("bert.") and not k.startswith("bert.pooler.")}
    model.load_state_dict(state, strict=True)
    return model.eval(), tokenizer


@torch.inference_mode()
def features(pair, texts, length=64, layers=False, batch=32):
    model, tokenizer = pair
    pieces, first = [], []
    for i in range(0, len(texts), batch):
        tokens = tokenizer(texts[i:i+batch], padding=True, max_length=length,
                           truncation=True, return_tensors="pt")
        out = model(**tokens, output_hidden_states=layers,
                    **({"use_cache": False} if model.config.is_decoder else {}))
        mask = tokens.attention_mask.unsqueeze(-1)
        states = out.hidden_states if layers else (out.last_hidden_state,)
        pieces.append(torch.stack([(h * mask).sum(1) / mask.sum(1) for h in states]))
        first.append(out.last_hidden_state[:, 0].clone())
    return torch.cat(pieces, dim=1), torch.cat(first)


def encode(pair, texts, mean=False):
    pooled, cls = features(pair, texts)
    return pooled[-1] if mean or pair[0].config.is_decoder else cls


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("texts", nargs="+")
    parser.add_argument("--epoch", type=int, default=90)
    parser.add_argument("--mean", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("embeddings.npy"))
    args = parser.parse_args()
    import numpy as np
    torch.set_num_threads(4)
    result = encode(load(args.model, args.epoch), args.texts, args.mean)
    assert torch.isfinite(result).all()
    np.save(args.out, result.numpy())
    print(tuple(result.shape), args.out)
