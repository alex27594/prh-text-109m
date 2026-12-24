"""CPU evaluation on WIT-1024 and STS-B test, with a local image cache."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from scipy.stats import spearmanr

from encode import features, load
from fetch import HERE, obtain


def image_cache(root):
    import timm
    import torchvision
    import PIL
    key = hashlib.sha256()
    for name in ("assets.json", "images.py"):
        key.update((HERE / name).read_bytes())
    for lib in (torch, torchvision, timm, PIL):
        key.update(lib.__version__.encode())
    path = root / (key.hexdigest() + ".safetensors")
    if not path.exists():
        from images import extract
        extract(root, path, "cpu")
    image = load_file(path)["blocks"]
    assert image.shape == (12, 1024, 768) and torch.isfinite(image).all()
    return image


def matrices(layers):
    # U-centering the off-diagonal Gram matrix yields unbiased linear CKA
    # after normalization. Its common HSIC factor cancels in the ratio.
    masks, grams = [], []
    for x in layers:
        t = torch.quantile(x.abs().flatten(), 0.95)
        x = F.normalize(x.clamp(-t, t))
        y = F.normalize(x)
        scores = (y @ y.T).fill_diagonal_(-torch.inf)
        masks.append(torch.zeros_like(scores).scatter_(1, scores.topk(10).indices, 1).flatten())
        gram = (x.double() @ x.double().T).fill_diagonal_(0)
        n = len(x)
        sums = gram.sum(1) / (n - 2)
        centered = gram - sums[:, None] - sums[None, :] + sums.sum() / (n - 1)
        grams.append(F.normalize(centered.fill_diagonal_(0).flatten(), dim=0))
    return torch.stack(masks), torch.stack(grams)


def score(image, text):
    a, b = matrices(image), matrices(text)
    out = {}
    for key, matrix in (("mknn", (a[0] @ b[0].T) / (10 * image.shape[1])),
                        ("cka", a[1] @ b[1].T)):
        i, j = divmod(int(matrix.argmax()), len(text))
        out[key] = float(matrix[i, j])
        out[key + "_image_block"] = i + 1
        out[key + "_text_state"] = j
        out["last_" + key] = float(matrix[-1, -1])
    return out


def sts(pair, root, reference):
    data = pq.read_table(root / "stsb/data/test-00000-of-00001.parquet").to_pydict()
    assert len(data["score"]) == 1379
    mean, cls = features(pair, data["sentence1"] + data["sentence2"], 77 if reference else 64)

    def rho(x):
        a, b = (x - x.mean(0)).chunk(2)
        return float(spearmanr(F.cosine_similarity(a, b).numpy(), data["score"]).statistic)

    native = mean[-1] if reference or pair[0].config.is_decoder else cls
    return dict(native=rho(native), mean=rho(mean[-1]))


@torch.inference_mode()
def evaluate(args):
    started = time.monotonic()
    obtain(args.data, offline=args.offline)
    image = image_cache(args.data)
    texts = [r[0] for p in sorted((args.data / "wit/data").glob("train-*.parquet"))
             for r in pq.read_table(p, columns=["text"])["text"].to_pylist()]
    assert len(texts) == 1024
    ref = args.model is None
    pair = load(args.data / "bert" if ref else args.model, args.epoch, ref)
    text, _ = features(pair, texts, 512 if ref else 64, layers=True, batch=8 if ref else 32)
    assert text.shape == (13, 1024, 768) and torch.isfinite(text).all()
    result = {"wit": score(image, text)}
    if args.overlap:
        hits = json.loads(args.overlap.read_text())
        exact = set(hits["exact"])
        for key, remove in (("without_exact", exact), ("without_either", exact | set(hits["prefix"]))):
            keep = [i for i in range(1024) if i not in remove]
            result[key] = dict(pairs=len(keep), **score(image[:, keep], text[:, keep]))
    if args.epoch == 90:
        result["stsb"] = sts(pair, args.data, ref)
    result["seconds"] = time.monotonic() - started
    result["peak_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.expected is not None and abs(result["wit"]["mknn"] - args.expected) > .003:
        raise ValueError("Outside WIT mKNN tolerance")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", type=Path, help="omit for the BERT reference")
    parser.add_argument("--data", type=Path, default=Path("assets"))
    parser.add_argument("--epoch", type=int, default=90)
    parser.add_argument("--expected", type=float)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--overlap", type=Path)
    torch.set_num_threads(4)
    evaluate(parser.parse_args())
