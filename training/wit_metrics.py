"""Pinned offline WIT evaluation."""
import hashlib
import json
import os
from pathlib import Path
import random
from contextlib import contextmanager

import numpy as np
import torch

from prh.metrics import _prh_prep, mutual_knn, unbiased_cka, prh_score

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ["EVAL_ASSETS"])


@contextmanager
def evaluation(device):
    # In particular, constructing the frozen encoders must not advance training RNG.
    before = random.getstate(), np.random.get_state(), torch.get_float32_matmul_precision()
    with torch.random.fork_rng(devices=[device.index]), torch.inference_mode(), torch.autocast("cuda", enabled=False):
        try:
            torch.set_float32_matmul_precision("highest")
            yield
        finally:
            random.setstate(before[0])
            np.random.set_state(before[1])
            torch.set_float32_matmul_precision(before[2])


def score(image, text, full):
    result = {}
    for stack in (image, text):
        values = torch.stack(stack if full else stack[-1:])
        if values.shape[1:] != (1024, 768) or not torch.isfinite(values).all() or not (
                values != values[:, :1]).flatten(1).any(1).all():
            raise ValueError("Missing, non-finite or constant WIT layer")
    a, b = _prh_prep(image[-1]), _prh_prep(text[-1])
    result["wit/last_mknn"] = mutual_knn(a, b)
    result["wit/last_cka"] = unbiased_cka(a, b)
    if full:
        assert len(image) == 12 and len(text) == 13
        for kind in ("mknn", "cka"):
            value, i, j = prh_score(image, text, metric=kind)
            result["wit/" + kind] = value
            result["wit/" + kind + "_image_block"] = i + 1
            result["wit/" + kind + "_text_state"] = j
    if not all(np.isfinite(x) for x in result.values()):
        raise ValueError("Invalid WIT score")
    return result


def encode(model, tokens, full):
    chunks = []
    for ids in tokens.split(64):
        mask = ids.ne(0)
        out = model(input_ids=ids, attention_mask=mask, output_hidden_states=full,
                    **({"use_cache": False} if model.config.is_decoder else {}))
        hs = out.hidden_states if full else (out.last_hidden_state,)
        w = mask.unsqueeze(-1).float()
        chunks.append([(h.float() * w).sum(1) / w.sum(1) for h in hs])
    return [torch.cat(parts) for parts in zip(*chunks)]


def build_reference(device):
    from images import image_layers
    from safetensors.torch import load_file
    from transformers import AutoTokenizer, BertConfig, BertModel

    assets = json.loads((ROOT / "assets.json").read_text())
    for item in assets:
        if item["path"].startswith("flickr/"):
            continue
        with (DATA / item["path"]).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == item["sha256"], item["path"]
    image, texts = image_layers(DATA, device)
    tok = AutoTokenizer.from_pretrained(str(DATA / "bert"), local_files_only=True)
    assert tok.pad_token_id == 0
    def tokenize(length):
        return tok(texts, padding="max_length", truncation=True, max_length=length,
                   return_tensors="pt").input_ids

    bert = BertModel(BertConfig.from_pretrained(str(DATA / "bert")), add_pooling_layer=False)
    weights = load_file(DATA / "bert/model.safetensors")
    state = {k[5:].replace(".gamma", ".weight").replace(".beta", ".bias"): v
             for k, v in weights.items() if k.startswith("bert.") and not k.startswith("bert.pooler.")}
    bert.load_state_dict(state, strict=True)
    base = encode(bert.eval().to(device), tokenize(512).to(device), True)
    baseline = score(image, base, True)
    print("WIT_BASELINE", json.dumps(baseline), flush=True)
    return {"images": [x.cpu() for x in image], "tokens": tokenize(64), "baseline": baseline}


class Wit:
    def __init__(self, device):
        with evaluation(device):
            key = hashlib.sha256((ROOT / "assets.json").read_bytes() +
                                 (ROOT / "images.py").read_bytes() +
                                 Path(__file__).read_bytes()).hexdigest()
            cache = DATA / ("wit-" + key + ".pt")
            if not cache.exists():
                result = build_reference(device)
                tmp = cache.with_suffix(f".{os.getpid()}.tmp")
                torch.save(result, tmp)
                tmp.replace(cache)
            else:
                result = torch.load(cache, map_location="cpu", weights_only=True)
            self.image = [x.to(device) for x in result["images"]]
            self.ids = result["tokens"].to(device)
            self.baseline = result["baseline"]
            self.ok = all(abs(self.baseline["wit/" + k] - expected) <= 0.003
                          for k, expected in (("mknn", 0.111), ("cka", 0.292)))
            print("WIT_REFERENCE", self.ok, self.baseline, flush=True)

    def measure(self, backbone, full, paired):
        if paired and not full:
            raise ValueError("Paired WIT estimates need a full layer search")
        bert = backbone.bert
        training = bert.training
        with evaluation(self.ids.device):
            try:
                text = encode(bert.eval(), self.ids, full)
                result = score(self.image, text, full)
                result["wit/baseline_ok"] = int(self.ok)
                draws = None
                if paired:
                    # Same 200 subsets for every method. Condition on each method's winning layers.
                    a = _prh_prep(self.image[result["wit/mknn_image_block"] - 1])
                    b = _prh_prep(text[result["wit/mknn_text_state"]])
                    rng = torch.Generator().manual_seed(0)
                    draws = []
                    for _ in range(200):
                        subset = torch.randperm(1024, generator=rng)[:800].to(a.device)
                        draws.append(mutual_knn(a[subset], b[subset]))
                return result, draws
            finally:
                bert.train(training)
