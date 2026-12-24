"""Dense matmul FLOPs for one forward + backward. One FMA counts as two."""
import hashlib
import json
from math import isfinite, sqrt
from pathlib import Path
from statistics import stdev

EPOCHS = {1, 2, 3, 5, 10, 25, 50, 75, 90}


def wit_assets_sha256():
    """Identify the public WIT inputs in manifest order."""
    manifest = Path(__file__).resolve().parents[1] / "assets.json"
    files = [r for r in json.loads(manifest.read_text())
             if r["path"].startswith(("bert/", "dino/", "wit/"))]
    return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def train_flops(length, width, intermediate, layers, *, vocab=0, projector=0, slices=0):
    # One padded encoder input. Dense attention also for the causal reference.
    attention = 4 * length * length * width
    linear = 2 * length * (4 * width**2 + 2 * intermediate * width)
    encoder = 3 * layers * (linear + attention)
    # The last position has no next-token logits. Fixed random directions have
    # no weight gradient. "projector" is sum(in_features * out_features).
    return encoder + 6 * ((length - 1) * width * vocab + projector) + 4 * slices


def choose(runs, fraction, axis="gpu_hours"):
    """Choose by cost alone, before opening any scores."""
    if set(runs) != {"G", "B", "N"} or not 0 < fraction <= 1:
        raise ValueError("Expected G/B/N and a positive fraction up to one")
    for rows in runs.values():
        if not rows or any(not isfinite(x[axis]) or x[axis] <= 0 for x in rows) or any(
                a[axis] >= b[axis] for a, b in zip(rows, rows[1:])):
            raise ValueError("Need increasing, positive costs on the retained trajectory")
    limit = fraction * min(rows[-1][axis] for rows in runs.values())
    selected, shortfalls = {}, {}
    for arm, rows in runs.items():
        selected[arm] = max((x for x in rows if x[axis] <= limit),
                            key=lambda x: x[axis], default=None)
        cost = selected[arm][axis] if selected[arm] else 0
        shortfalls[arm] = 100 * (limit - cost) / limit
    return dict(axis=axis, limit=limit, selected=selected, shortfall_pct=shortfalls,
                comparable=max(shortfalls.values()) <= 10 + 1e-10)


def compare(scores):
    """Paired intervals conditional on the selected layers, at one seed."""
    if set(scores) != {"G", "B", "N"} or not all(s["wit/baseline_ok"] for s in scores.values()):
        raise ValueError("Need three methods with verified WIT reference")
    if len({(s["wit_assets_sha256"], s["seed"]) for s in scores.values()}) != 1:
        raise ValueError("Mismatched WIT assets or training seed")
    result = {}
    for a, b in (("G", "N"), ("G", "B"), ("N", "B")):
        x, y = scores[a], scores[b]
        if len(x["draws"]) != 200 or len(y["draws"]) != 200:
            raise ValueError("Need all 200 paired subsets")
        diff = x["wit/mknn"] - y["wit/mknn"]
        last = x["wit/last_mknn"] - y["wit/last_mknn"]
        radius = 1.96 * stdev(i-j for i, j in zip(x["draws"], y["draws"])) * sqrt(800 / 224)
        result[a + "-" + b] = dict(delta=diff, ci95=[diff-radius, diff+radius],
                                    last_delta=last, same_sign=last*diff > 0,
                                    excludes_zero=abs(diff) > radius)
    return result
