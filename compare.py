"""Compare by logged training cost or by saved epochs. Rebuild both plots."""
import csv
import json
from pathlib import Path

from training.budget_math import choose, compare, wit_assets_sha256

OUT = Path(__file__).resolve().parent / "results"
METHODS = "GNB"


def read():
    data = {a: [] for a in METHODS}
    with (OUT / "trajectory.csv").open() as f:
        for row in csv.DictReader(f):
            arm = row.pop("method")
            data[arm].append({k: (int(v) if v.isdigit() else float(v)) for k, v in row.items() if v})
    for rows in data.values():
        assert rows[-1]["step"] == 439380
        assert [r["step"] for r in rows if r["step"] % 4882 == 0] == [i*4882 for i in range(1, 91)]
        assert all(r["rows"] == r["step"]*2048 for r in rows)
    return data


def report(data):
    draws = json.loads((OUT / "subsets.json").read_text())
    reference = json.loads((OUT / "reference.json").read_text())
    expected = wit_assets_sha256()
    if any(reference[a]["wit_assets_sha256"] != expected for a in METHODS):
        raise ValueError("WIT assets differ from the published reference")
    result = {}
    for name, fraction in (("half", .5), ("T", 1), ("final", None)):
        if fraction:
            point = choose(data, fraction)
            assert point["comparable"]
            epochs = {a: [r for r in rows if r["step"] % 4882 == 0] for a, rows in data.items()}
            point["saved_epochs"] = choose(epochs, fraction)
        else:
            point = {"selected": {a: rows[-1] for a, rows in data.items()}}
        scores = {}
        for a, row in point["selected"].items():
            scores[a] = {"seed": row["seed"],
                         "wit_assets_sha256": reference[a]["wit_assets_sha256"],
                         "wit/baseline_ok": reference[a]["reference_ok"],
                         "wit/mknn": row["mknn"], "wit/last_mknn": row["last_mknn"],
                         "draws": draws[f'{a}-{row["step"]}']}
        point["paired"] = compare(scores)
        result[name] = point
    (OUT / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def plot(data):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.35), sharey=True)
    colors = {"G": "#007360", "B": "#994604", "N": "#4149A1"}
    for ax, field, unit, limit, label in zip(axes, ["rows", "gpu_hours"], [1e6, 1], [940, 430],
                                             ["Row presentations (millions)", "Training GPU hours"]):
        ax.set(xlabel=label, xlim=(0, limit), ylim=(0, .20))
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="both", length=0, pad=6)
        ax.grid(axis="y", color="#d9dfe4", linewidth=.65)
        if field == "gpu_hours":
            t = min(rows[-1][field] for rows in data.values())
            ax.axvline(t, linewidth=1, linestyle="--", color="#697078")
            ax.text(t + 5, .011, f"T = {t:.1f}", color="#515963", fontsize=9)
        for a, rows in data.items():
            series = [r for r in rows if "mknn" in r]
            x, y = [r[field]/unit for r in series], [r["mknn"] for r in series]
            ax.plot(x, y, lw=.7, alpha=.36, color=colors[a])
            anchors = [r for r in series if r["step"] % 4882 == 0]
            ax.scatter([r[field]/unit for r in anchors], [r["mknn"] for r in anchors],
                       s=15, color=colors[a], zorder=4)
            ax.annotate(a, (x[-1], y[-1]), (5, 0), textcoords="offset points",
                        color=colors[a], va="center", fontweight="bold")
    axes[0].set_ylabel("WIT-1024 mutual 10-NN")
    fig.tight_layout(pad=1.4)
    fig.savefig(OUT / "curves.png", dpi=185)


if __name__ == "__main__":
    curves = read()
    report(curves)
    plot(curves)
