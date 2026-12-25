"""Regenerate the new paper tables, check result dependencies, and export precise rows."""

import csv
import json
import hashlib
from pathlib import Path
from collections import defaultdict
from statistics import mean
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
TABLES = HERE.parent / "paper/tables"
MODELS = {
    "clip-vit-b32": "B/32",
    "clip-vit-l14": "L/14",
    "siglip-base": "Base",
    "siglip-so400m": "SO400M",
}
DOMAINS = {
    "coco": "COCO",
    "rsitmd": "RSITMD",
    "educational": "Edu",
    "flickr30k": "Flickr",
}
DR = ["i2t", "t2i"]
rows = defaultdict(list)
raw = []
stress = []
measure = []


def read(p):
    return json.loads((RES / p).read_text())


def sha(p):
    return hashlib.sha256((RES / p).read_bytes()).hexdigest()


def row(name, *cols):
    rows[name].append(" & ".join(cols) + r" \\")


def fmt(x):
    return f"{x:.2f}"


def ci(x):
    return f"$[{x[1]:.2f},{x[2]:.2f}]$"


def change(x):
    return f"${x:+.2f}$"


def array(r):
    return np.array([r[d] for d in DR])


def summary():
    winner = read("selection.json")["winner"]
    assert winner == {"input": "cosine", "beta": 4, "steps": 10}
    for ds, domain in DOMAINS.items():
        if ds != "coco":
            for name in ["countstress"] + (
                ["balance", "robustness", "alternatives"] if ds != "flickr30k" else []
            ):
                rows[name].append(r"\midrule")
        for model, short in MODELS.items():
            if ds == "flickr30k" and model not in ["clip-vit-b32", "siglip-base"]:
                continue
            key = ds + ("_val_" if ds == "flickr30k" else "_test_") + model
            tag = [domain if model == "clip-vit-b32" else "", short]
            c = read("counts/" + key + ".json")
            assert [q["seed"] for q in c] == [101, 102, 103]
            delta = np.mean(
                [
                    [
                        array(q[mode]["balanced"])[:, 0]
                        - array(q[mode]["fusion"])[:, 0]
                        for mode in ["even", "skew"]
                    ]
                    for q in c
                ],
                axis=0,
            )
            stress.append(delta)
            row(
                "countstress",
                *tag,
                *(change(v) for v in delta.ravel()),
                *(
                    change(mean(q["t2i_delta_" + g] for q in c))
                    for g in ["single", "multi"]
                ),
            )
            if ds == "flickr30k":
                continue
            same, half = [
                read(f"balance/{key}_{mode}.json") for mode in ["same", "half"]
            ]
            assert all(
                x["selection_sha256"] == sha("selection.json") and x["config"] == winner
                for x in [same, half]
            )
            a = same["results"]
            b = a["balanced"]
            h = half["results"]["balanced"]
            ctrl = read("controls/" + key + ".json")
            assert (
                ctrl["lock"] == sha("selection.json")
                and ctrl["target_lr"] == read("target_rate.json")["winner"]
            )
            pair = ctrl["paired"]
            entries = {k: array(v["metrics"]) for k, v in a.items()}
            for name in ("source", "full", "dev_rate"):
                entries["B+" + name] = np.mean(
                    [array(q[name]["metrics"]) for q in pair], axis=0
                )
                if name != "source":
                    entries["F+" + name] = np.mean(
                        [array(q[name]["fused"]) for q in pair], axis=0
                    )
            for method, v in entries.items():
                raw.append([ds, model, method, *v.ravel()])
            measure.append(entries)
            row(
                "balance",
                *tag,
                *(
                    fmt(entries[method][i, 0])
                    for i in [0, 1]
                    for method in ["fusion", "csls10", "dual", "one", "balanced"]
                ),
            )
            row(
                "robustness",
                *tag,
                *(
                    p
                    for d in DR
                    for p in (change(b["vs_fusion"][d][0]), ci(b["vs_fusion"][d]))
                ),
                change(b["expected_i2t"] - a["fusion"]["expected_i2t"]),
                *(change(h["vs_fusion"][d][0]) for d in DR),
            )
            row(
                "alternatives",
                *tag,
                *(
                    fmt(entries[method][i, 0])
                    for i in [0, 1]
                    for method in ["balanced", "B+source", "B+full", "B+dev_rate"]
                ),
            )
            with np.load(RES / "balance" / (key + "_same.npz")) as ranks:
                for method in a:
                    for i, dr in enumerate(DR):
                        rr = ranks[method + "_" + dr]
                        np.testing.assert_allclose(
                            entries[method][i],
                            [100 * np.mean(rr < k) for k in (1, 5, 10)],
                        )
    labels = {
        "cosine": "Cosine",
        "fusion": "Fusion",
        "csls10": "CSLS",
        "dual": "Softmax product",
        "one": "One round",
        "balanced": "Ten rounds",
        "B+source": "Ten + S",
        "B+full": "Ten + ST",
        "B+dev_rate": "Ten + ST (low LR)",
        "F+full": "Fusion + ST",
        "F+dev_rate": "Fusion + ST (low LR)",
    }
    for m in labels:
        means = np.mean([q[m] for q in measure], axis=0)
        row("macro", labels[m], *(fmt(v) for v in means.ravel()))
        print(labels[m], means[:, 0].round(3))
    for name, data in rows.items():
        (TABLES / (name + ".tex")).write_text("\n".join(data) + "\n")
    with (RES / "full_pool.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "dataset",
                "model",
                "method",
                "I2T R1",
                "I2T R5",
                "I2T R10",
                "T2I R1",
                "T2I R5",
                "T2I R10",
            ]
        )
        w.writerows(raw)
    print("Matched counts (even, skew) x (I2T,T2I):", np.mean(stress[:12], axis=0))
    for start in [0, 4, 8, 12]:
        print(start, np.mean(stress[start : start + 4], axis=0))
    for name in ["net", "refinement", "interaction"]:
        z = np.array(
            [[q[name] for q in read(p)] for p in sorted((RES / "seeds").glob("*.json"))]
        )
        print(
            name,
            "negative",
            sum(z[:, :, 2].max(1) < 0),
            "positive",
            sum(z[:, :, 1].min(1) > 0),
        )


if __name__ == "__main__":
    summary()
