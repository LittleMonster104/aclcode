"""Exploratory follow-up: relax image scaling. Select by simulated imbalance on a separate development model."""

from pathlib import Path
import sys
import json
import argparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from audit import ROOT, OUT, MODELS, DOMAINS, load, read, sha
from replay import ranks, fusion
from controls import skew
from balance import metric, objective, balance

CHOICE = OUT / "relaxation.json"
DIR = OUT / "relax"


def relaxed(s, alpha):
    # The first row-only pass is retained as a reference, not the final marginal.
    n, m = s.shape
    z = s.double()
    z = (z - z.mean()) / z.std(unbiased=False).clamp_min(1e-12)
    kernel = (4 * z).exp()
    v = z.new_ones(m)
    prior = (m / n) / (kernel @ v)
    for _ in range(10):
        exact = (m / n) / (kernel @ v)
        u = prior.pow(1 - alpha) * exact.pow(alpha)
        v = 1 / (kernel.T @ u)
    return z + (u.log()[:, None] + v.log()) / 4


def gallery(key):
    d = load(ROOT / "features" / (key + ".pt"))
    return d["image_features"], d["text_features"], d["image_ids"]


def dev():
    key = "coco_val_siglip-base"
    x, y, ids = gallery(key)
    s = x @ y.T
    assert torch.allclose(relaxed(s, 1), balance(s, 4, 10)) and torch.allclose(
        relaxed(s, 0), balance(s, 4, 1)
    )
    pool, owners, _ = skew(x, y, ids, 2027)
    rows = []
    for a in (0.0, 0.5, 0.75, 0.9, 0.95, 1.0):
        orig = metric(ranks(relaxed(s, a), ids))
        stress = metric(ranks(relaxed(pool, a), owners))
        score = (objective(orig) + objective(stress)) / 2
        rows.append(dict(alpha=a, full=orig, skew=stress, objective=score))
    win = max(rows, key=lambda row: (row["objective"], row["alpha"]))["alpha"]
    obj = dict(key=key, skew_seed=2027, grid=rows, alpha=win)
    if CHOICE.exists() and obj != read(CHOICE):
        raise ValueError("Selection changed")
    CHOICE.write_text(json.dumps(obj, indent=2) + "\n")
    print(win, [(z["alpha"], z["objective"]) for z in rows])


def evaluate():
    DIR.mkdir(exist_ok=True)
    a = read(CHOICE)["alpha"]
    # New random masks are not the three run indices used in the original stress test.
    for ds, split, models in [(d, "test", MODELS) for d in DOMAINS] + [
        ("flickr30k", "val", MODELS[::2])
    ]:
        for model in models:
            key = ds + "_" + split + "_" + model
            x, y, ids = gallery(key)
            data = {
                "key": key,
                "alpha": a,
                "selection_sha256": sha(CHOICE),
                "pools": [],
            }
            for seed in (None, 101, 102, 103):
                s, lab = (x @ y.T, ids) if seed is None else skew(x, y, ids, seed)[:2]
                row = {
                    "seed": seed,
                    "fusion": metric(ranks(fusion(s), lab)),
                    "balanced": metric(ranks(balance(s, 4, 10), lab)),
                    "relaxed": metric(ranks(relaxed(s, a), lab)),
                }
                data["pools"].append(row)
            (DIR / (key + ".json")).write_text(json.dumps(data, indent=2) + "\n")
            print(key, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(6)
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["dev", "evaluate"])
    args = ap.parse_args()
    if args.stage == "dev":
        dev()
    else:
        evaluate()
