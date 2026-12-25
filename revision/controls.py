"""Follow-up controls. No change to the validation-selected balancing configuration."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import ROOT, OUT, MODELS, DOMAINS, read, load, sha, R, MAIN
from replay import Residual, project, refine, fusion, ranks
from balance import metric, compare, balance, DEV, get_scores, objective
import numpy as np
import torch

LOCK = "d6779cdfa9d8b7480e8512b541f86e5b17f00373bddcef93007716680d3833dd"


def skew(x, y, ids, seed):
    # One random caption for half the images, all captions for the rest. Same inputs for both scorers.
    g = np.random.default_rng(seed)
    group = g.permutation(len(x))[: len(x) // 2]
    ix = g.permutation(len(y))
    _, first = np.unique(ids.numpy()[ix], return_index=True)
    keep = ~np.isin(ids.numpy(), group)
    keep[ix[first]] = True
    assert (np.bincount(ids.numpy()[keep])[group] == 1).all()
    return x @ y[keep].T, ids[keep], group


def rates(device):
    key = "coco_val_clip-vit-b32"
    d = load(ROOT / "features" / (key + ".pt"))
    x, y, ids = d["image_features"], d["text_features"], d["image_ids"]
    cp = load(
        ROOT / "projectors/clip-vit-b32_e3_lr0.0001_tau0.07_b32_seed42_zero_epoch2.pt"
    )
    records = []
    assert d["metadata"]["split"] == "val"
    for lr in [0.0, 1e-5, 1e-4, 1e-3]:
        net = Residual(x.shape[1])
        net.load_state_dict(cp["state_dict"])
        net.to(device)
        if lr:
            net = refine(net, x, y, rate=lr)
        scores = project(net, x, y)
        m = metric(ranks(fusion(scores), ids))
        records.append(
            {
                "lr": lr,
                "fused": m,
                "balanced": metric(ranks(balance(scores, 4, 10), ids)),
            }
        )
    winner = max(records, key=lambda a: objective(a["fused"]))["lr"]
    print("validation", winner, records, flush=True)
    info = {
        "winner": winner,
        "data": key,
        "grid": records,
        "criterion": "Mean of fused validation I2T and T2I R@1. Includes zero (skip).",
    }
    (OUT / "target_rate.json").write_text(json.dumps(info, indent=2) + "\n")


def controls(device):
    assert sha(DEV) == LOCK
    conf = read(DEV)["winner"]
    rate = read(OUT / "target_rate.json")["winner"]
    dest = OUT / "controls"
    dest.mkdir(exist_ok=True)
    for model in MODELS:
        for ds in DOMAINS:
            stem = ds + "_test_" + model
            d = load(ROOT / "features" / (stem + ".pt"))
            x, y, ids = d["image_features"], d["text_features"], d["image_ids"]
            out = {
                "model": model,
                "dataset": ds,
                "skew": [],
                "paired": [],
                "lock": LOCK,
                "target_lr": rate,
            }
            traces = {}
            for seed in (42, 43, 44):
                scores, lab, group = skew(x, y, ids, seed)
                f = fusion(scores)
                a = ranks(f, lab)
                b = ranks(get_scores(scores, f, conf), lab)
                mask = np.isin(np.arange(len(x)), group)
                delta = (b[0] == 0).astype(float) - (a[0] == 0)
                out["skew"].append(
                    {
                        "seed": seed,
                        "texts": len(lab),
                        "fusion": metric(a),
                        "balanced": metric(b),
                        "single_delta": 100 * delta[mask].mean(),
                        "multi_delta": 100 * delta[~mask].mean(),
                    }
                )
                del f, scores
            with np.load(OUT / "balance" / (stem + "_same.npz")) as cache:
                ref = cache["balanced_i2t"], cache["balanced_t2i"]
            for seed in (42, 43, 44):
                name = stem + "_seed" + str(seed)
                test = read(R / MAIN / (name + ".json"))
                p = ROOT / "projectors" / Path(test["config"]["projector"]).name
                state = load(p)["state_dict"]
                net = Residual(x.size(1))
                net.load_state_dict(state)
                net.to(device)
                item = {"seed": seed}
                for key, lr in [("source", 0.0), ("full", 0.001), ("dev_rate", rate)]:
                    if key == "dev_rate" and lr in [0.0, 0.001]:
                        item[key] = item["source" if not lr else "full"]
                        continue
                    if lr:
                        net.load_state_dict(state)
                        net = refine(net, x, y, rate=lr)
                    s = project(net, x, y)
                    pair = ranks(get_scores(s, None, conf), ids)
                    item[key] = {
                        "metrics": metric(pair),
                        "delta": compare(pair, ref, ids.numpy()),
                    }
                    if key != "source":
                        item[key]["fused"] = metric(ranks(fusion(s), ids))
                    (
                        traces[str(seed) + "_" + key + "_i2t"],
                        traces[str(seed) + "_" + key + "_t2i"],
                    ) = pair
                    del s
                out["paired"].append(item)
            np.savez_compressed(dest / (stem + ".npz"), **traces)
            (dest / (stem + ".json")).write_text(json.dumps(out, indent=2) + "\n")
            print(stem, "done", flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("stage", choices=["dev", "test"])
    args.add_argument(
        "--device", default="mps" if torch.backends.mps.is_available() else "cpu"
    )
    a = args.parse_args()
    torch.set_num_threads(6)
    if a.stage == "dev":
        rates(a.device)
    else:
        controls(a.device)
