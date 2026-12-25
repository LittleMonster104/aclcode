"""Cross the pre-update projector and the producer of fixed pseudo-pairs.
Run 'train' with the original caches; 'report' only needs the numerical archive.
"""

import argparse
import copy
import json
import math
from pathlib import Path
import sys
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import OUT, ROOT, MAIN, R, DOMAINS, MODELS, load, read, sha, draw_diff
from replay import Residual, fusion, ranks, project
import numpy as np
import torch
from torch.nn import functional as F

SEEDS = (42, 43, 44)
DEST = OUT / "crossed"
KEYS = ("00", "01", "10", "11")
TABLES = Path(__file__).resolve().parents[1] / "paper/tables"


def choose(score):
    confidence, labels = score.max(1)
    sel = confidence.argsort(descending=True)[: math.ceil(len(score) / 10)]
    return sel, labels[sel]


def update(start, x, y, pairs, seed, rate=0.001):
    net = copy.deepcopy(start).train()
    device = next(net.parameters()).device
    x, y = x.to(device), y.to(device)
    images, labels = [v.to(device) for v in pairs]
    torch.manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=rate)
    for block in torch.randperm(len(images)).split(32):
        b = block.to(device)
        logits = (net(x[images[b]]) @ net(y).T) / 0.07
        loss = F.cross_entropy(logits, labels[b])
        if not torch.isfinite(loss):
            raise ValueError("nonfinite objective")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net.eval()


def train():
    DEST.mkdir(exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    for domain in DOMAINS:
        for model in MODELS:
            key = domain + "_test_" + model
            p = ROOT / "features" / (key + ".pt")
            assert sha(p) == read(OUT / "features.json")[p.name]["sha256"]
            data = load(p)
            x, y = data["image_features"], data["text_features"]
            ids = data["image_ids"]
            store = {}
            meta = []
            for seed in SEEDS:
                cp = (
                    ROOT
                    / "projectors"
                    / Path(
                        read(R / MAIN / f"{key}_seed{seed}.json")["config"]["projector"]
                    ).name
                )
                ref = read(OUT / "replay" / f"{key}_seed{seed}_same.json")
                assert sha(cp) == ref["sha256"]
                torch.manual_seed(seed)
                nets = [Residual(x.size(1)).to(device), Residual(x.size(1)).to(device)]
                nets[1].load_state_dict(load(cp)["state_dict"])
                selected = []

                def keep(tag, scores):
                    for direction, v in zip(("i", "t"), ranks(fusion(scores), ids)):
                        store[f"{seed}_{tag}_{direction}"] = v.astype(np.int32)

                for i, net in enumerate(nets):
                    score = project(net, x, y)
                    selected.append(choose(score))
                    keep("pre" + str(i), score if i else x @ y.T)
                    del score
                # No annotation or correctness enters selection, permutation, or update.
                for tag in KEYS:
                    start, producer = map(int, tag)
                    result = update(nets[start], x, y, selected[producer], seed)
                    keep(tag, project(result, x, y))
                for i, (sel, label) in enumerate(selected):
                    store[f"{seed}_pairs{i}"] = np.stack([sel.numpy(), label.numpy()])
                meta.append(
                    dict(
                        seed=seed,
                        checkpoint=ref["sha256"],
                        device=device,
                        version=str(torch.__version__),
                    )
                )
            np.savez_compressed(DEST / (key + ".npz"), **store)
            (DEST / (key + ".json")).write_text(json.dumps(meta, indent=2) + "\n")
            print(key, "completed", flush=True)


def effects(h):
    d = {tag: h[tag] - h["pre" + tag[0]] for tag in KEYS}
    init0 = d["10"] - d["00"]
    init1 = d["11"] - d["01"]
    pairs0 = d["01"] - d["00"]
    pairs1 = d["11"] - d["10"]
    start = (init0 + init1) / 2
    selection = (pairs0 + pairs1) / 2
    np.testing.assert_allclose(start + selection, d["11"] - d["00"])
    return {
        **d,
        "init0": init0,
        "init1": init1,
        "pairs0": pairs0,
        "pairs1": pairs1,
        "start": start,
        "selection": selection,
        "interaction": d["11"] - d["00"],
        "net": h["11"] - h["pre0"],
    }


def estimate(trace, seed, owners):
    n = int(owners.max()) + 1
    hit = {
        k: (trace[f"{seed}_{k}_i"] == 0).astype(float) for k in ("pre0", "pre1", *KEYS)
    }
    assert all(len(x) == n for x in hit.values())
    vals = effects(hit)
    cis = draw_diff(np.column_stack(list(vals.values())), np.random.default_rng(2027))
    text = effects({k: (trace[f"{seed}_{k}_t"] == 0).astype(float) for k in hit})
    jointly = (hit["pre0"] + hit["pre1"]) == 2
    retained = {k: 100 * float(hit[k][jointly].mean()) for k in KEYS}
    selections = []
    for i in (0, 1):
        sel, lab = trace[f"{seed}_pairs{i}"]
        assert len(sel) == len(set(sel)) == math.ceil(n / 10)
        assert (
            min(sel) >= 0 and max(sel) < n and min(lab) >= 0 and max(lab) < len(owners)
        )
        selections.append(dict(zip(sel, lab)))
    overlap = set(selections[0]) & set(selections[1])
    k = len(selections[0])
    return dict(
        seed=seed,
        i2t={name: ci.tolist() for name, ci in zip(vals, cis.T)},
        t2i={name: 100 * v.mean() for name, v in text.items()},
        common=int(jointly.sum()),
        retained=retained,
        image_overlap=100 * len(overlap) / k,
        pair_overlap=100
        * sum(selections[0][j] == selections[1][j] for j in overlap)
        / k,
        precision=[
            100 * sum(owners[j] == i for i, j in s.items()) / k for s in selections
        ],
    )


def report():
    counts = read(OUT / "caption_counts.json")
    groups = {}
    rows = []
    details = []
    checks = []
    domains = []
    signs = Counter()
    errors = []

    def save_row(table, tag, values):
        table.append(" & ".join([*tag, *values]) + r" \\")

    for domain, short in zip(DOMAINS, ["COCO", "RSITMD", "Edu"]):
        if rows:
            for t in (rows, details, checks):
                t.append(r"\midrule")
        owners = np.repeat(np.arange(len(counts[domain])), counts[domain])
        dataset = []
        for i, model in enumerate(MODELS):
            key = domain + "_test_" + model
            with np.load(DEST / (key + ".npz")) as trace, np.load(
                OUT / "seeds" / (key + ".npz")
            ) as prev:
                runs = [estimate(trace, s, owners) for s in SEEDS]
                for s in SEEDS:
                    for tag, original in [("00", "pseudo"), ("11", "full")]:
                        errors.append(
                            100
                            * abs(
                                np.mean(trace[f"{s}_{tag}_i"] == 0)
                                - np.mean(prev[f"{s}_{original}_i2t"] == 0)
                            )
                        )
            groups[key] = runs
            dataset.extend(runs)

            def entry(name):
                x = np.array([r["i2t"][name] for r in runs])
                sign = "+" if min(x[:, 1]) > 0 else "-" if max(x[:, 2]) < 0 else "?"
                signs[(name, sign)] += 1
                return f"${x[:,0].mean():+.2f}" + ("^{*}" if sign != "?" else "") + "$"

            tag = [short if not i else "", ["B/32", "L/14", "Base", "SO400M"][i]]
            save_row(
                rows,
                tag,
                [entry(k) for k in (*KEYS, "start", "selection", "interaction")],
            )
            save_row(
                details,
                tag,
                [entry(k) for k in ["init0", "init1", "pairs0", "pairs1", "net"]],
            )
            retained = np.array([[r["retained"][k] for k in KEYS] for r in runs]).mean(
                0
            )
            save_row(
                checks,
                tag,
                [
                    f"{np.mean([r[k] for r in runs]):.1f}"
                    for k in ["image_overlap", "pair_overlap", "common"]
                ]
                + [f"{v:.2f}" for v in retained],
            )
        for dr in ["i2t", "t2i"]:
            avg = {
                k: float(
                    np.mean([r[dr][k][0] if dr == "i2t" else r[dr][k] for r in dataset])
                )
                for k in dataset[0][dr]
            }
            print(short, dr, {k: round(v, 2) for k, v in avg.items()})
            save_row(
                domains,
                [short if dr == "i2t" else "", dr.upper()],
                [f"${avg[k]:+.2f}$" for k in ["start", "selection", "interaction"]],
            )
        print(
            "common",
            np.mean([[r["retained"][k] for k in KEYS] for r in dataset], 0).round(2),
        )
    print("Counts", signs, "largest diagonal difference", max(errors))
    for name, t in [
        ("crossed", rows),
        ("crossed_paths", details),
        ("crossed_checks", checks),
        ("crossed_domains", domains),
    ]:
        (TABLES / (name + ".tex")).write_text("\n".join(t) + "\n")
    (DEST / "summary.json").write_text(json.dumps(groups, indent=2) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(6)
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "report"])
    opt = ap.parse_args()
    if opt.stage == "train":
        train()
    else:
        report()
