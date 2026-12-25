"""Reciprocal subject holdout on slides. Strip cross-half exact text matches from both sides."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import OUT, ROOT, R, MAIN, MODELS, load, read, sha, draw_diff
from crossed import SEEDS, TABLES, choose, update
from replay import Residual, subset, ranks, project, fusion

DEST = OUT / "subjects"


def partition(data):
    labels = sorted(set(data["subjects"]))
    assert len(labels) == 22
    group = np.array([labels.index(k) for k in data["subjects"]])
    sides = np.isin(group, np.random.default_rng(42).permutation(22)[11:]).astype(int)
    texts = [" ".join(v.lower().split()) for v in data["texts"]]
    owner = data["image_ids"].numpy()
    vocab = [{v for v, i in zip(texts, owner) if sides[i] == s} for s in [0, 1]]
    common = vocab[0] & vocab[1]
    rejected = {int(i) for i, v in zip(owner, texts) if v in common}
    halves = [
        [int(j) for j in np.where(sides == s)[0] if j not in rejected] for s in [0, 1]
    ]
    assert not set(group[halves[0]]) & set(group[halves[1]])
    return dict(
        groups=group.tolist(),
        original=np.bincount(sides).tolist(),
        overlap=len(common),
        halves=halves,
    )


def train():
    DEST.mkdir(exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    for model in MODELS:
        key = "educational_test_" + model
        path = ROOT / "features" / (key + ".pt")
        assert sha(path) == read(OUT / "features.json")[path.name]["sha256"]
        data = load(path)
        part = partition(data)
        if model == MODELS[0]:
            (DEST / "split.json").write_text(json.dumps(part) + "\n")
            print(
                part["original"],
                part["overlap"],
                list(map(len, part["halves"])),
                flush=True,
            )
        assert part == read(DEST / "split.json")
        store = {}
        for side in (0, 1):
            x, y, _ = subset(data, part["halves"][side])
            ex, ey, owners = subset(data, part["halves"][1 - side])

            def record(tag, scores):
                for rule, mat in [("raw", scores), ("fused", fusion(scores))]:
                    for dr, rr in zip(("i", "t"), ranks(mat, owners)):
                        store[f"{side}_{tag}_{rule}_{dr}"] = rr.astype(np.int32)

            record("frozen", ex @ ey.T)
            for seed in SEEDS:
                cp = (
                    ROOT
                    / "projectors"
                    / Path(
                        read(R / MAIN / f"{key}_seed{seed}.json")["config"]["projector"]
                    ).name
                )
                assert (
                    sha(cp)
                    == read(OUT / "replay" / f"{key}_seed{seed}_same.json")["sha256"]
                )
                net = Residual(x.size(1)).to(device)
                net.load_state_dict(load(cp)["state_dict"])
                net.eval()
                record(f"{seed}_source", project(net, ex, ey))
                pairs = choose(project(net, x, y))
                store[f"{side}_{seed}_pairs"] = torch.stack(pairs).numpy()
                final = update(net, x, y, pairs, seed)
                record(f"{seed}_full", project(final, ex, ey))
        np.savez_compressed(DEST / f"{model}.npz", **store)
        print(model, "done", flush=True)


def report():
    split = read(DEST / "split.json")
    groups = split["groups"]
    a, b = split["halves"]
    print(split["original"], split["overlap"], len(a), len(b))
    assert len(groups) == 8027 and not set(a) & set(b)
    assert len({groups[j] for j in a}) == len({groups[j] for j in b}) == 11
    assert not {groups[j] for j in a} & {groups[j] for j in b}
    summary = {}
    rows = []
    for side in (0, 1):
        if side:
            rows.append(r"\midrule")
        for model, name in zip(MODELS, ["B/32", "L/14", "Base", "SO400M"]):
            stats = []
            with np.load(DEST / f"{model}.npz") as z:
                for seed in SEEDS:
                    n = len(split["halves"][side])
                    m = len(split["halves"][1 - side])
                    idx, labels = z[f"{side}_{seed}_pairs"]
                    assert (
                        len(set(idx)) == len(idx) == (n + 9) // 10
                        and min(idx) >= 0
                        and max(idx) < n
                    )
                    assert min(labels) >= 0 and max(labels) < 3 * n
                    r = dict(seed=seed, precision=100 * np.mean(idx == labels // 3))
                    for rule in ("fused", "raw"):
                        for dr in ("i", "t"):
                            hits = np.column_stack(
                                [
                                    z[f"{side}_{tag}_{rule}_{dr}"] == 0
                                    for tag in [
                                        "frozen",
                                        f"{seed}_source",
                                        f"{seed}_full",
                                    ]
                                ]
                            ).astype(float)
                            assert len(hits) == (m if dr == "i" else 3 * m)
                            r[rule + dr] = (100 * hits.mean(0)).tolist()
                            if dr == "i" and rule == "fused":
                                delta = hits[:, 2] - hits[:, 0]
                                r["net"] = draw_diff(
                                    delta[:, None], np.random.default_rng(2027)
                                )[:, 0].tolist()
                                # Resample the 11 evaluation subjects, retaining their slide counts.
                                _, ids = np.unique(
                                    np.array(groups)[split["halves"][1 - side]],
                                    return_inverse=True,
                                )
                                sample = np.random.default_rng(2027).integers(
                                    11, size=(2000, 11)
                                )
                                numerator = np.bincount(ids, weights=delta)[sample].sum(
                                    1
                                )
                                denominator = np.bincount(ids)[sample].sum(1)
                                r["subject_interval"] = np.percentile(
                                    100 * numerator / denominator, [2.5, 97.5]
                                ).tolist()
                    stats.append(r)
            summary[str(side) + model] = stats
            cis = np.array([r["net"] for r in stats])
            star = "^{*}" if (cis[:, 2] < 0).all() or (cis[:, 1] > 0).all() else ""
            f = np.mean([r["fusedi"] for r in stats], 0)
            t = np.mean([r["fusedt"] for r in stats], 0)
            label = ["A to B", "B to A"][side] if model == MODELS[0] else ""
            vals = [
                label,
                name,
                f"{np.mean([r['precision'] for r in stats]):.2f}",
                *[f"{v:.2f}" for v in f],
                f"${cis[:,0].mean():+.2f}{star}$",
                f"{t[0]:.2f}",
                f"{t[2]:.2f}",
            ]
            rows.append(" & ".join(vals) + r" \\")
    print("\n".join(rows))
    (TABLES / "subjects.tex").write_text("\n".join(rows) + "\n")
    (DEST / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(5)
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("train", "report"))
    if ap.parse_args().stage == "train":
        train()
    else:
        report()
