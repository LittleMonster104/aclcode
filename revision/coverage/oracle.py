"""Labeled validation diagnostics only. No test input or new hyperparameter search."""

import csv
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adaptation"))
from report import p, paired

HERE = Path(__file__).resolve().parent
OUT = HERE / "ranks"
CONFIG = "shared-Sdiv-10-4"
NAMES = (
    "skip",
    "pseudo5",
    "correct5",
    "correct10",
    "correct20",
    "all",
    "best1",
    "bidir5",
)


def uniform(labels, valid):
    w = valid.float()
    assert w.any(1).all()
    return labels, w / w.sum(1, keepdim=True)


def diagnose(x, y, owners, init, teacher):
    selected, _ = p.choose(p.project(init, x, y))
    score = p.project(teacher, x, y)
    ids, weights = p.targets(score, selected, y, "S")["Sdiv"]
    raw = score[selected]
    correct = owners[None, :] == selected[:, None]
    # Top-5 from the locked pipeline. Keep its indices in case of ties at the boundary.
    remainder = raw.clone().scatter_(1, ids, -torch.inf).topk(15, dim=1).indices
    order = torch.cat((ids, remainder), dim=1)
    assert (raw.gather(1, order).diff(dim=1) <= 0).all()
    counts = correct.sum(1)
    assert (counts > 0).all()
    q = {"pseudo5": (ids, weights)}
    for k in (5, 10, 20):
        candidates = order[:, :k]
        good = correct.gather(1, candidates)
        hit = good.any(1)
        w = torch.zeros_like(candidates, dtype=torch.float)
        w[:, :5] = weights
        # On misses preserve exactly the original soft supervision, not a smaller batch.
        w[hit] = uniform(candidates[hit], good[hit])[1]
        assert torch.equal(w[~hit, :5], weights[~hit])
        assert not w[hit][~good[hit]].any()
        q[f"correct{k}"] = candidates, w
    valid, indices = correct.int().topk(int(counts.max()), dim=1)
    assert torch.equal(valid.sum(1), counts)
    q["all"] = uniform(indices, valid)
    best = raw.masked_fill(~correct, -torch.inf).argmax(1, keepdim=True)
    q["best1"] = best, torch.ones_like(best, dtype=torch.float)
    # Fixed-budget, label-free expansion: take top five by fused score over the whole pool.
    fused = p.fusion(score)[selected]
    values, expanded = fused.topk(5, dim=1)
    z = y[expanded]
    redundancy = ((z @ z.transpose(1, 2) - 1) / 0.1).exp().sum(2)
    q["bidir5"] = (
        expanded,
        torch.nn.functional.normalize(
            (values / 0.5).softmax(1) / redundancy, p=1, dim=1
        ),
    )
    for key, (idx, w) in q.items():
        assert (w >= 0).all() and torch.allclose(w.sum(1), torch.ones(len(selected)))
        if key in ("best1", "all"):
            assert (correct.gather(1, idx) | (w == 0)).all()
    return selected, q


def run(d, m, seed):
    stem = OUT / f"{d}_{m}_{seed}"
    file = p.ROOT / "features" / f"{d}_val_{m}.pt"
    assert p.sha(file) == p.read(p.OUT / "features.json")[file.name]["sha256"]
    data = p.load(file)
    assert data["metadata"]["split"] == "val" and not data["metadata"]["smoke_test"]
    n = len(data["image_features"])
    perm = np.random.default_rng(2027).permutation(n)
    ai, ei = sorted(perm[: n // 2].tolist()), sorted(perm[n // 2 :].tolist())
    assert not set(ai) & set(ei)
    x, y, owner = p.subset(data, ai)
    ex, ey, ids = p.subset(data, ei)
    init, teacher = p.starts(m, x.size(1), seed)
    sel, q = diagnose(x, y, owner, init, teacher)
    arrays = {
        "counts": torch.bincount(ids).numpy(),
        "adapt_counts": torch.bincount(owner).numpy(),
        "selected": sel.numpy(),
    }
    for name in NAMES:
        if name == "skip":
            score = ex @ ey.T
        else:
            idx, w = q[name]
            arrays[name + "_idx"] = idx.numpy()
            arrays[name + "_w"] = w.numpy()
            net = p.train(init, x, y, sel, {"Sdiv": (idx, w)}, seed, CONFIG)
            score = p.evaluate(net, "shared", ex, ey)
        for dr, v in zip(("i", "t"), p.ranks(p.fusion(score), ids)):
            arrays[name + "_" + dr] = v.astype(np.int32)
    with np.load(p.HERE / "dev" / f"{d}_{m}_{seed}.npz") as old:
        for name, reference in [("skip", "skip"), ("pseudo5", CONFIG)]:
            for dr in ("i", "t"):
                np.testing.assert_array_equal(
                    arrays[name + "_" + dr] == 0, old[reference + "_" + dr] == 0
                )
    np.savez_compressed(stem.with_suffix(".npz"), **arrays)
    print(d, m, seed, "verified", flush=True)


def summarize():
    rows = []
    checks = 0
    for d, m in p.DEV:
        for seed in p.SEEDS:
            with np.load(OUT / f"{d}_{m}_{seed}.npz") as z:
                cnt = z["counts"]
                sel = z["selected"]
                ac = z["adapt_counts"]
                own = np.repeat(np.arange(len(ac)), ac)
                assert len(sel) == len(set(sel)) == (len(ac) + 9) // 10

                def hits(tag, dr):
                    return (z[tag + "_" + dr] == 0).astype(float)

                for tag, reference in [("skip", "skip"), ("pseudo5", CONFIG)]:
                    with np.load(p.HERE / "dev" / f"{d}_{m}_{seed}.npz") as old:
                        for dr in ("i", "t"):
                            np.testing.assert_array_equal(
                                hits(tag, dr), old[reference + "_" + dr] == 0
                            )
                            checks += 1
                refs = ("skip", "pseudo5", "correct5")
                contrasts = [(tag, ref) for tag in NAMES for ref in refs]
                mats = [
                    np.column_stack(
                        [hits(tag, dr) - hits(ref, dr) for tag, ref in contrasts]
                    )
                    for dr in ("i", "t")
                ]
                ci = paired(*mats, cnt)
                prev = None
                for tag in NAMES:
                    anypos = multi = mass = None
                    if tag != "skip":
                        idx, w = z[tag + "_idx"], z[tag + "_w"]
                        good = own[idx] == sel[:, None]
                        anypos = 100 * good.any(1).mean()
                        multi = 100 * (good.sum(1) > 1).mean()
                        mass = 100 * (good * w).sum(1).mean(dtype=np.float64)
                        if tag.startswith("correct"):
                            if prev is not None:
                                np.testing.assert_array_equal(
                                    idx[:, : prev.shape[1]], prev
                                )
                            prev = idx
                            assert np.isclose(mass, anypos)
                        if tag in ("all", "best1"):
                            assert np.isclose(mass, 100)
                    row = dict(
                        domain=d,
                        model=m,
                        seed=seed,
                        method=tag,
                        selected=len(sel),
                        coverage=anypos,
                        multiple=multi,
                        positive_mass=mass,
                    )
                    for j, dr in enumerate(("i", "t")):
                        row[dr] = 100 * hits(tag, dr).mean()
                        for ref in refs:
                            for suffix, val in zip(
                                ("", "_lo", "_hi"), ci[j][contrasts.index((tag, ref))]
                            ):
                                row[f"{dr}_vs_{ref}{suffix}"] = val
                    rows.append(row)

    def save(name, records):
        with (HERE / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=records[0].keys())
            w.writeheader()
            w.writerows(records)

    save("paired.csv", rows)
    summary = []
    for ds in ("coco", "educational", "both"):
        for model in ("clip-vit-b32", "siglip-base", "both"):
            for method in NAMES:
                sub = [
                    r
                    for r in rows
                    if ds in ("both", r["domain"])
                    and model in ("both", r["model"])
                    and r["method"] == method
                ]
                row = dict(domain=ds, model=model, method=method)
                for key in [
                    "coverage",
                    "multiple",
                    "positive_mass",
                    "i",
                    "t",
                    "i_vs_skip",
                    "t_vs_skip",
                    "i_vs_pseudo5",
                    "t_vs_pseudo5",
                ]:
                    row[key] = (
                        None
                        if sub[0][key] is None
                        else float(np.mean([r[key] for r in sub]))
                    )
                row["both_vs_skip"] = (row["i_vs_skip"] + row["t_vs_skip"]) / 2
                if model == "both":
                    print(
                        ds,
                        method,
                        *(
                            round(row[k] or 0, 4)
                            for k in (
                                "coverage",
                                "positive_mass",
                                "i",
                                "t",
                                "i_vs_skip",
                                "t_vs_skip",
                                "both_vs_skip",
                            )
                        ),
                    )
                summary.append(row)
    save("summary.csv", summary)
    print("Reproduced", checks, "archived hit vectors")


if __name__ == "__main__":
    torch.set_num_threads(6)
    assert (
        p.sha(p.HERE / "selection.json")
        == "65f9e5a9d24a97d219dde7b2fa37c57af800e1572096b23ec44d7f67b8ba7957"
    )
    if sys.argv[1:] == ["train"]:
        OUT.mkdir(exist_ok=True)
        for ds, model in p.DEV:
            for s in p.SEEDS:
                run(ds, model, s)
    elif sys.argv[1:] != ["report"]:
        raise SystemExit("Use train or report")
    summarize()
