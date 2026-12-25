"""Fixed post-validation check. No ownership information for selection, loss or weights."""

from pathlib import Path
import sys
import csv
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle import p, paired, CONFIG, HERE

OUT = HERE / "held"


def proposals(x, y, init, teacher):
    sel, _ = p.choose(p.project(init, x, y))
    score = p.project(teacher, x, y)
    raw = score[sel].topk(5, dim=1).indices
    values, ids = p.fusion(score)[sel].topk(5, dim=1)
    z = y[ids]
    red = ((z @ z.transpose(1, 2) - 1) / 0.1).exp().sum(2)
    w = torch.nn.functional.normalize((values / 0.5).softmax(1) / red, p=1, dim=1)
    return sel, raw, ids, w


def train(d, m, s):
    file = OUT / f"{d}_{m}_{s}.npz"
    x, y, (ex, ey, ev) = p.inputs(d, m, "test")
    init, teacher = p.starts(m, x.size(1), s)
    sel, raw, ids, w = proposals(x, y, init, teacher)
    net = p.train(init, x, y, sel, {"Sdiv": (ids, w)}, s, CONFIG)
    a = p.evaluate(net, "shared", ex, ey)
    arr = dict(
        sel=sel.numpy(),
        raw=raw.numpy(),
        ids=ids.numpy(),
        w=w.numpy(),
        counts=torch.bincount(ev).numpy(),
    )
    for name, mat in [("fusion", p.fusion(a)), ("B10", p.balance(a, 4, 10))]:
        for dr, v in zip(("i", "t"), p.ranks(mat, ev)):
            arr[name + "_" + dr] = v.astype(np.int32)
    np.savez_compressed(file, **arr)


def save(name, rows):
    with (HERE / name).open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def report():
    rows = []
    summary = []
    for d in p.DOMAINS:
        sp = p.read(p.R / p.HELD / "splits" / f"{d}_splitseed42.json")
        cnt = np.array(p.read(p.OUT / "caption_counts.json")[d])
        own = np.repeat(np.arange(len(sp["adapt_indices"])), cnt[sp["adapt_indices"]])
        for m in p.MODELS:
            for s in p.SEEDS:
                path = p.HERE / "test" / f"{d}_{m}_{s}.npz"
                assert p.sha(path) == p.read(path.with_suffix(".json"))["sha"]
                with np.load(OUT / path.name) as z, np.load(path) as ref, np.load(
                    p.OUT / "swap_heldout" / f"{d}_test_{m}.npz"
                ) as old:
                    np.testing.assert_array_equal(z["sel"], old[f"{s}_pairs"][0])
                    np.testing.assert_array_equal(z["counts"], ref["counts"])
                    assert np.allclose(z["w"].sum(1), 1)
                    for scorer, prefix in [("fusion", ""), ("B10", "B10_")]:
                        rec = dict(domain=d, model=m, seed=s, scorer=scorer)
                        for key in ("raw", "ids"):
                            rec["coverage_" + key] = (
                                100 * (own[z[key]] == z["sel"][:, None]).any(1).mean()
                            )
                        diff = []
                        for dr in ("i", "t"):
                            h = (z[scorer + "_" + dr] == 0).astype(float)
                            a = ref[prefix + "skip_" + dr] == 0
                            b = ref[prefix + CONFIG + "_" + dr] == 0
                            rec[dr] = 100 * h.mean()
                            rec[dr + "_skip"] = 100 * a.mean()
                            rec[dr + "_raw5"] = 100 * b.mean()
                            diff.append(np.column_stack([h - a, h - b]))
                        cis = paired(*diff, z["counts"])
                        for dr, ci in zip(("i", "t"), cis):
                            for vs, vals in zip(("skip", "raw5"), ci):
                                for suffix, v in zip(("", "_lo", "_hi"), vals):
                                    rec[dr + "_vs_" + vs + suffix] = v
                        rows.append(rec)
    save("held_paired.csv", rows)
    for d in [*p.DOMAINS, "all"]:
        for scorer in ("fusion", "B10"):
            sub = [v for v in rows if v["domain"] in (d,) or d == "all"]
            sub = [v for v in sub if v["scorer"] == scorer]
            assert len(sub) == (36 if d == "all" else 12)
            agg = dict(domain=d, scorer=scorer)
            for k in sub[0]:
                if k in ("domain", "scorer", "model", "seed") or k.endswith(
                    ("_hi", "_lo")
                ):
                    continue
                agg[k] = float(np.mean([r[k] for r in sub]))
                if "_vs_" in k:
                    groups = [
                        [r for r in sub if (r["domain"], r["model"]) == pair]
                        for pair in sorted(set((r["domain"], r["model"]) for r in sub))
                    ]
                    agg[k + "_positive"] = sum(
                        min(v[k + "_lo"] for v in group) > 0 for group in groups
                    )
                    agg[k + "_negative"] = sum(
                        max(v[k + "_hi"] for v in group) < 0 for group in groups
                    )
            agg["bidirectional_change"] = (agg["i_vs_skip"] + agg["t_vs_skip"]) / 2
            print(d, scorer, {k: round(v, 4) for k, v in list(agg.items())[2:]})
            summary.append(agg)
    save("held_summary.csv", summary)


if __name__ == "__main__":
    torch.set_num_threads(6)
    assert (
        p.sha(p.HERE / "selection.json")
        == "65f9e5a9d24a97d219dde7b2fa37c57af800e1572096b23ec44d7f67b8ba7957"
    )
    if sys.argv[1:] == ["train"]:
        OUT.mkdir(exist_ok=True)
        for ds in p.DOMAINS:
            for model in p.MODELS:
                for seed in p.SEEDS:
                    train(ds, model, seed)
    elif sys.argv[1:] != ["report"]:
        raise SystemExit("Use train or report")
    report()
