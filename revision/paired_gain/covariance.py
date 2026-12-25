"""Controlled centered pseudo-pair probe; validation only."""

import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import HERE, PLAN, p, paired, center, project, rotation, hits, save, key  # noqa: E402

PROTOCOL = "4072781677d79ccb327953c254716a7d9ea7ecb451e4a0b5a6348151e04a896a"
GRID = [(n, b) for n in (10, 100) for b in (0.03, 0.3)]
ARMS = ("full", "no_source", "shuffle", "no_center", "no_fusion")
BASE = (0.15, 0.5, 0)


def pseudo(x, y, n, raw=False):
    score = x @ y.T
    if not raw:
        score = p.fusion(score)
    sel = p.choose(score)[0] if n == 10 else torch.arange(len(x))
    vals, idx = score[sel].topk(5, dim=1)
    weights = (vals / 0.5).softmax(1)
    return x[sel], (weights[:, :, None] * y[idx]).sum(1)


def fit(x, y, n, b, shuffle=None, raw=False):
    u, v = pseudo(x, y, n, raw)
    if shuffle is not None:
        v = v[torch.randperm(len(v), generator=torch.Generator().manual_seed(shuffle))]
    return rotation(u - u.mean(0), v - v.mean(0), b)


def cell(d, m, seed, screen, winner=None):
    assert (d, m) in p.DEV
    x, y, (ex, ey, ids) = p.inputs(d, m, "val")
    _, src = p.starts(m, x.shape[1], seed)
    out = {"counts": torch.bincount(ids).numpy()}

    def add(k, mat, raw=False):
        for dr, h in zip("it", hits(mat if raw else p.fusion(mat), ids)):
            out[k + "_" + dr] = h
        if not screen and not raw:
            for dr, h in zip("it", hits(p.balance(mat, 4, 10), ids)):
                out["b10_" + k + "_" + dr] = h

    assert (
        torch.equal(ids, ids.sort().values)
        and len(out["counts"]) == len(ex)
        and out["counts"].min() > 0
    )
    if not screen:
        add("frozen", ex @ ey.T)
        with np.load(HERE / f"val_{d}_{m}_{seed}.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(out["counts"], z["counts"])
            for dr in "it":
                out["original_" + dr] = z["original_" + dr]
                for prefix in ("", "b10_"):
                    np.testing.assert_array_equal(
                        out[prefix + "frozen_" + dr],
                        z[prefix + key((0, 0, 0)) + "_" + dr],
                    )
                    out[prefix + "no_update_" + dr] = z[prefix + key(BASE) + "_" + dr]
    for arm in ["full"] if screen else ARMS:
        a = 0 if arm == "no_source" else 0.15
        c = 0 if arm == "no_center" else 0.5
        u, v = project(x, src, a), project(y, src, a)
        mx, my = u.mean(0), v.mean(0)
        u, v = center(u, mx, c), center(v, my, c)
        origin = u.mean(0)
        if not screen and arm in ("full", "no_source", "no_center"):
            base_score = (
                center(project(ex, src, a), mx, c)
                @ center(project(ey, src, a), my, c).T
            )
            add("fixed_" + arm, base_score)
        for n, b in GRID if screen else [winner]:
            rot = fit(
                u, v, n, b, seed if arm == "shuffle" else None, arm == "no_fusion"
            )
            ex0 = center(project(ex, src, a), mx, c)
            ey0 = center(project(ey, src, a), my, c)
            mat = normalize((ex0 - origin) @ rot + origin, dim=1) @ ey0.T
            tag = f"n{n}_b{b}" if screen else arm
            add(tag, mat, raw=arm == "no_fusion")
            if arm == "full" and not screen:
                add("raw_full", mat, raw=True)
    if not screen:
        for dr in "it":
            for prefix in ["", "b10_"]:
                np.testing.assert_array_equal(
                    out[prefix + "no_update_" + dr], out[prefix + "fixed_full_" + dr]
                )
                out[prefix + "only_center_" + dr] = out[
                    prefix + "fixed_no_source_" + dr
                ]
                out[prefix + "only_source_" + dr] = out[
                    prefix + "fixed_no_center_" + dr
                ]
            if seed == 42:
                with np.load(HERE / f"probe_{d}_{m}.npz", allow_pickle=False) as z:
                    np.testing.assert_array_equal(
                        z[f"n{n}_b{b}_" + dr], out["full_" + dr]
                    )
        out = {k: v for k, v in out.items() if "fixed_" not in k}
    return out


def screen():
    assert tuple(p.read(HERE / "screen.json")["configs"]["best_reduced"]) == BASE
    rec = []
    for d, m in p.DEV:
        out = cell(d, m, 42, True)
        np.savez_compressed(HERE / f"probe_{d}_{m}.npz", **out)
        for n, b in GRID:
            t = f"n{n}_b{b}"
            rec.append(
                dict(
                    domain=d,
                    model=m,
                    n=n,
                    b=b,
                    **{dr: 100 * out[t + "_" + dr].mean() for dr in "it"},
                )
            )
    save("probe.csv", rec)
    avgs = [
        np.mean([a[dr] for a in rec if (a["n"], a["b"]) == cfg for dr in "it"])
        for cfg in GRID
    ]
    win = GRID[int(np.argmax(avgs))]
    p.dump(
        HERE / "covariance.json",
        dict(grid=GRID, avg=avgs, selected=win, plan=p.sha(HERE / "covariance.md")),
    )
    print("screen", avgs, win, flush=True)


def report():
    rows = []
    contrasts = []
    summary = []
    byseed = []
    for d, m in p.DEV:
        for seed in p.SEEDS:
            with np.load(
                HERE / f"centered_{d}_{m}_{seed}.npz", allow_pickle=False
            ) as z:
                base = dict(domain=d, model=m, seed=seed)
                tags = sorted(k[:-2] for k in z.files if k.endswith("_i"))
                for tag in tags:
                    i, t = [100 * z[tag + "_" + dr].mean() for dr in "it"]
                    rows.append(dict(**base, arm=tag, i=i, t=t, mean=(i + t) / 2))
                tests = [
                    ("b10_full" if k.startswith("b10_") else "full", k)
                    for k in tags
                    if k not in ("full", "b10_full")
                ]
                tests += [
                    ("no_update", k) for k in ("only_source", "only_center", "frozen")
                ]
                diffs = [
                    np.column_stack(
                        [
                            z[f + "_" + dr].astype(float) - z[k + "_" + dr]
                            for f, k in tests
                        ]
                    )
                    for dr in "it"
                ]
                for dr, cis in zip("it", paired(*diffs, z["counts"])):
                    for (a, k), v in zip(tests, cis):
                        contrasts.append(
                            dict(
                                **base,
                                direction=dr,
                                arm=a,
                                ref=k,
                                delta=v[0],
                                lo=v[1],
                                hi=v[2],
                            )
                        )

    def stats(sub):
        return {k: float(np.mean([z[k] for z in sub])) for k in ["i", "t", "mean"]}

    for tag in tags:
        part = [x for x in rows if x["arm"] == tag]
        for seed in p.SEEDS:
            byseed.append(
                dict(
                    seed=seed, arm=tag, **stats([v for v in part if v["seed"] == seed])
                )
            )
        for d in ("both", "coco", "educational"):
            summary.append(
                dict(
                    domain=d,
                    arm=tag,
                    **stats([v for v in part if d in (v["domain"], "both")]),
                )
            )
    for n, ls in [
        ("cells", rows),
        ("paired", contrasts),
        ("summary", summary),
        ("seeds", byseed),
    ]:
        save("centered_" + n + ".csv", ls)
    for v in summary:
        if v["domain"] == "both" or not v["arm"].startswith("b10_"):
            print(v["domain"], v["arm"], *[round(v[k], 4) for k in ["i", "t", "mean"]])


if __name__ == "__main__":
    torch.set_num_threads(6)
    assert p.sha(HERE / "covariance.md") == PROTOCOL
    previous = p.read(HERE / "screen.json")
    assert previous["plan"] == PLAN == p.sha(HERE / "plan.md") and previous[
        "grid_sha"
    ] == p.sha(HERE / "grid.csv")
    if sys.argv[1:] == ["dev"]:
        if (HERE / "covariance.json").exists():
            raise SystemExit("Selection locked; use report")
        screen()
    elif sys.argv[1:] != ["report"]:
        raise SystemExit("dev | report")
    lock = p.read(HERE / "covariance.json")
    choice = lock["selected"]
    assert (
        lock["plan"] == PROTOCOL and tuple(choice) == GRID[int(np.argmax(lock["avg"]))]
    )
    if sys.argv[1:] == ["dev"]:
        for d, m in p.DEV:
            for seed in p.SEEDS:
                v = cell(d, m, seed, False, choice)
                np.savez_compressed(HERE / f"centered_{d}_{m}_{seed}.npz", **v)
                print("checked", d, m, seed, flush=True)
    report()
