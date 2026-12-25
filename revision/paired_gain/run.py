"""Small controlled validation-only study of residual ACE variants."""

import csv
import itertools
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "adaptation"))
from report import p, paired  # noqa: E402

PLAN = "64558986efce72cf4fc14a8dbf2f65fcf562c82d825d825df637ce851364b087"
GRID = list(itertools.product((0, 0.05, 0.15), (0, 0.5, 1), (0, 0.02, 0.1)))
ZERO = (0, 0, 0)


def key(cfg):
    return "a%g_c%g_b%g" % tuple(cfg)


def save(name, rows):
    with (HERE / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def project(z, model, a):
    if not a:
        return z
    device = next(model.parameters()).device
    diff = torch.cat([model.proj(v.to(device)).cpu() for v in z.split(1024)])
    return normalize(z + a * diff, dim=1)


def center(z, mu, c):
    return normalize(z - c * mu, dim=1) if c else z


def pseudo(x, y):
    s = p.fusion(x @ y.T)
    sel, _ = p.choose(s)
    values, idx = s[sel].topk(5, dim=1)
    w = (values / 0.5).softmax(1)
    return x[sel], (w[:, :, None] * y[idx]).sum(1)


def rotation(x, y, b):
    d = x.shape[1]
    eye = torch.eye(d, dtype=torch.float64)
    if not b:
        return eye.float()
    cross = (x.double().T @ y.double()) * (b * d / len(x))
    u, _, vh = torch.linalg.svd(eye + cross, full_matrices=False)
    rot = u @ vh
    assert torch.allclose(rot.T @ rot, eye, atol=1e-9)
    assert ((rot - eye) * (eye + cross)).sum() > -1e-7
    return rot.float()


def fit(x, y, src, a, c, bvals):
    # The only observations are the two unordered feature pools. No evaluation data.
    x, y = project(x, src, a), project(y, src, a)
    mx, my = x.mean(0), y.mean(0)
    xs, ys = center(x, mx, c), center(y, my, c)
    selected = pseudo(xs, ys) if any(bvals) else None
    return mx, my, {b: rotation(*selected, b) if b else None for b in bvals}


def hits(scores, ids):
    return tuple(v == 0 for v in p.ranks(scores, ids))


def controls(win, best):
    a, c, b = win
    return dict(
        full=win,
        frozen=ZERO,
        no_source=(0, c, b),
        no_update=(a, c, 0),
        no_center=(a, 0, b),
        center_only=(0, c, 0),
        best_reduced=best,
    )


def cell(d, m, seed, configs, final):
    assert (d, m) in p.DEV
    x, y, (ex, ey, ids) = p.inputs(d, m, "val")
    init, src = p.starts(m, x.shape[1], seed)
    assert torch.equal(ids, ids.sort().values)
    out = {"counts": torch.bincount(ids).numpy()}

    def add(name, mat):
        for dr, v in zip("it", hits(mat, ids)):
            out[name + "_" + dr] = v

    for (a, c), group in itertools.groupby(sorted(set(configs)), lambda cfg: cfg[:2]):
        mx, my, rot = fit(x, y, src, a, c, [cfg[2] for cfg in group])
        u, v = center(project(ex, src, a), mx, c), center(project(ey, src, a), my, c)
        for b, r in rot.items():
            tag = key((a, c, b))
            mat = (u @ r if b else u) @ v.T
            add(tag, p.fusion(mat))
            if final:
                add("raw_" + tag, mat)
                add("b10_" + tag, p.balance(mat, 4, 10))
    if final:
        # Original full ACE was not archived on these validation halves; replay it here.
        net = p.update(src, x, y, p.choose(p.project(src, x, y)), seed)
        add("original", p.fusion(p.project(net, ex, ey)))
    prev = p.HERE / "dev" / f"{d}_{m}_{seed}.npz"
    assert p.sha(prev) == p.read(prev.with_suffix(".json"))["sha"]
    with np.load(prev, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["counts"], out["counts"])
        for dr in "it":
            np.testing.assert_array_equal(
                z["skip_" + dr] == 0, out[key(ZERO) + "_" + dr]
            )
    return out


def metrics(out, tag):
    return [100 * out[tag + "_" + v].mean() for v in "it"]


def screen():
    scores = {cfg: [] for cfg in GRID}
    for d, m in p.DEV:
        out = cell(d, m, 42, GRID, False)
        for cfg in GRID:
            scores[cfg].append(metrics(out, key(cfg)))
        np.savez_compressed(HERE / f"screen_{d}_{m}.npz", **out)
        print("screen", d, m, flush=True)
    ordered = sorted(GRID, key=lambda cfg: (-np.mean(scores[cfg]), cfg))
    save(
        "grid.csv",
        [
            dict(
                config=key(k),
                avg=np.mean(scores[k]),
                **{
                    f"{d}_{m}_{dr}": scores[k][i][j]
                    for i, (d, m) in enumerate(p.DEV)
                    for j, dr in enumerate("it")
                },
            )
            for k in ordered
        ],
    )
    win = next(k for k in ordered if k[0] and k[2])
    best = next(k for k in ordered if not (k[0] and k[2]))
    lock = {
        "plan": PLAN,
        "configs": controls(win, best),
        "grid_sha": p.sha(HERE / "grid.csv"),
    }
    p.dump(HERE / "screen.json", lock)
    print("selection", lock, flush=True)


def confirm():
    lock = p.read(HERE / "screen.json")
    assert lock["plan"] == PLAN and p.sha(HERE / "grid.csv") == lock["grid_sha"]
    for d, m in p.DEV:
        for seed in p.SEEDS:
            out = cell(d, m, seed, [tuple(c) for c in lock["configs"].values()], True)
            if seed == 42:
                with np.load(HERE / f"screen_{d}_{m}.npz", allow_pickle=False) as z:
                    for n in out:
                        if n in z:
                            np.testing.assert_array_equal(z[n], out[n])
            np.savez_compressed(HERE / f"val_{d}_{m}_{seed}.npz", **out)
            print("checked", d, m, seed, flush=True)


def report():
    tags = {k: key(v) for k, v in p.read(HERE / "screen.json")["configs"].items()}
    tags["original"] = "original"
    tags["raw_full"] = "raw_" + tags["full"]
    tags.update(
        {
            "b10_" + k: "b10_" + v
            for k, v in tags.copy().items()
            if k in ("full", "frozen", "no_source", "no_update", "best_reduced")
        }
    )
    rows = []
    pairs = []
    for d, m in p.DEV:
        for seed in p.SEEDS:
            base = dict(domain=d, model=m, seed=seed)
            with np.load(HERE / f"val_{d}_{m}_{seed}.npz", allow_pickle=False) as z:
                for k, v in tags.items():
                    i, t = metrics(z, v)
                    rows.append(dict(**base, arm=k, i=i, t=t, avg=(i + t) / 2))
                tests = [
                    (k, "b10_full" if k.startswith("b10_") else "full")
                    for k in tags
                    if k not in ("full", "b10_full")
                ]
                diff = [
                    np.column_stack(
                        [
                            z[tags[f] + "_" + dr].astype(float) - z[tags[k] + "_" + dr]
                            for k, f in tests
                        ]
                    )
                    for dr in "it"
                ]
                for dr, cis in zip("it", paired(*diff, z["counts"])):
                    for (k, f), vals in zip(tests, cis):
                        pairs.append(
                            dict(
                                **base,
                                direction=dr,
                                arm=f,
                                ref=k,
                                delta=vals[0],
                                lo=vals[1],
                                hi=vals[2],
                            )
                        )
    save("metrics.csv", rows)
    save("paired.csv", pairs)
    summary = []
    for d in ("coco", "educational", "both"):
        for k in tags:
            sub = [v for v in rows if v["arm"] == k and d in (v["domain"], "both")]
            row = dict(
                domain=d,
                arm=k,
                **{v: float(np.mean([x[v] for x in sub])) for v in ["i", "t", "avg"]},
            )
            summary.append(row)
            print(d, k, *[round(row[n], 4) for n in ("i", "t", "avg")])
    save("summary.csv", summary)


if __name__ == "__main__":
    torch.set_num_threads(6)
    assert p.sha(HERE / "plan.md") == PLAN
    if sys.argv[1:] == ["dev"]:
        screen()
        confirm()
    elif sys.argv[1:] != ["report"]:
        raise SystemExit("dev | report")
    report()
