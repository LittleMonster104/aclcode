"""Validation-only reliability gate. See gate.md for choices and decision criteria."""

import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch.nn.functional import normalize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import HERE, center, hits, p, paired, project, rotation, save  # noqa: E402

OUT = HERE / "gate"
PLAN = "80567d1dbd0ce13723d3ba556b043e17fd4da72d7f5853e79b2f6d5da8bb657f"
PREV = "442c9df0528728106d0b9573982706be02d720cf3495183e7cd28a2dedc14b1d"
GRID = ("rotation", "shared01", "shared1")
BETA = {"shared01": 0.1, "shared1": 1.0}


class Pairs(NamedTuple):
    images: torch.Tensor
    captions: torch.Tensor
    weights: torch.Tensor
    reliability: torch.Tensor


class Features(NamedTuple):
    x: torch.Tensor
    y: torch.Tensor
    mx: torch.Tensor
    my: torch.Tensor
    a: float
    c: float


def prepare(x, y, src, a, c):
    u, v = project(x, src, a), project(y, src, a)
    mx, my = u.mean(0), v.mean(0)
    return Features(center(u, mx, c), center(v, my, c), mx, my, a, c)


class Gate:
    def __init__(self, x, y, frozen_top5):
        scores = p.fusion(x @ y.T)
        val, self.idx = scores.topk(5, 1)
        reverse, images = scores.topk(2, 0)
        self.order = val[:, 0].argsort(descending=True)
        same = (self.idx[:, :, None] == frozen_top5[:, None, :]).any(2)
        reciprocal = images[0, self.idx] == torch.arange(len(x))[:, None]
        mask = same & reciprocal
        fgap = val[:, 0] - val[:, 1]
        rgap = (reverse[0] - reverse[1])[self.idx[:, 0]]
        self.r = ((-torch.expm1(-fgap / 0.5)) * (-torch.expm1(-rgap / 0.5))).sqrt()
        accept = mask[:, 0] & (self.r > 0)
        self.sel = torch.where(accept)[0]
        self.sel = self.sel[self.r[self.sel].argsort(descending=True)]
        self.mask = mask
        self.logits = val / 0.5

    def select(self, learner, mode="full"):
        sel = self.sel
        if learner == "rotation":
            sel = sel[: (len(self.idx) + 9) // 10]
        rel = self.r[sel]
        if mode == "equal":
            sel = self.order[: len(sel)]
            if len(sel):
                rel = rel.mean().expand_as(rel)
        logits = self.logits[sel]
        if mode == "full":
            logits = logits.masked_fill(~self.mask[sel], -torch.inf)
        else:
            assert mode in ("equal", "ordinary_targets")
        weights = logits.softmax(1)
        assert torch.isfinite(weights).all() and torch.allclose(
            weights.sum(1), torch.ones_like(rel)
        )
        return Pairs(sel, self.idx[sel], weights, rel)


def target(y, pairs, shuffle=None):
    v = (y[pairs.captions] * pairs.weights[:, :, None]).sum(1)
    if shuffle is not None:
        perm = torch.randperm(len(v), generator=torch.Generator().manual_seed(shuffle))
        v = v[perm]
    return v


def fit(x, y, pairs, learner, shuffle=None):
    if len(pairs.images) < 2:
        return None
    u = x[pairs.images].double()
    v = target(y, pairs, shuffle).double()
    r = pairs.reliability[:, None].double()
    assert torch.all((r > 0) & (r <= 1))
    u = u - (r * u).sum(0) / r.sum()
    v = v - (r * v).sum(0) / r.sum()
    if learner == "rotation":
        return rotation(u * r, v, 0.03)
    n, d = u.shape
    e = u - v
    ident = torch.eye(d, dtype=e.dtype)
    system = ident + (BETA[learner] * d / n) * (e.T @ (r * e))
    w = torch.linalg.solve(system, ident)
    residual = (system @ w - ident).abs().max().item()
    assert residual < 1e-9, (learner, n, d, shuffle, residual)
    return w.float()


def apply(u, v, ox, oy, w, learner):
    if w is None:
        return u @ v.T
    u = normalize((u - ox) @ w + ox, dim=1)
    if learner != "rotation":
        v = normalize((v - oy) @ w + oy, dim=1)
    return u @ v.T


def diagnostic_owners(d, m, x, y):
    # Called only after fitting and scoring. Verify row order before auditing.
    assert (d, m) in p.DEV
    file = p.ROOT / "features" / f"{d}_val_{m}.pt"
    assert p.sha(file) == p.read(p.OUT / "features.json")[file.name]["sha256"]
    data = p.load(file)
    assert data["metadata"]["split"] == "val"
    n = len(data["image_features"])
    ai = sorted(np.random.default_rng(2027).permutation(n)[: n // 2].tolist())
    ax, ay, owner = p.subset(data, ai)
    assert torch.equal(x, ax) and torch.equal(y, ay)
    return owner


def audit(pairs, owner):
    mask = owner[pairs.captions] == pairs.images[:, None]
    return dict(
        count=len(mask),
        top1=int(mask[:, 0].sum()),
        top5=int(mask.any(1).sum()),
        retained=int((mask & (pairs.weights > 0)).any(1).sum()),
        positive_mass=float((pairs.weights.double() * mask).sum()),
        weight=float(pairs.reliability.double().sum()),
    )


def cell(d, m, seed, winner=None):
    assert (d, m) in p.DEV and seed in p.SEEDS
    x, y, (ex, ey, ids) = p.inputs(d, m, "val")
    assert torch.equal(ids, ids.sort().values)
    counts = torch.bincount(ids).numpy()
    assert len(counts) == len(ex) and counts.min() > 0
    _, src = p.starts(m, x.size(1), seed)
    out = {"counts": counts}
    diagnostics = {}
    frozen = p.fusion(x @ y.T).topk(5, 1).indices

    def store(tag, mat):
        def record(name, s):
            for dr, h in zip("it", hits(s, ids)):
                out[name + "_" + dr] = h

        record(tag, p.fusion(mat))
        if winner:
            record("b10_" + tag, p.balance(mat, 4, 10))
            if tag == "full":
                record("raw_full", mat)

    def group(a, c, tasks):
        z = prepare(x, y, src, a, c)
        gate = Gate(z.x, z.y, frozen)
        maps = {}
        for tag, learner in tasks:
            mode = tag if tag in ("equal", "ordinary_targets") else "full"
            pairs = gate.select(learner, mode)
            maps[tag] = fit(
                z.x, z.y, pairs, learner, seed if tag == "shuffle" else None
            )
            if winner and tag != "shuffle":
                diagnostics[tag] = pairs
        # No held-out inputs are used to derive updates, thresholds or pivots.
        u = center(project(ex, src, z.a), z.mx, z.c)
        v = center(project(ey, src, z.a), z.my, z.c)
        ox, oy = z.x.mean(0), z.y.mean(0)
        if winner and a and c:
            store("no_update", u @ v.T)
        for tag, learner in tasks:
            store(tag, apply(u, v, ox, oy, maps[tag], learner))

    if not winner:
        group(0.15, 0.5, [(k, k) for k in GRID])
        return out, {}
    assert winner in GRID
    tasks = [(k, winner) for k in ("full", "equal", "ordinary_targets", "shuffle")]
    if winner != "rotation":
        tasks.append(("gated_rotation", "rotation"))
    group(0.15, 0.5, tasks)
    group(0, 0.5, [("no_source", winner)])
    group(0.15, 0, [("no_center", winner)])
    store("frozen", ex @ ey.T)
    if winner == "rotation":
        for dr in "it":
            for pre in ("", "b10_"):
                out[pre + "gated_rotation_" + dr] = out[pre + "full_" + dr]
        diagnostics["gated_rotation"] = diagnostics["full"]
    with np.load(HERE / f"centered_{d}_{m}_{seed}.npz", allow_pickle=False) as prev:
        np.testing.assert_array_equal(counts, prev["counts"])
        for dr in "it":
            for prefix in ("", "b10_"):
                for tag in ("no_update", "frozen"):
                    k = prefix + tag + "_" + dr
                    np.testing.assert_array_equal(prev[k], out[k])
                out[prefix + "previous_" + dr] = prev[prefix + "full_" + dr]
    if seed == 42:
        with np.load(OUT / f"screen_{d}_{m}.npz", allow_pickle=False) as scr:
            for dr in "it":
                np.testing.assert_array_equal(scr[winner + "_" + dr], out["full_" + dr])
                np.testing.assert_array_equal(
                    scr["rotation_" + dr], out["gated_rotation_" + dr]
                )
    owner = diagnostic_owners(d, m, x, y)
    diagnostic = {tag: audit(ps, owner) for tag, ps in diagnostics.items()}
    assert diagnostic["full"]["count"] == diagnostic["equal"]["count"]
    assert abs(diagnostic["full"]["weight"] - diagnostic["equal"]["weight"]) < 0.001
    return out, diagnostic


def write_arrays(path, arrays):
    with path.open("xb") as f:
        np.savez_compressed(f, **arrays)
    return p.sha(path)


def screen():
    scores = {k: [] for k in GRID}
    files = {}
    for d, m in p.DEV:
        out, _ = cell(d, m, 42)
        path = OUT / f"screen_{d}_{m}.npz"
        files[path.name] = write_arrays(path, out)
        for k in GRID:
            scores[k].extend(100 * out[k + "_" + dr].mean() for dr in "it")
    avg = {k: float(np.mean(v)) for k, v in scores.items()}
    win = max(avg, key=avg.get)
    p.dump(OUT / "selection.json", dict(plan=PLAN, files=files, mean=avg, winner=win))
    print("seed 42", avg, "locked", win, flush=True)


def selection():
    lock = p.read(OUT / "selection.json")
    assert lock["plan"] == PLAN
    scores = {k: [] for k in GRID}
    for d, m in p.DEV:
        path = OUT / f"screen_{d}_{m}.npz"
        assert lock["files"][path.name] == p.sha(path)
        with np.load(path, allow_pickle=False) as z:
            for k in GRID:
                scores[k].extend(100 * z[k + "_" + dr].mean() for dr in "it")
    avg = {k: float(np.mean(v)) for k, v in scores.items()}
    assert avg == lock["mean"] and lock["winner"] == max(avg, key=avg.get)
    return lock["winner"]


def confirm():
    winner = selection()
    for d, m in p.DEV:
        for seed in p.SEEDS:
            name = f"{d}_{m}_{seed}"
            meta = OUT / (name + ".json")
            if meta.exists():
                continue
            out, diag = cell(d, m, seed, winner)
            digest = write_arrays(OUT / (name + ".npz"), out)
            p.dump(meta, dict(plan=PLAN, winner=winner, sha=digest, diagnostics=diag))
            print("checked", name, flush=True)


def report(dest=OUT):
    winner = selection()
    cells = []
    pairs = []
    quality = []
    for d, m in p.DEV:
        for seed in p.SEEDS:
            base = dict(domain=d, model=m, seed=seed)
            name = f"{d}_{m}_{seed}"
            rec = p.read(OUT / (name + ".json"))
            path = OUT / (name + ".npz")
            assert (
                rec["plan"] == PLAN
                and rec["winner"] == winner
                and rec["sha"] == p.sha(path)
            )
            for tag, diag in rec["diagnostics"].items():
                n = diag["count"]
                quality.append(
                    dict(
                        **base,
                        arm=tag,
                        count=n,
                        **{
                            k: 100 * v / n if n else None
                            for k, v in diag.items()
                            if k != "count"
                        },
                    )
                )
            with np.load(path, allow_pickle=False) as z:
                arms = sorted(k[:-2] for k in z.files if k.endswith("_i"))
                for arm in arms:
                    i, t = [100 * z[arm + "_" + dr].mean() for dr in "it"]
                    cells.append(dict(**base, arm=arm, i=i, t=t, mean=(i + t) / 2))
                tests = [
                    ("b10_full" if arm.startswith("b10_") else "full", arm)
                    for arm in arms
                    if arm not in ("full", "b10_full")
                ]
                tests += [("gated_rotation", ref) for ref in ("previous", "no_update")]
                diff = [
                    np.column_stack(
                        [
                            z[a + "_" + dr].astype(float) - z[b + "_" + dr]
                            for a, b in tests
                        ]
                    )
                    for dr in "it"
                ]
                for dr, ci in zip("it", paired(*diff, z["counts"])):
                    for (a, b), (delta, lo, hi) in zip(tests, ci):
                        pairs.append(
                            dict(
                                **base,
                                direction=dr,
                                arm=a,
                                ref=b,
                                delta=delta,
                                lo=lo,
                                hi=hi,
                            )
                        )
    summary = []
    seeds = []
    for arm in arms:
        part = [r for r in cells if r["arm"] == arm]

        def mean(sub):
            return {k: float(np.mean([r[k] for r in sub])) for k in ("i", "t", "mean")}

        for seed in p.SEEDS:
            seeds.append(
                dict(seed=seed, arm=arm, **mean([r for r in part if r["seed"] == seed]))
            )
        for d in ("both", "coco", "educational"):
            row = dict(
                domain=d,
                arm=arm,
                **mean([r for r in part if d in ("both", r["domain"])]),
            )
            summary.append(row)
            if d == "both" or arm in ("full", "no_update", "equal", "shuffle"):
                print(d, arm, *[round(row[k], 4) for k in ("i", "t", "mean")])
    for tag, rows in [
        ("summary", summary),
        ("seeds", seeds),
        ("cells", cells),
        ("quality", quality),
        ("paired", pairs),
    ]:
        save(dest / (tag + ".csv"), rows)


if __name__ == "__main__":
    torch.set_num_threads(6)
    assert p.sha(HERE / "gate.md") == PLAN and p.sha(HERE / "covariance.json") == PREV
    if sys.argv[1:] == ["dev"]:
        OUT.mkdir(exist_ok=False)
        screen()
        confirm()
    elif sys.argv[1:] == ["confirm"]:
        confirm()
    elif sys.argv[1:] != ["report"]:
        raise SystemExit("dev | confirm | report")
    report()
