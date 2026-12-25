"""Fixed validation controls to distinguish cross- from within-modality statistics."""

import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate as g  # noqa: E402

p = g.p
OUT = g.HERE / "mechanism"
LOCK = "60759cf95ad07f4b17125f5cf2a67c8ad063e6912fa5e0f4866797a0ac921c2e"


def moments(x, y, ps):
    u = x[ps.images].double()
    v = g.target(y, ps).double()
    r = ps.reliability.double()[:, None]
    u = u - (u * r).sum(0) / r.sum()
    v = v - (v * r).sum(0) / r.sum()
    M = u.T @ (r * u) + v.T @ (r * v)
    C = u.T @ (r * v)
    paired = M - C - C.T
    torch.testing.assert_close(paired, (u - v).T @ (r * (u - v)), atol=1e-10, rtol=0)
    assert 0 < paired.trace() and 0 < M.trace()
    return dict(
        full=paired, independent=M, trace_matched=M * (paired.trace() / M.trace())
    )


def cell(d, m, seed):
    assert (d, m) in p.DEV
    x, y, (ex, ey, ids) = p.inputs(d, m, "val")
    _, src = p.starts(m, x.size(1), seed)
    z = g.prepare(x, y, src, 0.15, 0.5)
    ps = g.Gate(z.x, z.y, p.fusion(x @ y.T).topk(5, 1).indices).select("shared01")
    grams = moments(z.x, z.y, ps)
    n = len(ps.images)
    dim = x.shape[1]
    eye = torch.eye(dim, dtype=torch.float64)
    u = g.center(g.project(ex, src, 0.15), z.mx, 0.5)
    v = g.center(g.project(ey, src, 0.15), z.my, 0.5)
    out = {"counts": torch.bincount(ids).numpy()}
    for tag, gram in grams.items():
        A = eye + (0.1 * dim / n) * gram
        w = torch.linalg.solve(A, eye)
        torch.testing.assert_close(A @ w, eye, atol=1e-9, rtol=0)
        mat = g.apply(u, v, z.x.mean(0), z.y.mean(0), w.float(), "shared01")
        for pre, score in [("", p.fusion(mat)), ("b10_", p.balance(mat, 4, 10))]:
            for dr, h in zip("it", g.hits(score, ids)):
                out[pre + tag + "_" + dr] = h
    path = g.OUT / f"{d}_{m}_{seed}.npz"
    assert p.sha(path) == p.read(path.with_suffix(".json"))["sha"]
    with np.load(path, allow_pickle=False) as old:
        for k in out:
            if k == "counts" or "full_" in k:
                np.testing.assert_array_equal(out[k], old[k])
        for k in old.files:
            if "no_update_" in k:
                out[k] = old[k]
    return out


def report(dest=OUT):
    rows = []
    contrasts = []
    summary = []
    meta = p.read(OUT / "records.json")
    assert meta["plan"] == p.sha(g.HERE / "mechanism.md") and meta["selection"] == LOCK
    for d, m in p.DEV:
        for seed in p.SEEDS:
            base = dict(domain=d, model=m, seed=seed)
            path = OUT / f"{d}_{m}_{seed}.npz"
            assert meta["files"][path.name] == p.sha(path)
            with np.load(path, allow_pickle=False) as z:
                arms = sorted(k[:-2] for k in z.files if k.endswith("_i"))
                for arm in arms:
                    i, t = [100 * z[arm + "_" + dr].mean() for dr in "it"]
                    rows.append(dict(**base, arm=arm, i=i, t=t, mean=(i + t) / 2))
                tests = [
                    (pre + a, pre + b)
                    for pre in ("", "b10_")
                    for a, b in [
                        ("full", "independent"),
                        ("full", "trace_matched"),
                        ("independent", "no_update"),
                        ("trace_matched", "no_update"),
                    ]
                ]
                diffs = [
                    np.column_stack(
                        [
                            z[a + "_" + dr].astype(float) - z[b + "_" + dr]
                            for a, b in tests
                        ]
                    )
                    for dr in "it"
                ]
                for dr, ci in zip("it", g.paired(*diffs, z["counts"])):
                    for (a, b), (delta, lo, hi) in zip(tests, ci):
                        contrasts.append(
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
    for d in ("both", "coco", "educational"):
        for a in arms:
            sub = [r for r in rows if r["arm"] == a and d in ("both", r["domain"])]
            avg = {k: float(np.mean([r[k] for r in sub])) for k in ("i", "t", "mean")}
            summary.append(dict(domain=d, arm=a, **avg))
            print(d, a, *[round(v, 4) for v in avg.values()])
    for key, records in [("cells", rows), ("paired", contrasts), ("summary", summary)]:
        g.save(dest / (key + ".csv"), records)


if __name__ == "__main__":
    torch.set_num_threads(6)
    assert p.sha(g.OUT / "selection.json") == LOCK and g.selection() == "shared01"
    if sys.argv[1:] == ["dev"]:
        OUT.mkdir(exist_ok=False)
        files = {}
        for d, m in p.DEV:
            for seed in p.SEEDS:
                out = cell(d, m, seed)
                path = OUT / f"{d}_{m}_{seed}.npz"
                files[path.name] = g.write_arrays(path, out)
                print("matched", d, m, seed, flush=True)
        p.dump(
            OUT / "records.json",
            dict(plan=p.sha(g.HERE / "mechanism.md"), selection=LOCK, files=files),
        )
    elif sys.argv[1:] != ["report"]:
        raise SystemExit("dev | report")
    report()
