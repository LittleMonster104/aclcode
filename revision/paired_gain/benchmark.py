"""Fixed gated ACE evaluation on both archived test protocols. No test selection."""

import itertools
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mechanism as mech  # noqa: E402

g = mech.g
p = g.p
OUT = g.HERE / "benchmark"
PLAN = "4c1986f03734255d0448d5a0eb7e5e9bc6d4be025888c655f2a01270ef5dfe1f"
MODES = ("half", "same")
ARMS = (
    "full",
    "frozen",
    "no_update",
    "no_source",
    "no_center",
    "equal",
    "shuffle",
    "trace",
)
SPLITS = {
    "coco": "7f8458e7c948cfcf5bf2e13bc2e8480940b53a724964b65710736adc55c0756f",
    "rsitmd": "f883b9bfc0b355a7748ed5d5afd88d1c314020cdbac2f224cd2f5940256fa73e",
    "educational": "5ca97d9d061bc1055bb970ca8d85509c236ec4cfbdba6a0b77062ed7e3749d57",
}


def check():
    assert p.sha(g.HERE / "benchmark.md") == PLAN
    assert (
        p.sha(g.HERE / "gate.py")
        == "3388a7326437c7b77bdcdaf50e794b50bc83137e7826e38ce99606729b7cdb6c"
    )
    assert (
        p.sha(g.HERE / "run.py")
        == "920729fa572cd99b7b3a56aaeb343410194f9396b2bf41e8a4b045d8d6ef006e"
    )
    assert p.sha(g.OUT / "selection.json") == mech.LOCK and g.selection() == "shared01"
    assert (
        p.SEEDS == (42, 43, 44) and len(p.MODELS) == 4 and set(p.DOMAINS) == set(SPLITS)
    )


def inputs(mode, d, m):
    f = p.ROOT / "features" / f"{d}_test_{m}.pt"
    digest = p.sha(f)
    assert digest == p.read(p.OUT / "features.json")[f.name]["sha256"]
    data = p.load(f)
    assert data["metadata"]["split"] == "test" and not data["metadata"]["smoke_test"]
    n = len(data["image_features"])
    if mode == "same":
        first = second = (
            data["image_features"],
            data["text_features"],
            data["image_ids"],
        )
    else:
        assert mode == "half"
        path = p.R / p.HELD / "splits" / f"{d}_splitseed42.json"
        assert p.sha(path) == SPLITS[d]
        sp = p.read(path)
        a, b = sp["adapt_indices"], sp["evaluation_indices"]
        assert sorted(a + b) == list(range(n)) and sp["seed"] == 42
        first, second = p.subset(data, a), p.subset(data, b)
        assert len(first[1]) + len(second[1]) == len(data["text_features"])
    for x, y, ids in (first, second):
        assert len(ids) == len(y) and torch.equal(ids, ids.sort().values)
        assert len(torch.bincount(ids)) == len(x) and torch.bincount(ids).min() > 0
    return first, second, digest


def fit(x, y, src, frozen, a, c, seed):
    # No evaluation tensors, owner vector or metrics in this interface.
    z = g.prepare(x, y, src, a, c)
    gate = g.Gate(z.x, z.y, frozen)
    ps = gate.select("shared01")
    w = g.fit(z.x, z.y, ps, "shared01")
    if not a or not c:
        tag = "no_source" if not a else "no_center"
        return z, {tag: w}, {tag: ps}
    alt = gate.select("shared01", "equal")
    assert len(alt.images) == len(ps.images)
    assert (
        abs(float(alt.reliability.double().sum() - ps.reliability.double().sum()))
        < 0.001
    )
    maps = dict(
        full=w,
        no_update=None,
        equal=g.fit(z.x, z.y, alt, "shared01"),
        shuffle=g.fit(z.x, z.y, ps, "shared01", seed),
    )
    maps["trace"] = None
    if w is not None:
        grams = mech.moments(z.x, z.y, ps)
        dim = x.shape[1]
        eye = torch.eye(dim, dtype=torch.float64)
        for name in ("full", "trace_matched"):
            A = eye + (0.1 * dim / len(ps.images)) * grams[name]
            M = torch.linalg.solve(A, eye)
            torch.testing.assert_close(A @ M, eye, atol=1e-9, rtol=0)
            if name == "full":
                torch.testing.assert_close(M.float(), w, atol=1e-7, rtol=0)
            else:
                maps["trace"] = M.float()
    return z, maps, dict(full=ps, equal=alt)


def record(out, tag, mat, ids):
    def add(key, s):
        for dr, rank in zip("it", p.ranks(s, ids)):
            assert 0 <= rank.min() and rank.max() < 65535
            out[key + "_" + dr] = rank.astype(np.uint16)

    add(tag, p.fusion(mat))
    add("b10_" + tag, p.balance(mat, 4, 10))
    if tag == "full":
        add("raw_full", mat)


def reference(mode, d, m, ex, ey, ids):
    out = {"counts": torch.bincount(ids).numpy()}
    record(out, "frozen", ex @ ey.T, ids)
    with np.load(
        p.OUT / "balance" / f"{d}_test_{m}_{mode}.npz", allow_pickle=False
    ) as z:
        for pre, orig in [("", "fusion"), ("b10_", "balanced")]:
            for dr, old in [("i", "i2t"), ("t", "t2i")]:
                for k in (1, 5, 10):
                    np.testing.assert_array_equal(
                        out[pre + "frozen_" + dr] < k, z[orig + "_" + old] < k
                    )
    return out


def run():
    check()
    OUT.mkdir(exist_ok=True)
    for mode, d, m in itertools.product(MODES, p.DOMAINS, p.MODELS):
        (x, y, owner), (ex, ey, ids), digest = inputs(mode, d, m)
        base = reference(mode, d, m, ex, ey, ids)
        frozen = p.fusion(x @ y.T).topk(5, 1).indices
        for seed in p.SEEDS:
            f = OUT / f"{mode}_{d}_{m}_{seed}.npz"
            meta = f.with_suffix(".json")
            if meta.exists():
                prev = p.read(meta)
                assert (
                    prev["plan"] == PLAN
                    and prev["sha"] == p.sha(f)
                    and prev["features"] == digest
                )
                continue
            _, src = p.starts(m, x.shape[1], seed)
            out = base.copy()
            pairs = {}
            for a, c in [(0.15, 0.5), (0, 0.5), (0.15, 0)]:
                z, maps, sel = fit(x, y, src, frozen, a, c, seed)
                pairs.update(sel)
                u = g.center(g.project(ex, src, a), z.mx, c)
                v = g.center(g.project(ey, src, a), z.my, c)
                for tag, w in maps.items():
                    record(
                        out,
                        tag,
                        g.apply(u, v, z.x.mean(0), z.y.mean(0), w, "shared01"),
                        ids,
                    )
            assert len(out) == 35
            diagnostics = {key: g.audit(ps, owner) for key, ps in pairs.items()}
            sha = g.write_arrays(f, out)
            p.dump(
                meta,
                dict(
                    plan=PLAN,
                    selection=mech.LOCK,
                    mode=mode,
                    domain=d,
                    model=m,
                    seed=seed,
                    features=digest,
                    split=SPLITS[d] if mode == "half" else None,
                    adapt_images=len(x),
                    adapt_texts=len(y),
                    eval_images=len(ex),
                    eval_texts=len(ey),
                    diagnostics=diagnostics,
                    sha=sha,
                ),
            )
            print("checked", f.stem, "accepted", len(pairs["full"].images), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(6)
    if sys.argv[1:] != ["run"]:
        raise SystemExit("run")
    run()
