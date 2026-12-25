"""Check the gated pilot using synthetic examples and archived validation hits."""

import contextlib
import csv
import io
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
from torch.nn.functional import normalize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mechanism as mech  # noqa: E402

g = mech.g


def synthetic():
    torch.manual_seed(2027)
    x = normalize(torch.randn(90, 16), dim=1)
    y = normalize(
        torch.cat([x + 0.02 * torch.randn_like(x), torch.randn(200, 16)]), dim=1
    )
    scores = g.p.fusion(x @ y.T)
    top = scores.topk(5, 1).indices
    # Reject the first example by excluding its match from frozen top five.
    top[0] = scores[0].topk(10).indices[5:]
    gate = g.Gate(x, y, top)
    pairs = gate.select("shared01")
    assert 0 not in pairs.images and len(pairs.images) > 20
    assert len(gate.select("rotation").images) == 9
    eligible = pairs.weights > 0
    assert (
        (pairs.captions[:, :, None] == top[pairs.images, None, :]).any(-1)[eligible]
    ).all()
    assert (scores.argmax(0)[pairs.captions] == pairs.images[:, None])[eligible].all()
    control = gate.select("shared01", "equal")
    torch.testing.assert_close(pairs.reliability.sum(), control.reliability.sum())
    assert torch.equal(
        control.images,
        scores.max(1).values.argsort(descending=True)[: len(pairs.images)],
    )
    v = g.target(y, pairs)
    perm = torch.randperm(len(v), generator=torch.Generator().manual_seed(42))
    torch.testing.assert_close(v[perm], g.target(y, pairs, 42))
    empty = g.Gate(x, torch.ones_like(y), top).select("shared01")
    assert not len(empty.images) and g.fit(x, y, empty, "shared01") is None
    assert torch.equal(g.apply(x, y, x.mean(0), y.mean(0), None, "shared01"), x @ y.T)
    G = mech.moments(x, y, pairs)
    torch.testing.assert_close(G["full"].trace(), G["trace_matched"].trace())
    u = x[pairs.images].double()
    v = v.double()
    r = pairs.reliability.double()
    r = r / r.sum()
    # Direct expected centered outer product under the product of marginals.
    diff = u[:, None, :] - v[None, :, :]
    diff -= ((u - v) * r[:, None]).sum(0)
    expected = (
        torch.einsum("i,j,ijd,ije->de", r, r, diff, diff)
        * pairs.reliability.double().sum()
    )
    torch.testing.assert_close(G["independent"], expected, atol=1e-10, rtol=0)
    for name, beta in g.BETA.items():
        w = g.fit(x, y, pairs, name)
        eigen = torch.linalg.eigvalsh(w)
        assert eigen.min() > 0 and eigen.max() < 1.00001
        H = np.eye(x.shape[1]) + beta * x.shape[1] / len(v) * G["full"].numpy()
        np.testing.assert_allclose(w.numpy(), np.linalg.inv(H), atol=1e-7, rtol=0)
    print(
        "PASS synthetic gate, ties, fallback, shuffle, independent expectation and solver"
    )


def check_intervals(module):
    with (module.OUT / "paired.csv").open() as f:
        rows = list(csv.DictReader(f))
    nchecks = 0
    for d, m in g.p.DEV:
        for seed in g.p.SEEDS:
            part = [
                r
                for r in rows
                if (r["domain"], r["model"], int(r["seed"])) == (d, m, seed)
            ]
            with np.load(module.OUT / f"{d}_{m}_{seed}.npz", allow_pickle=False) as z:
                counts = z["counts"]
                n = len(counts)
                owner = np.repeat(np.arange(n), counts)

                def grouped(row):
                    dr = "_" + row["direction"]
                    delta = z[row["arm"] + dr].astype(float) - z[row["ref"] + dr]
                    return delta if dr == "_i" else np.bincount(owner, weights=delta)

                matrix = np.stack([grouped(row) for row in part], axis=1)
                text = np.array([r["direction"] == "t" for r in part])
                point = 100 * matrix.sum(0) / np.where(text, len(owner), n)
                draws = []
                rng = np.random.default_rng(2027)
                for _ in range(20):
                    mult = np.stack(
                        [
                            np.bincount(v, minlength=n)
                            for v in rng.integers(n, size=(100, n))
                        ]
                    ).astype(float)
                    draws.append(
                        100
                        * (mult @ matrix)
                        / np.where(text, (mult @ counts)[:, None], n)
                    )
                estimates = np.column_stack(
                    [point, np.quantile(np.vstack(draws), [0.025, 0.975], axis=0).T]
                )
                ref = np.array(
                    [[float(r[k]) for k in ("delta", "lo", "hi")] for r in part]
                )
                np.testing.assert_allclose(estimates, ref, atol=1e-9, rtol=0)
                nchecks += len(part)
    assert nchecks == len(rows)
    print("PASS", module.OUT.name, nchecks, "paired estimates and intervals")


def reports():
    for module in [g, mech]:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            with contextlib.redirect_stdout(io.StringIO()):
                module.report(dest)
            files = list(dest.glob("*.csv"))
            assert len(files) == (5 if module is g else 3)
            for f in files:
                assert f.read_bytes() == (module.OUT / f.name).read_bytes(), f.name
            print("PASS", module.OUT.name, len(files), "report files identical")
        check_intervals(module)


def screen_replay():
    for d, m in g.p.DEV:
        arrays, _ = g.cell(d, m, 42)
        with np.load(g.OUT / f"screen_{d}_{m}.npz", allow_pickle=False) as z:
            for k, v in arrays.items():
                np.testing.assert_array_equal(v, z[k])
    print("PASS all four screens using direct solver, including unselected arms")


if __name__ == "__main__":
    torch.set_num_threads(6)
    assert (
        g.p.sha(g.HERE / "gate.md") == g.PLAN
        and g.p.sha(g.OUT / "selection.json") == mech.LOCK
    )
    synthetic()
    reports()
    if sys.argv[1:] == ["--replay"]:
        screen_replay()
    elif sys.argv[1:]:
        raise SystemExit("optional: --replay")
