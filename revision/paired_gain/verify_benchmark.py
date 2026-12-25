"""Independent checks of benchmark CSVs from rank vectors and cluster multiplicities."""

import csv
import sys
from pathlib import Path
from itertools import product
from collections import Counter
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_report as br  # noqa: E402

b, p = br.b, br.p


def read(name):
    with (b.OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def verify():
    b.check()
    rows = read("paired")
    cells = read("cells")
    summary = read("summary")
    effects = read("effects")
    assert (
        len(rows) == 2160
        and len(cells) == 1224
        and len(effects) == 720
        and len(summary) == 136
    )

    def sub(records, key):
        return [
            r
            for r in records
            if (r["protocol"], r["domain"], r["model"], int(r["seed"])) == key
        ]

    maxerror = 0
    N = 0
    for mode, d, m in product(b.MODES, p.DOMAINS, p.MODELS):
        matrices = []
        expected = []
        texts = []
        ref = None
        for seed in p.SEEDS:
            key = mode, d, m, seed
            rec, counts, z = br.load(*key)
            if ref is None:
                ref = counts
            np.testing.assert_array_equal(ref, counts)
            n = len(counts)
            owner = np.repeat(np.arange(n), counts)
            assert (
                rec["diagnostics"]["full"]["count"]
                == rec["diagnostics"]["equal"]["count"]
            )
            assert (
                rec["adapt_images"] + n
                == (2 if mode == "same" else 1)
                * p.read(p.OUT / "features.json")[f"{d}_test_{m}.pt"]["images"]
            )
            if mode == "half":
                with np.load(
                    p.HERE / "test" / f"{d}_{m}_{seed}.npz", allow_pickle=False
                ) as prev:
                    np.testing.assert_array_equal(counts, prev["counts"])
                    for prefix in ("", "b10_"):
                        for dr in "it":
                            np.testing.assert_array_equal(
                                z[prefix + "frozen_" + dr] < 1,
                                prev[prefix.upper() + "skip_" + dr] < 1,
                            )
            own = sub(cells, key)
            assert len(own) == 17 and {r["arm"] for r in own} == set(br.TAGS)
            for r in own:
                for dr in "it":
                    hist = np.bincount(z[r["arm"] + "_" + dr], minlength=10)
                    for k in (1, 5, 10):
                        assert (
                            abs(
                                100 * hist[:k].sum() / hist.sum()
                                - float(r[dr + str(k)])
                            )
                            < 1e-9
                        )
                assert (
                    abs(float(r["avg"]) - (float(r["i1"]) + float(r["t1"])) / 2) < 1e-9
                )
            pair = sub(rows, key)
            assert len(pair) == 30
            for r in pair:
                dr = r["direction"]
                suffix = "_" + dr
                v = (z[r["arm"] + suffix] < 1).astype(float) - (
                    z[r["ref"] + suffix] < 1
                )
                matrices.append(v if dr == "i" else np.bincount(owner, weights=v))
                texts.append(dr == "t")
                expected.append([float(r[k]) for k in ("delta", "lo", "hi")])
        mat = np.stack(matrices, axis=1)
        text = np.array(texts)
        rng = np.random.default_rng(2027)
        draws = []
        for _ in range(20):
            mult = np.stack(
                [np.bincount(ix, minlength=n) for ix in rng.integers(n, size=(100, n))]
            ).astype(float)
            draws.append(
                100 * (mult @ mat) / np.where(text, (mult @ counts)[:, None], n)
            )
        point = 100 * mat.sum(0) / np.where(text, len(owner), n)
        got = np.column_stack(
            [point, np.quantile(np.vstack(draws), [0.025, 0.975], axis=0).T]
        )
        maxerror = max(maxerror, float(np.max(np.abs(got - np.array(expected)))))
        N += len(got)
    assert maxerror < 1e-9 and N == len(rows)
    for v in summary:
        subrows = [
            r
            for r in cells
            if r["arm"] == v["arm"]
            and r["protocol"] == v["protocol"]
            and v["domain"] in ("all", r["domain"])
        ]
        for k in ("i1", "t1", "avg"):
            assert abs(np.mean([float(r[k]) for r in subrows]) - float(v[k])) < 1e-9
    for v in effects:
        group = [
            r
            for r in rows
            if all(
                v[k] == r[k]
                for k in ("protocol", "domain", "model", "direction", "arm", "ref")
            )
        ]
        assert len(group) == 3
        signs = Counter(
            1 if float(r["lo"]) > 0 else -1 if float(r["hi"]) < 0 else 0 for r in group
        )
        assert int(v["support"]) == (int(signs[1] == 3) - int(signs[-1] == 3))
        assert (
            abs(float(v["delta"]) - np.mean([float(r["delta"]) for r in group])) < 1e-9
        )
    print(
        "PASS: 72 records, 1224 bidirectional recall rows, 136 summaries, 720 support checks,",
        N,
        "intervals; max error",
        maxerror,
    )


if __name__ == "__main__":
    verify()
