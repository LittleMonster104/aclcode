"""Reconstruct the two test panels from saved ranks without access to features."""

import sys
from pathlib import Path
from itertools import product
from statistics import mean, stdev
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as b  # noqa: E402

p, g = b.p, b.g
OUT = b.OUT
PREF = ("", "b10_")
TAGS = [pre + a for pre in PREF for a in b.ARMS] + ["raw_full"]
TESTS = [
    ("b10_full" if k.startswith("b10_") else "full", k)
    for k in TAGS
    if k not in ("full", "b10_full")
]
DOM = dict(zip(p.DOMAINS, ["COCO", "RSITMD", "Edu"]))
MOD = dict(zip(p.MODELS, ["B/32", "L/14", "Base", "SO400M"]))
NAMES = {
    "frozen": "Frozen",
    "no_source": "w/o Source",
    "no_center": "w/o Centering",
    "equal": "w/o Gating",
    "no_update": "w/o Refinement",
    "full": "ACE Full",
    "trace": "Matched trace",
    "shuffle": "Shuffled",
}


def load(mode, d, m, seed):
    f = OUT / f"{mode}_{d}_{m}_{seed}.npz"
    rec = p.read(f.with_suffix(".json"))
    assert (mode, d, m, seed) == tuple(
        rec[k] for k in ("mode", "domain", "model", "seed")
    )
    assert (
        rec["plan"] == b.PLAN
        and rec["selection"] == b.mech.LOCK
        and p.sha(f) == rec["sha"]
    )
    assert (
        rec["features"] == p.read(p.OUT / "features.json")[f"{d}_test_{m}.pt"]["sha256"]
    )
    assert rec["split"] == (b.SPLITS[d] if mode == "half" else None)
    with np.load(f, allow_pickle=False) as z:
        out = dict(z)
    counts = out.pop("counts")
    assert (
        len(counts) == rec["eval_images"]
        and counts.sum() == rec["eval_texts"]
        and counts.min() > 0
    )
    assert set(out) == {k + "_" + dr for k in TAGS for dr in "it"}
    for key, v in out.items():
        n, limit = (
            (len(counts), counts.sum())
            if key.endswith("_i")
            else (counts.sum(), len(counts))
        )
        assert v.shape == (n,) and v.dtype == np.uint16 and v.max() < limit
    with np.load(
        p.OUT / "balance" / f"{d}_test_{m}_{mode}.npz", allow_pickle=False
    ) as z:
        for pre, orig in [("", "fusion"), ("b10_", "balanced")]:
            for dr, old in [("i", "i2t"), ("t", "t2i")]:
                for k in (1, 5, 10):
                    np.testing.assert_array_equal(
                        out[pre + "frozen_" + dr] < k, z[orig + "_" + old] < k
                    )
    return rec, counts, out


def analyze():
    cells = []
    contrasts = []
    quality = []
    for mode, d, m, seed in product(b.MODES, p.DOMAINS, p.MODELS, p.SEEDS):
        rec, counts, z = load(mode, d, m, seed)
        base = dict(protocol=mode, domain=d, model=m, seed=seed)
        for arm, q in rec["diagnostics"].items():
            n = q["count"]
            assert 0 <= n <= rec["adapt_images"]
            quality.append(
                dict(
                    **base,
                    arm=arm,
                    accepted=n,
                    percentage=100 * n / rec["adapt_images"],
                    **{
                        k: 100 * v / n if n else None
                        for k, v in q.items()
                        if k != "count"
                    },
                )
            )
        for arm in TAGS:
            vals = {
                dr + str(k): 100 * float((z[arm + "_" + dr] < k).mean())
                for dr in "it"
                for k in (1, 5, 10)
            }
            cells.append(
                dict(**base, arm=arm, **vals, avg=(vals["i1"] + vals["t1"]) / 2)
            )
        diffs = [
            np.column_stack(
                [
                    (z[a + "_" + dr] == 0).astype(float) - (z[k + "_" + dr] == 0)
                    for a, k in TESTS
                ]
            )
            for dr in "it"
        ]
        for dr, intervals in zip("it", g.paired(*diffs, counts)):
            for (a, k), (delta, lo, hi) in zip(TESTS, intervals):
                contrasts.append(
                    dict(**base, direction=dr, arm=a, ref=k, delta=delta, lo=lo, hi=hi)
                )
    return cells, contrasts, quality


def summarize(cells, contrasts):
    summary = []
    effects = []
    for mode, domain, arm in product(b.MODES, ["all"] + p.DOMAINS, TAGS):
        sub = [
            r
            for r in cells
            if r["protocol"] == mode
            and r["arm"] == arm
            and domain in ("all", r["domain"])
        ]
        assert len(sub) == (36 if domain == "all" else 12)
        seeds = {
            f"seed{s}": mean(r["avg"] for r in sub if r["seed"] == s) for s in p.SEEDS
        }
        summary.append(
            dict(
                protocol=mode,
                domain=domain,
                arm=arm,
                **{k: mean(v[k] for v in sub) for k in ("i1", "t1", "avg")},
                **seeds,
            )
        )
    groups = {}
    for v in contrasts:
        groups.setdefault(
            tuple(
                v[k] for k in ("protocol", "domain", "model", "direction", "arm", "ref")
            ),
            [],
        ).append(v)
    for (mode, d, m, dr, arm, ref), sub in groups.items():
        assert sorted(v["seed"] for v in sub) == list(p.SEEDS)
        sign = (
            1
            if min(v["lo"] for v in sub) > 0
            else -1
            if max(v["hi"] for v in sub) < 0
            else 0
        )
        effects.append(
            dict(
                protocol=mode,
                domain=d,
                model=m,
                direction=dr,
                arm=arm,
                ref=ref,
                delta=mean(v["delta"] for v in sub),
                support=sign,
            )
        )
    return summary, effects


def decision(summary):
    index = {(r["protocol"], r["domain"], r["arm"]): r for r in summary}
    result = []
    for mode in b.MODES:
        for ref in (
            "frozen",
            "no_update",
            "no_source",
            "no_center",
            "raw_full",
            "shuffle",
            "equal",
        ):

            def diff(d, k):
                return index[mode, d, "full"][k] - index[mode, d, ref][k]

            delta = diff("all", "avg")
            smallest = min(diff("all", f"seed{s}") for s in p.SEEDS)
            loss = [
                d + "_" + k for d in p.DOMAINS for k in ("i1", "t1") if diff(d, k) < 0
            ]
            main = ref in ("frozen", "no_update")
            result.append(
                dict(
                    protocol=mode,
                    ref=ref,
                    delta=delta,
                    min_seed=smallest,
                    declines=";".join(loss),
                    passed=smallest > 0 and (not main or (delta >= 0.20 and not loss)),
                )
            )
    return result


def tables(dest, cells, summary, effects):
    def write(name, rows):
        (dest / f"benchmark_{name}.tex").write_text(
            "".join(" & ".join(row) + r"\\" + "\n" for row in rows)
        )

    def delta(v):
        value = v["delta"]
        label = f"{value:+.2f}" if abs(value) >= 0.005 else "0.00"
        return "$" + label + ("^{*}" if v["support"] else "") + "$"

    index = {(r["protocol"], r["domain"], r["arm"]): r for r in summary}
    effect = {
        (v["protocol"], v["domain"], v["model"], v["direction"], v["ref"]): v
        for v in effects
    }
    means = []
    for arm, label in NAMES.items():
        means.append(
            [label]
            + [
                f"{index[mode,d,arm]['avg']:.2f}"
                for mode in b.MODES
                for d in [*p.DOMAINS, "all"]
            ]
            + [f"{index[mode,'all','b10_'+arm]['avg']:.2f}" for mode in b.MODES]
        )
    write("means", means)
    for mode in b.MODES:
        rows = []
        for d, m in product(p.DOMAINS, p.MODELS):
            sub = [
                v
                for v in cells
                if v["protocol"] == mode
                and v["domain"] == d
                and v["model"] == m
                and v["arm"] == "full"
            ]
            assert len(sub) == 3
            row = [DOM[d], MOD[m]]
            for dr in "it":
                values = [v[dr + "1"] for v in sub]
                row.append(f"${mean(values):.2f}\\pm{stdev(values):.2f}$")
                row.extend(f"{mean(v[dr+str(k)] for v in sub):.2f}" for k in (5, 10))
                row.extend(
                    delta(effect[mode, d, m, dr, ref])
                    for ref in ("frozen", "no_update")
                )
            rows.append(row)
        write(mode, rows)
    rows = []
    for d, m in product(p.DOMAINS, p.MODELS):
        row = [DOM[d], MOD[m]]
        for mode, dr in product(b.MODES, "it"):
            sub = [
                v[dr + "1"]
                for v in cells
                if v["protocol"] == mode
                and v["domain"] == d
                and v["model"] == m
                and v["arm"] == "b10_full"
            ]
            row.append(f"{mean(sub):.2f}")
            row.extend(
                delta(effect[mode, d, m, dr, ref])
                for ref in ("b10_frozen", "b10_no_update")
            )
        rows.append(row)
    write("b10", rows)


def report(dest, tdir):
    b.check()
    cells, contrasts, quality = analyze()
    summary, effects = summarize(cells, contrasts)
    for tag, rows in [
        ("cells", cells),
        ("paired", contrasts),
        ("quality", quality),
        ("summary", summary),
        ("effects", effects),
        ("criteria", decision(summary)),
    ]:
        g.save(dest / (tag + ".csv"), rows)
    tables(tdir, cells, summary, effects)
    print(
        "verified 72 test records;",
        len(cells),
        "rank summaries;",
        len(contrasts),
        "paired intervals",
    )
    for v in summary:
        if v["domain"] == "all" or v["arm"] in ("frozen", "no_update", "full"):
            print(
                v["protocol"],
                v["domain"],
                v["arm"],
                *[round(v[k], 4) for k in ("i1", "t1", "avg")],
            )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Supply the output table directory")
    report(OUT, Path(sys.argv[1]).resolve())
