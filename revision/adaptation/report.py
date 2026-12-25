"""Rebuild the diagnostics from saved ranks. No encoders or projectors required."""

import csv
from pathlib import Path
import sys
import json
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pilot as p
from audit import OUT, sha, read, HELD, R
from balance import metric


def write(name, rows):
    with (p.HERE / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def paired(first, second, counts):
    # Use a common set of resampled images in both directions. Columns = contrasts.
    n = len(counts)
    idx = np.cumsum(counts, dtype=np.int64) - counts
    grouped = np.add.reduceat(second, idx, axis=0)
    rng = np.random.default_rng(2027)
    image = []
    text = []
    for _ in range(20):
        sample = rng.integers(n, size=(100, n))
        image.append(100 * first[sample].mean(1))
        text.append(100 * grouped[sample].sum(1) / counts[sample].sum(1)[:, None])
    return [
        np.vstack(
            [100 * x.mean(0), np.percentile(np.concatenate(a), [2.5, 97.5], axis=0)]
        ).T
        for x, a in [(first, image), (second, text)]
    ]


def support(records, k):
    if min(r[k + "_lo"] for r in records) > 0:
        return "+"
    if max(r[k + "_hi"] for r in records) < 0:
        return "-"
    return "?"


def ranks_for(row):
    stem = p.HERE / row["stage"] / f"{row['domain']}_{row['model']}_{row['seed']}.npz"
    assert sha(stem) == row["sha"] and row["plan"] == sha(p.HERE / "plan.md")
    with np.load(stem) as z:
        cnt = z["counts"].astype(int)
        assert np.all(cnt > 0)
        data = {tag: (z[tag + "_i"], z[tag + "_t"]) for tag in row["scores"]}
    for tag, (a, b) in data.items():
        assert (
            len(a) == len(cnt)
            and len(b) == cnt.sum()
            and a.max() < len(b)
            and b.max() < len(a)
        )
        assert row["scores"][tag] == [100 * np.mean(v == 0) for v in (a, b)]
    return cnt, data


def validate(lock):
    dev = []
    for ds, m in p.DEV:
        for seed in p.SEEDS:
            row = read(p.HERE / "dev" / f"{ds}_{m}_{seed}.json")
            assert (row["domain"], row["model"], row["seed"], row["stage"]) == (
                ds,
                m,
                seed,
                "dev",
            )
            assert row["configs"] == [
                p.SKIP,
                *(p.GRID if seed == 42 else p.finalists(lock["screen"])),
            ]
            ranks_for(row)
            dev.append(row)
    assert p.select(dev) == lock
    tab = []
    for k in lock["screen"]:
        runs = [r for r in dev if k in r["scores"]]
        v = dict(
            config=k,
            runs=len(runs),
            screen=lock["screen"][k],
            confirmed=lock["confirmed"].get(k, ""),
        )
        for ds in ("coco", "educational"):
            q = [r for r in runs if r["domain"] == ds]
            gap = np.mean(
                [np.subtract(r["scores"][k], r["scores"]["skip"]) for r in q], 0
            )
            for dr, g in zip(("i", "t"), gap):
                v[ds + "_" + dr] = g
        tab.append(v)
    write("development", tab)
    return sum(len(r["configs"]) - 1 for r in dev)


def contrasts(lock):
    winner, div = lock["learned"], lock["div"]
    mode, _, anchor, rate = div.split("-")
    pairs = [
        ("winner", winner, "skip"),
        ("div", div, "skip"),
        ("original", "original", "skip"),
        ("winner_B10", "B10_" + winner, "B10_skip"),
        ("div_B10", "B10_" + div, "B10_skip"),
    ]
    for method in ("Shard", "Suniform", "Ssoft", "Sbi", "Fhard", "Fdiv"):
        pairs.append(("div_minus_" + method, div, f"{mode}-{method}-{anchor}-{rate}"))
    for branch in p.MODES:
        if branch != mode:
            pairs.append(("div_minus_" + branch, div, f"{branch}-Sdiv-{anchor}-{rate}"))
    pairs.extend(
        [
            ("anchor_minus_none", f"{mode}-Sdiv-10-{rate}", f"{mode}-Sdiv-0-{rate}"),
            ("low_minus_high", f"{mode}-Sdiv-{anchor}-4", f"{mode}-Sdiv-{anchor}-3"),
        ]
    )
    # Direct supplementary comparisons, not further selection criteria.
    pairs.append(("winner_minus_original", winner, p.ORIGINAL))
    pairs.append(("winner_minus_small_step", winner, "shared-Fhard-0-5"))
    pairs.extend(
        ("skip_reference_" + cfg, cfg, p.SKIP) for cfg in lock["test"] if cfg != p.SKIP
    )
    distinct = {}
    for name, left, right in pairs:
        if left != right:
            distinct.setdefault((left, right), name)
    return [(label, a, b) for (a, b), label in distinct.items()]


def audit_test(key, d, seed, cnt, data):
    split = read(R / HELD / "splits" / f"{d}_splitseed42.json")
    np.testing.assert_array_equal(
        cnt, np.array(read(OUT / "caption_counts.json")[d])[split["evaluation_indices"]]
    )
    diff = 0
    with np.load(OUT / "balance" / f"{key}_half.npz") as old:
        for tag, prior in [("skip", "fusion"), ("B10_skip", "balanced")]:
            for dr, v in zip(("i2t", "t2i"), data[tag]):
                np.testing.assert_array_equal(v == 0, old[prior + "_" + dr] == 0)
    for rate, name in [(3, "swap_heldout"), (5, "swap_low")]:
        with np.load(OUT / name / f"{key}.npz") as old:
            for dr, v in zip(("i", "t"), data[f"shared-Fhard-0-{rate}"]):
                diff += int(np.sum((v == 0) != (old[f"{seed}_0_{dr}"] == 0)))
    return diff


def average(rows, fields):
    return {k: float(np.mean([r[k] for r in rows])) for k in fields}


def main():
    lock = read(p.HERE / "selection.json")
    dev_n = validate(lock)
    pairs = contrasts(lock)
    detail = []
    cells = []
    all_scores = []
    diff = 0
    for d in p.DOMAINS:
        for m in p.MODELS:
            for seed in p.SEEDS:
                row = read(p.HERE / "test" / f"{d}_{m}_{seed}.json")
                assert (row["domain"], row["model"], row["seed"], row["stage"]) == (
                    d,
                    m,
                    seed,
                    "test",
                )
                assert (
                    row["configs"] == lock["test"] and row["strong"] == lock["strong"]
                )
                cnt, rr = ranks_for(row)
                diff += audit_test(f"{d}_test_{m}", d, seed, cnt, rr)
                hits = {
                    k: [(v == 0).astype(float) for v in pair] for k, pair in rr.items()
                }
                for k, rank in rr.items():
                    measures = metric(rank)
                    all_scores.append(
                        dict(
                            domain=d,
                            model=m,
                            seed=seed,
                            config=k,
                            **{
                                f"{dr}_r{cut}": v
                                for dr, vals in measures.items()
                                for cut, v in zip((1, 5, 10), vals)
                            },
                        )
                    )
                delta = [
                    np.column_stack([hits[a][j] - hits[b][j] for _, a, b in pairs])
                    for j in (0, 1)
                ]
                ci = paired(*delta, cnt)
                for ix, (label, a, b) in enumerate(pairs):
                    record = dict(
                        domain=d, model=m, seed=seed, contrast=label, left=a, right=b
                    )
                    for j, dr in enumerate(("i", "t")):
                        point, lo, hi = ci[j][ix]
                        assert np.isclose(
                            point, row["scores"][a][j] - row["scores"][b][j]
                        )
                        record.update(
                            {
                                dr + "_left": row["scores"][a][j],
                                dr + "_right": row["scores"][b][j],
                                dr: point,
                                dr + "_lo": lo,
                                dr + "_hi": hi,
                            }
                        )
                    record["both"] = (record["i"] + record["t"]) / 2
                    detail.append(record)
            fields = ["i_left", "i_right", "t_left", "t_right", "i", "t", "both"]
            for label, _, _ in pairs:
                rows = [
                    r
                    for r in detail
                    if (r["domain"], r["model"], r["contrast"]) == (d, m, label)
                ]
                assert len(rows) == 3
                cells.append(
                    dict(
                        domain=d,
                        model=m,
                        contrast=label,
                        **average(rows, fields),
                        i_support=support(rows, "i"),
                        t_support=support(rows, "t"),
                    )
                )
    write("metrics", all_scores)
    write("paired", detail)
    write("cells", cells)
    macro = []
    for ds in (*p.DOMAINS, "all"):
        for label, a, b in pairs:
            rows = [
                r
                for r in cells
                if r["contrast"] == label and (ds == "all" or r["domain"] == ds)
            ]
            assert len(rows) == (12 if ds == "all" else 4)
            count = {
                dr + "_" + name: sum(r[dr + "_support"] == sign for r in rows)
                for dr in ["i", "t"]
                for sign, name in [("+", "pos"), ("-", "neg")]
            }
            result = dict(
                domain=ds,
                contrast=label,
                left=a,
                right=b,
                **average(rows, fields),
                **count,
            )
            macro.append(result)
            if (
                label in ("winner", "div", "winner_B10", "original", "div_B10")
                or ds == "all"
            ):
                print(
                    ds, label, *(round(result[k], 4) for k in ["i", "t", "both"]), count
                )
    write("contrasts", macro)
    metrics = []
    for ds in (*p.DOMAINS, "all"):
        for cfg in sorted({r["config"] for r in all_scores}):
            rows = [
                r
                for r in all_scores
                if r["config"] == cfg and (ds == "all" or r["domain"] == ds)
            ]
            metrics.append(
                dict(
                    domain=ds,
                    config=cfg,
                    **average(rows, [k for k in rows[0] if "_r" in k]),
                )
            )
    write("means", metrics)
    info = dict(
        selection_sha=sha(p.HERE / "selection.json"),
        dev_runs=dev_n,
        test_runs=(len(lock["test"]) - 1) * 36,
        baseline_checks=144,
        replayed_hard_hit_disagreements=diff,
        contrast_intervals=2 * len(detail),
    )
    print(info)
    (p.HERE / "checks.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
