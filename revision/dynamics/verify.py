"""Independent paired-hit checks and post-hoc analyses of the pilot."""

import csv
from pathlib import Path
import sys
import json
import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit import OUT, read, draw_diff, R, HELD, MODELS, DOMAINS

HERE = Path(__file__).resolve().parent


def main():
    with (HERE / "paired.csv").open() as f:
        rows = {
            (x["domain"], x["model"], int(x["seed"]), x["mode"], int(x["start"])): x
            for x in csv.DictReader(f)
        }
    tests = []
    cross = []
    stats = []
    for d in DOMAINS:
        sp = read(R / HELD / "splits" / f"{d}_splitseed42.json")
        assert sorted(sp["adapt_indices"] + sp["evaluation_indices"]) == list(
            range(len(read(OUT / "caption_counts.json")[d]))
        )
        for m in MODELS:
            key = f"{d}_test_{m}"
            for seed in (42, 43, 44):
                f = HERE / "records" / f"{key}_{seed}"
                rec = read(f.with_suffix(".json"))
                n = rec["n"]
                assert n == len(sp["evaluation_indices"])
                with np.load(f.with_suffix(".npz")) as z:

                    def hits(tag, dr="i"):
                        return np.unpackbits(
                            z[tag + "_" + dr], count=n if dr == "i" else rec["m"]
                        ).astype(int)

                    for mode, folder in [("high", "swap_heldout"), ("low", "swap_low")]:
                        with np.load(OUT / folder / f"{key}.npz") as old:
                            for dr in ("i", "t"):
                                np.testing.assert_array_equal(
                                    hits("0_pre", dr), old["before_" + dr] == 0
                                )
                                for k in (0, 1):
                                    np.testing.assert_array_equal(
                                        hits(f"0_{mode}_{k}", dr),
                                        old[f"{seed}_{k}_{dr}"] == 0,
                                    )

                    def gap(i, rule):
                        return hits(f"{i}_{rule}_1") - hits(f"{i}_{rule}_0")

                    for rule in ["radius", "drift", "steps"]:
                        v = gap(0, rule)
                        assert (
                            abs(
                                v.mean() * 100
                                - float(rows[d, m, seed, rule, 0]["swap"])
                            )
                            < 1e-9
                        )
                        gain = int((v > 0).sum())
                        loss = int((v < 0).sum())
                        p = binomtest(gain, gain + loss).pvalue if gain + loss else 1.0
                        tests.append(
                            dict(
                                domain=d,
                                model=m,
                                seed=seed,
                                mode=rule,
                                gain=gain,
                                loss=loss,
                                p=p,
                            )
                        )
                    # Direct difference in how matching changes the swap for the two starts.
                    for rule in ["drift", "radius"]:
                        v = (gap(1, rule) - gap(1, "high")) - (
                            gap(0, rule) - gap(0, "high")
                        )
                        ci = draw_diff(v[:, None], np.random.default_rng(2027))[
                            :, 0
                        ].tolist()
                        cross.append(
                            dict(
                                domain=d,
                                model=m,
                                seed=seed,
                                mode=rule,
                                source_minus_identity_change=ci,
                            )
                        )
                    # Descriptive time-course from identical binary outcomes, not a stopping rule.
                    t = len(rec["runs"]["0_high_0"])
                    for j in sorted({0, 1, 2, 4, 8, t}):
                        if j > t:
                            continue
                        tags = [
                            "0_pre"
                            if not j
                            else f"0_high_{k}" + (f"_at{j}" if j < t else "")
                            for k in (0, 1)
                        ]
                        vals = [hits(k).mean() * 100 for k in tags]
                        stats.append([d, m, seed, j, *vals, vals[1] - vals[0]])
    assert len(tests) == 108 and len(cross) == 72
    adj = 0.0
    for idx, row in enumerate(sorted(tests, key=lambda r: r["p"])):
        adj = min(1.0, max(adj, (len(tests) - idx) * row["p"]))
        row["holm"] = adj
    for d in DOMAINS:
        for rule in ["radius", "drift", "steps"]:
            sub = [x for x in tests if x["domain"] == d and x["mode"] == rule]
            print(
                d,
                rule,
                "Holm-positive seeds",
                sum(x["holm"] < 0.05 and x["gain"] > x["loss"] for x in sub),
                "of",
                len(sub),
                "max p",
                max(x["holm"] for x in sub),
            )
            if rule == "steps":
                continue
            for m in MODELS:
                q = np.array(
                    [
                        x["source_minus_identity_change"]
                        for x in cross
                        if x["model"] == m and x["mode"] == rule and x["domain"] == d
                    ]
                )
                print(
                    m,
                    round(q[:, 0].mean(), 3),
                    "-" if max(q[:, 2]) < 0 else "+" if min(q[:, 1]) > 0 else "?",
                )
    (HERE / "sensitivity.json").write_text(
        json.dumps(dict(matched_exact=tests, interaction=cross), indent=2) + "\n"
    )
    with (HERE / "timecourse.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["domain", "model", "seed", "step", "frozen", "source", "swap"])
        w.writerows(stats)
    print(
        "Reference comparison passed on all 36 runs, both directions, two rates and both suppliers."
    )


if __name__ == "__main__":
    main()
