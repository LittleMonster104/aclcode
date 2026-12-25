"""Reconstruct the follow-up tables, including a paired scorer interaction."""

import csv
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from held import p, paired, HERE, OUT

TABLES = HERE.parents[1] / "paper/tables"


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(name, lines):
    text = "\n".join(
        " & ".join(v) + r" \\" if isinstance(v, list) else v for v in lines
    )
    (TABLES / (name + ".tex")).write_text(text + "\n")


def entry(v):
    star = "^{*}" if min(v[:, 1]) > 0 or max(v[:, 2]) < 0 else ""
    val = v[:, 0].mean()
    return f"${val if abs(val)>=.005 else 0:+.2f}{star}$"


def main():
    vals = rows(HERE / "summary.csv")
    lines = []
    for key, label in [
        ("skip", "Skip"),
        ("pseudo5", "Cosine-5"),
        ("bidir5", "Fused-5"),
        ("correct5", "Correct 5"),
        ("correct10", "Correct 10"),
        ("correct20", "Correct 20"),
        ("best1", "Best true"),
        ("all", "All true"),
    ]:
        if key == "correct5":
            lines.append(r"\midrule")
        row = [label]
        for d in ("coco", "educational"):
            (rec,) = [
                a
                for a in vals
                if (a["domain"], a["model"], a["method"]) == (d, "both", key)
            ]
            row.extend(
                [
                    f"{float(rec[k]):.2f}" if rec[k] else "---"
                    for k in ("coverage", "i", "t")
                ]
            )
        lines.append(row)
    save("coverage_val", lines)
    dyn = rows(HERE.parent / "dynamics/domain.csv")
    lines = []
    for d, name in zip(p.DOMAINS, ("COCO", "RSITMD", "Edu")):
        vals = [
            next(
                float(r["swap"])
                for r in dyn
                if (r["domain"], r["start"], r["mode"]) == (d, "0", mode)
            )
            for mode in ("high", "radius", "drift", "steps")
        ]
        lines.append([name, *[f"${v:+.2f}$" for v in vals]])
    save("matched_updates", lines)
    data = rows(HERE / "held_paired.csv")
    lines = []
    output = []
    for d, ds in zip(p.DOMAINS, ("COCO", "RSITMD", "Edu")):
        if lines:
            lines.append(r"\midrule")
        for j, m in enumerate(p.MODELS):
            sub = [r for r in data if (r["domain"], r["model"]) == (d, m)]
            assert len(sub) == 6
            row = [ds if not j else "", ["B/32", "L/14", "Base", "SO400M"][j]]
            row.extend(
                f"{np.mean([float(r[k]) for r in sub]):.2f}"
                for k in ("coverage_raw", "coverage_ids")
            )
            interactions = []
            for seed in p.SEEDS:
                file = f"{d}_{m}_{seed}.npz"
                with np.load(OUT / file) as z, np.load(p.HERE / "test" / file) as ref:
                    delta = []
                    for dr in ("i", "t"):

                        def hits(items, tag):
                            return (items[tag + "_" + dr] == 0).astype(float)

                        f = hits(z, "fusion") - hits(ref, "skip")
                        b = hits(z, "B10") - hits(ref, "B10_skip")
                        delta.append((b - f)[:, None])
                    ci = [v[0] for v in paired(*delta, z["counts"])]
                    interactions.append(ci)
                    for dr, v in zip(("i", "t"), ci):
                        check = sum(
                            (1 if r["scorer"] == "B10" else -1)
                            * float(r[dr + "_vs_skip"])
                            for r in sub
                            if int(r["seed"]) == seed
                        )
                        assert abs(check - v[0]) < 1e-8
                        output.append([d, m, seed, dr, *v])
            for scoring, base in [
                ("fusion", "raw5"),
                ("fusion", "skip"),
                ("B10", "skip"),
            ]:
                for dr in ("i", "t"):
                    key = dr + "_vs_" + base
                    row.append(
                        entry(
                            np.array(
                                [
                                    [float(r[key + k]) for k in ("", "_lo", "_hi")]
                                    for r in sub
                                    if r["scorer"] == scoring
                                ]
                            )
                        )
                    )
            row.append(entry(np.array(interactions)[:, 0]))
            lines.append(row)
    save("coverage_held", lines)
    with (HERE / "interaction.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "domain",
                "model",
                "seed",
                "direction",
                "B10_minus_fusion_effect",
                "lo",
                "hi",
            ]
        )
        w.writerows(output)


if __name__ == "__main__":
    main()
