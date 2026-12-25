"""Regenerate pilot summaries from packed paired hits; no model or image load."""

import csv
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit import DOMAINS, MODELS, read, sha, draw_diff

HERE = Path(__file__).resolve().parent
SEEDS = (42, 43, 44)
METHODS = ["high", "radius", "drift", "steps", "low"]


def save(name, rows):
    with (HERE / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def mean(rows, key):
    return float(np.mean([v[key] for v in rows]))


def sign(triples):
    return (
        "+"
        if min(x[1] for x in triples) > 0
        else "-"
        if max(x[2] for x in triples) < 0
        else "?"
    )


def check(rec, path):
    hits = {}
    with np.load(path) as z:
        assert len(z.files) == 2 * len(rec["snapshots"])
        for tag, row in rec["snapshots"].items():
            for dr, n, metric in [("i", rec["n"], "i2t"), ("t", rec["m"], "t2i")]:
                data = z[tag + "_" + dr]
                assert len(data) == (n + 7) // 8
                h = np.unpackbits(data, count=n).astype(float)
                assert abs(h.mean() * 100 - row[metric]) < 1e-9
                if dr == "i":
                    hits[tag] = h
            assert abs(row["drift"] - (row["image"] + row["text"]) / 2) < 1e-10
            assert 0 < row["alpha"] <= 1
    residual = {}
    for i in (0, 1):
        for metric in ("radius", "drift"):
            pair = [rec["snapshots"][f"{i}_{metric}_{k}"][metric] for k in (0, 1)]
            target = min(rec["snapshots"][f"{i}_high_{k}"][metric] for k in (0, 1))
            residual[f"{i}_{metric}"] = max(abs(x / target - 1) for x in pair)
    lengths = np.array(
        [[s["actual"] for s in rec["runs"][f"0_steps_{k}"]] for k in (0, 1)]
    )
    residual["step"] = float(np.max(abs(lengths[0] / lengths[1] - 1)))
    assert max(residual.values()) < 4e-5
    assert all(
        sum(step["batch"] for step in steps) == rec["selected"]
        for steps in rec["runs"].values()
    )
    return hits, residual


def process(rec, filename):
    hits, residual = check(rec, filename)
    ident = {k: rec[k] for k in ["domain", "model", "seed"]}
    runs = rec["runs"]
    snaps = rec["snapshots"]
    observations = []
    paths = []
    tags = []
    contrasts = []
    for i in (0, 1):
        base = snaps[f"{i}_pre"]
        for rule in METHODS if not i else METHODS[:3]:
            prefix = f"{i}_{rule}_"
            a, b = snaps[prefix + "0"], snaps[prefix + "1"]
            u, v = hits[prefix + "0"], hits[prefix + "1"]
            std = hits[f"{i}_high_1"] - hits[f"{i}_high_0"]
            contrasts.extend(
                [v - u, v - u - std, u - hits[f"{i}_pre"], v - hits[f"{i}_pre"]]
            )
            tags.append(
                dict(
                    **ident,
                    start=i,
                    mode=rule,
                    baseline=base["i2t"],
                    frozen=a["i2t"],
                    source=b["i2t"],
                    t_before=base["t2i"],
                    t_frozen=a["t2i"],
                    t_source=b["t2i"],
                    alpha_f=a["alpha"],
                    alpha_s=b["alpha"],
                    radius_f=a["radius"],
                    radius_s=b["radius"],
                    drift_f=a["drift"],
                    drift_s=b["drift"],
                )
            )
    cis = draw_diff(np.column_stack(contrasts), np.random.default_rng(2027)).T.reshape(
        len(tags), 4, 3
    )
    for row, vals in zip(tags, cis):
        for name, values in zip(["swap", "attenuation", "net_f", "net_s"], vals):
            for col, val in zip(["", "_lo", "_hi"], values):
                row[name + col] = float(val)
        assert np.isclose(row["source"] - row["frozen"], row["swap"])
        observations.append(row)
    for key, steps in runs.items():
        start, method, supplier = key.split("_")
        for j in sorted(set([0, 1, 2, 4, 8, len(steps)])):
            if j > len(steps) or (method == "steps" and j not in (0, len(steps))):
                continue
            tag = (
                start + "_pre" if not j else key if j == len(steps) else f"{key}_at{j}"
            )
            s = snaps[tag]
            paths.append(
                dict(
                    **ident,
                    start=int(start),
                    mode=method,
                    teacher=int(supplier),
                    step=j,
                    path_length=sum(q["actual"] for q in steps[:j]),
                    mean_gradient=mean(steps[:j], "gradient") if j else 0,
                    step_norm=steps[j - 1]["actual"] if j else 0,
                    **s,
                )
            )
    return observations, paths, residual


def validation():
    recs = read(HERE / "validation.json")
    multi = read(HERE / "validation_multi.json")
    rows = []
    for ds, m, i in sorted({(q["domain"], q["model"], q["start"]) for q in recs}):
        runs = [q for q in recs if (q["domain"], q["model"], q["start"]) == (ds, m, i)]
        assert sorted(q["seed"] for q in runs) == list(SEEDS)
        full = [q["full"] for q in runs]
        alt = [q for q in multi if (q["domain"], q["model"], q["start"]) == (ds, m, i)]
        assert sorted(q["seed"] for q in alt) == list(SEEDS)
        norms = np.mean([q["norms"] for q in full], 0)
        prec = np.mean([q["precision"] for q in runs], 0) * 100
        rows.append(
            dict(
                domain=ds,
                model=m,
                start=i,
                prec_f=prec[0],
                prec_s=prec[1],
                grad_f=norms[0],
                grad_s=norms[1],
                grad_ref=norms[2],
                frozen_multi=mean(alt, "frozen_ref"),
                source_multi=mean(alt, "source_ref"),
                **{
                    k: mean(full, k)
                    for k in ("frozen_ref", "source_ref", "frozen_source")
                },
            )
        )
    assert len(rows) == 8
    save("gradient_alignment", rows)


def main():
    obs = []
    paths = []
    errors = []
    replay = []
    for d in DOMAINS:
        for m in MODELS:
            for seed in SEEDS:
                stem = HERE / "records" / f"{d}_test_{m}_{seed}"
                r = read(stem.with_suffix(".json"))
                assert (r["domain"], r["model"], r["seed"]) == (d, m, seed)
                assert r["protocol"] == sha(HERE / "protocol.md")
                rows, trajectory, residual = process(r, stem.with_suffix(".npz"))
                obs += rows
                paths += trajectory
                errors.append(residual)
                replay.extend(r["replay"].values())
    assert len(obs) == 288 and len(replay) == 288
    save("paired", obs)
    save("trajectory", paths)
    cells = []
    for d in DOMAINS:
        for m in MODELS:
            for i in (0, 1):
                for method in METHODS if i == 0 else METHODS[:3]:
                    runs = [
                        r
                        for r in obs
                        if (r["domain"], r["model"], r["start"], r["mode"])
                        == (d, m, i, method)
                    ]
                    assert len(runs) == 3
                    row = dict(domain=d, model=m, start=i, mode=method)
                    for k in runs[0]:
                        if (
                            k not in row
                            and k != "seed"
                            and not k.endswith(("_lo", "_hi"))
                        ):
                            row[k] = mean(runs, k)
                    for k in ["swap", "attenuation", "net_f", "net_s"]:
                        row[k + "_support"] = sign(
                            [[r[k], r[k + "_lo"], r[k + "_hi"]] for r in runs]
                        )
                    cells.append(row)
    save("cells", cells)
    macros = []
    for d in DOMAINS:
        for i in (0, 1):
            for method in METHODS if i == 0 else METHODS[:3]:
                runs = [
                    r
                    for r in cells
                    if (r["domain"], r["start"], r["mode"]) == (d, i, method)
                ]
                assert len(runs) == 4
                avg = dict(domain=d, start=i, mode=method)
                for k in runs[0]:
                    if k.endswith("_support"):
                        for s, n in [("+", "positive"), ("-", "negative")]:
                            avg[k + "_" + n] = sum(r[k] == s for r in runs)
                    elif k not in avg and k != "model":
                        avg[k] = mean(runs, k)
                macros.append(avg)
                print(
                    d,
                    i,
                    method,
                    *(
                        round(avg[k], 3)
                        for k in (
                            "baseline",
                            "frozen",
                            "source",
                            "swap",
                            "attenuation",
                            "swap_support_positive",
                            "net_s_support_positive",
                        )
                    ),
                )
    save("domain", macros)
    validation()
    checks = {
        "n_cells": len(cells),
        "replay_vectors": len(replay),
        "replay_different_hits": sum(replay),
        "max_relative_errors": {k: max(v[k] for v in errors) for k in errors[0]},
    }
    print(checks)
    (HERE / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")


if __name__ == "__main__":
    main()
