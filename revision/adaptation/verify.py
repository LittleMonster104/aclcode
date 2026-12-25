"""Cross-check summaries, selection and matched baseline ranks without retraining."""

import csv
import sys
from pathlib import Path
import json
import hashlib

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pilot as p
from balance import compare


def read_csv(name):
    with (p.HERE / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def verify_dev():
    lock = p.read(p.HERE / "selection.json")
    dev = read_csv("development")
    assert len(dev) == 113
    assert sum(int(r["runs"]) == 4 for r in dev) + len(lock["confirmed"]) == 113
    all_rows = []
    for d, m in p.DEV:
        for s in p.SEEDS:
            path = p.HERE / "dev" / f"{d}_{m}_{s}.npz"
            with np.load(path) as z:
                candidates = list(lock["screen"] if s == 42 else lock["confirmed"])
                for cfg in candidates:
                    recalls = [
                        np.count_nonzero(z[cfg + "_" + k] == 0)
                        * 100
                        / len(z[cfg + "_" + k])
                        for k in ("i", "t")
                    ]
                    all_rows.append((d, m, s, cfg, sum(recalls) / 2))
    for stage in ("screen", "confirmed"):
        for cfg, expected in lock[stage].items():
            actual = [
                r
                for d, m, s, c, r in all_rows
                if c == cfg and (stage == "confirmed" or s == 42)
            ]
            assert len(actual) == (4 if stage == "screen" else 12)
            assert abs(np.mean(actual) - expected) < 1e-10
    winner = max(
        (k for k in lock["confirmed"] if k != "skip"), key=lock["confirmed"].get
    )
    assert lock["confirmed"][winner] == lock["confirmed"][lock["learned"]]
    print(
        "Validation: all screening and confirmation averages verified from rank arrays."
    )
    return lock


def exact_tests(lock):
    paired = read_csv("paired")
    tests = []
    for d in p.DOMAINS:
        for m in p.MODELS:
            key = d + "_test_" + m
            for seed in p.SEEDS:
                with np.load(p.HERE / "test" / f"{d}_{m}_{seed}.npz") as z:
                    counts = z["counts"].astype(int)
                    ids = np.repeat(np.arange(len(counts)), counts)
                    row = next(
                        q
                        for q in paired
                        if (q["domain"], q["model"], q["seed"], q["contrast"])
                        == (d, m, str(seed), "winner")
                    )
                    assert row["left"] == lock["learned"] and row["right"] == "skip"
                    if seed == 42:

                        def get_pair(cfg):
                            return z[cfg + "_i"], z[cfg + "_t"]

                        check = compare(
                            get_pair(row["left"]), get_pair(row["right"]), ids
                        )
                        for dr, tag in [("i", "i2t"), ("t", "t2i")]:
                            np.testing.assert_allclose(
                                check[tag],
                                [float(row[dr + k]) for k in ("", "_lo", "_hi")],
                                rtol=0,
                                atol=1e-9,
                            )
                    # Exploratory sensitivity only for I2T. Never treat caption observations as independent.
                    for cfg in sorted({lock["learned"], lock["div"]}):
                        a = z["skip_i"] == 0
                        b = z[cfg + "_i"] == 0
                        lost = np.count_nonzero(a & ~b)
                        won = np.count_nonzero(~a & b)
                        val = (
                            1.0
                            if lost + won == 0
                            else binomtest(won, won + lost).pvalue
                        )
                        tests.append(
                            dict(
                                key=key,
                                seed=seed,
                                config=cfg,
                                gained=won,
                                lost=lost,
                                p=val,
                            )
                        )
    adjusted = 0.0
    for i, rec in enumerate(sorted(tests, key=lambda v: v["p"])):
        adjusted = min(1.0, max(adjusted, rec["p"] * (len(tests) - i)))
        rec["holm"] = adjusted
    (p.HERE / "exact_i2t.json").write_text(json.dumps(tests, indent=2) + "\n")
    print(
        "Reproduced both directional intervals for the locked learned candidate at seed 42 in all 12 cells."
    )
    print(
        "Post-hoc I2T Holm family",
        len(tests),
        "significant:",
        [
            (q["key"], q["seed"], q["config"], q["gained"] - q["lost"])
            for q in tests
            if q["holm"] < 0.05
        ],
    )


def check_totals():
    rows = read_csv("metrics")
    summary = read_csv("means")
    for rec in summary:
        matched = [
            r
            for r in rows
            if r["config"] == rec["config"] and rec["domain"] in (r["domain"], "all")
        ]
        assert len(matched) == (36 if rec["domain"] == "all" else 12)
        for k in ["i2t_r1", "i2t_r5", "i2t_r10", "t2i_r1", "t2i_r5", "t2i_r10"]:
            assert (
                abs(float(rec[k]) - sum(float(r[k]) for r in matched) / len(matched))
                < 1e-9
            )
    print("Macro checks:", len(summary) * 6)


def manifest():
    files = [
        f
        for f in p.HERE.rglob("*")
        if f.is_file() and f.suffix in {".py", ".md", ".csv", ".json", ".npz"}
    ]
    (p.HERE / "SHA256SUMS.txt").write_text(
        "".join(
            hashlib.sha256(f.read_bytes()).hexdigest()
            + "  "
            + str(f.relative_to(p.HERE))
            + "\n"
            for f in sorted(files)
        )
    )


if __name__ == "__main__":
    conf = verify_dev()
    exact_tests(conf)
    check_totals()
    manifest()
