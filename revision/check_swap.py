"""Image-disjoint repeat of the fixed-image, identity-start caption comparison.
Also verify the full-pool 2x2x2 from ranks and compute paired exact tests.
"""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import ROOT, OUT, MAIN, HELD, R, MODELS, DOMAINS, read, load, sha, draw_diff
from crossed import SEEDS, KEYS, TABLES, DEST, choose, update
from captions import ALT
from replay import Residual, project, ranks, fusion, subset

CHECK = OUT / "swap_heldout"


def train(rate):
    CHECK.mkdir(exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    for ds in DOMAINS:
        split = read(R / HELD / "splits" / f"{ds}_splitseed42.json")
        for model in MODELS:
            key = ds + "_test_" + model
            path = ROOT / "features" / (key + ".pt")
            assert sha(path) == read(OUT / "features.json")[path.name]["sha256"]
            data = load(path)
            x, y, _ = subset(data, split["adapt_indices"])
            ex, ey, owners = subset(data, split["evaluation_indices"])
            store = {}

            def record(tag, s):
                for dr, rr in zip(("i", "t"), ranks(fusion(s), owners)):
                    store[tag + "_" + dr] = rr.astype(np.int32)

            record("before", ex @ ey.T)
            for seed in SEEDS:
                cp = (
                    ROOT
                    / "projectors"
                    / Path(
                        read(R / MAIN / f"{key}_seed{seed}.json")["config"]["projector"]
                    ).name
                )
                assert (
                    sha(cp)
                    == read(DEST / (key + ".json"))[SEEDS.index(seed)]["checkpoint"]
                )
                torch.manual_seed(seed)
                identity = Residual(x.size(1)).to(device)
                source = Residual(x.size(1)).to(device)
                source.load_state_dict(load(cp)["state_dict"])
                sel, base = choose(project(identity, x, y))
                other = project(source, x, y).argmax(1)[sel]
                store[f"{seed}_pairs"] = torch.stack([sel, base, other]).numpy()
                for producer, lab in enumerate((base, other)):
                    net = update(identity, x, y, (sel, lab), seed, rate)
                    record(f"{seed}_{producer}", project(net, ex, ey))
            np.savez_compressed(CHECK / (key + ".npz"), **store)
            print(key, "done", flush=True)


def exact(left, right):
    gained = int((~left & right).sum())
    lost = int((left & ~right).sum())
    n = gained + lost
    return {
        "gain": gained,
        "loss": lost,
        "p": binomtest(gained, n).pvalue if n else 1.0,
    }


def report():
    results = {}
    tests = {}
    counts = read(OUT / "caption_counts.json")
    rows = []
    D = read(ALT / "summary.json")
    C = read(DEST / "summary.json")
    for ds, name in zip(DOMAINS, ("COCO", "RSITMD", "Edu")):
        if rows:
            rows.append(r"\midrule")
        split = read(R / HELD / "splits" / f"{ds}_splitseed42.json")
        cnt = np.array(counts[ds])
        n = len(cnt)
        adapt = np.array(split["adapt_indices"])
        ev = np.array(split["evaluation_indices"])
        assert np.array_equal(np.sort(np.r_[adapt, ev]), np.arange(n))
        owners = np.repeat(np.arange(len(adapt)), cnt[adapt])
        assert np.all(np.diff(adapt) > 0)
        for m, model in enumerate(MODELS):
            key = f"{ds}_test_{model}"
            recs = []
            all_tests = {tag: [] for tag in KEYS}
            with np.load(CHECK / (key + ".npz")) as h, np.load(
                DEST / (key + ".npz")
            ) as a, np.load(ALT / (key + ".npz")) as b, np.load(
                OUT / "seeds" / (key + ".npz")
            ) as prev:
                with np.load(R / HELD / (key + "_seed42.ranks.npz")) as old:
                    for dr in ["i", "t"]:
                        np.testing.assert_array_equal(
                            h["before_" + dr] == 0,
                            old[f"baseline_fused_{dr}2" + ("t" if dr == "i" else "i")]
                            == 0,
                        )
                for ix, seed in enumerate(SEEDS):
                    for dr in ["i", "t"]:
                        for tag, leg in [("00", "pseudo"), ("11", "full")]:
                            ref = prev[
                                f"{seed}_{leg}_{dr}2" + ("t" if dr == "i" else "i")
                            ]
                            actual = a[f"{seed}_{tag}_{dr}"]
                            assert (ref == 0).sum() == (actual == 0).sum(), (
                                key,
                                seed,
                                tag,
                                dr,
                            )
                        for j, tag in enumerate(KEYS):
                            left = a[f"{seed}_{tag}_{dr}"] == 0
                            right = b[f"{seed}_{tag}_{dr}"] == 0
                            if tag[1] == "1":
                                left, right = right, left
                            if dr == "i":
                                all_tests[tag].append(exact(left, right))
                            reference = D[key][ix][dr][j]
                            val = reference[0] if dr == "i" else reference
                            assert abs(100 * (right.mean() - left.mean()) - val) < 1e-8
                    x = C[key][ix]["i2t"]
                    assert (
                        abs(x["start"][0] + x["selection"][0] - x["interaction"][0])
                        < 1e-8
                    )
                    sel, p0, p1 = h[f"{seed}_pairs"]
                    assert len(sel) == len(set(sel)) == (len(adapt) + 9) // 10
                    assert (
                        sel.min() >= 0
                        and sel.max() < len(adapt)
                        and min(p0.min(), p1.min()) >= 0
                        and max(p0.max(), p1.max()) < len(owners)
                    )
                    v = [h[f"{seed}_{j}_i"] == 0 for j in (0, 1)]
                    delta = v[1].astype(float) - v[0]
                    contrasts = [delta]
                    if CHECK.name == "swap_low":
                        with np.load(OUT / "swap_heldout" / (key + ".npz")) as prior:
                            np.testing.assert_array_equal(
                                prior[f"{seed}_pairs"], h[f"{seed}_pairs"]
                            )
                            high = [prior[f"{seed}_{j}_i"] == 0 for j in (0, 1)]
                            contrasts.append(high[1].astype(float) - high[0] - delta)
                    ci = draw_diff(
                        np.column_stack(contrasts), np.random.default_rng(2027)
                    )
                    recs.append(
                        dict(
                            seed=seed,
                            precision=[
                                100 * np.mean(owners[k] == sel) for k in (p0, p1)
                            ],
                            before=100 * np.mean(h["before_i"] == 0),
                            after=[100 * np.mean(q) for q in v],
                            contrast=ci[:, 0].tolist(),
                            exact=exact(*v),
                        )
                    )
                    if len(contrasts) == 2:
                        recs[-1]["high_minus_low"] = ci[:, 1].tolist()
            results[key] = recs
            tests[key] = all_tests
            differences = []
            for field in ("contrast", "high_minus_low"):
                if field in recs[0]:
                    v = np.array([q[field] for q in recs])
                    star = "^{*}" if v[:, 1].min() > 0 or v[:, 2].max() < 0 else ""
                    differences.append(f"${v[:,0].mean():+.2f}{star}$")
            vals = np.mean(
                [[*q["precision"], q["before"], *q["after"]] for q in recs], 0
            )
            tag = [name if not m else "", ("B/32", "L/14", "Base", "SO400M")[m]]
            rows.append(
                " & ".join([*tag, *(f"{z:.2f}" for z in vals), *differences]) + r" \\"
            )
    # Each family covers every seed separately. No assumption that the seed-specific tests are independent.
    for label, family in [
        (
            "same",
            [v for group in tests.values() for sub in group.values() for v in sub],
        ),
        ("held", [r["exact"] for runs in results.values() for r in runs]),
    ]:
        prev_p = 0.0
        for i, rec in enumerate(sorted(family, key=lambda a: a["p"])):
            prev_p = min(1.0, max(prev_p, (len(family) - i) * rec["p"]))
            rec["holm"] = prev_p
        print(label, len(family), "exact tests")
    (CHECK / "summary.json").write_text(
        json.dumps({"full_tests": tests, "held": results}, indent=2) + "\n"
    )
    (
        TABLES / ("swap_low.tex" if CHECK.name == "swap_low" else "swap_held.tex")
    ).write_text("\n".join(rows) + "\n")
    for k in results:
        print(
            k,
            max(v["holm"] for v in tests[k]["00"]),
            max(v["exact"]["holm"] for v in results[k]),
        )


if __name__ == "__main__":
    torch.set_num_threads(6)
    arg = argparse.ArgumentParser()
    arg.add_argument("stage", choices=["train", "report"])
    arg.add_argument("--low", action="store_true")
    args = arg.parse_args()
    if args.low:
        CHECK = OUT / "swap_low"
    if args.stage == "train":
        train(1e-5 if args.low else 0.001)
    else:
        report()
