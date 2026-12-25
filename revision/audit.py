"""Independent numerical checks; only loads tensors via the restricted PyTorch loader."""

import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "ace"
R = ROOT / "results"
OUT = HERE / "results"
MODELS = ["clip-vit-b32", "clip-vit-l14", "siglip-base", "siglip-so400m"]
DOMAINS = ["coco", "rsitmd", "educational"]
MAIN = "reviewer2_r1protocol"
FAC = "reviewer3_factorial"
HELD = "reviewer3_heldout"


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def check_features():
    data = ROOT.parent / "data"
    paths = {
        "flickr30k": "flickr30k/dataset_flickr30k.json",
        "coco": "coco/dataset_coco.json",
        "educational": "educational/annotations/dataset_edu_ppt_hq_karpathy.json",
        "rsitmd": "rsitmd/RSITMD/dataset_RSITMD.json",
    }
    records = {}
    for ds, path in paths.items():
        annotations = read(data / path)["images"]
        keys = {}
        for p in sorted((ROOT / "features").glob(ds + "_*.pt")):
            d = load(p)
            m = d["metadata"]
            split = m["split"]
            assert (
                m["dataset"] == ds
                and p.stem == f"{ds}_{split}_{m['model']}"
                and not m["smoke_test"]
            )
            if split not in keys:
                subset = [r for r in annotations if r["split"] == split]
                ids = [r["filename"] for r in subset]
                assert len(ids) == len(set(ids))
                for other, (names, _, _) in keys.items():
                    assert not set(ids).intersection(names), (ds, split, other)
                key = "raw_en" if ds == "educational" else "raw"
                texts = [s[key] for r in subset for s in r["sentences"]]
                idx = torch.repeat_interleave(
                    torch.arange(len(ids)),
                    torch.tensor([len(r["sentences"]) for r in subset]),
                )
                keys[split] = ids, texts, idx
            names, texts, idx = keys[split]
            assert (
                names == d["image_names"]
                and texts == d["texts"]
                and torch.equal(idx, d["image_ids"])
            ), p
            x, y = d["image_features"], d["text_features"]
            assert (
                len(x) == len(names)
                and len(y) == len(texts)
                and x.shape[1] == y.shape[1] == m["feature_dim"]
            )
            assert all((z.norm(dim=1) - 1).abs().max() < 1e-4 for z in (x, y))
            pair = (x[idx] * y).sum(1).mean().item()
            roll = (x[idx.roll(333)] * y).sum(1).mean().item()
            records[p.name] = {
                "sha256": sha(p),
                "images": len(x),
                "texts": len(y),
                "paired": pair,
                "shifted_index": roll,
            }
            del x, y, d
        print("aligned", ds, flush=True)
        del annotations, keys
    return records


def draw_diff(deltas, rng):
    # All columns use the same sampled indices unless the historical code started a new draw stream.
    n = len(deltas)
    vals = []
    for _ in range(20):
        idx = rng.integers(0, n, size=(100, n))
        vals.append(np.column_stack([100 * v[idx].mean(1) for v in deltas.T]))
    return np.vstack(
        (100 * deltas.mean(0), np.percentile(np.concatenate(vals), [2.5, 97.5], axis=0))
    )


def verify_ci(v, stats, factorial=False):
    d = {}
    for name, info in stats.items():
        if not isinstance(info, dict):
            continue
        if name.startswith("refinement_interaction"):
            f = name.split("_")[-1]
            d[name] = (
                v["full_" + f]
                - v["projector_" + f]
                - v["pseudo_only_" + f]
                + v["baseline_" + f]
            )
        else:
            left, right = (
                ("projector_fused", "projector_raw")
                if name == "fusion_increment_after_projector"
                else name.split("_minus_")
            )
            d[name] = v[left] - v[right]
    rng = np.random.default_rng(2027)
    a = np.column_stack(list(d.values()))
    assert (
        stats["n_bootstraps"] == 2000
        and stats["seed"] == 2027
        and stats["n_queries"] == len(a)
    )
    ci = (
        np.column_stack([draw_diff(col[:, None], rng) for col in a.T])
        if factorial
        else draw_diff(a, rng)
    )
    saved = np.array(
        [[stats[k][field] for k in d] for field in ("delta", "ci_low", "ci_high")]
    )
    np.testing.assert_allclose(ci, saved, atol=1e-6, rtol=0)
    return {k: ci[:, i].tolist() for i, k in enumerate(d)}


def verify_runs(counts=None):
    records = {}
    metrics = 0
    for ds in DOMAINS:
        split = read(R / HELD / "splits" / f"{ds}_splitseed42.json")
        adapt, test = map(
            np.array, [split["adapt_indices"], split["evaluation_indices"]]
        )
        n = len(adapt) + len(test)
        order = np.random.default_rng(42).permutation(n)
        m = round(n / 2)
        assert np.array_equal(adapt, np.sort(order[:m])) and np.array_equal(
            test, np.sort(order[m:])
        )
        for model in MODELS:
            if counts is None:
                owners = load(ROOT / "features" / f"{ds}_test_{model}.pt")[
                    "image_ids"
                ].numpy()
            else:
                owners = np.repeat(np.arange(n), counts[ds])
            for seed in (42, 43, 44):
                stem = f"{ds}_test_{model}_seed{seed}"
                records[stem] = {}
                for folder in (MAIN, FAC, HELD):
                    p = R / folder / (stem + ".json")
                    doc = read(p)
                    conf = doc["config"]
                    assert (
                        conf["source_seed"],
                        conf["pseudo_seed"],
                        conf["dataset"],
                        conf["model"],
                        conf["ratio"],
                    ) == (seed, 42, ds, model, 0.1)
                    if folder == HELD:
                        c = doc["counts"]
                        assert (
                            c["adapt_images"] == m and c["evaluation_images"] == n - m
                        )
                        assert (
                            c["adapt_texts"] == np.isin(owners, adapt).sum()
                            and c["evaluation_texts"] == np.isin(owners, test).sum()
                        )
                    if folder != FAC:
                        v = {}
                    stages = (
                        doc["stages"]
                        if folder != FAC
                        else {"pseudo_only": doc["pseudo_only"]["metrics"]}
                    )
                    with np.load(
                        p.with_suffix(".ranks.npz"), allow_pickle=False
                    ) as ranks:
                        for stage, block in stages.items():
                            for f, dirs in block.items():
                                for dr, entries in dirs.items():
                                    k = f + "_" + dr.lower()
                                    rr = ranks[k if folder == FAC else stage + "_" + k]
                                    assert len(rr) == (
                                        (
                                            n - m
                                            if dr == "I2T"
                                            else c["evaluation_texts"]
                                        )
                                        if folder == HELD
                                        else (n if dr == "I2T" else len(owners))
                                    )
                                    for cutoff in (1, 5, 10):
                                        assert (
                                            abs(
                                                entries[f"R@{cutoff}"]
                                                - 100 * np.mean(rr < cutoff)
                                            )
                                            < 1e-4
                                        ), (p, stage, f, dr)
                                        metrics += 1
                                    if dr == "I2T":
                                        v[stage + "_" + f] = (rr == 0).astype(float)
                    records[stem][folder] = verify_ci(
                        v, doc["paired_bootstrap"], folder == FAC
                    )
            print("paired", ds, model, flush=True)
    return {
        "metrics": metrics,
        "intervals": sum(len(v) for d in records.values() for v in d.values()),
        "records": records,
    }


def check_correlation():
    rng = np.random.default_rng(2027)
    xx = []
    yy = []
    with (R / "reviewer3_correlation/directional_error_correlation.csv").open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        k = int(row["K"])
        key = row["dataset_key"] + "_test_" + row["model_key"]
        ids = load(ROOT / "features" / (key + ".pt"))["image_ids"].numpy()
        with np.load(R / MAIN / (key + "_seed42.ranks.npz")) as ranks:
            a = (ranks["baseline_raw_i2t"] >= k).astype(float)
            b = (ranks["baseline_raw_t2i"] >= k).astype(float)
        phi = np.corrcoef(a[ids], b)[0, 1]
        assert abs(phi - float(row["phi"])) < 1e-10
        if k == 1:
            xx.append(phi)
            yy.append(float(row["fusion_delta_i2t_r1"]))
        cnt = np.bincount(ids)
        y = np.bincount(ids, weights=b)
        n = len(a)
        M = np.array([cnt, a * cnt, y, a * y]).T
        vals = []
        for _ in range(20):
            ix = rng.integers(n, size=(100, n))
            z, u, v, w = [col[ix].sum(1) for col in M.T]
            vals.extend((z * w - u * v) / np.sqrt(u * v * (z - u) * (z - v)))
        np.testing.assert_allclose(
            np.percentile(vals, [2.5, 97.5]),
            [float(row["cluster_bootstrap_ci_" + s]) for s in ["low", "high"]],
            atol=1e-9,
        )
    orig = read(R / "reviewer3_correlation/summary.json")["fusion_gain_association"]
    out = {}
    for name, x, y in [
        ("spearman", rankdata(xx), rankdata(yy)),
        ("pearson", np.array(xx), np.array(yy)),
    ]:
        x = x - x.mean()
        y = y - y.mean()
        w = x @ y
        scale = np.linalg.norm(x) * np.linalg.norm(y)
        perm = np.stack([rng.permutation(y) for _ in range(100000)])
        p = (1 + (np.abs(perm @ x / scale) >= abs(w / scale) - 1e-15).sum()) / 100001
        assert abs(p - orig[name + "_permutation_p_two_sided"]) < 1e-5
        out[name] = [float(w / scale), float(p)]
    return out


if __name__ == "__main__":
    torch.set_num_threads(4)
    for tag, func in [
        ("features", check_features),
        ("ranks", verify_runs),
        ("correlation", check_correlation),
    ]:
        data = func()
        (OUT / (tag + ".json")).write_text(json.dumps(data, indent=2) + "\n")
        print(tag, len(data), str(data)[:105], flush=True)
