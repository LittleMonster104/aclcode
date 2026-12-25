"""Score-only retrieval. The scorer receives only scores, never caption owners or counts per image."""

from pathlib import Path
import argparse
import json
import sys
import time
import itertools
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import ROOT, OUT, MODELS, DOMAINS, read, load, sha, R, MAIN, HELD, draw_diff
from replay import fusion, ranks, subset

DEV = OUT / "selection.json"
GRID = [
    dict(input=kind, beta=beta, steps=n)
    for kind, beta, n in itertools.product(("cosine", "fusion"), (1, 2, 4, 8), (1, 10))
]


def balance(scores, beta, steps):
    # Sinkhorn scaling: row target M/N, column target 1. Work with scalar potentials for the final ordering.
    n, m = scores.shape
    z = scores.double()
    z = (z - z.mean()) / z.std(unbiased=False).clamp_min(1e-12)
    kernel = (beta * z).exp_()
    v = kernel.new_ones(m)
    for _ in range(steps):
        u = (m / n) / (kernel @ v)
        v = 1 / (kernel.T @ u)
    assert (
        torch.isfinite(u).all()
        and torch.isfinite(v).all()
        and u.min() > 0
        and v.min() > 0
    )
    return z.add_(u.log()[:, None], alpha=1 / beta).add_(v.log(), alpha=1 / beta)


def get_scores(s, f, c):
    return balance(s if c["input"] == "cosine" else f, c["beta"], c["steps"])


def metric(pair):
    return {
        d: [float(100 * np.mean(v < k)) for k in (1, 5, 10)]
        for d, v in zip(("i2t", "t2i"), pair)
    }


def objective(measures):
    return 0.5 * (measures["i2t"][0] + measures["t2i"][0])


def dev():
    key = "coco_val_clip-vit-b32"
    p = ROOT / "features" / (key + ".pt")
    d = load(p)
    assert d["metadata"]["split"] == "val" and not d["metadata"]["smoke_test"]
    s = d["image_features"] @ d["text_features"].T
    f = fusion(s)
    ids = d["image_ids"]
    candidates = []
    for config in GRID:
        scores = get_scores(s, f, config)
        measures = metric(ranks(scores, ids))
        candidates.append(
            dict(config=config, metrics=measures, objective=objective(measures))
        )
        print(config, measures, flush=True)
        del scores
    winner = max(
        candidates,
        key=lambda a: (a["objective"], -a["config"]["steps"], -a["config"]["beta"]),
    )["config"]
    result = dict(
        selection="Mean of I2T and T2I R@1 on COCO validation CLIP-B/32; ties: fewer steps, lower beta, cosine.",
        dataset=key,
        sha256=sha(p),
        frozen=metric(ranks(s, ids)),
        fusion=metric(ranks(f, ids)),
        candidates=candidates,
        winner=winner,
        locked_controls=["cosine", "fusion", "csls10", "dual", "one", "balanced"],
    )
    if DEV.exists() and read(DEV) != result:
        raise RuntimeError("Not overwriting a different validation record")
    DEV.write_text(json.dumps(result, indent=2) + "\n")
    print("LOCKED", winner)


def all_scores(s, f, c):
    yield "cosine", s
    yield "fusion", f
    yield (
        "csls10",
        2 * s
        - s.topk(10, dim=1).values.mean(1, keepdim=True)
        - s.topk(10, dim=0).values.mean(0, keepdim=True),
    )
    # Product of row and column softmax probabilities, in log space (same input and temperature).
    a = s if c["input"] == "cosine" else f
    z = a.double()
    z = (z - z.mean()) * (c["beta"] / z.std(unbiased=False))
    yield "dual", 2 * z - z.logsumexp(0, keepdim=True) - z.logsumexp(1, keepdim=True)
    del z
    yield "one", balance(a, c["beta"], 1)
    yield "balanced", get_scores(s, f, c)


def tie_checks(s, ids):
    pos = s[ids, torch.arange(len(ids))]
    best = s.new_full((len(s),), -float("inf")).scatter_reduce_(
        0, ids, pos, reduce="amax"
    )
    top = s.max(1).values
    tie = (s == top[:, None]).sum(1)
    correct = torch.bincount(ids[pos == top[ids]], minlength=len(top))
    return {
        "expected_i2t": 100 * (correct.double() / tie).mean().item(),
        "tied_queries": int((tie > 1).sum()),
        "best_i2t": 100 * (top == best).double().mean().item(),
    }


def compare(pair, ref, ids):
    d1 = (pair[0] == 0).astype(float) - (ref[0] == 0)
    d2 = (pair[1] == 0).astype(float) - (ref[1] == 0)
    # T2I uses image clusters (all captions); resample both numerator and denominator.
    n = len(d1)
    rng = np.random.default_rng(2027)
    sums = np.bincount(ids, weights=d2)
    counts = np.bincount(ids)
    estimates = []
    for _ in range(20):
        ix = rng.integers(n, size=(100, n))
        estimates.extend(sums[ix].sum(1) / counts[ix].sum(1) * 100)
    return dict(
        i2t=draw_diff(d1[:, None], np.random.default_rng(2027))[:, 0].tolist(),
        t2i=[100 * float(d2.mean()), *np.percentile(estimates, [2.5, 97.5]).tolist()],
    )


def evaluate(ds, model, config, mode, lock):
    key = ds + "_test_" + model
    p = ROOT / "features" / (key + ".pt")
    d = load(p)
    assert d["metadata"]["split"] == "test" and not d["metadata"]["smoke_test"]
    x, y, ids = d["image_features"], d["text_features"], d["image_ids"]
    if mode == "half":
        x, y, ids = subset(
            d,
            read(R / HELD / "splits" / f"{ds}_splitseed42.json")["evaluation_indices"],
        )
    out = OUT / "balance"
    out.mkdir(exist_ok=True)
    base = out / (key + "_" + mode)
    s = x @ y.T
    f = fusion(s)
    trace = {}
    results = {}
    start = time.monotonic()
    for name, score in all_scores(s, f, config):
        if mode == "half" and name not in ["balanced", "fusion"]:
            continue
        pair = ranks(score, ids)
        results[name] = {"metrics": metric(pair)}
        trace[name + "_i2t"], trace[name + "_t2i"] = pair
        if name in ["fusion", "balanced"]:
            results[name].update(tie_checks(score, ids))
        if name == "fusion":
            ref = pair
            with np.load(
                R / (MAIN if mode == "same" else HELD) / (key + "_seed42.ranks.npz")
            ) as old:
                for dr, rr in zip(("i2t", "t2i"), ref):
                    assert all(
                        np.array_equal(rr < k, old["baseline_fused_" + dr] < k)
                        for k in (1, 5, 10)
                    ), (key, mode, dr)
        if name == "balanced":
            results[name]["vs_fusion"] = compare(pair, ref, ids.numpy())
            if mode == "same":
                for ablation in ("one", "dual", "csls10"):
                    results[name]["vs_" + ablation] = compare(
                        pair,
                        (trace[ablation + "_i2t"], trace[ablation + "_t2i"]),
                        ids.numpy(),
                    )
        del score
    np.savez_compressed(base.with_suffix(".npz"), **trace)
    doc = dict(
        dataset=key,
        mode=mode,
        selection_sha256=lock,
        features_sha256=sha(p),
        config=config,
        results=results,
        seconds=time.monotonic() - start,
    )
    base.with_suffix(".json").write_text(json.dumps(doc, indent=2) + "\n")
    print(key, mode, results["balanced"]["vs_fusion"], flush=True)


def test():
    # Non-square, uneven ownership and ties. Permuting either gallery must permute scores, not change decisions.
    s = torch.tensor([[1.0, 1.0, 0.0, 0.0, -0.4], [0.0, 0.5, 0.9, 0.8, 0.8]])
    ids = torch.tensor([0, 1, 0, 1, 1])
    a, b = ranks(s, ids)
    assert a.tolist() == [0, 1] and b.tolist() == [0, 1, 1, 0, 0]
    assert tie_checks(s, ids)["expected_i2t"] == 25
    p = torch.tensor([3, 2, 1, 4, 0])
    q = torch.tensor([1, 0])
    a = balance(s, 2, 10)
    torch.testing.assert_close(balance(s[q][:, p], 2, 10), a[q][:, p])
    torch.testing.assert_close(balance(s * 2 + 4, 2, 10), a, atol=1e-6, rtol=1e-6)
    assert torch.isfinite(balance(torch.zeros(3, 4), 2, 10)).all()
    print("rank, tie and permutation checks passed")


if __name__ == "__main__":
    torch.set_num_threads(6)
    arg = argparse.ArgumentParser()
    arg.add_argument("stage", choices=["test", "dev", "evaluate"])
    stage = arg.parse_args().stage
    if stage == "test":
        test()
    elif stage == "dev":
        dev()
    else:
        lock = sha(DEV)
        conf = read(DEV)["winner"]
        for ds in DOMAINS:
            for model in MODELS:
                for mode in ("same", "half"):
                    evaluate(ds, model, conf, mode, lock)
