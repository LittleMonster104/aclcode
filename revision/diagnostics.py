"""Recompute feature shift and the five-fold label diagnostics independently."""

from pathlib import Path
import sys
import re
import json

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import ROOT, R, OUT, MAIN, FAC, MODELS, DOMAINS, load, read
from replay import Residual, project
from scipy.optimize import minimize
from scipy.special import expit
import torch
import numpy as np


def calibrate(a, ids):
    conf, ix = a.max(1)
    correct = (ids[ix] == torch.arange(len(a))).numpy().astype(float)
    x = conf.numpy().astype(float)
    folds = np.empty(len(x), int)
    g = np.random.default_rng(2027)
    for label in [0, 1]:
        pos = np.flatnonzero(correct == label)
        g.shuffle(pos)
        folds[pos] = np.arange(len(pos)) % 5
    prob = np.empty_like(x)
    for f in range(5):
        keep = folds != f
        z = (x - x[keep].mean()) / max(x[keep].std(), 1e-8)

        def loss(params):
            score = z[keep] * params[0] + params[1]
            err = expit(score) - correct[keep]
            return np.logaddexp(
                0, score * (1 - 2 * correct[keep])
            ).mean() + 1e-6 * params[0] ** 2, np.array(
                [(err * z[keep]).mean() + 2e-6 * params[0], err.mean()]
            )

        fitted = minimize(loss, [1.0, 0.0], method="L-BFGS-B", jac=True)
        assert fitted.success
        prob[~keep] = expit(fitted.x[0] * z[~keep] + fitted.x[1])
    ece = sum(
        abs((prob[i] - correct[i]).sum()) for i in np.array_split(prob.argsort(), 10)
    ) / len(x)
    q = prob.clip(1e-12, 1 - 1e-12)
    return np.array(
        [
            100 * ece,
            ((prob - correct) ** 2).mean(),
            -np.log(np.where(correct, q, 1 - q)).mean(),
        ]
    )


def mmd(a, b):
    rng = torch.Generator().manual_seed(42)
    out = []
    n = 452
    for _ in range(3):
        v = torch.cat(
            [z[torch.randperm(len(z), generator=rng)[:n]] for z in (a, b)]
        ).double()
        distance = (2 - 2 * (v @ v.T)).clamp_min(0)
        bandwidth = distance[~torch.eye(2 * n, dtype=torch.bool)].median()
        kernel = torch.exp(-distance / bandwidth)
        kernel.fill_diagonal_(0)
        out.append(
            float(
                (kernel[:n, :n].sum() + kernel[n:, n:].sum()) / (n * (n - 1))
                - 2 * kernel[:n, n:].mean()
            )
        )
    return np.mean(out), np.std(out, ddof=1)


def vocab(d):
    return set(
        re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?", " ".join(d["texts"]).lower())
    )


def main():
    torch.set_num_threads(6)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    source = load(ROOT / "features/flickr30k_train_clip-vit-b32.pt")
    sv = vocab(source)
    shift = {}
    orig = read(R / "domain_shift_clip-vit-b32.json")
    for ds in DOMAINS:
        split = "test" if ds == "rsitmd" else "val"
        tag = ds + "/" + split
        d = load(ROOT / "features" / f"{ds}_{split}_clip-vit-b32.pt")
        vv = vocab(d)
        z = len(vv - sv) / len(vv)
        shift[tag] = {"novel": z}
        ref = orig["targets"][tag]
        assert (
            abs(
                z
                - ref["lexical"][
                    "target_vocabulary_absent_from_flickr30k_train_fraction"
                ]
            )
            < 1e-8
        )
        for kind in ["image", "text"]:
            name = kind + "_features"
            metrics = mmd(source[name], d[name])
            shift[tag][kind] = metrics
            np.testing.assert_allclose(
                metrics,
                [
                    ref[kind + "_shift"]["mmd2_rbf_unbiased_" + s]
                    for s in ["mean", "sd"]
                ],
                atol=1e-6,
            )
    results = {}
    for ds in DOMAINS:
        for model in MODELS:
            name = ds + "_test_" + model
            data = load(ROOT / "features" / (name + ".pt"))
            x = data["image_features"]
            y = data["text_features"]
            ids = data["image_ids"]
            base = calibrate(x @ y.T, ids)
            for seed in (42, 43, 44):
                key = name + "_seed" + str(seed)
                stored = read(R / FAC / (key + ".json"))["diagnostics"]
                cp = Path(read(R / MAIN / (key + ".json"))["config"]["projector"]).name
                net = Residual(x.size(1))
                net.load_state_dict(load(ROOT / "projectors" / cp)["state_dict"])
                net.to(device)
                learned = calibrate(project(net, x, y), ids)
                ref = np.array(
                    [
                        [
                            stored["source_" + s]["cross_fitted_platt"][k]
                            for k in (
                                "ece_equal_count_10_bins_percent",
                                "brier_score",
                                "nll",
                            )
                        ]
                        for s in ["off", "on"]
                    ]
                )
                results[key] = (np.stack([base, learned]) - ref).tolist()
    output = {
        "shift": shift,
        "calibration_errors": results,
        "largest_abs_error": np.max(
            np.abs(list(results.values())), axis=(0, 1)
        ).tolist(),
    }
    (OUT / "diagnostics.json").write_text(json.dumps(output, indent=2) + "\n")
    print(shift, output["largest_abs_error"])


if __name__ == "__main__":
    main()
