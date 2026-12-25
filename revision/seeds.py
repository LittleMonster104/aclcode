"""Sensitivity to explicit hidden-layer initialization and target-shuffle seeds."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
from scipy.stats import rankdata
from audit import ROOT, R, MAIN, FAC, OUT, MODELS, DOMAINS, read, load, draw_diff
from replay import Residual, project, refine, ranks, fusion
from balance import metric


def diagnostics(a, owners, stored):
    c, idx = a.max(1)
    order = c.argsort(descending=True)
    hit = owners[idx] == torch.arange(len(c))
    n = len(c)
    pos = int(hit.sum())
    auc = (rankdata(c.numpy())[hit.numpy()].sum() - pos * (pos + 1) / 2) / (
        pos * (n - pos)
    )
    diff = {}
    for row in stored["coverage"]:
        k = int(np.ceil(n * row["ratio"]))
        correct = int(hit[order[:k]].sum())
        assert row["k"] == k
        diff[str(row["ratio"])] = correct - row["correct"]
    chosen = order[: int(np.ceil(0.1 * n))]
    old = stored["multi_caption_at_operating_budget"]
    diff["repeated"] = (
        len(chosen) - len(idx[chosen].unique()) - old["duplicate_pseudo_texts"]
    )
    diff["false_negative_positions"] = (
        int(owners.bincount()[chosen].sum() - hit[chosen].sum())
        - old["valid_captions_in_negative_positions"]
    )
    return {
        "count_difference": diff,
        "auc_error": float(auc - stored["confidence_auroc"]),
    }


def main():
    torch.set_num_threads(6)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    out = OUT / "seeds"
    out.mkdir(exist_ok=True)
    for ds in DOMAINS:
        for model in MODELS:
            key = f"{ds}_test_{model}"
            data = load(ROOT / "features" / (key + ".pt"))
            x = data["image_features"]
            y = data["text_features"]
            ids = data["image_ids"]
            raw = x @ y.T
            ref = ranks(fusion(raw), ids)
            records = []
            trace = {}
            for seed in (42, 43, 44):
                f = f"{key}_seed{seed}.json"
                conf = read(R / MAIN / f)["config"]
                cp = load(ROOT / "projectors" / Path(conf["projector"]).name)
                diag = read(R / FAC / f)["diagnostics"]
                row = {
                    "seed": seed,
                    "source_off": diagnostics(raw, ids, diag["source_off"]),
                }
                torch.manual_seed(seed)
                net = Residual(x.size(1)).to(device)
                refine(net, x, y, seed=seed)
                pseudo = ranks(fusion(project(net, x, y)), ids)
                net.load_state_dict(cp["state_dict"])
                proj = project(net, x, y)
                row["source_on"] = diagnostics(proj, ids, diag["source_on"])
                source = ranks(fusion(proj), ids)
                del proj
                refine(net, x, y, seed=seed)
                full = ranks(fusion(project(net, x, y)), ids)
                for tag, pair in [
                    ("pseudo", pseudo),
                    ("source", source),
                    ("full", full),
                    ("frozen", ref),
                ]:
                    row[tag] = metric(pair)
                    for dr, v in zip(["i2t", "t2i"], pair):
                        trace[f"{seed}_{tag}_{dr}"] = v
                a, b, c, d = [
                    (v[0] == 0).astype(float) for v in (ref, pseudo, source, full)
                ]
                vals = draw_diff(
                    np.column_stack((d - a, d - c, d - c - b + a)),
                    np.random.default_rng(2027),
                )
                for i, k in enumerate(["net", "refinement", "interaction"]):
                    row[k] = vals[:, i].tolist()
                records.append(row)
            del raw
            np.savez_compressed(out / (key + ".npz"), **trace)
            (out / (key + ".json")).write_text(json.dumps(records, indent=2) + "\n")
            print(key, flush=True)


if __name__ == "__main__":
    main()
