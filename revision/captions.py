"""Follow-up: change only the caption predictor for a fixed ordered image list."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import ROOT, OUT, MAIN, R, MODELS, DOMAINS, load, read, sha, draw_diff
from crossed import SEEDS, KEYS, TABLES, DEST, choose, update
from replay import Residual, project, ranks, fusion

ALT = OUT / "captions"


def train():
    ALT.mkdir(exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    for ds in DOMAINS:
        for model in MODELS:
            key = ds + "_test_" + model
            path = ROOT / "features" / (key + ".pt")
            assert sha(path) == read(OUT / "features.json")[path.name]["sha256"]
            data = load(path)
            x = data["image_features"]
            y = data["text_features"]
            ids = data["image_ids"]
            store = {}
            with np.load(DEST / (key + ".npz")) as prior:
                for seed in SEEDS:
                    cfg = read(R / MAIN / f"{key}_seed{seed}.json")["config"]
                    cp = ROOT / "projectors" / Path(cfg["projector"]).name
                    assert (
                        sha(cp)
                        == read(DEST / (key + ".json"))[SEEDS.index(seed)]["checkpoint"]
                    )
                    torch.manual_seed(seed)
                    nets = [
                        Residual(x.size(1)).to(device),
                        Residual(x.size(1)).to(device),
                    ]
                    nets[1].load_state_dict(load(cp)["state_dict"])
                    selected = []
                    prediction = []
                    for i, net in enumerate(nets):
                        score = project(net, x, y)
                        sel, lab = choose(score)
                        prediction.append(score.argmax(1))
                        del score
                        np.testing.assert_array_equal(
                            torch.stack((sel, lab)).numpy(), prior[f"{seed}_pairs{i}"]
                        )
                        selected.append(sel)
                    for i, sel in enumerate(selected):
                        store[f"{seed}_other{i}"] = prediction[1 - i][sel].numpy()
                    for tag in KEYS:
                        start, images = map(int, tag)
                        sel = selected[images]
                        pairs = (sel, prediction[1 - images][sel])
                        net = update(nets[start], x, y, pairs, seed)
                        for dr, rr in zip(
                            ("i", "t"), ranks(fusion(project(net, x, y)), ids)
                        ):
                            store[f"{seed}_{tag}_{dr}"] = rr.astype(np.int32)
            np.savez_compressed(ALT / (key + ".npz"), **store)
            print(key, "done", flush=True)


def report():
    counts = read(OUT / "caption_counts.json")
    data = {}
    rows = []
    for domain, name in zip(DOMAINS, ["COCO", "RSITMD", "Edu"]):
        owners = np.repeat(np.arange(len(counts[domain])), counts[domain])
        dd = []
        if rows:
            rows.append(r"\midrule")
        for index, model in enumerate(MODELS):
            key = f"{domain}_test_{model}"
            data[key] = []
            with np.load(DEST / (key + ".npz")) as ref, np.load(
                ALT / (key + ".npz")
            ) as alt:
                for seed in SEEDS:
                    prec = []
                    changes = []
                    for i in (0, 1):
                        sel, initial = ref[f"{seed}_pairs{i}"]
                        other = alt[f"{seed}_other{i}"]
                        assert len(sel) == len(other)
                        assert 0 <= min(other) and max(other) < len(owners)
                        labs = [initial, other] if i == 0 else [other, initial]
                        prec.extend(100 * np.mean(owners[v] == sel) for v in labs)
                        changes.append(100 * np.mean(initial != other))
                    effects = {}
                    for dr in ("i", "t"):
                        vectors = []
                        for tag in KEYS:
                            a = ref[f"{seed}_{tag}_{dr}"]
                            b = alt[f"{seed}_{tag}_{dr}"]
                            assert (
                                len(a)
                                == len(b)
                                == (len(counts[domain]) if dr == "i" else len(owners))
                            )
                            # Always subtract the result with frozen-predicted captions from the source-predicted result.
                            vectors.append(
                                (1 - 2 * int(tag[1]))
                                * ((b == 0).astype(float) - (a == 0))
                            )
                        diff = np.column_stack(vectors)
                        effects[dr] = (
                            draw_diff(diff, np.random.default_rng(2027)).T.tolist()
                            if dr == "i"
                            else (diff.mean(0) * 100).tolist()
                        )
                    record = {
                        "seed": seed,
                        "precision": prec,
                        "changed": changes,
                        **effects,
                    }
                    data[key].append(record)
                    dd.append(record)
            vals = np.array([v["i"] for v in data[key]])
            means = np.mean([v["precision"] for v in data[key]], axis=0)
            fields = [
                name if not index else "",
                ["B/32", "L/14", "Base", "SO400M"][index],
                *(f"{v:.2f}" for v in means),
            ]
            for m, lo, hi in zip(
                vals[:, :, 0].mean(0), vals[:, :, 1].min(0), vals[:, :, 2].max(0)
            ):
                fields.append(f"${m:+.2f}" + ("^{*}" if lo > 0 or hi < 0 else "") + "$")
            rows.append(" & ".join(fields) + r" \\")
        print(
            domain,
            "precision",
            np.mean([v["precision"] for v in dd], 0).round(2),
            "I2T",
            np.array([v["i"] for v in dd])[:, :, 0].mean(0).round(2),
            "T2I",
            np.mean([v["t"] for v in dd], 0).round(2),
        )
    (ALT / "summary.json").write_text(json.dumps(data, indent=2) + "\n")
    (TABLES / "caption_swap.tex").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(6)
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("train", "report"))
    args = ap.parse_args()
    if args.stage == "train":
        train()
    else:
        report()
