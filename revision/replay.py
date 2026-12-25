"""Replay source-initialized ACE from frozen features; no target IDs in the training API."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import ROOT, R, MAIN, HELD, MODELS, DOMAINS, OUT, load, read, sha, draw_diff
import json
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Residual(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d, d // 2), nn.ReLU(), nn.Linear(d // 2, d))
        nn.init.zeros_(self.proj[-1].bias)
        nn.init.zeros_(self.proj[-1].weight)

    def forward(self, z):
        return F.normalize(z + self.proj(z), dim=1)


@torch.no_grad()
def project(net, x, y):
    device = next(net.parameters()).device

    def apply(z):
        return torch.cat([net(v.to(device)).cpu() for v in z.split(1024)])

    return apply(x) @ apply(y).T


def train_source(features, seed, device):
    assert (
        features["metadata"]["dataset"] == "flickr30k"
        and features["metadata"]["split"] == "train"
    )
    torch.manual_seed(seed)
    x = features["image_features"][features["image_ids"]].to(device)
    y = features["text_features"].to(device)
    net = Residual(x.shape[1]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    for _ in range(2):
        for idx in torch.randperm(len(y)).split(32):
            batch = idx.to(device)
            a = (net(x[batch]) @ net(y[batch]).T) / 0.07
            label = torch.arange(len(idx), device=device)
            loss = 0.5 * (F.cross_entropy(a, label) + F.cross_entropy(a.T, label))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return net


def refine(net, x, y, rate=0.001, seed=42, budget=0.1):
    s = project(net, x, y)
    conf, pred = s.max(dim=1)
    sel = conf.argsort(descending=True)[: math.ceil(budget * len(x))]
    del s
    device = next(net.parameters()).device
    x = x.to(device)
    y = y.to(device)
    sel = sel.to(device)
    lab = pred.to(device)[sel]
    torch.manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=rate)
    for idx in torch.randperm(len(sel)).split(32):
        b = idx.to(device)
        logits = (net(x[sel[b]]) @ net(y).T) / 0.07
        loss = F.cross_entropy(logits, lab[b])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net


def fusion(a):
    return 0.5 * (
        (a - a.mean(1, keepdim=True)) / (a.std(1, keepdim=True) + 1e-8)
        + (a - a.mean(0, keepdim=True)) / (a.std(0, keepdim=True) + 1e-8)
    )


def ranks(a, ids):
    # Best positive per image; one valid image per caption. Only column lookups use IDs.
    pos = a[ids, torch.arange(len(ids))]
    best = a.new_full((len(a),), -float("inf")).scatter_reduce_(
        0, ids, pos, reduce="amax"
    )
    assert torch.isfinite(best).all()
    return ((a > best[:, None]).sum(1).numpy(), (a > pos).sum(0).numpy())


def subset(data, indices):
    ids = data["image_ids"]
    mapping = torch.full((len(data["image_features"]),), -1, dtype=torch.long)
    mapping[indices] = torch.arange(len(indices))
    new = mapping[ids]
    keep = new >= 0
    return data["image_features"][indices], data["text_features"][keep], new[keep]


def replay(args):
    target = OUT / ("retrain" if args.train_source else "replay")
    target.mkdir(exist_ok=True)
    for model in MODELS:
        if args.train_source and model != MODELS[0]:
            continue
        for ds in DOMAINS:
            if args.train_source and ds != "coco":
                continue
            data = load(ROOT / "features" / f"{ds}_test_{model}.pt")
            for seed in (42, 43, 44):
                if args.train_source and seed != 42:
                    continue
                stem = f"{ds}_test_{model}_seed{seed}"
                ref = read(R / MAIN / (stem + ".json"))
                cp = ROOT / "projectors" / Path(ref["config"]["projector"]).name
                for proto in (
                    ["same"]
                    if args.train_source
                    else (
                        ["same", "held", "clean"] if ds == "coco" else ["same", "held"]
                    )
                ):
                    out = target / (stem + "_" + proto + ".json")
                    if out.exists() and not args.replace:
                        continue
                    if proto == "clean":
                        ref = read(R / "reviewer3_decontamination" / (stem + ".json"))
                        cp = (
                            ROOT
                            / "projectors"
                            / f"reviewer3_decontaminated_{model}_seed{seed}.pt"
                        )
                        bad = set(ref["exclusions"]["target"])
                        keep = [
                            i for i, x in enumerate(data["image_names"]) if x not in bad
                        ]
                        assert len(keep) == 4983
                        x, y, ids = subset(data, keep)
                        ax, ay = x, y
                    elif proto == "held":
                        ref = read(R / HELD / (stem + ".json"))
                        split = read(R / HELD / "splits" / f"{ds}_splitseed42.json")
                        ax, ay, _ = subset(data, split["adapt_indices"])
                        x, y, ids = subset(data, split["evaluation_indices"])
                    else:
                        x, y, ids = (
                            data["image_features"],
                            data["text_features"],
                            data["image_ids"],
                        )
                        ax, ay = x, y
                    weights = load(cp)
                    cfg = weights["config"]
                    assert (
                        cfg["model"] == model
                        and cfg["seed"] == seed
                        and cfg["zero_init"]
                    )
                    assert (
                        cfg["learning_rate"] == 1e-4
                        and weights.get("record", cfg).get("epoch", cfg["epochs"]) == 2
                    )
                    if proto == "clean":
                        assert (
                            cfg["excluded_source_images"] == ref["exclusions"]["source"]
                        )
                    elif "source_metadata" in weights:
                        assert (
                            weights["source_metadata"]["dataset"] == "flickr30k"
                            and weights["source_metadata"]["split"] == "train"
                        )
                    net = Residual(x.size(1))
                    net.load_state_dict(weights["state_dict"])
                    net.to(args.device)
                    item = {
                        "checkpoint": cp.name,
                        "sha256": sha(cp),
                        "protocol": proto,
                        "device": args.device,
                        "version": str(torch.__version__),
                        "metrics": {},
                        "errors": {},
                    }
                    if args.train_source:
                        net = train_source(
                            load(ROOT / "features" / f"flickr30k_train_{model}.pt"),
                            seed,
                            args.device,
                        )
                        item["max_weight_error"] = max(
                            float((v.cpu() - weights["state_dict"][k]).abs().max())
                            for k, v in net.state_dict().items()
                        )
                    trace = {}
                    for stage in ("baseline", "projector", "full"):
                        if stage == "full":
                            net = refine(net, ax, ay)
                        a = x @ y.T if stage == "baseline" else project(net, x, y)
                        for f in ["raw", "fused"]:
                            pair = ranks(a if f == "raw" else fusion(a), ids)
                            for dr, v in zip(["I2T", "T2I"], pair):
                                trace[stage + "_" + f + "_" + dr] = v
                                for k in (1, 5, 10):
                                    hit = 100 * np.mean(v < k)
                                    key = f"{stage}_{f}_{dr}_{k}"
                                    item["metrics"][key] = hit
                                    item["errors"][key] = (
                                        hit - ref["stages"][stage][f][dr][f"R@{k}"]
                                    )
                        del a
                    delta = (trace["full_fused_I2T"] == 0).astype(float) - (
                        trace["baseline_fused_I2T"] == 0
                    )
                    item["full_minus_fusion"] = draw_diff(
                        delta[:, None], np.random.default_rng(2027)
                    )[:, 0].tolist()
                    np.savez_compressed(out.with_suffix(".npz"), **trace)
                    out.write_text(json.dumps(item, indent=2) + "\n")
                    print(
                        stem,
                        proto,
                        "max delta",
                        max(map(abs, item["errors"].values())),
                        flush=True,
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--device", default="mps" if torch.backends.mps.is_available() else "cpu"
    )
    p.add_argument("--train-source", action="store_true")
    p.add_argument("--replace", action="store_true")
    torch.set_num_threads(6)
    replay(p.parse_args())
