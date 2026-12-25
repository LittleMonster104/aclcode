"""Sensitivity to the oracle definition: uniform CE over every annotated positive."""

import sys
from pathlib import Path
import json
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import (
    HERE,
    SEEDS,
    starts,
    data_for,
    choose,
    project,
    vector,
    grad_vector,
    DEVICE,
)
from validation import stats


def measure(net, x, y, pairs, owner, seed):
    before = vector(net)
    sel, frozen, source = pairs
    total = [torch.zeros_like(before.cpu(), dtype=torch.float64) for _ in range(3)]
    torch.manual_seed(seed)
    for block in torch.randperm(len(sel)).split(32):
        pos = (sel[block, None] == owner[None, :]).float()
        assert (pos.sum(1) > 0).all()
        targets = (frozen[block], source[block], pos / pos.sum(1, keepdim=True))
        for j, target in enumerate(targets):
            logits = net(x[sel[block].to(DEVICE)]) @ net(y).T / 0.07
            loss = F.cross_entropy(logits, target.to(DEVICE))
            net.zero_grad(set_to_none=True)
            loss.backward()
            total[j] += grad_vector(net).cpu().double() * (len(block) / len(sel))
    net.zero_grad(set_to_none=True)
    assert torch.equal(vector(net), before)
    return stats(total)


def main():
    single = json.loads((HERE / "validation.json").read_text())
    records = []
    for d in ("coco", "educational"):
        for m in ("clip-vit-b32", "siglip-base"):
            data = data_for(f"{d}_val_{m}")
            assert data["metadata"]["split"] == "val"
            x, y, owner = [
                data[k] for k in ("image_features", "text_features", "image_ids")
            ]
            xx, yy = x.to(DEVICE), y.to(DEVICE)
            for seed in SEEDS:
                nets = starts(m, seed, x.size(1))
                sel, frozen = choose(project(nets[0], x, y))
                source = project(nets[1], x, y).argmax(1)[sel]
                for i, net in enumerate(nets):
                    g = measure(net, xx, yy, (sel, frozen, source), owner, seed)
                    prev = next(
                        v["full"]
                        for v in single
                        if (v["domain"], v["model"], v["seed"], v["start"])
                        == (d, m, seed, i)
                    )
                    assert abs(prev["frozen_source"] - g["frozen_source"]) < 1e-5
                    records.append(dict(domain=d, model=m, seed=seed, start=i, **g))
            print(d, m, "checked")
    (HERE / "validation_multi.json").write_text(
        json.dumps(records, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
