"""Validation only: gradients at fixed weights, without optimizer steps or test features."""

import json
from pathlib import Path
import sys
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
    objective,
    grad_vector,
    DEVICE,
)


def cosine(a, b):
    assert a.norm() > 0 and b.norm() > 0
    return F.cosine_similarity(a, b, dim=0).item()


def stats(grads):
    return dict(
        frozen_ref=cosine(grads[0], grads[2]),
        source_ref=cosine(grads[1], grads[2]),
        frozen_source=cosine(grads[0], grads[1]),
        norms=[g.norm().item() for g in grads],
    )


def measure(net, x, y, pairs, seed):
    # Every batch is evaluated at the original weights. No state is updated.
    device = next(net.parameters()).device
    before = vector(net)
    torch.manual_seed(seed)
    blocks = torch.randperm(len(pairs[0])).split(32)
    images, *labels = [z.to(device) for z in pairs]
    total = [torch.zeros_like(before.cpu(), dtype=torch.float64) for _ in labels]
    rows = []
    for idx in blocks:
        b = idx.to(device)
        grads = []
        for i, lab in enumerate(labels):
            loss = objective(net, x, y, images[b], lab[b])
            net.zero_grad(set_to_none=True)
            loss.backward()
            grads.append(grad_vector(net).cpu().double())
            total[i] += grads[-1] * (len(b) / len(images))
        rows.append(dict(size=len(b), **stats(grads)))
    net.zero_grad(set_to_none=True)
    assert torch.equal(vector(net), before)
    return dict(full=stats(total), batches=rows)


def main():
    records = []
    for domain in ("coco", "educational"):
        for model in ("clip-vit-b32", "siglip-base"):
            data = data_for(f"{domain}_val_{model}")
            assert data["metadata"]["split"] == "val"
            x, y, owner = [
                data[k] for k in ("image_features", "text_features", "image_ids")
            ]
            xx, yy = x.to(DEVICE), y.to(DEVICE)
            for seed in SEEDS:
                nets = starts(model, seed, x.size(1))
                scores = [project(net, x, y) for net in nets]
                sel, lab = choose(scores[0])
                other = scores[1].argmax(1)[sel]
                allowed = sel[:, None] == owner[None, :]
                assert allowed.any(1).all()
                precision = [
                    float((owner[pred] == sel).float().mean()) for pred in (lab, other)
                ]
                for i, net in enumerate(nets):
                    oracle = (
                        scores[i][sel].masked_fill(~allowed, float("-inf")).argmax(1)
                    )
                    assert torch.equal(owner[oracle], sel)
                    g = measure(net, xx, yy, (sel, lab, other, oracle), seed)
                    records.append(
                        dict(
                            domain=domain,
                            model=model,
                            seed=seed,
                            start=i,
                            precision=precision,
                            **g,
                        )
                    )
                del scores
            print(domain, model, "done", flush=True)
    assert len(records) == 24
    file = HERE / "validation.json"
    file.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
