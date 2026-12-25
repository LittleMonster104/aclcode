"""Validation-only selection, then a locked, image-disjoint experimental panel."""

import argparse
import copy
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit import DOMAINS, MODELS, R, MAIN, HELD, OUT, ROOT, read, load, sha
from replay import Residual, subset, project, fusion, ranks
from crossed import choose, SEEDS, update
from balance import balance

HERE = Path(__file__).resolve().parent
DEV = [(d, m) for d in ("coco", "educational") for m in ("clip-vit-b32", "siglip-base")]
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
MODES = ("shared", "image", "text", "asym")
TARGETS = ("Fhard", "Shard", "Suniform", "Ssoft", "Sbi", "Sdiv", "Fdiv")
GRID = sorted(
    f"{m}-{t}-{a}-{r}"
    for m, t, a, r in itertools.product(MODES, TARGETS, (0, 10), (3, 4))
)
SKIP = "skip"
ORIGINAL = "original"


def dump(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def inputs(domain, model, stage):
    split = "test" if stage == "test" else "val"
    key = f"{domain}_{split}_{model}"
    path = ROOT / "features" / (key + ".pt")
    assert sha(path) == read(OUT / "features.json")[path.name]["sha256"]
    d = load(path)
    assert d["metadata"]["split"] == split and not d["metadata"]["smoke_test"]
    n = len(d["image_features"])
    if split == "val":
        p = np.random.default_rng(2027).permutation(n)
        ai, ei = sorted(p[: n // 2].tolist()), sorted(p[n // 2 :].tolist())
    else:
        sp = read(R / HELD / "splits" / f"{domain}_splitseed42.json")
        ai, ei = sp["adapt_indices"], sp["evaluation_indices"]
    assert sorted(ai + ei) == list(range(n))
    x, y, _ = subset(d, ai)
    return x, y, subset(d, ei)


def starts(model, dim, seed):
    # Read only the source weight filename and verify the checkpoint digest.
    key = f"coco_test_{model}"
    file = Path(read(R / MAIN / f"{key}_seed{seed}.json")["config"]["projector"]).name
    f = ROOT / "projectors" / file
    assert (
        sha(f) == read(OUT / "crossed" / f"{key}.json")[SEEDS.index(seed)]["checkpoint"]
    )
    torch.manual_seed(seed)
    init, source = [Residual(dim).to(DEVICE).eval() for _ in range(2)]
    source.load_state_dict(load(f)["state_dict"])
    return init, source


def targets(scores, sel, texts, teacher):
    # Reuse the exact argmax tie rule of the archived hard labels.
    raw = scores[sel]
    values, ids = raw.topk(5, dim=1)
    out = {teacher + "hard": (raw.argmax(1, keepdim=True), torch.ones(len(sel), 1))}
    if teacher == "S":
        out["Suniform"] = (ids, torch.full_like(values, 0.2))
        out["Ssoft"] = (ids, (values / 0.02).softmax(1))
    z = fusion(scores)[sel].gather(1, ids)
    bidir = (z / 0.5).softmax(1)
    if teacher == "S":
        out["Sbi"] = (ids, bidir)
    features = texts[ids]
    redundancy = ((features @ features.transpose(1, 2) - 1) / 0.1).exp().sum(2)
    out[teacher + "div"] = (ids, F.normalize(bidir / redundancy, p=1, dim=1))
    for indices, w in out.values():
        assert (w >= 0).all() and torch.allclose(
            w.sum(1), torch.ones(len(sel)), atol=1e-6
        )
        assert (indices >= 0).all() and (indices < len(texts)).all()
    return out


def prepare(x, y, init, teacher):
    score = project(init, x, y)
    sel, _ = choose(score)
    labs = targets(score, sel, y, "F")
    del score
    score = project(teacher, x, y)
    labs.update(targets(score, sel, y, "S"))
    return sel, labs, choose(score)


def transform(net, z, side, mode):
    if mode in ("image", "text") and mode != side:
        return z
    if mode == "asym" and side == "text":
        return F.normalize(z + 0.25 * net.proj(z), dim=1)
    return net(z)


def train(init, x, y, sel, labs, seed, config):
    # No owners, evaluation data or validation metrics here.
    mode, kind, penalty, power = config.split("-")
    assert mode in MODES and kind in TARGETS
    net = copy.deepcopy(init).train()
    device = next(net.parameters()).device
    x, y = x.to(device), y.to(device)
    indices, weights = [v.to(device) for v in labs[kind]]
    images = sel.to(device)
    opt = torch.optim.Adam(net.parameters(), lr=10.0 ** (-int(power)))
    torch.manual_seed(seed)
    for block in torch.randperm(len(sel)).split(32):
        b = block.to(device)
        a = x[images[b]]
        u = transform(net, a, "image", mode)
        v = transform(net, y, "text", mode)
        scores = (u @ v.T) / 0.07
        if kind.endswith("hard"):
            loss = F.cross_entropy(scores, indices[b, 0])
        else:
            loss = (
                -(scores.log_softmax(1).gather(1, indices[b]) * weights[b])
                .sum(1)
                .mean()
            )
        if int(penalty):
            loss = loss + 0.5 * int(penalty) * (
                (u - a).square().sum(1).mean() + (v - y).square().sum(1).mean()
            )
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def evaluate(net, mode, ex, ey):
    if mode == SKIP:
        return ex @ ey.T
    device = next(net.parameters()).device

    def project_side(z, side):
        return torch.cat(
            [transform(net, t.to(device), side, mode).cpu() for t in z.split(1024)]
        )

    return project_side(ex, "image") @ project_side(ey, "text").T


def cell(ds, m, seed, stage, candidates, strong=()):
    out = HERE / stage
    out.mkdir(exist_ok=True)
    stem = out / f"{ds}_{m}_{seed}"
    file = stem.with_suffix(".json")
    digest = sha(HERE / "plan.md")
    if file.exists():
        record = read(file)
        assert (
            record["plan"] == digest
            and record["configs"] == candidates
            and record["strong"] == list(strong)
        )
        assert record["sha"] == sha(stem.with_suffix(".npz"))
        return record
    t = time.time()
    x, y, (ex, ey, owner) = inputs(ds, m, stage)
    init, source = starts(m, x.size(1), seed)
    sel, labs, original = prepare(x, y, init, source)
    if stage == "test":
        with np.load(OUT / "swap_heldout" / f"{ds}_test_{m}.npz") as z:
            np.testing.assert_array_equal(
                z[f"{seed}_pairs"],
                torch.stack(
                    [sel, labs["Fhard"][0][:, 0], labs["Shard"][0][:, 0]]
                ).numpy(),
            )
    arrays = {"counts": torch.bincount(owner).numpy().astype(np.int16)}
    scores = {}

    def record(tag, mat):
        rr = ranks(mat, owner)
        for dr, v in zip(("i", "t"), rr):
            assert v.min() >= 0 and v.max() < 65535
            arrays[tag + "_" + dr] = v.astype(np.uint16)
        scores[tag] = [float(100 * (v == 0).mean()) for v in rr]

    for cfg in candidates:
        if cfg == SKIP:
            net, mode = None, SKIP
        elif cfg == ORIGINAL:
            net, mode = update(source, x, y, original, seed), "shared"
        else:
            net, mode = train(init, x, y, sel, labs, seed, cfg), cfg.split("-")[0]
        score = evaluate(net, mode, ex, ey)
        record(cfg, fusion(score))
        if cfg in strong:
            record("B10_" + cfg, balance(score, 4, 10))
        del score
    np.savez_compressed(stem.with_suffix(".npz"), **arrays)
    result = dict(
        domain=ds,
        model=m,
        seed=seed,
        stage=stage,
        plan=digest,
        configs=candidates,
        strong=list(strong),
        scores=scores,
        device=DEVICE,
        sha=sha(stem.with_suffix(".npz")),
    )
    dump(file, result)
    print(
        stage, ds, m, seed, len(candidates), round(time.time() - t, 1), "s", flush=True
    )
    return result


def averages(records):
    records = sorted(records, key=lambda v: (v["seed"], v["domain"], v["model"]))
    return {
        k: float(np.mean([r["scores"][k] for r in records]))
        for k in records[0]["configs"]
    }


def best(values, pool):
    return min(pool, key=lambda k: (-values[k], k))


def finalists(screen):
    picks = [best(screen, [k for k in GRID if k.startswith(m + "-")]) for m in MODES]
    picks.extend(
        best(screen, [k for k in GRID if "-" + kind + "-" in k])
        for kind in ("Sdiv", "Sbi", "Ssoft", "Fhard")
    )
    return sorted(set(picks))


def panel(winner, div):
    mode, kind, anchor, rate = div.split("-")
    assert kind == "Sdiv"
    configs = {SKIP, ORIGINAL, winner, "shared-Fhard-0-3", "shared-Fhard-0-5"}
    configs.update(f"{m}-Sdiv-{anchor}-{rate}" for m in MODES)
    configs.update(f"{mode}-{t}-{anchor}-{rate}" for t in TARGETS)
    configs.add(f"{mode}-Sdiv-{10-int(anchor)}-{rate}")
    configs.add(f"{mode}-Sdiv-{anchor}-{7-int(rate)}")
    return sorted(configs)


def select(all_dev):
    all_dev = sorted(all_dev, key=lambda v: (v["seed"], v["domain"], v["model"]))
    screen = averages([v for v in all_dev if v["seed"] == 42])
    advance = finalists(screen)
    metrics = {
        k: float(np.mean([q["scores"][k] for q in all_dev])) for k in [SKIP, *advance]
    }
    winner = best(metrics, advance)
    div = best(screen, [k for k in GRID if "-Sdiv-" in k])
    gaps = {
        d: float(
            np.mean(
                [
                    np.subtract(q["scores"][winner], q["scores"][SKIP])
                    for q in all_dev
                    if q["domain"] == d
                ]
            )
        )
        for d in ("coco", "educational")
    }
    use = metrics[winner] - metrics[SKIP] >= 0.20 and min(gaps.values()) >= 0
    return dict(
        plan=sha(HERE / "plan.md"),
        screen=screen,
        confirmed=metrics,
        gaps=gaps,
        learned=winner,
        div=div,
        decision=winner if use else SKIP,
        test=panel(winner, div),
        strong=sorted({SKIP, winner, div}),
    )


def dev():
    dev = [cell(d, m, 42, "dev", [SKIP, *GRID]) for d, m in DEV]
    advance = finalists(averages(dev))
    dev.extend(
        cell(d, m, s, "dev", [SKIP, *advance]) for d, m in DEV for s in SEEDS[1:]
    )
    lock = select(dev)
    path = HERE / "selection.json"
    if path.exists():
        assert read(path) == lock
    else:
        dump(path, lock)
    print("LOCK", sha(path), {k: v for k, v in lock.items() if k != "screen"})


def test(digest):
    file = HERE / "selection.json"
    assert sha(file) == digest
    lock = read(file)
    assert lock == select(
        [read(HERE / "dev" / f"{d}_{m}_{s}.json") for d, m in DEV for s in SEEDS]
    )
    for ds in DOMAINS:
        for m in MODELS:
            for seed in SEEDS:
                cell(ds, m, seed, "test", lock["test"], lock["strong"])


if __name__ == "__main__":
    torch.set_num_threads(6)
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["dev", "test"])
    ap.add_argument("--digest")
    args = ap.parse_args()
    if args.stage == "dev":
        dev()
    else:
        test(args.digest)
