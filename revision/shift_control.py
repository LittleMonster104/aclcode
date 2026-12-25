"""Image framing and UCA-objective batch controls. No test labels in updates."""

import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import ROOT, R, HELD, OUT, MAIN, load, sha, read, draw_diff
from crossed import SEEDS, TABLES, choose, update
from replay import subset, Residual, project, ranks, fusion

OUTDIR = OUT / "shift"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
DOMAINS = ("rsitmd", "educational")


def vision():
    from safetensors.torch import load_file
    from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

    hub = (
        ROOT.parent
        / "models/huggingface/hub/models--openai--clip-vit-base-patch32/snapshots"
    )
    cfg = next(hub.glob("*/config.json"))
    path = next(hub.glob("*/model.safetensors"))
    model = CLIPVisionModelWithProjection(
        CLIPVisionConfig.from_pretrained(cfg, local_files_only=True)
    )
    weights = load_file(path)
    model.load_state_dict({k: weights[k] for k in model.state_dict()}, strict=True)
    model.requires_grad_(False)
    for layer in model.modules():
        if isinstance(layer, torch.nn.LayerNorm):
            layer.requires_grad_(True)
    return model.eval().to(DEVICE), sha(path)


def prepare(ds, data, padded):
    root = (ROOT.parent / "data").resolve()
    with np.load(ROOT / "features/contamination_hashes" / f"{ds}_test.npz") as z:
        paths = [(root / p.split("/aclcode/data/", 1)[1]).resolve() for p in z["paths"]]
        hashes = z["sha256"].tolist()
    assert [p.name for p in paths] == data["image_names"]

    def transform(i):
        p = paths[i]
        assert p.is_relative_to(root) and sha(p) == hashes[i]
        with Image.open(p) as im:
            im = im.convert("RGB")
        w, h = im.size
        base = (max if padded else min)(w, h)
        w, h = [max(1, int(v * 224 / base)) for v in (w, h)]
        im = im.resize((w, h), Image.Resampling.BICUBIC)
        left, top = round((w - 224) / 2), round((h - 224) / 2)
        if padded:
            canvas = Image.new("RGB", (224, 224), (123, 117, 104))
            canvas.paste(im, (-left, -top))
            return np.array(canvas)
        return np.array(im.crop((left, top, left + 224, top + 224)))

    images = np.empty((len(paths), 224, 224, 3), dtype=np.uint8)
    with ThreadPoolExecutor(6) as pool:
        for i, image in enumerate(pool.map(transform, range(len(paths)))):
            images[i] = image
    return torch.from_numpy(images)


def features(net, images):
    x = images.to(DEVICE).float() / 255
    x = (x - x.new_tensor([0.48145466, 0.4578275, 0.40821073])) / x.new_tensor(
        [0.26862954, 0.26130258, 0.27577711]
    )
    return F.normalize(net(x.permute(0, 3, 1, 2).contiguous()).image_embeds, dim=1)


@torch.no_grad()
def encode(net, images, idx):
    net.eval()
    return torch.cat(
        [features(net, images[idx[j : j + 64]]).cpu() for j in range(0, len(idx), 64)]
    )


def spread(x):
    return (x - x.mean(0)).norm(dim=1)


def gap(x, y):
    return (F.normalize(x).mean(0) - F.normalize(y).mean(0)).norm()


def margin(x):
    best = x.sort(dim=1, descending=True).values
    return best[:, 0] - best[:, 1]


def adapt(net, images, indices, texts, seed):
    # Batch port of UCA's image-query objective, not the online scoring protocol.
    net.train()
    params = [p for p in net.parameters() if p.requires_grad]
    assert len(params) == 52
    opt = torch.optim.AdamW(params, lr=7e-4, weight_decay=0.0)
    gallery = texts.detach().to(DEVICE)
    order = list(indices)
    random.Random(seed).shuffle(order)
    queue = []
    for i in range(0, len(order), 64):
        batch = images[order[i : i + 64]]
        for step in range(3):
            x = features(net, batch)
            y = gallery[(x @ gallery.T).argmax(1)]
            if not step and i // 64 < int(64 / 0.3):
                with torch.no_grad():
                    cost = 2 * (x - y).norm(dim=1) - spread(x) - spread(y)
                    for j in cost.argsort()[: int(0.3 * len(x))].tolist():
                        queue.append((cost[j].item(), x[j].detach(), y[j].detach()))
                    queue = sorted(queue, key=lambda row: row[0])[:64]
            qx, qy = [torch.stack([row[j] for row in queue]) for j in (1, 2)]
            ref = gap(qx, qy)
            g = gap(x, y)
            scores = x @ y.T
            logits = scores / 0.02
            entropy = -(logits.softmax(1) * logits.log_softmax(1)).sum(1).mean()
            loss = (
                entropy * (ref / (g.detach() + 0.001)).clamp(max=1)
                + (g - ref).square()
                + (-0.1 * spread(x)).exp().mean()
            )
            if len(batch) % 2 == 0:
                m = margin(scores)
                loss = loss + (
                    (m.mean() - margin(qx @ qy.T).mean()).abs()
                    - m.std() / len(batch) ** 0.5
                ).clamp(min=0)
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()


def save_ranks(store, tag, score, owners):
    for suffix, v in zip(("i", "t"), ranks(score, owners)):
        store[f"{tag}_{suffix}"] = v.astype(np.int32)


def run_uca(ds, net, images, data, split):
    path = OUTDIR / f"{ds}_uca.npz"
    stored = {}
    original = {
        k: p.detach().clone() for k, p in net.named_parameters() if p.requires_grad
    }
    all_ids = list(range(len(images)))
    for mode in ("held", "same"):
        ai, ei = (
            (split["adapt_indices"], split["evaluation_indices"])
            if mode == "held"
            else (all_ids, all_ids)
        )
        _, at, _ = subset(data, ai)
        _, et, owners = subset(data, ei)
        for seed in SEEDS:
            with torch.no_grad():
                for k, p in net.named_parameters():
                    if k in original:
                        p.copy_(original[k])
            torch.manual_seed(seed)
            adapt(net, images, ai, at, seed)
            z = encode(net, images, ei)
            if seed == SEEDS[0]:
                save_ranks(
                    stored, mode + "_frozen", data["image_features"][ei] @ et.T, owners
                )
            save_ranks(stored, f"{mode}_{seed}", z @ et.T, owners)
            print(
                ds,
                mode,
                seed,
                "UCA-B",
                100 * np.mean(stored[f"{mode}_{seed}_i"] == 0),
                flush=True,
            )
    np.savez_compressed(path, **stored)
    with torch.no_grad():
        for k, p in net.named_parameters():
            if k in original:
                p.copy_(original[k])


def run_factor(data, split, crop, fit):
    # Build diagnostic galleries only. The optimizer receives two unpaired sets.
    assert data["aspects"] == ["subject", "knowledge", "teaching_visual"] * len(crop)
    assert torch.equal(data["image_ids"], torch.arange(len(crop)).repeat_interleave(3))
    ai, ei = split["adapt_indices"], split["evaluation_indices"]
    assert not set(ai).intersection(ei)
    store = {}
    for seed in SEEDS:
        file = read(R / MAIN / f"educational_test_clip-vit-b32_seed{seed}.json")[
            "config"
        ]["projector"]
        cp = ROOT / "projectors" / Path(file).name
        assert (
            sha(cp)
            == read(
                OUT / "replay" / f"educational_test_clip-vit-b32_seed{seed}_same.json"
            )["sha256"]
        )
        start = Residual(512).to(DEVICE)
        start.load_state_dict(load(cp)["state_dict"])
        start.eval()
        for variant, features_ in [("crop", crop), ("fit", fit)]:
            x, ex = features_[ai], features_[ei]
            for aspect in range(3):
                key = f"{variant}_{aspect}_{seed}"
                t = data["text_features"][aspect::3]
                y, ey = t[ai], t[ei]
                sel, lab = choose(project(start, x, y))
                final = update(start, x, y, (sel, lab), seed)
                store[key + "_pairs"] = torch.stack((sel, lab)).numpy()
                for name, net in [("pre", start), ("post", final)]:
                    save_ranks(
                        store,
                        key + "_" + name,
                        fusion(project(net, ex, ey)),
                        torch.arange(len(ei)),
                    )
        print("framing", seed, flush=True)
    np.savez_compressed(OUTDIR / "framing.npz", **store)


def run():
    OUTDIR.mkdir(exist_ok=True)
    net, weight = vision()
    for ds in DOMAINS:
        file = ROOT / "features" / f"{ds}_test_clip-vit-b32.pt"
        assert sha(file) == read(OUT / "features.json")[file.name]["sha256"]
        data = load(file)
        split = read(R / HELD / "splits" / f"{ds}_splitseed42.json")
        images = prepare(ds, data, False)
        crop = encode(net, images, list(range(len(images))))
        sim = F.cosine_similarity(crop, data["image_features"])
        meta = dict(
            weight=weight,
            mean=sim.mean().item(),
            minimum=sim.min().item(),
            device=DEVICE,
        )
        print(ds, meta, flush=True)
        assert meta["mean"] > 0.999
        (OUTDIR / f"{ds}_vision.json").write_text(json.dumps(meta, indent=2) + "\n")
        data["image_features"] = crop
        if ds == "educational":
            fit = encode(net, prepare(ds, data, True), list(range(len(images))))
            run_factor(data, split, crop, fit)
        run_uca(ds, net, images, data, split)


def report():
    out = {}
    rows = []

    def paired(delta):
        vals = np.array(
            [
                draw_diff(row[:, None], np.random.default_rng(2027))[:, 0]
                for row in delta
            ]
        )
        star = "^{*}" if (vals[:, 1] > 0).all() or (vals[:, 2] < 0).all() else ""
        return vals.tolist(), f"${vals[:,0].mean():+.2f}{star}$"

    def cell(v):
        return f"${v.mean():.2f}\\pm{v.std(ddof=1):.2f}$"

    def row(vals):
        rows.append(" & ".join(vals) + r" \\")

    def write(name):
        print("\n".join(rows))
        (TABLES / (name + ".tex")).write_text("\n".join(rows) + "\n")
        rows.clear()

    with np.load(OUTDIR / "framing.npz") as z:
        effects = {}
        pre = {}
        for framing in ("crop", "fit"):
            for aspect, kind in enumerate(("Context", "Knowledge", "Visual")):
                prefix = f"{framing}_{aspect}"
                pairs = np.stack([z[f"{prefix}_{s}_pairs"] for s in SEEDS])
                assert (
                    pairs.shape == (3, 2, 402)
                    and pairs.min() >= 0
                    and pairs.max() < 4014
                )
                assert all(len(set(v[0])) == 402 for v in pairs)
                p = 100 * (pairs[:, 0] == pairs[:, 1]).mean(1)

                def hits(tag, dr):
                    h = np.stack(
                        [z[f"{prefix}_{s}_{tag}_{dr}"] == 0 for s in SEEDS]
                    ).astype(float)
                    assert h.shape == (3, 4013)
                    return h

                a, b = hits("pre", "i"), hits("post", "i")
                pre[prefix] = a
                effects[prefix] = b - a
                ci, diff = paired(b - a)
                vals = [
                    100 * h.mean(1) for h in (a, b, hits("pre", "t"), hits("post", "t"))
                ]
                out[prefix] = dict(
                    precision=p.tolist(), pre_post=[v.tolist() for v in vals], delta=ci
                )
                row(
                    [
                        framing.capitalize(),
                        kind,
                        cell(p),
                        cell(vals[0]),
                        cell(vals[1]),
                        diff,
                        *[f"{v.mean():.2f}" for v in vals[2:]],
                    ]
                )
        for k in ("crop", "fit"):
            ci, stat = paired(effects[k + "_2"] - effects[k + "_0"])
            out[k + "_visual_minus_context"] = ci
            print(k, "visual minus context", stat)
        for aspect in ("0", "1", "2"):
            ci, stat = paired(effects["fit_" + aspect] - effects["crop_" + aspect])
            out[aspect + "_fit_minus_crop"] = ci
            before, change = paired(pre["fit_" + aspect] - pre["crop_" + aspect])
            out[aspect + "_fit_minus_crop_pre"] = before
            print(aspect, "before refinement fit minus crop", change)
            print(aspect, "fit minus crop", stat)
    write("framing")
    for ds, tag in zip(DOMAINS, ("RSITMD", "Edu")):
        with np.load(OUTDIR / f"{ds}_uca.npz") as z:
            for mode in ("same", "held"):
                for dr in ("i", "t"):
                    base = z[f"{mode}_frozen_{dr}"]
                    post = np.stack([z[f"{mode}_{s}_{dr}"] for s in SEEDS])
                    expected = {
                        "rsitmd": (452, 226, 5),
                        "educational": (8027, 4013, 3),
                    }[ds]
                    assert len(base) == expected[mode == "held"] * (
                        1 if dr == "i" else expected[2]
                    )
                    vals = []
                    for k in (1, 5, 10):
                        vals.append(
                            [
                                100 * (base < k).mean(),
                                (100 * (post < k).mean(1)).tolist(),
                            ]
                        )
                    key = f"{ds}_{mode}_{dr}"
                    out[key] = dict(metrics=vals)
                    if dr == "i":
                        out[key]["delta"], stat = paired(
                            (post == 0).astype(float) - (base == 0)
                        )
                    else:
                        stat = f"${np.mean(vals[0][1])-vals[0][0]:+.2f}$"
                    row(
                        [
                            tag,
                            mode.capitalize(),
                            {"i": "I2T", "t": "T2I"}[dr],
                            f"{vals[0][0]:.2f}",
                            *[cell(np.array(v[1])) for v in vals],
                            stat,
                        ]
                    )
    write("ucab")
    for ds, tag in [("coco", "COCO"), ("rsitmd", "RSITMD")]:
        for method in ("tcr", "uca"):
            v = read(R / f"{method}_{ds}_test_clip-vit-b32_t2i.json")
            assert (
                not v["smoke_test"]
                and v["config"]["direction"] == "t2i"
                and v["num_queries"] == (25010 if ds == "coco" else 2260)
            )
            row(
                [
                    tag,
                    method.upper(),
                    *[f"{v['metrics'][f'R@{k}']:.2f}" for k in (1, 5, 10)],
                ]
            )
    write("online_reverse")
    (OUTDIR / "summary.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(6)
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["train", "report"])
    if parser.parse_args().stage == "train":
        run()
    else:
        report()
