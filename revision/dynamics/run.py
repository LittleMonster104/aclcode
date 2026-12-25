"""Exploratory ACE optimization diagnostics. Run from workspace with python3 -I."""

import argparse
import copy
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit import ROOT, R, MAIN, MODELS, DOMAINS, HELD, OUT, read, load, sha
from replay import Residual, project, fusion, ranks, subset
from crossed import choose, SEEDS

HERE = Path(__file__).resolve().parent

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
RESULTS = HERE / "records"


def data_for(key):
    f = ROOT / "features" / f"{key}.pt"
    assert sha(f) == read(OUT / "features.json")[f.name]["sha256"]
    return load(f)


def starts(model, seed, dim):
    name = f"coco_test_{model}"
    f = (
        ROOT
        / "projectors"
        / Path(read(R / MAIN / f"{name}_seed{seed}.json")["config"]["projector"]).name
    )
    assert (
        sha(f)
        == read(OUT / "crossed" / f"{name}.json")[SEEDS.index(seed)]["checkpoint"]
    )
    torch.manual_seed(seed)
    nets = [Residual(dim).to(DEVICE) for _ in range(2)]
    nets[1].load_state_dict(load(f)["state_dict"])
    return [m.eval() for m in nets]


def vector(net):
    return parameters_to_vector(net.parameters()).detach().clone()


@torch.no_grad()
def assign(net, v):
    # copy into existing storage so Adam's parameter identities and moments are preserved
    offset = 0
    for p in net.parameters():
        p.copy_(v[offset : offset + p.numel()].view_as(p))
        offset += p.numel()
    assert offset == len(v)


def grad_vector(net):
    return torch.cat([p.grad.detach().reshape(-1) for p in net.parameters()])


def objective(net, x, y, sel, labels):
    return F.cross_entropy(net(x[sel]) @ net(y).T / 0.07, labels)


def traces(start, x, y, pairs, seed, rate, sync=False):
    # No evaluation features, owner vectors or oracle gradients in this API.
    device = next(start.parameters()).device
    x, y = x.to(device), y.to(device)
    sel, *labs = [v.to(device) for v in pairs]
    torch.manual_seed(seed)
    blocks = torch.randperm(len(sel)).split(32)
    nets = [copy.deepcopy(start).train() for _ in labs]
    opts = [torch.optim.Adam(n.parameters(), lr=rate) for n in nets]
    initial = vector(start)
    logs = [[] for _ in labs]
    saved = [{} for _ in labs]
    for j, block in enumerate(blocks, 1):
        b = block.to(device)
        before = [vector(n) for n in nets]
        steps = []
        grads = []
        losses = []
        for net, opt, lab, prev in zip(nets, opts, labs, before):
            loss = objective(net, x, y, sel[b], lab[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grads.append(grad_vector(net))
            losses.append(loss.detach().item())
            opt.step()
            steps.append(vector(net) - prev)
        lengths = [v.norm().item() for v in steps]
        assert min(lengths) > 0 and np.isfinite(lengths + losses).all()
        for k, net in enumerate(nets):
            if sync and lengths[k] > min(lengths):
                assign(net, before[k] + steps[k] * (min(lengths) / lengths[k]))
            v = vector(net)
            step = v - before[k]
            logs[k].append(
                dict(
                    step=j,
                    batch=len(block),
                    loss=losses[k],
                    gradient=grads[k].norm().item(),
                    proposed=lengths[k],
                    actual=step.norm().item(),
                    radius=(v - initial).norm().item(),
                    descent_cos=F.cosine_similarity(-grads[k], step, dim=0).item(),
                )
            )
            if j in (1, 2, 4, 8, len(blocks)) and (not sync or j == len(blocks)):
                saved[k][j] = v.cpu()
        if sync:
            assert np.isclose(logs[0][-1]["actual"], logs[1][-1]["actual"], rtol=2e-5)
    return logs, saved


@torch.no_grad()
def embeds(net, x, y):
    device = next(net.parameters()).device

    def apply(z):
        return torch.cat([net(block.to(device)).cpu() for block in z.split(1024)])

    return apply(x), apply(y)


def drift(pair, ref):
    # Half squared chord length equals cosine distance for unit vectors, stable near zero.
    return [float(0.5 * (v - u).square().sum(1).mean()) for v, u in zip(pair, ref)]


@torch.no_grad()
def match(start, x, y, ref, ends, drifts, mode):
    device = next(start.parameters()).device
    init = vector(start).cpu()
    delta = [v - init for v in ends]
    sizes = [d.double().norm().item() for d in delta] if mode == "radius" else drifts
    k = int(np.argmax(sizes))
    target = min(sizes)
    assert target > 0
    alpha = [1.0, 1.0]
    if mode == "radius":
        alpha[k] = target / sizes[k]
    else:
        net = copy.deepcopy(start)
        lo, hi = 0.0, 1.0
        for _ in range(22):
            a = (lo + hi) / 2
            assign(net, (init + a * delta[k]).to(device))
            value = np.mean(drift(embeds(net, x, y), ref))
            if value < target:
                lo = a
            else:
                hi = a
            if abs(value - target) / target < 1e-5:
                break
        alpha[k] = a
    new = list(ends)
    new[k] = init + alpha[k] * delta[k]
    return new, alpha


def experiment(ds, model, seed, data, split, archive):
    x, y, _ = subset(data, split["adapt_indices"])
    ex, ey, ids = subset(data, split["evaluation_indices"])
    assert set(split["adapt_indices"]).isdisjoint(split["evaluation_indices"])
    nets = starts(model, seed, x.shape[1])
    sel, lab = choose(project(nets[0], x, y))
    other = project(nets[1], x, y).argmax(1)[sel]
    pairs = (sel, lab, other)
    for prior in archive.values():
        np.testing.assert_array_equal(
            prior[f"{seed}_pairs"], torch.stack(pairs).numpy()
        )
    result = {
        "seed": seed,
        "n": len(ex),
        "m": len(ey),
        "selected": len(sel),
        "runs": {},
        "snapshots": {},
        "replay": {},
    }
    stored = {}
    for i, start in enumerate(nets):
        ref = embeds(start, x, y)
        labels = (ref[0] @ ref[1].T).argmax(1)
        net = copy.deepcopy(start)
        init = vector(start).cpu()

        def record(tag, v, alpha=1.0):
            assign(net, v.to(DEVICE))
            z = embeds(net, x, y)
            di, dt = drift(z, ref)
            stable = float(((z[0] @ z[1].T).argmax(1) == labels).float().mean())
            score = (
                ex @ ey.T if i == 0 and tag.endswith("_pre") else project(net, ex, ey)
            )
            ri, rt = ranks(fusion(score), ids)
            for dr, r in zip(("i", "t"), (ri, rt)):
                stored[tag + "_" + dr] = np.packbits(r == 0)
            entry = dict(
                radius=(v - init).double().norm().item(),
                image=di,
                text=dt,
                drift=(di + dt) / 2,
                stability=stable,
                i2t=float(100 * np.mean(ri == 0)),
                t2i=float(100 * np.mean(rt == 0)),
                alpha=alpha,
            )
            result["snapshots"][tag] = entry
            return entry

        record(f"{i}_pre", init)
        for method, rate, sync in [
            ("high", 0.001, False),
            ("low", 0.00001, False),
            ("steps", 0.001, True),
        ]:
            if i and method != "high":
                continue
            logs, saved = traces(start, x, y, pairs, seed, rate, sync)
            ends = []
            drifts = []
            for k in (0, 1):
                key = f"{i}_{method}_{k}"
                result["runs"][key] = logs[k]
                for j, v in saved[k].items():
                    tag = key if j == len(logs[k]) else key + f"_at{j}"
                    entry = record(tag, v)
                assert np.isclose(entry["radius"], logs[k][-1]["radius"], rtol=1e-4)
                ends.append(v)
                drifts.append(entry["drift"])
                if not i and method in archive:
                    for dr, n in [("i", len(ex)), ("t", len(ey))]:
                        hits = np.unpackbits(stored[key + "_" + dr], count=n).astype(
                            bool
                        )
                        baseline = archive[method][f"{seed}_{k}_{dr}"] == 0
                        result["replay"][key + "_" + dr] = int(np.sum(hits != baseline))
            if method == "high":
                for rule in ("radius", "drift"):
                    matched, factors = match(start, x, y, ref, ends, drifts, rule)
                    a, b = [
                        record(f"{i}_{rule}_{k}", matched[k], factors[k])
                        for k in (0, 1)
                    ]
                    assert np.isclose(a[rule], b[rule], rtol=3e-5, atol=1e-10), (
                        rule,
                        a,
                        b,
                    )
    return result, stored


def test(ds, model):
    key = ds + "_test_" + model
    data = data_for(key)
    split = read(R / HELD / "splits" / f"{ds}_splitseed42.json")
    for seed in SEEDS:
        stem = RESULTS / f"{key}_{seed}"
        if stem.with_suffix(".json").exists():
            assert stem.with_suffix(".npz").is_file()
            continue
        t = time.time()
        with np.load(OUT / "swap_heldout" / (key + ".npz")) as h, np.load(
            OUT / "swap_low" / (key + ".npz")
        ) as low:
            rec, arrays = experiment(
                ds, model, seed, data, split, {"high": h, "low": low}
            )
        rec.update(
            domain=ds,
            model=model,
            device=DEVICE,
            version=str(torch.__version__),
            protocol=sha(HERE / "protocol.md"),
        )
        np.savez_compressed(stem.with_suffix(".npz"), **arrays)
        stem.with_suffix(".json").write_text(
            json.dumps(rec, indent=2, allow_nan=False) + "\n"
        )
        print(
            key,
            seed,
            "seconds",
            round(time.time() - t, 1),
            "replay discordances",
            sum(rec["replay"].values()),
            flush=True,
        )


if __name__ == "__main__":
    torch.set_num_threads(6)
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", choices=DOMAINS)
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    for domain in [args.domain] if args.domain else DOMAINS:
        for backbone in [args.model] if args.model else MODELS:
            test(domain, backbone)
