"""Hold the image gallery and total number of captions fixed; vary multiplicity over images."""

from pathlib import Path
import sys
import json

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import OUT, MODELS, DOMAINS, read
from replay import fusion, ranks
from balance import metric, balance
from controls import skew
from relax import gallery
import numpy as np
import torch


def equalized(x, y, ids, m, seed):
    n = len(x)
    g = np.random.default_rng(seed)
    per_image = np.bincount(ids)
    q, r = divmod(m, n)
    assert min(per_image) >= q
    count = np.full(n, q)
    count[g.choice(np.flatnonzero(per_image > q), r, replace=False)] += 1
    order = g.permutation(len(y))
    owners = ids.numpy()[order]
    by_owner = np.argsort(owners, kind="stable")
    within = np.arange(len(y)) - np.repeat(np.cumsum(per_image) - per_image, per_image)
    select = order[by_owner[within < np.repeat(count, per_image)]]
    select.sort()
    assert len(select) == m and np.array_equal(np.bincount(ids[select]), count)
    return x @ y[select].T, ids[select]


def run():
    torch.set_num_threads(6)
    out = OUT / "counts"
    out.mkdir(exist_ok=True)
    for ds in DOMAINS + ["flickr30k"]:
        for model in MODELS[::2] if ds == "flickr30k" else MODELS:
            key = ds + ("_val_" if ds == "flickr30k" else "_test_") + model
            x, y, ids = gallery(key)
            rows = []
            for seed in (101, 102, 103):
                s, owners, single = skew(x, y, ids, seed)
                m = len(owners)
                result = dict(seed=seed, m=m)
                for condition in ["skew", "even"]:
                    if condition == "even":
                        s, owners = equalized(x, y, ids, m, seed)
                    b = ranks(balance(s, 4, 10), owners)
                    f = ranks(fusion(s), owners)
                    result[condition] = dict(fusion=metric(f), balanced=metric(b))
                    if condition == "skew":
                        old = read(OUT / "relax" / (key + ".json"))["pools"][seed - 100]
                        for k, v in result[condition].items():
                            assert old[k] == v
                        ix = np.isin(owners.numpy(), single)
                        d = (b[1] == 0).astype(float) - (f[1] == 0)
                        result["t2i_delta_single"] = 100 * d[ix].mean()
                        result["t2i_delta_multi"] = 100 * d[~ix].mean()
                    del s
                rows.append(result)
            (out / (key + ".json")).write_text(json.dumps(rows, indent=2) + "\n")
            print(key, flush=True)


if __name__ == "__main__":
    run()
