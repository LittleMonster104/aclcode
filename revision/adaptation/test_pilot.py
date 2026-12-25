"""CPU-only controls on small synthetic inputs; no access to local benchmark outcomes."""

import sys
from pathlib import Path
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pilot as p


def equal(a, b):
    return all(torch.equal(v, w) for v, w in zip(a.parameters(), b.parameters()))


def main():
    torch.set_num_threads(2)
    torch.manual_seed(11)
    x, y = [F.normalize(torch.randn(n, 48), dim=1) for n in (651, 876)]
    init = p.Residual(48)
    teacher = p.Residual(48)
    with torch.no_grad():
        teacher.proj[-1].weight.normal_(0.0, 0.05)
    sel, labs, source = p.prepare(x, y, init, teacher)
    assert len(sel) == 66 and len(labs) == 7
    assert not torch.equal(labs["Fhard"][0], labs["Shard"][0])
    assert set(labs) == set(p.TARGETS)
    for name, (ids, w) in labs.items():
        assert len(ids) == 66 and w.shape == ids.shape and not w.requires_grad
        score = x[sel] @ y.T / 0.07
        dense = torch.zeros_like(score).scatter_add_(1, ids, w)
        ref = F.cross_entropy(score, dense)
        actual = -(score.log_softmax(1).gather(1, ids) * w).sum(1).mean()
        torch.testing.assert_close(ref, actual)
    same = p.train(init, x, y, sel, labs, 42, "shared-Fhard-0-3")
    assert equal(same, p.update(init, x, y, (sel, labs["Fhard"][0].flatten()), 42))
    assert not equal(same, init)
    assert init.proj[-1].weight.count_nonzero() == 0
    torch.testing.assert_close(p.evaluate(same, "shared", x, y), p.project(same, x, y))
    for mode in p.MODES:
        out = p.train(init, x, y, sel, labs, 42, f"{mode}-Sdiv-10-4")
        assert not equal(init, out)
        for side, z in [("image", x), ("text", y)]:
            v = p.transform(out, z, side, mode)
            frozen = mode in ("image", "text") and side != mode
            assert torch.equal(v, z) == frozen
            if not frozen:
                torch.testing.assert_close(v.norm(dim=1), torch.ones(len(v)))
        if mode == "asym":
            torch.testing.assert_close(
                p.transform(out, y, "text", mode), F.normalize(y + 0.25 * out.proj(y))
            )
    # If two candidate features are identical, redundancy reweights them equally.
    artificial = torch.full((9, 16), -5.0)
    artificial[:, 0:5] = torch.arange(5.0)
    weights = p.targets(artificial, torch.arange(9), torch.eye(16), "S")
    torch.testing.assert_close(weights["Sdiv"][1], weights["Sbi"][1])
    texts = torch.eye(16)
    texts[1] = texts[2]
    ids, w = p.targets(artificial, torch.arange(9), texts, "S")["Sdiv"]
    ratio = (w / weights["Sbi"][1])[0]
    assert ratio[ids[0] == 1] < ratio[ids[0] == 3]
    torch.testing.assert_close(ratio[ids[0] == 1], ratio[ids[0] == 2])
    # An improvement concentrated in one domain should not enable updates.
    assert len(p.GRID) == 112 and len(set(p.GRID)) == 112
    for a, b, enabled in [(1.0, -0.2, False), (0.01, 0.01, False), (0.3, 0.3, True)]:
        rec = []
        for d, m in p.DEV:
            for s in p.SEEDS:
                scores = {k: [50.0 + (a if d == "coco" else b)] * 2 for k in p.GRID}
                scores["skip"] = [50.0, 50.0]
                rec.append(
                    dict(domain=d, model=m, seed=s, scores=scores, configs=list(scores))
                )
        lock = p.select(rec)
        assert (lock["decision"] != "skip") == enabled
        assert lock == p.select(list(reversed(rec)))
    print(
        "OK: sparse targets, frozen branches, asymmetric residual, hard replay, duplicate penalty, and validation-only selection rule"
    )


if __name__ == "__main__":
    main()
