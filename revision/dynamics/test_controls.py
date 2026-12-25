"""Small CPU checks of instrumentation and matched interventions, no feature caches."""

import sys
from pathlib import Path
import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import traces, match, embeds, drift, vector, assign, Residual, choose, project
from crossed import update
from validation import measure


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    x, y = [
        torch.nn.functional.normalize(torch.randn(n, 32), dim=1) for n in (650, 764)
    ]
    start = Residual(32)
    initial = vector(start)
    sel, lab = choose(project(start, x, y))
    pairs = (sel, lab, lab.roll(1))
    logs, saved = traces(start, x, y, pairs, 42, 0.001)
    assert len(logs[0]) == 3 and [r["batch"] for r in logs[0]] == [32, 32, 1]
    endpoints = [w[3] for w in saved]
    for k in (0, 1):
        regular = update(start, x, y, (sel, pairs[k + 1]), 42)
        assert torch.equal(endpoints[k], vector(regular))
    ref = embeds(start, x, y)
    net = Residual(32)

    def distance(v):
        assign(net, v)
        return float(np.mean(drift(embeds(net, x, y), ref)))

    sizes = [distance(v) for v in endpoints]
    for mode in ("radius", "drift"):
        matched, alpha = match(start, x, y, ref, endpoints, sizes, mode)
        assert max(alpha) == 1.0 and min(alpha) > 0.0
        a, b = [
            (v - initial).double().norm().item() if mode == "radius" else distance(v)
            for v in matched
        ]
        np.testing.assert_allclose(a, b, rtol=3e-5)
    # Same predictions must not diverge under matched-step Adam.
    logs, same = traces(start, x, y, (sel, lab, lab), 42, 0.001, True)
    assert torch.equal(same[0][3], same[1][3]) and torch.equal(same[0][3], endpoints[0])
    logs, swapped = traces(start, x, y, pairs, 42, 0.001, True)
    logs2, reverse = traces(start, x, y, (sel, pairs[2], lab), 42, 0.001, True)
    for k in (0, 1):
        assert torch.equal(swapped[k][3], reverse[1 - k][3])
        assert logs[k] == logs2[1 - k]
    g = measure(start, x, y, (*pairs, lab), 42)
    assert abs(g["full"]["frozen_ref"] - 1) < 1e-10 and torch.equal(
        initial, vector(start)
    )
    print(
        "CPU reference Adam, final short batch, ray matching, matched-step symmetry, oracle self-alignment, and unchanged start: OK"
    )


if __name__ == "__main__":
    main()
