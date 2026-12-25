"""Descriptive follow-up: text queries by type, using the same fitted models and gallery."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report import write, p
from audit import draw_diff


def main():
    rows = []
    chosen = p.read(p.HERE / "selection.json")["learned"]
    for m in p.MODELS:
        path = p.ROOT / "features" / f"educational_test_{m}.pt"
        assert p.sha(path) == p.read(p.OUT / "features.json")[path.name]["sha256"]
        data = p.load(path)
        assert data["aspects"] == ["subject", "knowledge", "teaching_visual"] * 8027
        assert np.array_equal(data["image_ids"].numpy(), np.arange(8027).repeat(3))
        del data
        for seed in p.SEEDS:
            f = p.HERE / "test" / f"educational_{m}_{seed}.npz"
            with np.load(f) as z:
                assert np.all(z["counts"] == 3) and len(z["counts"]) == 4013
                for prefix in ("", "B10_"):
                    before = (z[prefix + "skip_t"] == 0).reshape(-1, 3).astype(float)
                    after = (
                        (z[prefix + chosen + "_t"] == 0).reshape(-1, 3).astype(float)
                    )
                    delta = after - before
                    contrasts = np.column_stack([delta, delta[:, 2] - delta[:, 0]])
                    ci = draw_diff(contrasts, np.random.default_rng(2027)).T
                    for j, aspect in enumerate(
                        ["context", "knowledge", "visual", "visual_minus_context"]
                    ):
                        rows.append(
                            dict(
                                model=m,
                                seed=seed,
                                scorer=prefix.rstrip("_") or "fusion",
                                aspect=aspect,
                                baseline=100 * before[:, j].mean() if j < 3 else "",
                                learned=100 * after[:, j].mean() if j < 3 else "",
                                change=ci[j, 0],
                                lo=ci[j, 1],
                                hi=ci[j, 2],
                            )
                        )
    write("slide_queries", rows)
    for scorer in ("fusion", "B10"):
        for a in ("context", "knowledge", "visual", "visual_minus_context"):
            v = [r for r in rows if r["aspect"] == a and r["scorer"] == scorer]
            print(
                scorer,
                a,
                round(np.mean([r["change"] for r in v]), 3),
                [
                    (
                        "+"
                        if min(q["lo"] for q in v if q["model"] == m) > 0
                        else "-"
                        if max(q["hi"] for q in v if q["model"] == m) < 0
                        else "?"
                    )
                    for m in p.MODELS
                ],
            )


if __name__ == "__main__":
    main()
