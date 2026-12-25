"""Post-hoc validation-only check: do candidate captions cover the labeled alternatives?"""

import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report import write, p


def main():
    rows = []
    for d, m in p.DEV:
        data = p.load(p.ROOT / "features" / f"{d}_val_{m}.pt")
        assert data["metadata"]["split"] == "val"
        n = len(data["image_features"])
        ai = sorted(np.random.default_rng(2027).permutation(n)[: n // 2].tolist())
        x, y, owner = p.subset(data, ai)
        for seed in p.SEEDS:
            sel, labs, _ = p.prepare(x, y, *p.starts(m, x.size(1), seed))
            bi = labs["Sbi"][1]
            div = labs["Sdiv"][1]
            assert torch.equal(labs["Sbi"][0], labs["Sdiv"][0])
            for name, (indices, w) in sorted(labs.items()):
                correct = owner[indices] == sel[:, None]
                mass = (correct.float() * w).sum(1)
                rows.append(
                    dict(
                        domain=d,
                        model=m,
                        seed=seed,
                        target=name,
                        selected=len(sel),
                        any_annotated=100 * correct.any(1).float().mean().item(),
                        multiple_annotated=100
                        * (correct.sum(1) > 1).float().mean().item(),
                        annotated_mass=100 * mass.mean().item(),
                        effective_count=(1 / w.square().sum(1)).mean().item(),
                        tv_vs_Sbi=(
                            0.5 * (bi - div).abs().sum(1).mean().item()
                            if name == "Sdiv"
                            else ""
                        ),
                    )
                )
    assert len(rows) == 84
    write("coverage_val", rows)
    for d in ("coco", "educational"):
        for name in ("Fhard", "Shard", "Suniform", "Ssoft", "Sbi", "Sdiv"):
            vals = [v for v in rows if v["domain"] == d and v["target"] == name]
            print(
                d,
                name,
                *(
                    round(np.mean([v[k] for v in vals]), 3)
                    for k in [
                        "any_annotated",
                        "multiple_annotated",
                        "annotated_mass",
                        "effective_count",
                    ]
                ),
                round(np.mean([v["tv_vs_Sbi"] for v in vals]), 4)
                if name == "Sdiv"
                else "",
            )


if __name__ == "__main__":
    torch.set_num_threads(5)
    main()
