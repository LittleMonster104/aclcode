"""Verify from anonymous ranking arrays without using features, text or images."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import verify_runs, sha, read, OUT, DOMAINS, MODELS, R, HELD
from balance import compare, metric
import numpy as np


def main():
    counts = read(OUT / "caption_counts.json")
    stats = verify_runs(counts)
    assert stats == read(OUT / "ranks.json")
    print(
        "Verified",
        stats["metrics"],
        "recalls and",
        stats["intervals"],
        "paired intervals",
    )
    selection = read(OUT / "selection.json")
    winner = max(selection["candidates"], key=lambda v: v["objective"])
    assert winner["config"] == selection["winner"]
    checked = 0
    for ds in DOMAINS:
        split = read(R / HELD / "splits" / f"{ds}_splitseed42.json")
        for mode in ["same", "half"]:
            n = np.array(counts[ds])
            n = n if mode == "same" else n[split["evaluation_indices"]]
            ids = np.repeat(np.arange(len(n)), n)
            for model in MODELS:
                stem = OUT / "balance" / f"{ds}_test_{model}_{mode}"
                doc = read(stem.with_suffix(".json"))
                assert (
                    doc["selection_sha256"] == sha(OUT / "selection.json")
                    and doc["config"] == selection["winner"]
                )
                with np.load(stem.with_suffix(".npz")) as arrays:
                    for tag, entry in doc["results"].items():
                        pair = arrays[tag + "_i2t"], arrays[tag + "_t2i"]
                        assert len(pair[0]) == len(n) and len(pair[1]) == len(ids)
                        assert metric(pair) == entry["metrics"]

                    def ranks(tag):
                        return arrays[tag + "_i2t"], arrays[tag + "_t2i"]

                    for k, v in doc["results"]["balanced"].items():
                        if not k.startswith("vs_"):
                            continue
                        calculated = compare(ranks("balanced"), ranks(k[3:]), ids)
                        for dr in ["i2t", "t2i"]:
                            np.testing.assert_allclose(
                                calculated[dr], v[dr], rtol=0, atol=1e-8
                            )
                            checked += 1
    print("Verified", checked, "additional bidirectional contrast intervals")


if __name__ == "__main__":
    main()
