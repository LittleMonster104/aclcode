"""Run the eight ACE-Single S/T/F controls on synthetic or locally encoded features."""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ace.ace import (
    ResidualProjector,
    train_source_projector,
    select_pseudo_pairs,
    refine_with_pseudo_pairs,
)
from ace.retrieval import apply_projector, dual_end_scores, metrics_from_scores
from ace.heldout_protocol import split_image_indices, subset_by_images


from ace.inputs import synthetic, validate


def score(model, pool, device):
    x, y = pool["image_features"], pool["text_features"]
    if model is not None:
        x, y = apply_projector(model, x, y, device)
    return x @ y.T


def run(source, target, args):
    validate(source)
    validate(target)
    if source["image_features"].size(1) != target["image_features"].size(1):
        raise ValueError("Use the same encoder for both inputs")
    if args.protocol == "held":
        if len(target["image_features"]) < 4:
            raise ValueError("Need at least four target images for a disjoint split")
        a, e = split_image_indices(len(target["image_features"]), seed=42)
        adapt, evaluation = (subset_by_images(target, i) for i in (a, e))
    else:
        adapt = evaluation = target
    x, y = adapt["image_features"], adapt["text_features"]
    trained, _ = train_source_projector(
        source["image_features"],
        source["text_features"],
        source["image_ids"],
        zero_init=True,
        epochs=2,
        learning_rate=1e-4,
        seed=args.seed,
        device=args.device,
    )
    rows = {}
    for s, start in enumerate((None, trained)):
        # Only the adaptation feature matrices enter pseudo-pair selection and fitting.
        selected, labels, _ = select_pseudo_pairs(
            score(start, adapt, args.device), ratio=0.1
        )
        torch.manual_seed(args.seed)
        init = start if s else ResidualProjector(x.size(1), zero_init=True)
        updated, _ = refine_with_pseudo_pairs(
            init,
            x,
            y,
            selected,
            labels,
            seed=42,
            learning_rate=1e-3,
            device=args.device,
        )
        for t, model in enumerate((start, updated)):
            scores = score(model, evaluation, args.device)
            for f, matrix in enumerate((scores, dual_end_scores(scores))):
                rows[f"{s}{t}{f}"] = metrics_from_scores(
                    matrix, evaluation["image_ids"]
                )
    print("ACE-Single: STF    I2T R@1/5/10 (%)      T2I R@1/5/10 (%)")
    for key, metrics in rows.items():
        print(
            key,
            *[
                "  ".join(f"{v:5.2f}" for v in metrics[d].values())
                for d in ("I2T", "T2I")
            ],
            sep="    ",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path)
    p.add_argument("--target", type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--protocol", choices=["held", "same"], default="held")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    if bool(args.source) != bool(args.target):
        p.error(
            "Supply both --source and --target, or neither for the synthetic example."
        )
    if args.source:
        if args.source.samefile(args.target):
            p.error("Source and target must be distinct files.")
        source, target = (
            torch.load(path, weights_only=True, map_location="cpu")
            for path in (args.source, args.target)
        )
        sm, tm = source.get("metadata", {}), target.get("metadata", {})
        if sm.get("split", "train") != "train" or (
            sm.get("model") and tm.get("model") and sm["model"] != tm["model"]
        ):
            p.error("Expected training source and consistent encoder metadata.")
        if sm.get("smoke_test") or tm.get("smoke_test"):
            print("Limited input: smoke test only.")
    else:
        print("Synthetic smoke test only. These are NOT paper results.")
        torch.manual_seed(2027)
        source, target = synthetic(64, 0.2), synthetic(96, 0.4)
    print("Protocol:", args.protocol, "Source seed:", args.seed)
    run(source, target, args)
