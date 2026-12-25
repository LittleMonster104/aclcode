"""Run ACE Full, frozen and no-refinement on synthetic or local embeddings."""

import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "revision/paired_gain"))
import gate  # noqa: E402
from ace.ace import train_source_projector  # noqa: E402
from ace.heldout_protocol import split_image_indices, subset_by_images  # noqa: E402
from ace.retrieval import metrics_from_scores  # noqa: E402
from ace.inputs import synthetic, validate  # noqa: E402


@torch.no_grad()
def fit(x, y, projector):
    """Fit using only the two unlabeled adaptation matrices and the source model."""
    if len(x) < 2 or len(y) < 5:
        raise ValueError("The adaptation pool needs >= 2 images and >= 5 captions.")
    top5 = gate.p.fusion(x @ y.T).topk(5, dim=1).indices
    z = gate.prepare(x, y, projector, 0.15, 0.5)
    pairs = gate.Gate(z.x, z.y, top5).select("shared01")
    w = gate.fit(z.x, z.y, pairs, "shared01")
    return z, w, len(pairs.images)


def report(name, scores, owners):
    for scorer in ("Fusion", "B10"):
        matrix = (
            gate.p.fusion(scores)
            if scorer == "Fusion"
            else gate.p.balance(scores, 4, 10)
        )
        if not torch.isfinite(matrix).all():
            raise ValueError("Non-finite scores. Check the input embeddings.")
        m = metrics_from_scores(matrix, owners)
        print(
            f"{name:20} {scorer:7}",
            *[f'{m[d][f"R@{k}"]:6.2f}' for d in ("I2T", "T2I") for k in (1, 5, 10)],
        )
        del matrix


def run(source, target, args):
    validate(source)
    validate(target)
    if (
        source["image_features"].shape[1] != target["image_features"].shape[1]
        or source["image_features"].shape[1] < 2
    ):
        raise ValueError("Use the same encoder and dimension >= 2 for both inputs.")
    if args.protocol == "held":
        if len(target["image_features"]) < 4:
            raise ValueError("A held-out split requires at least four target images.")
        a, e = split_image_indices(len(target["image_features"]), seed=42)
        adapt, evaluation = (subset_by_images(target, i) for i in (a, e))
    else:
        adapt = evaluation = target
    projector, _ = train_source_projector(
        source["image_features"],
        source["text_features"],
        source["image_ids"],
        epochs=2,
        batch_size=32,
        learning_rate=1e-4,
        temperature=0.07,
        seed=args.seed,
        device=args.device,
        zero_init=True,
    )
    z, w, n = fit(adapt["image_features"], adapt["text_features"], projector)
    x, y = evaluation["image_features"], evaluation["text_features"]
    ids = evaluation["image_ids"]
    u = gate.center(gate.project(x, projector, z.a), z.mx, z.c)
    v = gate.center(gate.project(y, projector, z.a), z.my, z.c)
    print(
        f'Accepted {n}/{len(z.x)} images; correction: {"identity" if w is None else "shared01"}'
    )
    print("Condition            Scorer      I2T R@1/5/10 (%)    T2I R@1/5/10 (%)")
    report("Frozen", x @ y.T, ids)
    report("w/o Refinement", u @ v.T, ids)
    report("ACE Full", gate.apply(u, v, z.x.mean(0), z.y.mean(0), w, "shared01"), ids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--protocol", choices=("held", "same"), default="held")
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device for source training and projection. The correction is solved on CPU.",
    )
    args = parser.parse_args()
    if bool(args.source) != bool(args.target):
        parser.error("Supply both --source and --target, or neither.")
    if args.source:
        if args.source.samefile(args.target):
            parser.error("Source and target files must differ.")
        source, target = (
            torch.load(path, weights_only=True, map_location="cpu")
            for path in (args.source, args.target)
        )
        sm, tm = source.get("metadata", {}), target.get("metadata", {})
        if sm.get("split", "train") != "train" or (
            sm.get("model") and tm.get("model") and sm["model"] != tm["model"]
        ):
            parser.error("Use a training source and matching encoders.")
        if sm.get("smoke_test") or tm.get("smoke_test"):
            print("Limited input: smoke test only.")
    else:
        print("Synthetic demonstration only. These are NOT paper results.")
        torch.manual_seed(2027)
        source, target = synthetic(64, 0.2), synthetic(96, 0.4)
    print("Protocol:", args.protocol, "Source seed:", args.seed)
    run(source, target, args)
