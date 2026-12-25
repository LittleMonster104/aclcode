#!/usr/bin/env python3
"""Extract frozen VLM features with explicit multi-caption alignment.

All model and data paths are local to this repository copy. Ground-truth
Target owners support splitting and evaluation, never target fitting.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = ROOT / "models"
MODEL_SPECS = {
    "clip-vit-b32": {"family": "clip", "id": "ViT-B/32", "weight": "ViT-B-32.pt"},
    "clip-vit-l14": {"family": "clip", "id": "ViT-L/14", "weight": "ViT-L-14.pt"},
    "siglip-base": {"family": "siglip", "id": "google/siglip-base-patch16-224"},
    "siglip-so400m": {"family": "siglip", "id": "google/siglip-so400m-patch14-384"},
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=MODEL_SPECS)
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["flickr30k", "coco", "rsitmd", "educational"],
    )
    parser.add_argument("--split", required=True)
    parser.add_argument("--image-batch", type=int, default=32)
    parser.add_argument("--text-batch", type=int, default=128)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Smoke-test only; never use for full results",
    )
    parser.add_argument(
        "--device", default="mps" if torch.backends.mps.is_available() else "cpu"
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def load_records(dataset, split):
    if dataset == "flickr30k":
        annotation = ROOT / "data/flickr30k/dataset_flickr30k.json"
        image_root = ROOT / "data/flickr30k/flickr30k_images"
        text_key = "raw"
    elif dataset == "coco":
        annotation = ROOT / "data/coco/dataset_coco.json"
        image_root = ROOT / "data/coco"
        text_key = "raw"
    elif dataset == "rsitmd":
        annotation = ROOT / "data/rsitmd/RSITMD/dataset_RSITMD.json"
        image_root = ROOT / "data/rsitmd/RSITMD/images"
        text_key = "raw"
    else:
        annotation = (
            ROOT / "data/educational/annotations/dataset_edu_ppt_hq_karpathy.json"
        )
        image_root = ROOT / "data/educational/images"
        text_key = "raw_en"
    with annotation.open() as handle:
        data = json.load(handle)
    images = [item for item in data["images"] if item.get("split") == split]
    records = []
    for item in images:
        if dataset == "flickr30k":
            # The local image release uses the original Karpathy imgid as filename.
            image_path = image_root / f"{item['imgid']}.jpg"
        else:
            image_path = image_root / item.get("filepath", "") / item["filename"]
        sentences = item["sentences"]
        records.append(
            {
                "image_id": item.get("imgid", len(records)),
                "filename": item["filename"],
                "path": image_path,
                "texts": [sentence[text_key] for sentence in sentences],
                "aspects": [sentence.get("aspect", "all") for sentence in sentences],
                "subject": item.get("subject", ""),
            }
        )
    return records


def load_model(model_name, device):
    spec = MODEL_SPECS[model_name]
    if spec["family"] == "clip":
        import clip

        weight = MODEL_ROOT / "clip" / spec["weight"]
        model, preprocess = clip.load(str(weight), device=device, jit=False)
        return model, preprocess, None
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(MODEL_ROOT / "huggingface")
    from transformers import AutoModel, AutoProcessor

    model = AutoModel.from_pretrained(
        spec["id"], local_files_only=True, use_safetensors=True
    )
    processor = AutoProcessor.from_pretrained(spec["id"], local_files_only=True)
    model.to(device)
    return model, None, processor


def batches(items, size):
    for start in range(0, len(items), size):
        yield start, items[start : start + size]


@torch.inference_mode()
def encode_images(records, model, preprocess, processor, family, batch_size, device):
    output = []
    iterator = tqdm(
        batches(records, batch_size),
        total=(len(records) + batch_size - 1) // batch_size,
        desc="images",
    )
    for _, batch in iterator:
        images = [Image.open(record["path"]).convert("RGB") for record in batch]
        if family == "clip":
            inputs = torch.stack([preprocess(image) for image in images]).to(device)
            features = model.encode_image(inputs)
        else:
            inputs = processor(images=images, return_tensors="pt").to(device)
            output_features = model.get_image_features(**inputs)
            features = getattr(output_features, "pooler_output", output_features)
        output.append(F.normalize(features.float(), dim=-1).cpu())
    return torch.cat(output)


@torch.inference_mode()
def encode_texts(texts, model, processor, family, batch_size, device):
    output = []
    iterator = tqdm(
        batches(texts, batch_size),
        total=(len(texts) + batch_size - 1) // batch_size,
        desc="texts",
    )
    for _, batch in iterator:
        if family == "clip":
            import clip

            inputs = clip.tokenize(batch, truncate=True).to(device)
            features = model.encode_text(inputs)
        else:
            # SigLIP was trained with fixed-length padding; its pooler uses the last token.
            inputs = processor(
                text=batch,
                return_tensors="pt",
                padding="max_length",
                max_length=64,
                truncation=True,
            ).to(device)
            output_features = model.get_text_features(**inputs)
            features = getattr(output_features, "pooler_output", output_features)
        output.append(F.normalize(features.float(), dim=-1).cpu())
    return torch.cat(output)


def main():
    args = parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    records = load_records(args.dataset, args.split)
    if args.limit:
        records = records[: args.limit]
    if not records:
        raise RuntimeError(f"No records for {args.dataset}/{args.split}")
    missing = [
        str(record["path"]) for record in records if not record["path"].is_file()
    ]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} images; first: {missing[:3]}")
    model, preprocess, processor = load_model(args.model, args.device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    family = MODEL_SPECS[args.model]["family"]
    print(
        json.dumps(
            {
                "model": args.model,
                "dataset": args.dataset,
                "split": args.split,
                "images": len(records),
                "captions": sum(len(record["texts"]) for record in records),
                "device": args.device,
                "smoke_test": bool(args.limit),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    start = time.time()
    image_features = encode_images(
        records, model, preprocess, processor, family, args.image_batch, args.device
    )
    texts, image_ids, aspects = [], [], []
    for index, record in enumerate(records):
        texts.extend(record["texts"])
        image_ids.extend([index] * len(record["texts"]))
        aspects.extend(record["aspects"])
    text_features = encode_texts(
        texts, model, processor, family, args.text_batch, args.device
    )
    assert image_features.shape[0] == len(records)
    assert text_features.shape[0] == len(texts) == len(image_ids)
    assert image_features.shape[1] == text_features.shape[1]
    output = (
        args.output
        or ROOT / "ace/features" / f"{args.dataset}_{args.split}_{args.model}.pt"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "image_features": image_features,
        "text_features": text_features,
        "image_ids": torch.tensor(image_ids, dtype=torch.long),
        "image_names": [record["filename"] for record in records],
        "source_image_ids": [record["image_id"] for record in records],
        "subjects": [record["subject"] for record in records],
        "texts": texts,
        "aspects": aspects,
        "metadata": {
            "model": args.model,
            "model_id": MODEL_SPECS[args.model]["id"],
            "dataset": args.dataset,
            "split": args.split,
            "text_field": "raw_en" if args.dataset == "educational" else "raw",
            "normalized": True,
            "feature_dim": image_features.shape[1],
            "num_images": len(records),
            "num_texts": len(texts),
            "smoke_test": bool(args.limit),
            "seconds": time.time() - start,
        },
    }
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(output)
    print("Saved the local feature cache.", flush=True)
    print(json.dumps(payload["metadata"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
