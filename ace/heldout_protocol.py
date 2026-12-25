"""Shared image-disjoint held-out protocol for ACE and matched adapter controls."""

from __future__ import annotations

import json

import numpy as np
import torch


def split_image_indices(n_images, seed=42, adapt_fraction=0.5):
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_images)
    n_adapt = int(round(n_images * adapt_fraction))
    adapt = np.sort(order[:n_adapt])
    evaluate = np.sort(order[n_adapt:])
    assert not set(adapt) & set(evaluate)
    assert len(adapt) + len(evaluate) == n_images
    return adapt, evaluate


def subset_by_images(data, image_indices):
    image_indices = np.asarray(image_indices, dtype=np.int64)
    n_images = len(data["image_features"])
    index_map = -np.ones(n_images, dtype=np.int64)
    index_map[image_indices] = np.arange(len(image_indices))
    text_mask = np.isin(data["image_ids"].numpy(), image_indices)
    new_ids = index_map[data["image_ids"].numpy()[text_mask]]
    assert np.all(new_ids >= 0)
    text_indices = np.flatnonzero(text_mask)
    return {
        "image_features": data["image_features"][
            torch.from_numpy(image_indices).long()
        ],
        "text_features": data["text_features"][torch.from_numpy(text_indices).long()],
        "image_ids": torch.from_numpy(new_ids).long(),
        "text_indices": text_indices,
    }


def save_split(path, dataset, adapt, evaluate, seed=42):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": dataset,
        "seed": seed,
        "unit": "image; all captions follow their image",
        "adapt_fraction": 0.5,
        "adapt_indices": adapt.tolist(),
        "evaluation_indices": evaluate.tolist(),
        "adapt_images": len(adapt),
        "evaluation_images": len(evaluate),
        "overlap": 0,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
