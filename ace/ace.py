"""Shared source training and the ACE-Single contrastive control (not ACE Full)."""

from __future__ import annotations

import copy
import math

import torch
from torch import nn
import torch.nn.functional as F


class ResidualProjector(nn.Module):
    def __init__(self, dimension, zero_init=False):
        super().__init__()
        hidden = dimension // 2
        self.proj = nn.Sequential(
            nn.Linear(dimension, hidden),
            nn.ReLU(),
            nn.Linear(hidden, dimension),
        )
        if zero_init:
            # Start exactly at the frozen backbone instead of a random residual perturbation.
            nn.init.zeros_(self.proj[-1].weight)
            nn.init.zeros_(self.proj[-1].bias)

    def forward(self, features):
        return F.normalize(features + self.proj(features), dim=-1)


def bidirectional_loss(images, texts, temperature):
    logits = images @ texts.T / temperature
    labels = torch.arange(len(images), device=images.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def train_source_projector(
    image_features,
    text_features,
    image_ids,
    epochs=2,
    batch_size=32,
    learning_rate=1e-3,
    temperature=0.07,
    seed=42,
    device="mps",
    epoch_callback=None,
    zero_init=False,
):
    """Train only on paired source data; image_ids expand images to caption pairs."""
    torch.manual_seed(seed)
    dimension = image_features.shape[1]
    projector = ResidualProjector(dimension, zero_init=zero_init).to(device)
    paired_images = image_features[image_ids].to(device)
    paired_texts = text_features.to(device)
    optimizer = torch.optim.Adam(projector.parameters(), lr=learning_rate)
    history = []
    n_pairs = len(paired_texts)
    for epoch in range(epochs):
        projector.train()
        order = torch.randperm(n_pairs)
        total_loss = 0.0
        for start in range(0, n_pairs, batch_size):
            indices = order[start : start + batch_size].to(device)
            images = projector(paired_images[indices])
            texts = projector(paired_texts[indices])
            loss = bidirectional_loss(images, texts, temperature)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(indices)
        record = {"epoch": epoch + 1, "loss": total_loss / n_pairs}
        history.append(record)
        print(
            f"source epoch={epoch + 1}/{epochs} loss={record['loss']:.6f}", flush=True
        )
        if epoch_callback is not None:
            epoch_callback(projector, record)
    projector.eval()
    return projector, history


def select_pseudo_pairs(similarity, ratio, selection="top", seed=42):
    """Select using predictions only. Ground truth is intentionally not an argument."""
    n_images = len(similarity)
    k = max(1, math.ceil(ratio * n_images))
    confidence, predicted = similarity.max(dim=1)
    if selection == "top":
        selected = torch.argsort(confidence, descending=True)[:k]
    elif selection == "random":
        generator = torch.Generator(device=similarity.device).manual_seed(seed)
        selected = torch.randperm(
            n_images, generator=generator, device=similarity.device
        )[:k]
    else:
        raise ValueError(selection)
    return selected, predicted[selected], confidence


def refine_with_pseudo_pairs(
    projector,
    original_images,
    original_texts,
    selected_images,
    pseudo_texts,
    epochs=1,
    batch_size=32,
    learning_rate=1e-3,
    temperature=0.07,
    seed=42,
    device="mps",
):
    """Fine-tune the source projector over the full target text pool.

    Only predicted/oracle text indices differ between experimental conditions.
    Original frozen features are passed in, so each update starts from v+P(v),
    rather than recursively feeding normalized outputs back into P.
    """
    torch.manual_seed(seed)
    refined = copy.deepcopy(projector).to(device)
    refined.train()
    optimizer = torch.optim.Adam(refined.parameters(), lr=learning_rate)
    original_images = original_images.to(device)
    original_texts = original_texts.to(device)
    selected_images = selected_images.to(device)
    pseudo_texts = pseudo_texts.to(device)
    n_selected = len(selected_images)
    history = []
    for epoch in range(epochs):
        order = torch.randperm(n_selected)
        total_loss = 0.0
        for start in range(0, n_selected, batch_size):
            batch = order[start : start + batch_size].to(device)
            image_indices = selected_images[batch]
            labels = pseudo_texts[batch]
            images = refined(original_images[image_indices])
            # The loss normalizes over every text in the unlabeled target pool.
            texts = refined(original_texts)
            logits = images @ texts.T / temperature
            loss = F.cross_entropy(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        record = {"epoch": epoch + 1, "loss": total_loss / n_selected}
        history.append(record)
        print(
            f"pseudo epoch={epoch + 1}/{epochs} loss={record['loss']:.6f}", flush=True
        )
    refined.eval()
    return refined, history
