"""Multi-caption retrieval metrics and score fusion.

I2T uses the best-ranked positive caption per image. T2I evaluates every
caption against its source image. Ranks are zero-based; ties are handled
optimistically by counting strictly greater scores.
"""

from __future__ import annotations

import torch


def recall_from_ranks(ranks):
    return {f"R@{k}": 100.0 * (ranks < k).float().mean().item() for k in (1, 5, 10)}


def ranks_from_scores(scores, image_ids, image_chunk=128, text_chunk=512):
    n_images, n_texts = scores.shape
    if image_ids.shape != (n_texts,):
        raise ValueError("image_ids must have one entry per text")
    i2t_ranks = torch.empty(n_images, dtype=torch.long)
    for start in range(0, n_images, image_chunk):
        end = min(start + image_chunk, n_images)
        block = scores[start:end]
        targets = torch.arange(start, end, device=scores.device)
        positive = image_ids.unsqueeze(0) == targets.unsqueeze(1)
        best_positive = block.masked_fill(~positive, -torch.inf).max(dim=1).values
        i2t_ranks[start:end] = (block > best_positive.unsqueeze(1)).sum(dim=1).cpu()
    t2i_ranks = torch.empty(n_texts, dtype=torch.long)
    text_positions = torch.arange(n_texts, device=scores.device)
    for start in range(0, n_texts, text_chunk):
        end = min(start + text_chunk, n_texts)
        block = scores[:, start:end]
        positive_scores = scores[image_ids[start:end], text_positions[start:end]]
        t2i_ranks[start:end] = (block > positive_scores.unsqueeze(0)).sum(dim=0).cpu()
    return i2t_ranks, t2i_ranks


def metrics_from_scores(scores, image_ids, return_ranks=False):
    i2t_ranks, t2i_ranks = ranks_from_scores(scores, image_ids)
    result = {"I2T": recall_from_ranks(i2t_ranks), "T2I": recall_from_ranks(t2i_ranks)}
    if return_ranks:
        result["ranks"] = {"I2T": i2t_ranks, "T2I": t2i_ranks}
    return result


def dual_end_scores(similarity, eps=1e-8):
    row_normalized = (similarity - similarity.mean(dim=1, keepdim=True)) / (
        similarity.std(dim=1, keepdim=True) + eps
    )
    column_normalized = (similarity - similarity.mean(dim=0, keepdim=True)) / (
        similarity.std(dim=0, keepdim=True) + eps
    )
    return 0.5 * (row_normalized + column_normalized)


def apply_projector(projector, image_features, text_features, device, chunk=1024):
    projector.eval()
    images, texts = [], []
    with torch.no_grad():
        for start in range(0, len(image_features), chunk):
            images.append(
                projector(image_features[start : start + chunk].to(device)).cpu()
            )
        for start in range(0, len(text_features), chunk):
            texts.append(
                projector(text_features[start : start + chunk].to(device)).cpu()
            )
    return torch.cat(images), torch.cat(texts)


def subset_by_aspect(data, aspect, image_features=None, text_features=None):
    indices = [index for index, value in enumerate(data["aspects"]) if value == aspect]
    if not indices:
        raise ValueError(f"No texts with aspect {aspect}")
    image_features = (
        data["image_features"] if image_features is None else image_features
    )
    text_features = data["text_features"] if text_features is None else text_features
    index = torch.tensor(indices, dtype=torch.long)
    old_ids = data["image_ids"][index]
    unique_images = torch.unique(old_ids, sorted=True)
    if len(unique_images) != len(image_features):
        raise ValueError(
            "Aspect subset does not cover every image exactly once per side"
        )
    id_map = {int(old): new for new, old in enumerate(unique_images.tolist())}
    new_ids = torch.tensor([id_map[int(old)] for old in old_ids], dtype=torch.long)
    return image_features, text_features[index], new_ids


def pseudo_label_diagnostics(
    similarity, image_ids, ratios=(0.01, 0.05, 0.10, 0.20, 0.30)
):
    n_images = similarity.shape[0]
    confidence, predicted = similarity.max(dim=1)
    correct = image_ids[predicted].cpu() == torch.arange(n_images)
    confidence = confidence.cpu()
    predicted = predicted.cpu()
    order = torch.argsort(confidence, descending=True)
    results = {
        "overall_argmax_precision": 100.0 * correct.float().mean().item(),
        "coverage": [],
        "num_duplicate_pseudo_texts": int(
            len(predicted) - len(torch.unique(predicted))
        ),
    }
    positives = int(correct.sum())
    negatives = int((~correct).sum())
    if positives and negatives:
        pos_scores = confidence[correct]
        neg_scores = confidence[~correct]
        # Mann-Whitney formulation, with average credit for ties.
        pairwise = (pos_scores.unsqueeze(1) > neg_scores.unsqueeze(0)).float().mean()
        pairwise += (
            0.5 * (pos_scores.unsqueeze(1) == neg_scores.unsqueeze(0)).float().mean()
        )
        results["confidence_auroc"] = pairwise.item()
    else:
        results["confidence_auroc"] = None
    for ratio in ratios:
        k = max(1, int(torch.ceil(torch.tensor(ratio * n_images)).item()))
        selected = order[:k]
        selected_correct = correct[selected]
        results["coverage"].append(
            {
                "ratio": ratio,
                "k": k,
                "precision": 100.0 * selected_correct.float().mean().item(),
                "correct": int(selected_correct.sum()),
                "mean_confidence": confidence[selected].mean().item(),
            }
        )
    results["per_image"] = {
        "confidence": confidence,
        "predicted_text": predicted,
        "correct": correct,
        "order": order,
    }
    return results
