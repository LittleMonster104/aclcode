"""Common local feature validation and synthetic inputs for the demos."""

import torch
from torch.nn.functional import normalize


def synthetic(n, noise):
    x = normalize(torch.randn(n, 32), dim=1)
    ids = torch.arange(n).repeat_interleave(3)
    y = normalize(x[ids] + noise * torch.randn(len(ids), 32), dim=1)
    return dict(image_features=x, text_features=y, image_ids=ids)


def validate(data):
    x, y, ids = (data[k] for k in ("image_features", "text_features", "image_ids"))
    if (
        x.ndim != 2
        or y.ndim != 2
        or x.size(1) != y.size(1)
        or len(x) < 2
        or ids.dtype != torch.long
        or ids.shape != (len(y),)
        or not torch.equal(ids.unique(sorted=True), torch.arange(len(x)))
    ):
        raise ValueError(
            "Expected two feature matrices and one owner per caption, covering every image"
        )
    for v in (x, y):
        if v.dtype != torch.float32 or not torch.allclose(
            v.norm(dim=1), torch.ones(len(v)), atol=1e-4
        ):
            raise ValueError("Expected normalized float32 features")
