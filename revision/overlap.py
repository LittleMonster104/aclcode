"""Recheck local image bytes, perceptual hashes, duplicates, split membership and the old cache."""

from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict, Counter
from pathlib import Path
from io import BytesIO
import hashlib
import json
import sys
import numpy as np
import torch
from scipy.fft import dctn
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import ROOT, OUT, R, read, load
from replay import ranks, fusion
from balance import metric

DATA = ROOT.parent / "data"


def fingerprints(path):
    p = (DATA / path).resolve()
    assert p.is_relative_to(DATA.resolve())
    raw = p.read_bytes()
    with Image.open(BytesIO(raw)) as im:
        a = np.array(
            im.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64
        )
    low = dctn(a, type=2, norm="ortho")[:8, :8].flatten()
    h = int.from_bytes(np.packbits(low > np.median(low[1:])).tobytes(), "big")
    return hashlib.sha256(raw).hexdigest(), h


def extract(key):
    f = load(ROOT / "features" / (key + "_clip-vit-b32.pt"))
    with np.load(
        ROOT / "features/contamination_hashes" / (key + ".npz"), allow_pickle=False
    ) as a:
        rel = [s.split("/aclcode/data/", 1)[1] for s in a["paths"]]
        expected = (
            [str(i) + ".jpg" for i in f["source_image_ids"]]
            if key.startswith("flickr")
            else f["image_names"]
        )
        assert [Path(p).name for p in rel] == expected
        with ThreadPoolExecutor(6) as pool:
            pairs = list(pool.map(fingerprints, rel))
        assert [p[0] for p in pairs] == a["sha256"].tolist()
        # Image decoding and DCT rounding can differ across library versions. Audit both hash sets.
        cached = a["phash"].tolist()
        diff = [(p[1] ^ h).bit_count() for p, h in zip(pairs, cached)]
        print(
            key,
            "pHash changes",
            sum(v != 0 for v in diff),
            "max Hamming",
            max(diff),
            flush=True,
        )
    texts = defaultdict(set)
    for idx, text in zip(f["image_ids"].tolist(), f["texts"]):
        texts[" ".join(text.lower().split())].add(f["image_names"][idx])
    print("verified image bytes and hashes", key, len(rel), flush=True)
    return (
        pairs,
        texts,
        f["image_names"],
        cached,
        dict(n=len(diff), changed=sum(v != 0 for v in diff), max_hamming=max(diff)),
    )


def overlap():
    source, src_text, sname, old, meta = extract("flickr30k_train")
    sindex = defaultdict(list)
    results = {"source": meta}
    oldindex = defaultdict(list)
    for i, h in enumerate(old):
        oldindex[h].append(i)
    for i, (_, h) in enumerate(source):
        sindex[h].append(i)
    masks = (
        [0]
        + [1 << i for i in range(64)]
        + [(1 << i) | (1 << j) for i in range(64) for j in range(i)]
    )
    for ds in ("coco", "rsitmd", "educational"):
        target, tgt_text, tname, cached, meta = extract(ds + "_test")
        common = src_text.keys() & tgt_text.keys()
        hits = [
            (sname[i], tname[j])
            for j, (_, h) in enumerate(target)
            for mask in masks
            for i in sindex.get(h ^ mask, ())
        ]
        previous = [
            (sname[i], tname[j])
            for j, h in enumerate(cached)
            for mask in masks
            for i in oldindex.get(h ^ mask, ())
        ]
        assert sorted(previous) == sorted(hits), (ds, len(previous), len(hits))
        exact = len({s for s, _ in source} & {s for s, _ in target})
        bad_s = {s for s, t in hits} | {x for txt in common for x in src_text[txt]}
        bad_t = {t for s, t in hits} | {x for txt in common for x in tgt_text[txt]}
        results[ds] = {
            "exact_images": exact,
            "phash_candidates": len(hits),
            "exact_texts": len(common),
            "bad_source": len(bad_s),
            "bad_target": len(bad_t),
        }
        if ds == "coco":
            for f in (R / "reviewer3_decontamination").glob("*seed*.json"):
                exc = read(f)["exclusions"]
                assert sorted(bad_s) == exc["source"] and sorted(bad_t) == exc["target"]
        else:
            assert not any(results[ds].values())
        results[ds].update(meta)
    return results


def duplicates():
    annotations = read(
        DATA / "educational/annotations/dataset_edu_ppt_hq_karpathy.json"
    )["images"]
    txt = defaultdict(set)
    triples = defaultdict(Counter)
    for item in annotations:
        triple = tuple(x["raw_en"].strip() for x in item["sentences"])
        split = item["split"]
        triples[triple][split] += 1
        for t in triple:
            txt[t].add(split)
    return dict(
        num_images=len(annotations),
        groups=sum(len(v) > 1 for v in triples.values()),
        recurring_texts=sum(len(v) > 1 for v in txt.values()),
        affected=sum(sum(v.values()) for v in triples.values() if len(v) > 1),
    )


def old_cache():
    old = load(DATA / "coco/coco_karpathy_test_5captions_clip_features.pt")
    new = load(ROOT / "features/coco_test_clip-vit-b32.pt")
    ids = new["image_ids"]
    starts = torch.tensor(np.unique(ids.numpy(), return_index=True)[1])
    x = old["vision_features"][starts]
    y = old["text_features"]
    assert (x[ids] - old["vision_features"]).abs().max() < 1e-4
    scores = x @ y.T
    return {
        "old_raw": metric(ranks(scores, ids)),
        "old_fused": metric(ranks(fusion(scores), ids)),
        "new_raw": metric(ranks(new["image_features"] @ new["text_features"].T, ids)),
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    for key, fn in [
        ("legacy", old_cache),
        ("duplicates", duplicates),
        ("overlap", overlap),
    ]:
        data = fn()
        print(key, data, flush=True)
        (OUT / (key + ".json")).write_text(json.dumps(data, indent=2) + "\n")
