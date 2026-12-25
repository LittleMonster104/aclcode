"""Audit fixed-length SigLIP caches using local weights and the serialized fast tokenizer."""

import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from transformers import SiglipTextModel
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import OUT, ROOT, R, MAIN, FAC, HELD, load, sha, read
from replay import subset, ranks, fusion


@torch.no_grad()
def audit():
    hub = ROOT.parent / "models/huggingface/hub"
    records = {}
    for name in ("siglip-base", "siglip-so400m"):
        path = next(hub.glob(f"models--google--{name}-*/snapshots/*"))
        tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        assert read(path / "tokenizer_config.json")["model_max_length"] == 64
        tok.enable_truncation(64)
        model = SiglipTextModel.from_pretrained(
            path, local_files_only=True, use_safetensors=True
        ).eval()
        for file in sorted((ROOT / "features").glob(f"*_{name}.pt")):
            if file.name.startswith("smoke"):
                continue
            assert sha(file) == read(OUT / "features.json")[file.name]["sha256"]
            data = load(file)
            meta = data["metadata"]
            assert not meta["smoke_test"] and meta["model"] == name
            # Restrict to short examples so dynamic padding does not accidentally use 64 tokens.
            tok.no_padding()
            perm = np.random.default_rng(2027).permutation(len(data["texts"]))
            idx = [
                int(i)
                for i in perm[:1024]
                if len(tok.encode(data["texts"][i]).ids) <= 32
            ][:64]
            assert len(idx) == 64

            def compare(length):
                tok.enable_padding(length=length, pad_id=1, pad_token="</s>")
                batch = tok.encode_batch([data["texts"][i] for i in idx])
                ids = torch.tensor([v.ids for v in batch])
                vec = model(input_ids=ids).pooler_output
                sim = F.cosine_similarity(vec, data["text_features"][idx], dim=1)
                return dict(length=ids.size(1), cosine=sim.tolist())

            fixed = compare(64)
            dynamic = compare(None)
            assert dynamic["length"] <= 32
            rec = dict(
                indices=idx,
                fixed=fixed,
                dynamic=dynamic,
                metadata_matches=0,
                frozen_comparisons=0,
            )
            if meta["split"] == "train":
                rec["checkpoints"] = []
                for seed in (42, 43, 44):
                    ref = read(R / MAIN / f"coco_test_{name}_seed{seed}.json")
                    cp = ROOT / "projectors" / Path(ref["config"]["projector"]).name
                    assert load(cp)["source_metadata"] == meta
                    digest = sha(cp)
                    for ds in ("coco", "rsitmd", "educational"):
                        assert (
                            read(
                                OUT
                                / "replay"
                                / f"{ds}_test_{name}_seed{seed}_same.json"
                            )["sha256"]
                            == digest
                        )
                    rec["checkpoints"].append(digest)
            if meta["split"] == "test":
                split = read(
                    R / HELD / "splits" / f"{meta['dataset']}_splitseed42.json"
                )
                for group in (MAIN, FAC, HELD):
                    for seed in [42, 43, 44]:
                        desc = read(R / group / f"{file.stem}_seed{seed}.json")
                        assert desc["feature_metadata"] == meta
                        rec["metadata_matches"] += 1
                    if group == FAC:
                        continue
                    x, y, owners = (
                        subset(data, split["evaluation_indices"])
                        if group == HELD
                        else (
                            data["image_features"],
                            data["text_features"],
                            data["image_ids"],
                        )
                    )
                    scores = x @ y.T
                    for rule in ["raw", "fused"]:
                        both = ranks(
                            scores if rule == "raw" else fusion(scores), owners
                        )
                        for seed in [42, 43, 44]:
                            with np.load(
                                R / group / f"{file.stem}_seed{seed}.ranks.npz"
                            ) as prev:
                                for direction, rank in zip(("i2t", "t2i"), both):
                                    ref = prev[f"baseline_{rule}_{direction}"]
                                    for k in [1, 5, 10]:
                                        assert (ref < k).sum() == (rank < k).sum(), (
                                            group,
                                            file.name,
                                            rule,
                                            seed,
                                            direction,
                                            k,
                                        )
                                        rec["frozen_comparisons"] += 1
                    del scores
            records[file.stem] = rec
            print(
                file.stem,
                min(fixed["cosine"]),
                np.mean(fixed["cosine"]),
                np.mean(dynamic["cosine"]),
                int(np.sum(np.array(fixed["cosine"]) > dynamic["cosine"])),
                rec["metadata_matches"],
                rec["frozen_comparisons"],
                flush=True,
            )
    (OUT / "padding_audit.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(5)
    audit()
