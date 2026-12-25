# Source-Paired Test-Time Adaptation for Zero-Shot Cross-Modal Retrieval: Understanding When Lightweight Adaptation Helps

Anonymous code and numerical evidence for the ACL ARR submission. **ACE Full** trains a shared residual projector on source pairs, selects reciprocal matches on an unlabeled target pool, and fits one closed-form correction to both modalities. The frozen encoders do not update. **ACE-Single** is the earlier single-caption contrastive control, not ACE Full with its gate removed.

## Quick start

Use Python 3.12 in a fresh environment. Run from the directory containing this file. A CPU suffices for the demos and the verification commands. Once dependencies are installed, these commands need no network, images, checkpoints, feature caches or API keys.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -I run_ace.py
python -I reproduce.py --output work
```

- **Demo:** `run_ace.py` uses synthetic embeddings by default. It compares frozen retrieval, projection and centering without refinement, and ACE Full under Fusion and B10. Synthetic outputs are not paper results. Use `--protocol same` for transductive access. `run_single.py` runs the separate eight-condition ACE-Single factorial (Appendix G). Its `111` row is **not** ACE Full.
- **Paper evidence:** `reproduce.py` checks the SHA-256 manifest, unpacks seven local archives into a new directory and runs 23 offline checks and reports. It compares 38 regenerated LaTeX row files with [the reference files](reference/), checks the 18 diagnostic entries in Table 4 and generates the ACE-Single confidence plot. These are rank-level and recorded-statistic checks, not end-to-end retraining or a reconstruction of every typeset table.
- Use an **unused** output directory. Omit `--output work` for a temporary copy or use `--prepare work` to unpack only. Do not disable Python assertions. The [detailed guide](revision/README.md) lists the individual commands to run **inside** the prepared copy. Run those commands only there, as they rewrite summaries.

Expected final line:

```text
PASS: 23 checks, 38 matching table files, Table 4 verified, confidence plot generated.
```

## Where to find the results

The test panel contains 72 records: three domains × four backbones × three source seeds × two protocols. `half` uses disjoint adaptation and evaluation images; `same` uses the full pool for both. The two galleries differ in size. Compare methods **within** a protocol and a scorer. Mean bidirectional R@1 (%) from Table 1:

| Protocol | Scorer | Frozen | Without refinement | ACE Full |
|---|---|---:|---:|---:|
| Image-disjoint | Fusion | 35.35 | 36.09 | 37.04 |
| Transductive | Fusion | 29.31 | 29.97 | 30.75 |
| Image-disjoint | B10 | 40.04 | 40.08 | 40.84 |
| Transductive | B10 | 33.72 | 33.77 | 34.64 |

After verification, inspect `work/revision/paired_gain/benchmark/`: `summary.csv` gives means; `cells.csv` gives per-run recall; `quality.csv` contains post-fit diagnostics; `paired.csv` and `effects.csv` give paired intervals and support flags. `criteria.csv` includes failed checks as well as successes. The benchmark study was retrospective, not a blind test on new domains. Average gains do not imply that every backbone or direction improved.

## Code and evidence map

| Paper component | Files |
|---|---|
| Algorithms 1 and 2 | [Source projector](ace/ace.py), [gate, soft targets and shared correction](revision/paired_gain/gate.py), [feature CLI](run_ace.py) |
| Validation choice (Appendix K) | [Gate protocol](revision/paired_gain/gate.md), [validation checks](revision/paired_gain/verify_gate.py), [matched-trace control](revision/paired_gain/mechanism.py), `evidence/development.zip` |
| ACE Full (Tables 1, 2, 4, 40 and 41) | [Fixed protocol](revision/paired_gain/benchmark.md), [benchmark](revision/paired_gain/benchmark.py), [report](revision/paired_gain/benchmark_report.py), [independent checks](revision/paired_gain/verify_benchmark.py), `evidence/benchmark.zip` |
| Scoring and data access | [Fusion and ranks](revision/replay.py), [Sinkhorn balancing](revision/balance.py), [held-out split](ace/heldout_protocol.py) |
| ACE-Single and exploratory controls | [Factorial CLI](run_single.py), [caption swaps](revision/check_swap.py), [matched updates](revision/dynamics/), [framing](revision/shift_control.py), [subject transfer](revision/subject_control.py), [five-caption controls](revision/coverage/) |

The locked ACE Full configuration is `shared01`: source residual multiplier 0.15, centering fraction 0.5, soft-target temperature 0.5 and shared shrinkage 0.1. Selection always uses fusion. B10 changes only evaluation. `no_update` keeps the preparation but skips the correction. `equal` matches image count and total weight, uses maximum fused scores and equal image weights, and keeps an unmasked **softmax** over the five captions. Historical record names and equation numbers in earlier protocols refer to those experiments, not the current manuscript numbering.

## Run ACE Full on local features

```sh
python -I run_ace.py --source ace/features/flickr30k_train_clip-vit-b32.pt --target ace/features/coco_test_clip-vit-b32.pt --protocol held --seed 42
```

Use two distinct trusted PyTorch files from the same backbone. Each contains unit-normalized float32 `image_features` (N × D) and `text_features` (M × D), and int64 `image_ids` (M,) giving one owner in `[0,N)` per caption. Every image must have a caption. The adaptation pool needs at least two images and five captions. `held` splits target images in half with seed 42; captions follow their owners. `same` uses the entire target pool. Source owners expand supervised training pairs; target owners are used for splitting and evaluation, never for fitting. `--device` controls training and projection; the linear solve runs on CPU. Large pools require several GB of memory.

[Optional feature extraction](ace/extract_features.py) reads local Karpathy-style annotations under `data/` and models under `models/`. It also requires `tqdm` and either OpenAI CLIP or Transformers with a compatible SigLIP processor, tokenizer and safetensors weights. See `load_records` for directory layouts. Fresh runs need not reproduce historical checkpoints exactly.

## Scope and data access

Only code, protocols, aggregate measurements, numerical ranks, local indices and de-identified metadata are included. This repository does not distribute images, slide text, captions, model weights, private features or third-party baseline implementations. Use public data and models under their respective licenses. The educational slides are not released. Stored diagnostics cannot establish annotation quality independently of the original data. Full historical replay requires the original feature caches, checkpoints and metadata. Keep locally generated features, annotations and working directories private.

External baseline projects: [TCR](https://github.com/XLearning-SCU/2025-ICLR-TCR), [UCA](https://github.com/ZHOURui6025/UAI-UCA), [REST](https://github.com/XLearning-SCU/2026-TPAMI-REST). The archive includes historical comparisons, not a fresh run of every external method.
