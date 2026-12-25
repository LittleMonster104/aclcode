# Reproducing the retrieval study

The evidence archive is for **rank-level verification**, not a distribution of encoders, original images, generated captions or feature tensors. It contains code, de-identified numerical records and ranks. Its relative paths mirror the project. Run commands from the directory containing `paper`, `revision` and `ace` in a fresh working copy created with `python -I reproduce.py --prepare work`. The commands below assume you have changed into that working copy. No network services or model APIs are needed for the checks. Use Python 3.12; the recorded environment is in `revision/requirements.txt`. Keep assertions enabled.

**Method names.** ACE (ACE Full) is the reliability-gated shared correction in `paired_gain/gate.py` and `paired_gain/benchmark.py`. In the test records, `equal` is ACE w/o Gating (equal image count and total weight, ordinary confidence, unmasked targets); `no_update` is ACE w/o Refinement (same projected, centered inputs, no correction). ACE-Single is the earlier hard-label contrastive control. Its historical record names, including `full` in the original factorial runs, have not been relabeled or reused as ACE Full results. The framing, overlap, subject and caption-swap reruns refer to ACE-Single. Original protocol files are unchanged.

## Included, data-free checks

```sh
python3 -I revision/balance.py test
python3 -I revision/verify_release.py
python3 -I paper/build_results.py
python3 -I revision/report.py
python3 -I revision/crossed.py report
python3 -I revision/captions.py report
python3 -I revision/check_swap.py report
python3 -I revision/check_swap.py report --low
python3 -I revision/shift_control.py report
python3 -I revision/subject_control.py report
python3 -I revision/dynamics/test_controls.py
python3 -I revision/dynamics/report.py
python3 -I revision/dynamics/verify.py
python3 -I revision/adaptation/test_pilot.py
python3 -I revision/adaptation/report.py
python3 -I revision/adaptation/verify.py
python3 -I revision/coverage/oracle.py report
python3 -I revision/coverage/held.py report
python3 -I revision/coverage/tables.py
python3 -I revision/paired_gain/verify_gate.py
python3 -I revision/paired_gain/tables.py
python3 -I revision/paired_gain/benchmark_report.py paper/tables
python3 -I revision/paired_gain/verify_benchmark.py
```

The first command checks non-square score matrices, permutation equivariance, invariance to global positive affine transformations and tied ranks. The second recomputes recall and paired bootstrap statistics from saved ranking arrays. The remaining commands run control tests and regenerate 38 table row files, the confidence plot and numerical summaries. The root runner checks the release manifest before unpacking and compares the generated rows with `reference/`. Run reports only in the working copy: they rewrite summaries. The paper sources are not required.

### ACE-Single supervision controls (Table 3 and Appendix H)

The four report commands use `revision/results/{crossed,captions,swap_heldout,swap_low}` respectively. The full-pool matrices use seeds 42–44 for both target initialization (when applicable) and shuffling, unlike the fixed ACE-Single shuffle in Tables 19–20. In `crossed`, the two digits select learner start and pair producer (0 = identity, 1 = source). In `captions`, the second digit still chooses the image list, but the opposite model predicts captions. The contrast always subtracts frozen predictions from source predictions. Each stored rank is zero-based; suffixes `i` and `t` indicate image and text queries. The decomposition in Tables 24–26 uses changes relative to the corresponding pre-update model, not differences between final scores alone.

The two held-out reports use the identity start and frozen image list. `pairs` stores three rows of local adaptation indices: images and their two predicted captions. Evaluation ranks belong to the disjoint half. Target rates are 1e-3 and 1e-5; the low-rate report checks identical assignments and recomputes `high_minus_low` from four paired outcomes per image. Exact two-sided McNemar tests use Holm correction within the full-pool family (144) and separately within each held-out rate (36 each). The duplicate `full_tests` record in the low-rate report is the same family, not another experiment. Table stars use unadjusted paired intervals in all three runs, not these p-values.

### Shift and preprocessing controls (Appendices A and I)

`shift_control.py report` reconstructs the six framing/text conditions from held-out ranks and selected adaptation pairs, the UCA-B comparison from raw ranks, and the online text-query table from four additional stored records. The same 4,013 held-out slide indices are paired across framing and caption comparisons. One text per image means that local image and caption indices coincide only for an annotated pair. For UCA-B only the image tower adapts. T2I here reverses the final matrix; the online text-query runs instead update text parameters.

`subject_control.py report` checks the two sets of eleven anonymized subject codes, then recomputes image-paired and subject-cluster intervals from the ranks. The two directions share a partition; do not count them as independent splits. Absence of shared normalized caption strings is checked at split construction, not inferable from the anonymous ranks. `padding_audit.json` contains sampled indices and per-caption cosines for both padding rules, per-cache verification counts and checkpoint hashes. Only a local re-encoding can verify these cosines independently.

### Update size and candidate coverage (Appendix J)

`dynamics/records` contains step diagnostics and packed top-one outcomes. The controls test Adam parity and matching on synthetic inputs. The reports compare matched updates with stored reference runs. Validation gradient summaries use saved measurements, not gradients reconstructed from ranks.

`adaptation/plan.md` and `adaptation/selection.json` describe the separate 112-configuration screen on COCO and slide validation. It chose skip. `shared-Sdiv-10-4` is the best learned diagnostic (Cosine-5), not the chosen action. Fused-5 (`bidir5` in validation records) is a later exploratory variant. `coverage/ranks` contains validation results, including labeled replacements. `coverage/held` contains only the label-free variant on the original test partitions. Coverage counts annotated matches in the five candidates after prediction; it is not the fraction of images used for training. The coverage table command constructs the interaction from paired top-one outcomes under both scorers. T2I resampling retains each image's caption cluster.

### ACE development (Appendix K, Tables 37–39)

`paired_gain/gate` and `paired_gain/mechanism` contain only exploratory validation results. The preliminary screens (`plan.md`, `covariance.md`) chose the no-update reference and the earlier rotation. `gate.md` describes the three-way comparison and `gate/selection.json` fixes `shared01`. Here `full` under `gate/` and `mechanism/` means ACE Full, not the ACE-Single configuration in Tables 19–20. `no_update` retains projection and centering. The disjoint halves are the same development splits used in Appendix J. The mean gain cleared the threshold but COCO I2T declined under fusion. The subsequent `mechanism.md` comparison retains weighted marginal moments and removes the cross term, with and without trace matching.

`verify_gate.py` checks synthetic cases and reconstructs summaries and paired intervals from top-one hit arrays (not ranks) and counts. The `quality` records use stored diagnostic counts; verifying the original selection and true candidate identities requires the validation features and annotations. `tables.py` writes the three validation row files. Do not use `--replay` without the private development assets and original source checkpoints.

### ACE test evaluation (Tables 1–2 and Appendix L, Tables 40–41)

`paired_gain/benchmark.md` specifies both test protocols for the same validation choice. The `benchmark` subdirectory contains separate per-run ranks and aggregate diagnostics for `half` (disjoint transfer) and `same` (transductive). Each test cell uses seeds 42–44. Both `full` and `b10_full` use ACE Full; only the evaluation scorer changes. `raw_full` retains fusion for the gate. `benchmark_report.py` reconstructs R@1/5/10, per-seed bootstrap intervals, summaries, selection criteria and four table fragments. `verify_benchmark.py` independently checks these recall values, paired intervals and support flags. Keep byte-exact source files because the learner and selection digests are checked.

Re-fitting requires the original checkpoints, test features, held-out split files and local run metadata, not just the numerical archive. In a separate copy with those assets, use a fresh empty `paired_gain/benchmark` output directory under `revision`, then run `python3 -I revision/paired_gain/benchmark.py run` followed by the last two report commands. Do not change the validation choice or overwrite the evidence when replaying. Previously inspected benchmarks are not fresh data.

## Full feature-level experiments (additional local assets required)

In this layout `ace/` contains `features/`, `projectors/` and `results/`. The public numerical archive includes selected results only. `features/{dataset}_{split}_{model}.pt` needs float32 normalized image and text matrices (`image_features`, `text_features`), an integer `image_ids` vector from caption to image, `metadata` with dataset/model/split and `smoke_test=false`, and for alignment checks `image_names`, `source_image_ids` and `texts`. The input fingerprints are in `revision/results/features.json`. The full audit additionally needs the original annotations, hash caches and images under `data/`. Do not supply image IDs to the scorer or pseudo-pair training function. IDs are needed to construct splits and diagnostic galleries, to compute scores against labels, and to expand **source** annotations for supervised source training.

```sh
python3 -I revision/audit.py
python3 -I revision/overlap.py
python3 -I revision/diagnostics.py
python3 -I revision/replay.py --replace
python3 -I revision/replay.py --train-source --replace
python3 -I revision/seeds.py
python3 -I revision/balance.py dev
python3 -I revision/balance.py evaluate
python3 -I revision/controls.py dev
python3 -I revision/controls.py test
python3 -I revision/relax.py dev
python3 -I revision/relax.py evaluate
python3 -I revision/matched_counts.py
python3 -I revision/report.py
python3 -I revision/crossed.py train
python3 -I revision/captions.py train
python3 -I revision/check_swap.py train
python3 -I revision/check_swap.py train --low
```

After training, rerun the four supervision reports in the order shown above. Train only in a separate workspace: these commands overwrite numeric records. The caption experiment checks its selected pairs against the preceding crossed run; both use the same feature and checkpoint hashes.

The replay starts from 12 source checkpoints and 12 decontaminated checkpoints. `--train-source` retrains only the specified B/32 seed-42 COCO audit case. `--replace` is for fresh reruns; without it, replay skips completed records. Training uses PyTorch MPS where available, otherwise CPU. `seeds.py` explicitly seeds the hidden layer before source-free refinement, unlike the historical records. `balance.py` is CPU-based and uses dense float64 scaling; it is intended for a fixed batch, not streaming. A complete set of feature tensors and several GB of RAM are required. Floating-point and library differences can change results. Do not replace a locked selection after seeing test results. On a different system, use the bundled `selection.json` for evaluation if the development record differs numerically, and document that deviation. The original run used the same fixed configuration for every test: global cosine standardization, beta 4, ten row-then-column rounds.

For Appendix J, use the same local assets and checkpoints after the supervision checks. Keep the archived selection and run only in a separate copy. The pilot reuses completed records; for a training replay start with empty `dev` and `test` output directories in that copy. The digest below is for the archived pilot decision, **not** the separate balancing grid. Stop and record discrepancies if reproducing selection fails. Only the validation oracle uses labels for training.

```sh
python3 -I revision/dynamics/run.py
python3 -I revision/dynamics/validation.py
python3 -I revision/dynamics/validation_multi.py
python3 -I revision/adaptation/pilot.py dev
python3 -I revision/adaptation/pilot.py test --digest 65f9e5a9d24a97d219dde7b2fa37c57af800e1572096b23ec44d7f67b8ba7957
python3 -I revision/coverage/oracle.py train
python3 -I revision/coverage/held.py train
```

Afterward, rerun the data-free reports above. The optional `adaptation/diagnose.py` and `adaptation/aspects.py` diagnostics also require local assets.

### Optional local image and text checks

The following require the original local assets, not just the rank package. For the two encoder checks the additional versions were `transformers==4.41.1`, `tokenizers==0.19.1`, `safetensors==0.4.3`. Supply local snapshots of `openai/clip-vit-base-patch32` and the two Google SigLIP models under `models/huggingface/hub`. Image loading checks relative paths and hashes against the original `features/contamination_hashes` records. The CLIP port uses the vision configuration and safetensors weights, not a remote model implementation. The SigLIP diagnostic uses the serialized tokenizer, sampling 64 short texts per cache to distinguish padding lengths. Use fresh output copies and keep the original SHA records.

```sh
python3 -I revision/padding_audit.py
python3 -I revision/subject_control.py train
python3 -I revision/subject_control.py report
python3 -I revision/shift_control.py train
python3 -I revision/shift_control.py report
```

## Scope and interpretation

`selection.json` records the 16 balancing candidates on COCO validation B/32. `target_rate.json` records four development choices, including no update. `relaxation.json` is an exploratory follow-up on a different backbone, not a new independent dataset. The first skew check uses seeds 42–44. The gallery-size-matched comparison uses fresh masks 101–103; labels construct pools but are not parameters of either scoring function. Flickr30K validation is an auxiliary source-domain check only. Results are in percentage points. A saved contrast is `[estimate, lower, upper]`; the endpoints are unadjusted percentile 95% intervals over paired queries or image clusters, conditional on the fitted model and gallery. A negative outcome is retained. Use `run_ace.py` in the release root for new ACE Full experiments on your own feature files.
