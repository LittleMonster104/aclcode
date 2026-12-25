"""Rebuild the ARR tables and confidence figure from saved runs (no training).
Run python3 -I paper/build_results.py from the project root; requires numpy, matplotlib.
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
R = ROOT.parent / 'ace/results'
OUT = ROOT / 'tables'
OUT.mkdir(exist_ok=True)
DOMAINS = {'coco': 'COCO', 'rsitmd': 'RSITMD', 'educational': 'Edu'}
MODELS = {'clip-vit-b32': 'B/32', 'clip-vit-l14': 'L/14', 'siglip-base': 'Base', 'siglip-so400m': 'SO400M'}
SEEDS = (42, 43, 44)
rows = defaultdict(list)
counts = defaultdict(Counter)


def read(path):
    return json.loads((R / path).read_text())


def row(table, *cells):
    rows[table].append(' & '.join(map(str, cells)) + r' \\')


def runs(folder, key):
    return [read(f'{folder}/{key}_seed{s}.json') for s in SEEDS]


def score(metrics, f='fused', d='I2T', k=1):
    return metrics[f][d][f'R@{k}']


def fmt(values, sd=True):
    value = f'{mean(values):.2f}'
    return value + (rf'$\pm${stdev(values):.2f}' if sd else '')


def contrast(records, key, label):
    vals = [r['paired_bootstrap'][key] for r in records]
    status = '+' if min(v['ci_low'] for v in vals) > 0 else '-' if max(v['ci_high'] for v in vals) < 0 else '?'
    counts[label][status] += 1
    delta = mean(v['delta'] for v in vals)
    if abs(delta) < .005:
        return '$0.00$'
    return rf'${delta:+.2f}' + (r'^{*}' if status != '?' else '') + '$'


def interval(v):
    return f"$[{v['ci_low']:.2f},{v['ci_high']:.2f}]$"


def fusion_ci(key):
    # Frozen scores are deterministic. One paired resample per query set, not three copies.
    with np.load(R / f'reviewer2_r1protocol/{key}_seed42.ranks.npz') as r:
        diff = (r['baseline_fused_i2t'] == 0).astype(float) - (r['baseline_raw_i2t'] == 0)
    rng = np.random.default_rng(2027)
    draws = [100 * diff[rng.integers(len(diff), size=len(diff))].mean() for _ in range(2000)]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    counts['frozen fusion']['+' if lo > 0 else '-' if hi < 0 else '?'] += 1
    return interval({'ci_low': lo, 'ci_high': hi})


with (R / 'reviewer3_correlation/directional_error_correlation.csv').open() as f:
    phi = {(v['dataset_key'], v['model_key']): v for v in csv.DictReader(f) if v['K'] == '1'}

plt.rcParams.update({'font.size': 8.5, 'text.color': '#24282e', 'axes.labelcolor': '#24282e',
                     'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
fig, axes = plt.subplots(3, 4, figsize=(6.45, 3.45), sharex=True, sharey='row')
fig.subplots_adjust(left=.142, right=.984, bottom=.155, top=.90, hspace=.29, wspace=.16)
for i, (dataset, domain) in enumerate(DOMAINS.items()):
    if i:
        for name in ('factorial', 'effects', 'diagnostics', 'budget', 'checks', 'uncertainty', 'calibration'):
            rows[name].append(r'\midrule')
    for j, (model, short) in enumerate(MODELS.items()):
        key = f'{dataset}_test_{model}'
        a = runs('reviewer2_r1protocol', key)
        b = runs('reviewer3_factorial', key)
        h = runs('reviewer3_heldout', key)
        for seed, x, y, z in zip(SEEDS, a, b, h):
            for record in (x, y, z):
                c = record['config']
                assert (c['source_seed'], c['pseudo_seed'], c['ratio']) == (seed, 42, .1)
                assert c['bootstrap_samples'] == 2000 and not record['feature_metadata']['smoke_test']
            src = x['source_checkpoint_config']
            assert src['seed'] == seed and src['zero_init'] and src['learning_rate'] == .0001
            assert src['epochs'] == 2 or x['source_checkpoint_record']['epoch'] == 2
            assert y['ratio_grid']['0.10']['metrics'] == x['stages']['full']
            assert z['config']['split_seed'] == 42
            with np.load(R / f'reviewer2_r1protocol/{key}_seed{seed}.ranks.npz') as ranks:
                for stage, m in x['stages'].items():
                    for f in ('raw', 'fused'):
                        for direction in ('I2T', 'T2I'):
                            for k in (1, 5, 10):
                                recall = 100 * np.mean(ranks[f'{stage}_{f}_{direction.lower()}'] < k)
                                assert abs(score(m, f, direction, k) - recall) < .0001
        stages = [[x['stages']['baseline'] for x in a], [y['pseudo_only']['metrics'] for y in b],
                  [x['stages']['projector'] for x in a], [x['stages']['full'] for x in a]]
        tag = [domain if not j else '', short]
        means = [mean(score(m, f) for m in stage) for stage in stages for f in ('raw','fused')]
        row('factorial', *tag, *(f'{v:.2f}' for v in means))
        for direction in ('I2T', 'T2I'):
            counts[direction + ' fusion > full'][mean(score(m, d=direction) for m in stages[3]) < score(stages[0][0], d=direction)] += 1
        for t, stage in enumerate(stages):
            for f in ('raw', 'fused'):
                row(dataset, short if not t and f == 'raw' else '', (('Raw', 'T', 'S', 'ST') if f == 'raw' else ('F', 'T+F', 'S+F', 'ST+F'))[t],
                    *(fmt([score(m, f, d, k) for m in stage], t > 0) for d in ('I2T','T2I') for k in (1,5,10)))
        if j < 3:
            rows[dataset].append(r'\midrule')
        full = 'full_fused_minus_baseline_fused'
        inter = 'refinement_interaction_fused'
        row('effects', *tag, contrast(a, 'projector_raw_minus_baseline_raw', 'S'),
            contrast(a, 'fusion_increment_after_projector', 'F|S'),
            contrast(b, 'pseudo_only_fused_minus_baseline_fused', 'T|F'),
            contrast(a, 'full_fused_minus_projector_fused', 'T|SF'), contrast(b, inter, 'interaction'),
            contrast(a, full, 'full'), contrast(h, full, 'held-out'))
        row('uncertainty', *tag, *(interval(v['paired_bootstrap'][k]) for batch,k in [(a,full),(b,inter)] for v in batch))
        corr = phi[dataset, model]
        row('checks', *tag, f'${means[1]-means[0]:+.2f}$', fusion_ci(key), f"{float(corr['phi']):.3f}",
            f"[{float(corr['cluster_bootstrap_ci_low']):.3f},{float(corr['cluster_bootstrap_ci_high']):.3f}]",
            f"{score(h[0]['stages']['baseline']):.2f}", fmt([score(v['stages']['full']) for v in h]))
        off, on = [[y['diagnostics']['source_' + side] for y in b] for side in ('off','on')]
        audit = [v['multi_caption_at_operating_budget'] for v in on]
        row('diagnostics', *tag, *(f"{mean(v['confidence_auroc'] for v in vs):.3f}" for vs in (off,on)),
            *(f"{mean(v['coverage'][k]['precision'] for v in vs):.2f}" for vs,k in [(off,2),(on,2),(on,3)]),
            f"{mean(v['mean_valid_captions_in_negative_positions_per_selected_pair'] for v in audit):.2f}",
            f"{mean(v['duplicate_pseudo_texts_percent'] for v in audit):.2f}")
        row('calibration', *tag, *(f"{mean(v['cross_fitted_platt'][metric] for v in vs):.3f}" for vs in (off,on)
            for metric in ('ece_equal_count_10_bins_percent','brier_score','nll')))
        row('budget', *tag, *(f"{mean(v['coverage'][k]['precision'] for v in on):.2f}" for k in range(5)),
            f'{means[5]:.2f}', *(f"{mean(score(y['ratio_grid'][r]['metrics']) for y in b):.2f}" for r in ('0.01','0.05','0.10','0.20','0.30')))
        if not i:
            clean = runs('reviewer3_decontamination', key)
            row('clean', short, f"{score(clean[0]['stages']['baseline']):.2f}", fmt([score(v['stages']['full']) for v in clean]), contrast(clean, full, 'clean'))
        if not j:
            for protocol, batch in [('transductive',a),('heldout',h)]:
                tcr = read(f'reviewer3_tcr_batch/{dataset}_{protocol}_seed42.json')
                base = score(batch[0]['stages']['baseline'], 'raw')
                assert abs(base-tcr['baseline_metrics']['R@1']) < .0001 and not tcr['smoke_test']
                pseudo = stages[1] if batch is a else [v['stages']['pseudo_only'] for v in h]
                row('matched', domain, 'Same' if batch is a else 'Held', f'{base:.2f}', fmt([score(m,'raw') for m in pseudo]), f"{tcr['metrics']['R@1']:.2f}")
        ax = axes[i,j]
        bins = [v['pseudo_label_diagnostics']['reliability_bins_equal_count'] for v in a]
        x = [mean(b[k]['mean_confidence'] for b in bins) for k in range(10)]
        y = [100 * mean(b[k]['empirical_correctness'] for b in bins) for k in range(10)]
        ax.plot(x, y, '-o', color='#2067a4', lw=1.3, ms=4.3, markeredgewidth=.45, markeredgecolor='white')
        ax.set_ylim(0, [80,30,45][i]); ax.set_yticks([[0,40,80],[0,15,30],[0,20,40]][i])
        ax.set_xlim(.0, 1); ax.set_xticks([.2,.5,.8]); ax.grid(axis='y', color='#d9dfe4', lw=.5)
        ax.tick_params(length=2, pad=2, colors='#343942'); ax.set_axisbelow(True)
        for spine in ax.spines.values(): spine.set_color('#b2bbc3')
        if not j: ax.set_ylabel(domain, labelpad=5)
        if not i: ax.set_title(['CLIP B/32','CLIP L/14','SigLIP Base','SigLIP SO400M'][j], fontsize=9.2)
fig.text(.013,.53,'Correct predictions (%)', ha='center', va='center', rotation=90)
fig.text(.555,.009,'Mean maximum cosine similarity', ha='center')
fig.savefig(ROOT / 'Figures/confidence.pdf')
(ROOT / '.build').mkdir(exist_ok=True)
fig.savefig(ROOT / '.build/confidence.png', dpi=160)
for name, data in rows.items():
    (OUT / (name + '.tex')).write_text('\n'.join(data) + '\n')
for label, result in counts.items(): print(label, dict(result))
print('\n'.join(rows['matched']))
