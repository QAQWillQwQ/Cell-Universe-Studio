#!/usr/bin/env python3
"""Plot measured fluorescence sensitivity; no inference or threshold fitting."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def event_key(row):
    return row['from_frame'], tuple(row['before_ids']), tuple(row['after_ids'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    moving = json.loads((args.folder/'results.json').read_text())
    fixed = json.loads((args.folder/'fixed_support.json').read_text())
    assert moving['input_gt_sha256'] == fixed['source_gt_sha256']
    lookup = {event_key(row): row for row in moving['comparisons']}
    assert len(lookup) == len(fixed['records']) == 123
    records = fixed['records']
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), constrained_layout=True)
    colors = {'continuation': '#267a9b', 'division': '#d67532'}
    for kind in colors:
        rows = [r for r in records if r['kind'] == kind]
        x = [lookup[event_key(r)]['ratios']['1.0']['background_corrected_sum'] for r in rows]
        y = [r['corrected_ratio'] for r in rows]
        axes[0].scatter(x, y, color=colors[kind], label=f'{kind} (n={len(rows)})',
                        alpha=.75, s=22 if kind == 'continuation' else 50, edgecolor='white', linewidth=.35)
    axes[0].plot([.15, 5], [.15, 5], color='#999999', lw=.8)
    axes[0].set(xscale='log', yscale='log', xlabel='Moving GT body: after / before',
                ylabel='Fixed spatial support: after / before', title='Measurement support changes ratios')
    axes[0].legend(fontsize=8, loc='upper left')
    divisions = [r for r in records if r['kind'] == 'division']
    for i, row in enumerate(divisions):
        vals = [lookup[event_key(row)]['ratios']['1.0']['background_corrected_sum'], row['corrected_ratio']]
        axes[1].plot([0, 1], vals, 'o-', color=plt.cm.tab10(i), alpha=.85,
                     label=f"f{row['from_frame']} to f{row['to_frame']}, event {i+1}")
    axes[1].set(xticks=[0, 1], xticklabels=['Moving GT body', 'Fixed support'],
                ylabel='Daughter union / mother signal', title='Six manually encoded divisions', ylim=(.4, 1.15))
    axes[1].legend(fontsize=7, loc='lower right')
    data = [[r['corrected_ratio'] for r in records if r['kind'] == kind] for kind in colors]
    bp = axes[2].boxplot(data, tick_labels=['Continuation\nn=117', 'Division\nn=6'], widths=.4,
                         showfliers=False, patch_artist=True)
    for box, color in zip(bp['boxes'], colors.values()):
        box.set_facecolor(color); box.set_alpha(.2)
    rng = np.random.default_rng(7)
    for i, (values, color) in enumerate(zip(data, colors.values()), 1):
        axes[2].scatter(i+rng.uniform(-.12, .12, len(values)), values, s=12, alpha=.6, color=color)
    axes[2].set(ylabel='Fixed support: after / before', title='Continuity is not a fixed equality')
    for ax in axes:
        ax.axhline(1, color='#666666', ls=':', lw=.9)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.12)
    fig.suptitle('Pos1 f1-15, local background subtracted fluorescence\nGT localized diagnostic; not physical mass or autonomous tracking accuracy', fontsize=12)
    fig.savefig(args.folder/'fluorescence_support.png', dpi=170)
    fig.savefig(args.folder/'fluorescence_support.pdf')
    print(args.folder/'fluorescence_support.png')


if __name__ == '__main__':
    main()
