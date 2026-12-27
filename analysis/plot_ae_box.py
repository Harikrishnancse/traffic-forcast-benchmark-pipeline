"""Box plot of the absolute errors (AE = |prediction - truth|) of every saved run, best mean MAE on top.

Box: 25th to 75th percentile, line: median, whiskers: 5th to 95th percentile, diamond: mean (= MAE).
Points beyond the whiskers are not drawn (a run has hundreds of millions of errors). Missing true values are
skipped, as in compare.py, so the mean and median equal its Mean MAE and Median MAE.

Outputs (in results/<DATASET>/):  ae_boxplot.png, ae_boxplot.pdf and ae_boxplot.csv (the plotted numbers);
with --horizon H the names end in _hH.

Usage (needs matplotlib):
  python analysis/plot_ae_box.py [--dataset PEMS07M]
  python analysis/plot_ae_box.py --horizon 12                     # only the errors 12 steps (1 h) ahead
  python analysis/plot_ae_box.py --runs CustomGNN PDFormer        # only these runs
  python analysis/plot_ae_box.py --every 10                       # quick look: every 10th test window
"""
import argparse
import csv
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')   # no display needed
import matplotlib.pyplot as plt
import numpy as np

from compare import CHUNK, REPO, targets_path

SPEED_MPH = ('PEMS07M', 'METR_LA', 'PEMS_BAY')
PERCENTILES = (5, 25, 50, 75, 95)
BLUE, INK, INK2, GRID = '#257de0', '#191919', '#666666', '#e7e7e7'


def abs_errors(run_dir, meta, true, every, horizon):
    pred = np.load(os.path.join(run_dir, 'predictions.npy'), mmap_mode='r')
    steps = slice(None) if horizon is None else slice(horizon - 1, horizon)
    out = []
    for s in range(0, len(pred), CHUNK * every):
        window = slice(s, s + CHUNK * every, every)
        p, t = np.asarray(pred[window, steps], dtype=np.float32), np.asarray(true[window, steps])
        out.append(np.abs(p - t)[t > meta['mae_thresh']])
    return np.concatenate(out)


def box_stats(run_dir, ref, every, horizon):
    """Returns the box numbers of one run and its targets (checked against ref, the first run's targets)."""
    meta = json.load(open(os.path.join(run_dir, 'meta.json')))
    true = np.load(targets_path(run_dir, meta), mmap_mode='r')
    if ref is not None and (true.shape != ref.shape or not np.allclose(true[::97], ref[::97], atol=1e-3)):
        raise SystemExit(f'{run_dir}: test targets differ from the first run (different split/windows?)')
    ae = abs_errors(run_dir, meta, true, every, horizon)
    stats = {'run': meta['run_name'], 'points': len(ae), 'mean': float(ae.mean(dtype=np.float64))}
    values = np.percentile(ae, PERCENTILES, overwrite_input=True)
    stats.update({f'p{q}': float(v) for q, v in zip(PERCENTILES, values)})
    return stats, true


def draw(stats, title, unit, path):
    n = len(stats)
    fig, ax = plt.subplots(figsize=(9, 1.5 + 0.36 * n), layout='constrained')
    boxes = [{'label': s['run'], 'whislo': s['p5'], 'q1': s['p25'], 'med': s['p50'], 'q3': s['p75'],
              'whishi': s['p95'], 'mean': s['mean']} for s in stats]
    ax.bxp(boxes, positions=range(n), orientation='horizontal', widths=0.55, showfliers=False, showmeans=True,
           patch_artist=True, capwidths=0.25,
           boxprops={'facecolor': BLUE, 'alpha': 0.35, 'edgecolor': 'none'},
           medianprops={'color': INK, 'linewidth': 2, 'solid_capstyle': 'butt'},
           whiskerprops={'color': INK2, 'linewidth': 1}, capprops={'color': INK2, 'linewidth': 1},
           meanprops={'marker': 'D', 'markersize': 6, 'markerfacecolor': BLUE, 'markeredgecolor': 'white'})
    ax.invert_yaxis()   # best on top
    ax.set_xlim(left=0)
    ax.set_xlabel('Absolute error' + (f' ({unit})' if unit else ''), color=INK2)
    ax.set_title(title, loc='left', color=INK, fontsize=12, pad=24)
    ax.text(0, 1.02, 'Box: 25th–75th percentile   Line: median   Diamond: mean   Whiskers: 5th–95th percentile',
            transform=ax.transAxes, color=INK2, fontsize=8.5, va='bottom')
    ax.grid(axis='x', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=INK2)
    ax.tick_params(axis='y', labelcolor=INK)
    # values at the right edge, so the figure can be read without the table
    for x, name, key in ((1.06, 'Median', 'p50'), (1.15, 'Mean', 'mean')):
        ax.text(x, 1.02, name, transform=ax.transAxes, color=INK2, fontsize=8.5, ha='right', va='bottom')
        for i, s in enumerate(stats):
            ax.text(x, i, f'{s[key]:.2f}', transform=ax.get_yaxis_transform(), color=INK, fontsize=9,
                    ha='right', va='center')
    for ext in ('png', 'pdf'):
        fig.savefig(f'{path}.{ext}', dpi=300, facecolor='white')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', default='PEMS07M')
    ap.add_argument('--runs', nargs='+', help='run names (default: every saved run)')
    ap.add_argument('--horizon', type=int, help='only this forecast step (1 = first); default: all steps')
    ap.add_argument('--every', type=int, default=1, help='use every k-th test window (faster, approximate)')
    ap.add_argument('--unit', help='unit on the axis (default: mph for the speed datasets it knows)')
    a = ap.parse_args()

    res_dir = os.path.join(REPO, 'results', a.dataset)
    dirs = {os.path.basename(os.path.dirname(f)): os.path.dirname(f)
            for f in sorted(glob.glob(os.path.join(res_dir, '*', 'predictions.npy')))}
    names = a.runs or list(dirs)
    unknown = [r for r in names if r not in dirs]
    if unknown or not names:
        raise SystemExit(f'No predictions for {unknown or "any run"} in {res_dir}. Saved runs: {", ".join(dirs) or "none"}')

    stats, ref = [], None
    for name in names:
        print('reading', name, flush=True)
        s, true = box_stats(dirs[name], ref, a.every, a.horizon)
        ref = true if ref is None else ref
        stats.append(s)
    stats.sort(key=lambda s: s['mean'])

    title = f'Absolute error on {a.dataset}, ' + ('all forecast steps' if a.horizon is None else f'forecast step {a.horizon}')
    if a.every > 1:
        title += f' (every {a.every}th test window)'
    unit = a.unit if a.unit is not None else ('mph' if a.dataset in SPEED_MPH else '')
    path = os.path.join(res_dir, 'ae_boxplot' + ('' if a.horizon is None else f'_h{a.horizon}'))
    draw(stats, title, unit, path)
    with open(path + '.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(stats[0])); w.writeheader(); w.writerows(stats)
    print(f'Wrote {path}.png, .pdf and .csv')


if __name__ == '__main__':
    main()
