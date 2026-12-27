"""Compare benchmark runs from their saved test predictions.

Each run (written by model/BasicTrainer.py at test time) is a folder
    results/<DATASET>/<run_name>/predictions.npy   [num_windows, pred_len, num_nodes]  (float16)
with the test targets saved once per split in results/<DATASET>/test_targets/ (older runs: <run_name>/targets.npy)
where window i is the i-th test window in time order, so window i / horizon step h
predicts the absolute test target index i + h.

For every run this script computes
  * window metrics   : MAE / RMSE / MAPE over all windows and all steps (same masks as OpenCity's
                       test loop, so "avg" reproduces the "Average Horizon" line), and at chosen
                       horizon steps (default 12, 36, 72, 144, 288 = 1 h, 3 h, 6 h, 12 h, 24 h)
  * aggregated prediction: one final forecast per time step = mean of all overlapping window
                       predictions for that step; saved as aggregated_prediction.npy [T, N],
                       with metrics against the matching ground truth
  * MedAE / GMAE     : median and geometric mean of the absolute errors, same points as MAE. Errors smaller than
                       float16 can resolve (about 0.016 at 60 mph) count as that size in GMAE, because one zero
                       error would make the geometric mean 0
  * RMSE_window_*    : mean, median and geometric mean of the RMSE of each test window (all its steps and sensors).
                       Over single points, a median or geometric mean "RMSE" would equal MedAE or GMAE

Outputs (in results/<DATASET>/):
  summary.csv        one row per run (window + aggregated metrics)
  per_horizon.csv    MAE / RMSE / MAPE / MedAE / GMAE for every horizon step 1..pred_len, every run
  aggregated_target.npy  ground truth for the aggregated series [T, N]

Usage:  python analysis/compare.py [--dataset PEMS07M] [--horizons 12 36 72 144 288]
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHUNK = 256   # windows per chunk, keeps memory low for [~4500, 288, N] arrays


class Acc:
    """Masked metric accumulator, same masking as lib/metrics.py (true > thresh)."""

    def __init__(self, shape=()):
        self.ae = np.zeros(shape); self.se = np.zeros(shape); self.n = np.zeros(shape)
        self.ape = np.zeros(shape); self.n_ape = np.zeros(shape); self.log_ae = np.zeros(shape)

    def add(self, pred, true, mae_thresh, mape_thresh, axis=None):
        pred = pred.astype(np.float64); true = true.astype(np.float64)
        m = true > mae_thresh
        mp = true > mape_thresh
        err = np.where(m, pred - true, 0.0)
        self.ae += np.abs(err).sum(axis=axis); self.se += (err ** 2).sum(axis=axis); self.n += m.sum(axis=axis)
        floor = np.spacing(np.abs(pred).astype(np.float16)).astype(np.float64) / 2   # rounding error of saved predictions
        self.log_ae += np.where(m, np.log(np.maximum(np.abs(err), floor)), 0.0).sum(axis=axis)
        safe = np.where(mp, true, 1.0)
        self.ape += np.where(mp, np.abs((true - pred) / safe), 0.0).sum(axis=axis); self.n_ape += mp.sum(axis=axis)

    def result(self):
        return self.ae / self.n, np.sqrt(self.se / self.n), self.ape / self.n_ape

    def gmae(self):
        return np.exp(self.log_ae / self.n)


def median_valid(abs_err):
    """Median of the non-NaN values (NaN = missing true value)."""
    v = abs_err.ravel()
    missing = np.isnan(v)
    return float(np.median(v[~missing] if missing.any() else v))


def targets_path(run_dir, meta):
    """Shared targets (meta "targets_file", relative to results/<dataset>/) or the run's own targets.npy (older runs)."""
    own = os.path.join(run_dir, 'targets.npy')
    if meta.get('targets_file'):
        path = os.path.join(os.path.dirname(run_dir), meta['targets_file'])
        if os.path.isfile(path):
            return path
    if os.path.isfile(own):
        return own
    raise FileNotFoundError(f'{run_dir}: no test targets (looked for {meta.get("targets_file")} and targets.npy)')


def evaluate_run(run_dir, ref_targets, horizons):
    meta = json.load(open(os.path.join(run_dir, 'meta.json')))
    pred = np.load(os.path.join(run_dir, 'predictions.npy'), mmap_mode='r')
    true = np.load(targets_path(run_dir, meta), mmap_mode='r')
    if ref_targets is not None and (true.shape != ref_targets.shape or
                                    not np.allclose(true[::97], ref_targets[::97], atol=1e-3)):
        raise ValueError(f'{run_dir}: test targets differ from the first run (different split/windows?)')
    W, H, N = pred.shape
    mt, mpt = meta['mae_thresh'], meta['mape_thresh']

    overall, per_step = Acc(), Acc((H,))
    abs_err = np.empty((W, H, N), dtype=np.float32)       # kept for the medians
    win_rmse = np.empty(W)
    agg_sum = np.zeros((W + H - 1, N)); agg_cnt = np.zeros((W + H - 1, 1)); agg_true = np.zeros((W + H - 1, N))
    for s in range(0, W, CHUNK):
        p = np.asarray(pred[s:s + CHUNK], dtype=np.float64); t = np.asarray(true[s:s + CHUNK], dtype=np.float64)
        overall.add(p, t, mt, mpt)
        per_step.add(p, t, mt, mpt, axis=(0, 2))
        abs_err[s:s + CHUNK] = np.where(t > mt, np.abs(p - t), np.nan)
        win = Acc((len(p),)); win.add(p, t, mt, mpt, axis=(1, 2))
        win_rmse[s:s + CHUNK] = win.result()[1]
        for i in range(p.shape[0]):                       # window s+i covers series steps s+i .. s+i+H-1
            agg_sum[s + i:s + i + H] += p[i]; agg_cnt[s + i:s + i + H] += 1; agg_true[s + i:s + i + H] = t[i]
    agg_pred = (agg_sum / agg_cnt).astype(np.float32)
    np.save(os.path.join(run_dir, 'aggregated_prediction.npy'), agg_pred)

    agg = Acc(); agg.add(agg_pred, agg_true, mt, mpt)
    mae, rmse, mape = overall.result()
    h_mae, h_rmse, h_mape = per_step.result()
    a_mae, a_rmse, a_mape = agg.result()
    h_med, h_gm = np.array([median_valid(abs_err[:, h]) for h in range(H)]), per_step.gmae()
    row = {'run': meta['run_name'], 'model': meta['model'], 'mode': meta['mode'],
           'epochs': meta['epochs'] if meta['mode'] != 'test' else 0, 'batch_size': meta['batch_size'],
           'windows': W, 'pred_len': H, 'MAE_avg': mae, 'RMSE_avg': rmse, 'MAPE_avg': mape,
           'MedAE_avg': median_valid(abs_err), 'GMAE_avg': overall.gmae(),
           'RMSE_window_mean': np.nanmean(win_rmse), 'RMSE_window_median': np.nanmedian(win_rmse),
           'RMSE_window_gmean': np.exp(np.nanmean(np.log(win_rmse)))}
    for h in horizons:
        row[f'MAE@{h}'], row[f'RMSE@{h}'], row[f'MAPE@{h}'] = h_mae[h - 1], h_rmse[h - 1], h_mape[h - 1]
        row[f'MedAE@{h}'], row[f'GMAE@{h}'] = h_med[h - 1], h_gm[h - 1]
    row.update({'MAE_aggregated': a_mae, 'RMSE_aggregated': a_rmse, 'MAPE_aggregated': a_mape,
                'MedAE_aggregated': median_valid(np.where(agg_true > mt, np.abs(agg_pred - agg_true), np.nan)),
                'GMAE_aggregated': agg.gmae()})
    logged = meta.get('average_horizon_metrics', {})
    if logged and abs(logged['MAE'] - mae) > 1e-3 * max(1.0, mae):
        print(f'  WARNING {meta["run_name"]}: recomputed MAE {mae:.4f} != logged {logged["MAE"]:.4f}')
    return row, (h_mae, h_rmse, h_mape, h_med, h_gm), true, agg_true


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', default='PEMS07M')
    ap.add_argument('--horizons', type=int, nargs='+', default=[12, 36, 72, 144, 288])
    a = ap.parse_args()

    res_dir = os.path.join(REPO, 'results', a.dataset)
    runs = sorted(d for d in glob.glob(os.path.join(res_dir, '*')) if os.path.isfile(os.path.join(d, 'predictions.npy')))
    if not runs:
        raise SystemExit(f'No runs with predictions.npy in {res_dir}')

    rows, per_h, ref, agg_true = [], {}, None, None
    for d in runs:
        print('evaluating', os.path.basename(d))
        row, hm, targets, agg_true = evaluate_run(d, ref, [h for h in a.horizons])
        ref = targets if ref is None else ref
        rows.append(row); per_h[row['run']] = hm
    np.save(os.path.join(res_dir, 'aggregated_target.npy'), agg_true.astype(np.float32))

    rows.sort(key=lambda r: r['MAE_avg'])
    with open(os.path.join(res_dir, 'summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(os.path.join(res_dir, 'per_horizon.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['run', 'horizon_step', 'MAE', 'RMSE', 'MAPE', 'MedAE', 'GMAE'])
        for run, metrics in per_h.items():
            for h, values in enumerate(zip(*metrics)):
                w.writerow([run, h + 1, *values])

    cols = {'MAE_avg': 'Mean MAE', 'MedAE_avg': 'Median MAE', 'GMAE_avg': 'Geometric MAE', 'RMSE_avg': 'Mean RMSE',
            'RMSE_window_median': 'Median RMSE', 'RMSE_window_gmean': 'GM RMSE', 'MAPE_avg': 'MAPE',
            'MAE_aggregated': 'MAE_aggregated'}
    print('\n' + f'{"run":32s}' + ''.join(f'{label:>15s}' for label in cols.values()))
    for r in rows:
        print(f'{r["run"]:32s}' + ''.join(f'{(r[c] * 100 if "MAPE" in c else r[c]):15.3f}' for c in cols))
    print('\nMean RMSE: over all points. Median / GM RMSE: median / geometric mean of the RMSE of each test window.')
    print(f'(MAPE in %) Wrote {res_dir}/summary.csv and per_horizon.csv')


if __name__ == '__main__':
    main()
