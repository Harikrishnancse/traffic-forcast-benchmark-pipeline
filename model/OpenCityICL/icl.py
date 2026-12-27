"""Retrieval-based error correction of a frozen forecaster (ICL-v2).

The memory holds past windows with the forecaster's error (truth - forecast). A new forecast is corrected by
adding alpha * (softmax-weighted mean error of its k most similar memory windows). Similarity is the cosine
between keys built from the input history, the forecast itself and the time of day.

A memory window is used only if its last true value is already known at the forecast time.
"""
import itertools
import math

import torch

# key weights: (history, forecast, time of day)
KEY_SETS = {'hist': (1, 0, 0), 'hist+pred': (1, 1, 0), 'tod-only': (0, 0, 1),
            'hist+pred+tod': (1, 1, 1), 'hist+pred+2tod': (1, 1, 2)}


def _unit(a):
    return a / (a.norm(dim=1, keepdim=True) + 1e-8)


class ErrorMemory:
    def __init__(self, series, starts, preds, train_end, test_start, his, steps_per_day,
                 key_block=12, mode='static', mae_thresh=0.0):
        """series [T, N]; starts [W] first input step of each window; preds [W, pred, N] its forecast (real units).
        Training period: steps < train_end; validation: train_end .. test_start; test: >= test_start."""
        self.his, self.pred, self.N = his, preds.shape[1], preds.shape[2]
        self.steps_per_day, self.key_block = steps_per_day, key_block
        self.mean = series[:train_end].mean(0, keepdim=True)
        self.std = series[:train_end].std(0, keepdim=True, unbiased=False) + 1e-6

        origin, end = starts + his, starts + his + self.pred
        is_mem = end <= train_end
        is_val = (origin >= train_end) & (end <= test_start)
        self.n_mem, self.n_val = int(is_mem.sum()), int(is_val.sum())
        if self.n_mem == 0 or self.n_val == 0:
            raise ValueError('Too few windows for the memory or validation period; lower icl_stride')

        truth = torch.stack([series[s + his:s + his + self.pred] for s in starts.tolist()])
        # missing true values (0) carry no error
        errors = torch.where(truth > mae_thresh, truth - preds, torch.zeros_like(preds))
        hist = torch.stack([series[s:s + his] for s in starts.tolist()])
        keys = self._keys(hist, preds, origin)

        self.val = (preds[is_val], truth[is_val], [key[is_val] for key in keys], origin[is_val])
        self.val_mask = truth[is_val] > mae_thresh
        self.train_pool = ([key[is_mem] for key in keys], errors[is_mem], end[is_mem])
        # rolling: also windows forecast from the validation or test period (windows that straddle a split are left out)
        keep = is_mem if mode == 'static' else is_mem | is_val | (origin >= test_start)
        self.pool = ([key[keep] for key in keys], errors[keep], end[keep])
        self.best = None

    def _keys(self, hist, preds, origin):
        W = len(hist)
        h = ((hist - self.mean) / self.std).reshape(W, self.his // self.key_block, self.key_block, -1)
        p = ((preds - self.mean) / self.std).reshape(W, self.pred // self.key_block, self.key_block, -1)
        h, p = h.mean(2).reshape(W, -1), p.mean(2).reshape(W, -1)
        phase = 2 * math.pi * (origin % self.steps_per_day).to(h.dtype) / self.steps_per_day
        return (_unit(h - h.mean(1, keepdim=True)), _unit(p - p.mean(1, keepdim=True)),
                torch.stack([phase.sin(), phase.cos()], 1))

    @staticmethod
    def _weights(q_keys, q_origin, pool, key_set, k, tau):
        """[Q, M] retrieval weights: softmax over the k most similar windows whose truth is known at q_origin."""
        keys, _, end = pool
        w = KEY_SETS[key_set]
        sim = sum(wi / sum(w) * (q @ m.T) for wi, q, m in zip(w, q_keys, keys) if wi)
        sim = sim.masked_fill(end[None] > q_origin[:, None], -math.inf)
        top, idx = sim.topk(min(k, sim.shape[1]), dim=1)
        # nan: no window available yet -> no correction
        return torch.zeros_like(sim).scatter_(1, idx, torch.softmax(top / tau, 1).nan_to_num(0.0))

    def _correction(self, weights, errors, alpha):
        return alpha * (weights @ errors.flatten(1)).reshape(-1, self.pred, self.N)

    def tune(self, ks, taus, alphas):
        """Pick key set, k, tau and alpha by MAE on the validation windows (memory: training period)."""
        preds, truth, keys, origin = self.val
        n = self.val_mask.sum()
        mae = lambda c: (((preds + c - truth).abs() * self.val_mask).sum(dtype=torch.float64) / n).item()
        results = []
        for key_set, k, tau in itertools.product(KEY_SETS, ks, taus):
            unscaled = self._correction(self._weights(keys, origin, self.train_pool, key_set, k, tau),
                                        self.train_pool[1], 1.0)
            results += [(mae(alpha * unscaled), key_set, k, tau, alpha) for alpha in alphas]
        val_mae, *self.best = min(results, key=lambda r: r[0])
        return {'base_val_mae': mae(torch.zeros_like(preds)), 'val_mae': val_mae,
                **dict(zip(('keys', 'k', 'tau', 'alpha'), self.best))}

    def correct(self, hist, preds, origin):
        """hist [B, his, N], preds [B, pred, N], origin [B] (first forecast step) -> correction [B, pred, N]."""
        key_set, k, tau, alpha = self.best
        weights = self._weights(self._keys(hist, preds, origin), origin, self.pool, key_set, k, tau)
        return self._correction(weights, self.pool[1], alpha)
