"""Compatibility scaler (BasicTS itself stays untouched).

BasicTS 1.1's ZScoreScaler.fit does `torch.Tensor(np.mean(data))` when `norm_each_channel=False`. With current
NumPy / PyTorch versions that raises "TypeError: new(): data must be a sequence (got numpy.float32)". This subclass
computes exactly the same statistics (global mean and std over the training split, std 0 -> 1) and only builds the
tensors in a way that works on every version. Everything else is inherited unchanged.
"""
import numpy as np
import torch
from basicts.scaler import ZScoreScaler


class ZScoreScalerCompat(ZScoreScaler):

    def fit(self, data) -> None:
        if self.stats:                                   # stats loaded from a checkpoint
            return
        if isinstance(data, np.ndarray):
            if self.norm_each_channel:
                mean = np.mean(data, axis=-2, keepdims=True)
                std = np.std(data, axis=-2, keepdims=True)
                std[std == 0] = 1.0
            else:
                mean = np.mean(data)
                std = np.std(data)
                if std == 0:
                    std = 1.0
            self.stats["mean"] = torch.as_tensor(np.asarray(mean, dtype=np.float32))
            self.stats["std"] = torch.as_tensor(np.asarray(std, dtype=np.float32))
        else:
            super().fit(data)                            # tensor input: BasicTS's own code path works
