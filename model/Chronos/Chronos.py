"""Zero-shot wrapper for Amazon's Chronos foundation models (pip install "chronos-forecasting>=3.0").

  chronos-2, chronos-3-{tiny,mini,small,base,large}   multivariate: the N sensors of a test window
                                                       are forecast jointly as one task, so the model
                                                       attends across sensors (spatio-temporal use)
  chronos-bolt-{tiny,mini,small,base}                  univariate: every sensor on its own

Weights are read only from local files: --chronos_model is a folder name under model_weights/Chronos/
(config.json + model.safetensors, see download_data.sh) or a path to such a folder. Nothing is fetched over
the network; a missing folder is an error.

Run with --real_value True: the model reads raw values (speed in mph) and returns raw values.
Zeros are treated as missing (NaN) in the context, the same convention as the masked metrics.
Each test window is forecast on its own (cross_learning=False), so overlapping windows cannot leak future values.
No weights are trained: nothing is saved.
"""
import os
import warnings

import torch
import torch.nn as nn

WEIGHTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                           'model_weights', 'Chronos')


def local_weights(name):
    """Folder holding the checkpoint: an existing path, or model_weights/Chronos/<name>."""
    path = name if os.path.isdir(name) else os.path.join(WEIGHTS_DIR, os.path.basename(name.rstrip('/')))
    if not os.path.isfile(os.path.join(path, 'config.json')):
        raise FileNotFoundError(f'Chronos weights not found in {path} (needs config.json + model.safetensors). '
                                f'Run: bash download_data.sh')
    return path


class Chronos(nn.Module):
    def __init__(self, args_predictor, device, dim_in):
        super().__init__()
        try:
            from chronos import BaseChronosPipeline
        except ImportError as e:
            raise ImportError('Chronos needs: pip install "chronos-forecasting>=3.0"') from e
        a = args_predictor
        self.model_id = a.chronos_model
        self.output_window = a.output_window
        self.multivariate = a.chronos_multivariate
        self.batch_series = a.chronos_batch_series
        self.zero_as_missing = a.zero_as_missing
        dtype = torch.bfloat16 if (str(device).startswith('cuda') and a.chronos_bf16) else torch.float32
        path = local_weights(self.model_id)
        print(f'Chronos: loading {path}')
        pipe = BaseChronosPipeline.from_pretrained(path, device_map=str(device), dtype=dtype, local_files_only=True)
        self.is_bolt = type(pipe).__name__ == 'ChronosBoltPipeline'
        if self.is_bolt and self.multivariate:
            warnings.warn(f'{self.model_id} is univariate only; forecasting each sensor separately')
            self.multivariate = False
        self._pipe = [pipe]          # in a list so its weights stay out of this module's state_dict / optimizer
        self.dummy = nn.Parameter(torch.zeros(1), requires_grad=False)
        warnings.filterwarnings('ignore', message='We recommend keeping prediction length')

    @torch.no_grad()
    def forward(self, x, select_dataset=None):          # x: [B, T, N, 1] raw values
        pipe = self._pipe[0]
        B, T, N, _ = x.shape
        ctx = x[..., 0].permute(0, 2, 1).float()         # [B, N, T]
        if self.zero_as_missing:
            ctx = ctx.masked_fill(ctx == 0, float('nan'))
        ctx = ctx.cpu()
        H = self.output_window
        kw = {}
        if not self.is_bolt:
            kw = dict(batch_size=self.batch_series, cross_learning=False)
            if type(pipe).__name__ == 'Chronos3Pipeline':
                kw.update(clip_nonnegative=False, snap_integers=False)
        if self.multivariate:
            _, mean = pipe.predict_quantiles(ctx, prediction_length=H, quantile_levels=[0.5], **kw)
            y = torch.stack(mean)                         # [B, N, H]
        else:
            flat = ctx.reshape(B * N, T)
            if self.is_bolt:
                means = [pipe.predict_quantiles(chunk, prediction_length=H, quantile_levels=[0.5])[1]
                         for chunk in flat.split(self.batch_series)]
                y = torch.cat(means).reshape(B, N, H)
            else:
                _, mean = pipe.predict_quantiles(flat[:, None, :], prediction_length=H, quantile_levels=[0.5], **kw)
                y = torch.stack(mean)[:, 0].reshape(B, N, H)
        y = torch.nan_to_num(y.float())
        return y.permute(0, 2, 1).unsqueeze(-1).to(x.device)   # [B, H, N, 1]
