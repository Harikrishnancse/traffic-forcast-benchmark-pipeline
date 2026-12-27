import torch

from OpenCity.OpenCity import OpenCity
from OpenCityICL.icl import ErrorMemory


class OpenCityICL(OpenCity):
    """Frozen OpenCity + retrieval of its past errors (see icl.py). Loads plain OpenCity checkpoints.

    The memory is built on the first test batch, once the checkpoint is loaded. Test windows must arrive in time
    order, as the test dataloader gives them; each batch is checked against the series.
    """

    def __init__(self, args, dataset_use, device, dim_in):
        super().__init__(args, dataset_use, device, dim_in)
        self.args = args
        self.memory = None
        T = len(args.icl_series)
        # same split as lib/data_process.split_data_by_ratio
        self.test_start = T - int(T * args.test_ratio)
        self.train_end = T - int(T * (args.val_ratio + args.test_ratio))
        self.next_start = self.test_start

    def _build_memory(self, his, pred, batch_size, select_dataset):
        a = self.args
        series = torch.from_numpy(a.icl_series).float()
        starts = torch.arange(0, len(series) - his - pred + 1, a.icl_stride)
        print('ICL: forecasting {} memory windows'.format(len(starts)))
        preds = []
        for chunk in starts.split(batch_size):
            x = torch.stack([series[s:s + his] for s in chunk.tolist()]).to(self.device)
            y = torch.stack([series[s + his:s + his + pred] for s in chunk.tolist()]).to(self.device)
            preds.append(super().forward(x, y, select_dataset)[..., 0])
        self.series = series[..., 0].to(self.device)
        self.memory = ErrorMemory(self.series, starts.to(self.device), torch.cat(preds), self.train_end,
                                  self.test_start, his, 1440 // a.icl_interval, a.icl_key_block, a.icl_memory,
                                  a.icl_mae_thresh)
        best = self.memory.tune(a.icl_k, a.icl_tau, a.icl_alpha)
        print('ICL ({}): {} training / {} validation / {} retrievable windows; chosen on validation: {}'.format(
            a.icl_memory, self.memory.n_mem, self.memory.n_val, len(self.memory.pool[1]), best))

    @torch.no_grad()
    def forward(self, input, lbls, select_dataset):
        base = super().forward(input, lbls, select_dataset)   # only the calendar features of lbls are used
        B, his = input.shape[:2]
        if self.memory is None:
            self._build_memory(his, lbls.shape[1], B, select_dataset)

        starts = torch.arange(self.next_start, self.next_start + B, device=self.device)
        self.next_start += B
        hist = input[..., 0]
        for i in (0, B - 1):
            s = int(starts[i])
            if not torch.equal(hist[i], self.series[s:s + his]):
                raise RuntimeError('OpenCityICL: test windows are not in time order or not in real units')
        return base + self.memory.correct(hist, base[..., 0], starts + his).unsqueeze(-1)
