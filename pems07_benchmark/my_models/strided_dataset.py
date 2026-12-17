"""Forecasting dataset with a configurable window stride (BasicTS itself always uses stride 1).

Subclasses BasicTS's `BasicTSForecastingDataset` without modifying it. Window k starts at step k * stride, so
stride=1 reproduces BasicTS exactly, stride=288 gives day-aligned, non-overlapping-start windows on 5-minute data.
The stride can differ between training and evaluation (val/test).
"""
from typing import Union

from basicts.data import BasicTSForecastingDataset
from basicts.utils.constants import BasicTSMode


class StridedForecastingDataset(BasicTSForecastingDataset):
    # the signature is spelled out on purpose: BasicTS fills `input_len`, `output_len`, ... by inspecting it
    def __init__(
            self,
            dataset_name: str,
            input_len: int,
            output_len: int,
            mode: Union[BasicTSMode, str],
            use_timestamps: bool = False,
            local: bool = True,
            data_file_path: Union[str, None] = None,
            memmap: bool = False,
            train_stride: int = 1,
            eval_stride: int = 1) -> None:
        super().__init__(dataset_name, input_len, output_len, mode, use_timestamps, local, data_file_path, memmap)
        is_train = str(getattr(mode, "value", mode)) == "train"
        self.stride = int(train_stride if is_train else eval_stride)
        if self.stride < 1:
            raise ValueError("stride must be >= 1")

    def __len__(self) -> int:
        n_all = super().__len__()                       # number of stride-1 windows
        return max(0, (n_all - 1) // self.stride + 1) if n_all > 0 else 0

    def __getitem__(self, index: int) -> dict:
        return super().__getitem__(index * self.stride)
