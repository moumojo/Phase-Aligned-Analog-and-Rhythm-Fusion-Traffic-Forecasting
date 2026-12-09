# data/unified_dataset.py

from torch.utils.data import Dataset
import torch
import numpy as np


class UnifiedTrafficDataset(Dataset):
    def __init__(
        self,
        dataset_key,
        stage,
        split,
        time_interval,
        tg_in_one_day,
        time_lag,
        pre_len,
        inflow_data,
        split_config,
        inner_batch_size=16,
        normalization_stats=None,
    ):
        super().__init__()

        self.dataset_key = dataset_key
        self.stage = stage
        self.split = split
        self.time_interval = time_interval
        self.tg_in_one_day = tg_in_one_day
        self.time_lag = time_lag
        self.pre_len = pre_len
        self.inflow_data = inflow_data
        self.split_config = split_config
        self.inner_batch_size = inner_batch_size

        self.X = []
        self.Y = []
        self.Y_original = []

        self.start_index, self.end_index = self._build_start_end()
        self.start_index = max(0, self.start_index)
        self.end_index = min(self.end_index, self.inflow_data.shape[1])

        if normalization_stats is None:
            fit_end_ratio = self.split_config.get(
                "normalization_fit_end_ratio"
            )
            if self.split_config.get("normalization_scope") == "full_array":
                fit_start, fit_end = 0, self.inflow_data.shape[1]
            elif fit_end_ratio is None:
                fit_start = max(0, self.start_index - self.time_lag)
                fit_end = min(
                    self.inflow_data.shape[1],
                    self.end_index,
                )
            else:
                fit_start = 0
                fit_end = int(
                    self.inflow_data.shape[1] * fit_end_ratio
                )
            fit_data = self.inflow_data[:, fit_start:fit_end, :]
            self.min_inflow = float(np.min(fit_data))
            self.max_inflow = float(np.max(fit_data))
        else:
            self.min_inflow, self.max_inflow = normalization_stats
            self.min_inflow = float(self.min_inflow)
            self.max_inflow = float(self.max_inflow)

        self.normalization_stats = (self.min_inflow, self.max_inflow)
        self.norm_inflow = self.normalization(
            self.inflow_data,
            self.min_inflow,
            self.max_inflow,
        )

        if self.start_index >= self.end_index:
            print(
                f"[{self.dataset_key}-{self.stage}-{self.split}] "
                f"invalid range: {self.start_index} >= {self.end_index}"
            )
            self.X = torch.empty(0)
            self.Y = torch.empty(0)
            self.Y_original = torch.empty(0)
        else:
            self.X = np.array([
                self.norm_inflow[:, idx - self.time_lag:idx, :]
                for idx in range(self.start_index, self.end_index)
            ])
            self.Y = np.array([
                self.norm_inflow[:, idx:idx + self.pre_len, 0]
                for idx in range(self.start_index, self.end_index)
            ])
            self.Y_original = np.array([
                self.inflow_data[:, idx:idx + self.pre_len, 0]
                for idx in range(self.start_index, self.end_index)
            ])

            self.X = torch.from_numpy(self.X)
            self.Y = torch.from_numpy(self.Y)
            self.Y_original = torch.from_numpy(self.Y_original)

        print(
            f"[{self.dataset_key}-{self.stage}-{self.split}] "
            f"start={self.start_index}, end={self.end_index}, "
            f"X={self.X.shape}, Y={self.Y.shape}"
        )

    def normalization(self, data, min_value, max_value):
        if max_value == min_value:
            return np.zeros_like(data, dtype=np.float32)
        return (data - min_value) / (max_value - min_value)

    def get_max_min_inflow(self):
        return self.max_inflow, self.min_inflow

    def _days_to_steps(self, days):
        return int(self.tg_in_one_day * days)

    def _total_len(self):
        return self.inflow_data.shape[1]

    def _build_start_end(self):
        mode = self.split_config["mode"]
        total_len = self._total_len()

        if mode == "fixed_days_tail":
            return self._fixed_days_tail(total_len)

        if mode == "ratio_tail":
            return self._ratio_tail(total_len)

        if mode == "window_from_end":
            return self._window_from_end(total_len)

        if mode == "ratio_window":
            return self._ratio_window(total_len)

        if mode == "sequential_ratio":
            return self._sequential_ratio(total_len)

        raise ValueError(f"Unsupported split mode: {mode}")

    def _fixed_days_tail(self, total_len):
        reserve_days = self.split_config["reserve_days"]
        val_days = self.split_config["val_days"]
        test_start_days_before_end = self.split_config["test_start_days_before_end"]
        test_days = self.split_config["test_days"]
        train_subtract_pre_len = self.split_config.get("train_subtract_pre_len", True)

        reserve_steps = self._days_to_steps(reserve_days)
        val_steps = self._days_to_steps(val_days)
        test_start_steps = self._days_to_steps(test_start_days_before_end)
        test_steps = self._days_to_steps(test_days)

        if self.split == "train":
            start_index = int(self.time_lag)
            end_index = int(total_len - reserve_steps - (self.pre_len if train_subtract_pre_len else 0))
        elif self.split == "val":
            start_index = int(total_len - reserve_steps)
            end_index = int(start_index + val_steps)
        elif self.split == "test":
            start_index = int(total_len - test_start_steps)
            end_index = int(start_index + test_steps)
        else:
            raise ValueError(f"Invalid split: {self.split}")

        return start_index, end_index

    def _ratio_tail(self, total_len):
        train_ratio = self.split_config["train_ratio"]
        val_ratio = self.split_config["val_ratio"]
        test_ratio = self.split_config["test_ratio"]
        train_subtract_pre_len = self.split_config.get("train_subtract_pre_len", False)

        train_end = int(total_len * train_ratio)
        val_len = int(total_len * val_ratio)
        test_len = int(total_len * test_ratio)

        if self.split == "train":
            start_index = int(self.time_lag)
            end_index = int(train_end - (self.pre_len if train_subtract_pre_len else 0))
        elif self.split == "val":
            start_index = int(train_end)
            end_index = int(start_index + val_len)
        elif self.split == "test":
            start_index = int(total_len - test_len)
            end_index = int(total_len)
        else:
            raise ValueError(f"Invalid split: {self.split}")

        return start_index, end_index

    def _window_from_end(self, total_len):
        train_start_days_before_end = self.split_config["train_start_days_before_end"]
        train_len_days = self.split_config["train_len_days"]

        val_start_days_before_end = self.split_config["val_start_days_before_end"]
        val_len_days = self.split_config["val_len_days"]

        test_start_days_before_end = self.split_config["test_start_days_before_end"]
        test_len_days = self.split_config["test_len_days"]

        train_subtract_pre_len = self.split_config.get("train_subtract_pre_len", True)
        val_subtract_pre_len = self.split_config.get("val_subtract_pre_len", False)

        if self.split == "train":
            start_index = int(
                total_len - self._days_to_steps(train_start_days_before_end)
                - (self.pre_len if train_subtract_pre_len else 0)
            )
            end_index = int(start_index + self._days_to_steps(train_len_days))

        elif self.split == "val":
            start_index = int(
                total_len - self._days_to_steps(val_start_days_before_end)
                - (self.pre_len if val_subtract_pre_len else 0)
            )
            end_index = int(start_index + self._days_to_steps(val_len_days))

        elif self.split == "test":
            start_index = int(total_len - self._days_to_steps(test_start_days_before_end))
            end_index = int(start_index + self._days_to_steps(test_len_days))

        else:
            raise ValueError(f"Invalid split: {self.split}")

        return start_index, end_index

    def _ratio_window(self, total_len):
        train_start_cfg = self.split_config["train_start"]
        train_len_ratio = self.split_config["train_len_ratio"]
        val_start_ratio = self.split_config["val_start_ratio"]
        val_len_ratio = self.split_config["val_len_ratio"]
        test_start_ratio = self.split_config["test_start_ratio"]
        test_len_ratio = self.split_config["test_len_ratio"]

        train_len = int(total_len * train_len_ratio)
        val_len = int(total_len * val_len_ratio)
        test_len = int(total_len * test_len_ratio)

        if self.split == "train":
            if train_start_cfg == "time_lag":
                start_index = int(self.time_lag)
            else:
                start_index = int(total_len * float(train_start_cfg))
            end_index = int(start_index + train_len)

        elif self.split == "val":
            start_index = int(total_len * val_start_ratio)
            end_index = int(start_index + val_len)

        elif self.split == "test":
            start_index = int(total_len * test_start_ratio)
            end_index = int(start_index + test_len)

        else:
            raise ValueError(f"Invalid split: {self.split}")

        return start_index, end_index

    def _sequential_ratio(self, total_len):
        train_start = int(
            total_len * self.split_config["train_start_ratio"]
        )
        train_end = int(total_len * self.split_config["train_end_ratio"])
        val_start = int(
            total_len * self.split_config["val_start_ratio"]
        )
        val_end = int(total_len * self.split_config["val_end_ratio"])
        test_start = int(
            total_len * self.split_config["test_start_ratio"]
        )
        test_end = int(total_len * self.split_config["test_end_ratio"])

        if self.split == "train":
            return max(int(self.time_lag), train_start), train_end
        if self.split == "val":
            return val_start, val_end
        if self.split == "test":
            return test_start, test_end
        raise ValueError(f"Invalid split: {self.split}")

    def __len__(self):
        if len(self.X) == 0:
            return 0
        if self.split_config.get("drop_partial_batch", False):
            return len(self.X) // self.inner_batch_size
        return (
            len(self.X) + self.inner_batch_size - 1
        ) // self.inner_batch_size

    def __getitem__(self, idx):
        if len(self.X) == 0:
            if self.split == "test":
                return torch.empty(0), torch.empty(0), torch.empty(0)
            return torch.empty(0), torch.empty(0)

        start_idx = idx * self.inner_batch_size
        end_idx = min(start_idx + self.inner_batch_size, len(self.X))

        if self.split in ["train", "val"]:
            return self.X[start_idx:end_idx], self.Y[start_idx:end_idx]

        if self.split == "test":
            return (
                self.X[start_idx:end_idx],
                self.Y[start_idx:end_idx],
                self.Y_original[start_idx:end_idx],
            )

        raise ValueError(f"Invalid split: {self.split}")
