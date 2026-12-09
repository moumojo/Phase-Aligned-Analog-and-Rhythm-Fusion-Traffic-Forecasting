"""Periodic history gathering, recurrence estimation, and benchmark splits."""
import os

import numpy as np
import torch

from data.dataset_registry import get_stage_cfg
from data.raw_data_loader import load_stage2_raw_data
from data.unified_dataset import UnifiedTrafficDataset

os.environ.setdefault('LLM_UTP_SPLIT_PROTOCOL', 'official_source')

DATASETS = ['bj', 'sh', 'hz', 'pems03', 'pems04', 'pems08', 'bike', 'taxi']
HISTORY = 12
HALF_WINDOW = 2  # aligned window covers t-kP-2 .. t-kP+2
LAGS = 3         # upstream candidates end 1..3 steps before t
# Both training stages read the selected Stage 2 arrays.


def split_range(dataset_key, stage, split, total_len, inner_batch_size=16):
    """Return (start, windows_used) exactly as UnifiedTrafficDataset does."""
    cfg = get_stage_cfg(dataset_key, stage)
    probe = UnifiedTrafficDataset.__new__(UnifiedTrafficDataset)
    probe.split_config = cfg['split_config']
    probe.split = split
    probe.time_lag = HISTORY
    probe.pre_len = 1
    probe.tg_in_one_day = cfg['tg_in_one_day']
    probe.inflow_data = np.empty((1, total_len, 1))
    start, end = probe._build_start_end()
    start, end = max(0, start), min(end, total_len)
    if stage == 'pretrain':
        # The source split lets HZ's Stage 1 validation run into the test
        # period (924..1386 vs test from 1334).  Stage 1 windows are cut at
        # the test start so no test target is used for training or selection.
        end = min(end, split_range(dataset_key, 'predict', 'test', total_len, inner_batch_size)[0])
    count = max(0, end - start)
    if cfg['split_config'].get('drop_partial_batch', False):
        count = count // inner_batch_size * inner_batch_size
    return start, count


def pretest_scaling():
    """PARF_NORM=pretest: scale with the min/max of the data before the test period (no test value)."""
    return os.environ.get('PARF_NORM', '') == 'pretest'


def full_array_minmax(array):
    """official_source normalization: min/max over the whole array, all channels."""
    return float(np.min(array)), float(np.max(array))


def detect_period(series, end, low=20, high=400):
    """Dominant node-averaged autocorrelation lag inside [0, end) only."""
    x = series[:, :end].astype(np.float64)
    x = x - x.mean(axis=1, keepdims=True)
    energy = (x * x).sum()
    best, best_score = low, -np.inf
    for lag in range(low, min(high, end // 2)):
        score = (x[:, :-lag] * x[:, lag:]).sum() / energy
        if score > best_score:
            best, best_score = lag, score
    return best


def select_neighbours(series, start, end, count, lags=LAGS):
    """[N, count] sensors whose x(t-d), d<=lags, best correlate with x_i(t) on [start, end)."""
    x = torch.as_tensor(series[:, start:end], dtype=torch.float32)
    z = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-8)
    target = z[:, lags:]
    score = torch.full((x.shape[0], x.shape[0]), -float('inf'))
    for d in range(1, lags + 1):
        score = torch.maximum(score, target @ z[:, lags - d:z.shape[1] - d].T / target.shape[1])
    score.fill_diagonal_(-float('inf'))  # score[i, j]: j's past -> i's next value
    return score.topk(count, dim=1).indices


class PeriodicSeries:
    """One normalized dataset on the device plus batched history gathering."""

    def __init__(self, key, array, period, num_days, device, neighbours=None):
        self.key = key
        self.neighbours = None if neighbours is None else neighbours.to(device)
        self.period = int(period)
        self.num_days = int(num_days)
        if pretest_scaling():  # check: Min-Max from the observations before the test period only
            start = split_range(key, 'predict', 'test', array.shape[1])[0]
            self.min_value, self.max_value = full_array_minmax(array[:, :start])
        else:
            self.min_value, self.max_value = full_array_minmax(array)
        norm = (array[..., 0] - self.min_value) / (self.max_value - self.min_value)
        self.series = torch.as_tensor(norm, dtype=torch.float32, device=device)
        self.num_nodes, self.length = self.series.shape
        self.device = device

    def gather(self, targets):
        """targets: LongTensor [B] of target steps. Returns model inputs and y."""
        t = targets.to(self.device).view(-1, 1)
        steps = torch.arange(HISTORY, device=self.device)
        recent_idx = t - HISTORY + steps  # [B, L]
        days = torch.arange(1, self.num_days + 1, device=self.device)
        base = t - days.view(1, -1) * self.period  # [B, K]
        mask = base - HISTORY >= 0
        ctx_idx = base.unsqueeze(-1) - HISTORY + steps  # [B, K, L]
        nxt_idx = base.unsqueeze(-1) + torch.arange(
            -HALF_WINDOW, HALF_WINDOW + 1, device=self.device)  # [B, K, W]
        ctx_idx = ctx_idx.clamp(min=0)
        nxt_idx = nxt_idx.clamp(min=0)

        def take(index):
            flat = self.series[:, index.reshape(-1)]  # [N, prod]
            return flat.view(self.num_nodes, *index.shape).movedim(0, 1)

        phase_steps = torch.cat((recent_idx, t), dim=1)  # [B, L+1]
        return {
            'recent': take(recent_idx),  # [B, N, L]
            'ctx': take(ctx_idx),  # [B, N, K, L]
            'nxt': take(nxt_idx),  # [B, N, K, W]
            'day_mask': mask,  # [B, K]
            'phase': (phase_steps % self.period).float() / self.period,  # [B, L+1]
            'nbr': self.take_neighbours(t),  # [B, N, M, L+D] or None
        }, take(t).squeeze(-1)  # y: [B, N]


    def take_neighbours(self, t):
        if self.neighbours is None:
            return None
        idx = (t - HISTORY - LAGS + torch.arange(HISTORY + LAGS, device=self.device)).clamp(min=0)
        values = self.series[:, idx]                                   # [N, B, L+D]
        return values[self.neighbours].permute(2, 0, 1, 3)             # [B, N, M, L+D]


def build_split_batches(dataset_key, stage, split, total_len, batch_size=16):
    """Consecutive target windows grouped into batches of 16, as the baseline."""
    start, count = split_range(dataset_key, stage, split, total_len, batch_size)
    targets = np.arange(start, start + count)
    return [torch.as_tensor(targets[i:i + batch_size])
            for i in range(0, count, batch_size)], (start, count)


def load_series(stage, keys, num_days, device, neighbours=0):
    """Load Stage 1 or Stage 2 arrays.  Periods and neighbour sets are chosen on
    the Stage 1 TRAIN part only."""
    stage1 = {key: load_stage2_raw_data(key) for key in keys}
    periods, nbrs = {}, {}
    for key in keys:
        train_start, train_count = split_range(key, 'pretrain', 'train', stage1[key].shape[1])
        periods[key] = detect_period(stage1[key][..., 0], train_start + train_count)
        nbrs[key] = (select_neighbours(stage1[key][..., 0], train_start, train_start + train_count,
                                       neighbours) if neighbours > 0 else None)
    arrays = stage1
    return {k: PeriodicSeries(k, arrays[k], periods[k], num_days, device, nbrs[k])
            for k in keys}, periods
