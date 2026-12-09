"""Zero-parameter baselines on the Stage 2 test windows (no training).

    cd Phase-Aligned-Analog-and-Rhythm-Fusion
    python scripts/zero_param_baselines.py

P is the day period detected on the Stage 1 TRAIN part (the same P as PAT).
  last value                 x(t-1)
  seasonal naive             x(t-P)
  seasonal naive + drift     x(t-P) + x(t-1) - x(t-P-1)
  same-phase HA              mean over valid k=1..7 of x(t-kP)  (no shift)
  same-phase mean increment  mean over valid k=1..7 of x(t-kP) + x(t-1) - x(t-kP-1)
                             (PAT's level-corrected analog with equal weights;
                             falls back to x(t-1) when no previous day exists)
Same test windows, normalization, x registry max + clip and sklearn metrics as
pat_run.evaluate, so the numbers compare with PAT and the LLM-UTP paper.
Results: printed and written to results_zero_param.md.
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['LLM_UTP_SPLIT_PROTOCOL'] = 'official_source'

from data.dataset_registry import DATASET_REGISTRY  # noqa: E402
from data.periodic import DATASETS, HALF_WINDOW, build_split_batches, load_series  # noqa: E402
from data.raw_data_loader import load_stage2_raw_data  # noqa: E402
from utils.source_metrics import Metrics, restore_source_predictions  # noqa: E402

NUM_DAYS = 7
METHODS = ['last value', 'seasonal naive', 'seasonal naive + drift', 'same-phase HA',
           'same-phase mean increment']
NAME = {'bj': 'BJ', 'sh': 'SH', 'hz': 'HZ', 'pems03': 'PEMS03', 'pems04': 'PEMS04',
        'pems08': 'PEMS08', 'bike': 'Bike', 'taxi': 'Taxi'}
PAPER_S1 = {'bj': (23.48, 42.06, 8.82), 'sh': (26.79, 48.49, 13.48), 'hz': (26.35, 44.15, 11.43),
            'pems03': (10.70, 16.11, 6.35), 'pems04': (15.99, 25.99, 7.25),
            'pems08': (11.87, 18.53, 5.16), 'bike': (3.67, 6.99, 19.96), 'taxi': (16.74, 32.14, 10.63)}


def forecasts(batch):
    """All baselines in normalized units, each [B, N]."""
    recent, ctx, nxt, mask = batch['recent'], batch['ctx'], batch['nxt'], batch['day_mask']
    last = recent[..., -1]
    aligned = nxt[..., HALF_WINDOW]                         # x(t-kP)        [B, N, K]
    corrected = aligned + last.unsqueeze(-1) - ctx[..., -1]  # + x(t-1) - x(t-kP-1)
    m = mask.unsqueeze(1).to(recent.dtype)                  # [B, 1, K]
    has_day1 = m[..., 0]
    count = m.sum(-1)
    mean_inc = (corrected * m).sum(-1) / count.clamp(min=1)
    return {
        'last value': last,
        'seasonal naive': has_day1 * aligned[..., 0] + (1 - has_day1) * last,
        'seasonal naive + drift': has_day1 * corrected[..., 0] + (1 - has_day1) * last,
        'same-phase HA': torch.where(count > 0, (aligned * m).sum(-1) / count.clamp(min=1), last),
        'same-phase mean increment': torch.where(count > 0, mean_inc, last),
    }


@torch.no_grad()
def evaluate(key, device):
    series, periods = load_series('finetune', [key], NUM_DAYS, device)
    s = series[key]
    batches, _ = build_split_batches(key, 'predict', 'test', s.length)
    raw = load_stage2_raw_data(key)
    preds, truths = {m: [] for m in METHODS}, []
    for targets in batches:
        out = forecasts(s.gather(targets)[0])
        for m in METHODS:
            preds[m].append(out[m].float().cpu().numpy())
        truths.append(raw[:, targets.numpy(), 0].T)
    truth = np.concatenate(truths)
    result = {}
    for m in METHODS:
        pred = restore_source_predictions(np.concatenate(preds[m]).astype(np.float64),
                                          DATASET_REGISTRY[key]['finetune']['max_inflow'])
        rmse, _, mae, wmape = Metrics(truth, pred).evaluate_performance()
        result[m] = (float(mae), float(rmse), float(wmape) * 100)
    return result, periods[key]


def main():
    (ROOT / 'outputs').mkdir(exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    keys = sys.argv[1].split(',') if len(sys.argv) > 1 else DATASETS
    out = ['## Zero-parameter baselines, test set (MAE / RMSE / WMAPE %)', '',
           '| Dataset | P | ' + ' | '.join(METHODS) + ' | LLM-UTP (S1) |',
           '|---|---|' + '---|' * (len(METHODS) + 1)]
    for key in keys:
        res, period = evaluate(key, device)
        cells = [f'{v[0]:.3f} / {v[1]:.3f} / {v[2]:.2f}%' for v in (res[m] for m in METHODS)]
        p = PAPER_S1[key]
        out.append(f'| {NAME[key]} | {period} | ' + ' | '.join(cells) + f' | {p[0]:.2f} / {p[1]:.2f} / {p[2]:.2f}% |')
        print(out[-1], flush=True)
    text = '\n'.join(out)
    print('\n' + text)
    (ROOT / 'outputs/results_zero_param.md').write_text(text + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
