"""S1 diagnostics without retraining, averaged over the three S1 seeds (A_nost, _s2027, _s2028).

    python scripts/diag_s1_branches.py

For every dataset and seed, on the retained test windows, in original flow units:
  full        final PARF forecast
  no_resid    gate-weighted mixture g*A + (1-g)*R, residual r set to zero (same weights)
  A, A_raw    analog forecast with and without the endpoint shift (same retrieval weights)
Restoration (x registry max, clip at 0) and metrics match pat_run.evaluate.
Prints a table and writes results_s1_branches.md.
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['LLM_UTP_SPLIT_PROTOCOL'] = 'official_source'
os.chdir(ROOT)

import pat_run  # noqa: E402
from data.dataset_registry import DATASET_REGISTRY  # noqa: E402
from data.periodic import DATASETS, build_split_batches, load_series  # noqa: E402
from data.raw_data_loader import load_stage2_raw_data  # noqa: E402
from utils.source_metrics import Metrics, restore_source_predictions  # noqa: E402

TAGS = ['A_nost', 'A_nost_s2027', 'A_nost_s2028']
KINDS = ['full', 'no_resid', 'A', 'A_raw']


def checkpoint(key, tag):
    seed = {'A_nost': 2026, 'A_nost_s2027': 2027, 'A_nost_s2028': 2028}[tag]
    return ROOT / 'checkpoints' / 'S1' / f'seed{seed}' / key / 'best_model.pth'


@torch.no_grad()
def run(key, tag):
    model, _ = pat_run.load_checkpoint(checkpoint(key, tag))
    series = load_series('finetune', [key], 7, pat_run.DEVICE)[0][key]
    raw = load_stage2_raw_data(key)
    preds, truths = {k: [] for k in KINDS}, []
    for targets in build_split_batches(key, 'predict', 'test', series.length)[0]:
        batch = series.gather(targets)[0]
        full = model(batch)
        analog = model.analog(batch['recent'], batch['ctx'], batch['nxt'], batch['day_mask'])
        A, A_raw = analog[0][..., 2], analog[1][..., 2]
        g, R = model.last_gate, model.last_prior[..., -1]
        out = {'full': full, 'no_resid': g * A + (1 - g) * R, 'A': A, 'A_raw': A_raw}
        for k in KINDS:
            preds[k].append(out[k].float().cpu().numpy())
        truths.append(raw[:, targets.numpy(), 0].T)
    truth, scale = np.concatenate(truths), DATASET_REGISTRY[key]['finetune']['max_inflow']
    res = {}
    for k in KINDS:
        p = restore_source_predictions(np.concatenate(preds[k]).astype(np.float64), scale)
        rmse, _, mae, wmape = Metrics(truth, p).evaluate_performance()
        res[k] = (float(mae), float(rmse), float(wmape) * 100)
    return res


def main():
    rows = {}
    for key in DATASETS:
        per_seed = [run(key, tag) for tag in TAGS]
        rows[key] = {k: np.mean([s[k] for s in per_seed], axis=0) for k in KINDS}
        r = rows[key]
        print(f'{key:7s} full {r["full"][0]:.3f}  no_resid {r["no_resid"][0]:.3f} '
              f'({100 * (r["no_resid"][0] / r["full"][0] - 1):+.2f}%)  A {r["A"][0]:.3f} / {r["A"][1]:.3f}  '
              f'A_raw {r["A_raw"][0]:.3f} / {r["A_raw"][1]:.3f} ({100 * (r["A"][0] / r["A_raw"][0] - 1):+.1f}%)',
              flush=True)
    out = ['## S1 diagnostics (mean of 3 seeds), MAE / RMSE', '',
           '| Dataset | PARF S1 | w/o residual | change | A | A_raw | MAE change (A vs A_raw) |',
           '|---|---|---|---|---|---|---|']
    for key, r in rows.items():
        out.append(f'| {key} | {r["full"][0]:.3f} / {r["full"][1]:.3f} | {r["no_resid"][0]:.3f} / {r["no_resid"][1]:.3f} '
                   f'| {100 * (r["no_resid"][0] / r["full"][0] - 1):+.2f}% | {r["A"][0]:.2f} / {r["A"][1]:.2f} '
                   f'| {r["A_raw"][0]:.2f} / {r["A_raw"][1]:.2f} | {100 * (r["A"][0] / r["A_raw"][0] - 1):+.1f}% |')
    (ROOT / 'outputs').mkdir(exist_ok=True)
    (ROOT / 'outputs/results_s1_branches.md').write_text('\n'.join(out) + '\n', encoding='utf-8')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
