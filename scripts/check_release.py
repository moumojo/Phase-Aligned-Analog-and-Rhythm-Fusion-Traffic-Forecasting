"""Check bundled checkpoint loading and a synthetic training step."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pat_run
from data.periodic import PeriodicSeries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    pat_run.DEVICE = torch.device('cpu')
    assert all(p.suffix == '.pth' for p in (ROOT / 'checkpoints').rglob('*') if p.is_file())
    checkpoints = sorted((ROOT / 'checkpoints').rglob('*.pth'))
    assert len(checkpoints) == 35
    loaded = 0
    example = None
    for checkpoint in checkpoints:
        model, config = pat_run.load_checkpoint(checkpoint)
        assert sum(p.numel() for p in model.parameters()) == 327222, checkpoint
        loaded += 1
        if example is None:
            example = model

    # No benchmark data: use three synthetic nodes and complete historical cycles.
    rng = np.random.default_rng(2026)
    flow = rng.uniform(1, 100, (3, 260, 1)).astype(np.float32)
    series = PeriodicSeries('bj', flow, 20, 7, 'cpu')
    batch, target = series.gather(torch.tensor([200, 201]))
    example.train()
    optimizer = torch.optim.AdamW(example.parameters(), lr=1e-3)
    prediction, mse, objective = pat_run.loss_terms(example, batch, target)
    assert prediction.shape == (2, 3)
    assert torch.isfinite(prediction).all() and torch.isfinite(objective)
    optimizer.zero_grad(set_to_none=True)
    objective.backward()
    assert all(torch.isfinite(p.grad).all() for p in example.parameters() if p.grad is not None)
    optimizer.step()
    example.eval()
    with torch.no_grad():
        assert torch.isfinite(example(batch)).all()
    report = {'checkpoint_strict_loads': loaded, 'parameters': 327222,
              'synthetic_forward_backward_optimizer_step': 'passed',
              'torch': torch.__version__, 'numpy': np.__version__}
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
