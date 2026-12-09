"""PARF training and rolling evaluation. See README.md for S1/S2/S3 commands."""
import argparse
import inspect
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

os.environ['LLM_UTP_SPLIT_PROTOCOL'] = 'official_source'

from data.dataset_registry import DATASET_REGISTRY  # noqa: E402
from data.periodic import DATASETS, build_split_batches, load_series, pretest_scaling  # noqa: E402
from data.raw_data_loader import load_stage2_raw_data  # noqa: E402
from model.pat import PATLLM, PATModel  # noqa: E402
from utils.source_metrics import Metrics, restore_source_predictions  # noqa: E402

ROOT = Path(__file__).resolve().parent
GPT2 = os.environ.get('PARF_GPT2', 'openai-community/gpt2')
DEVICE = torch.device(os.environ.get('PARF_DEVICE', 'cuda' if torch.cuda.is_available() and torch.cuda.device_count() > 0 else 'cpu'))
AUX_WEIGHT = 0.1
PAT_ARGS = set(inspect.signature(PATModel.__init__).parameters) - {'self'}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def model_config(args):
    return dict(num_days=args.days, hidden=args.hidden, routes=args.routes, layers=args.layers,
                prototypes=args.prototypes, harmonics=args.harmonics, dropout=args.dropout,
                use_prototypes=not args.no_prototypes, use_analogs=not args.no_analogs,
                use_transport=not args.no_transport, use_phase=not args.recent_only,
                neighbours=0 if args.recent_only else args.neighbours, llm=args.llm,
                neighbour_read=args.neighbour_read, llm_random_init=args.llm_random_init,
                use_level_shift=not args.no_level_shift)


def build_model(config):
    """config: model_config(...) or the 'model' entry of a run_config.json."""
    kwargs = {k: v for k, v in config.items() if k in PAT_ARGS}
    llm = config.get('llm', config.get('backbone') == 'patutp')
    model = (PATLLM(str(GPT2), llm_random_init=config.get('llm_random_init', False), **kwargs)
             if llm else PATModel(**kwargs))
    return model.to(DEVICE)


def loss_terms(model, batch, y):
    """Returns prediction, main MSE (early stopping) and the training objective."""
    pred = model(batch)
    main = F.mse_loss(pred, y)
    pat = getattr(model, 'pat', model)
    fit = (F.mse_loss(pat.last_prior[..., :-1], batch['recent']) if pat.use_prototypes
           else torch.zeros((), device=y.device))
    if isinstance(model, PATLLM):
        # every forecaster on its own loss + Gaussian likelihood of its reliability
        err2 = (model.last_sources - y.unsqueeze(-1)) ** 2
        s = model.last_log_precision
        nll = 0.5 * (torch.exp(s) * err2.detach() - s).mean()
        return pred, main, main + err2.mean(dim=(0, 1)).sum() + nll + AUX_WEIGHT * fit
    aux = fit
    if pat.use_prototypes:
        aux = aux + F.mse_loss(pat.last_prior[..., -1], y)
    if pat.use_analogs:
        aux = aux + F.mse_loss(pat.last_centre, y)
    return pred, main, main + AUX_WEIGHT * aux


def run_epoch(model, series, batches, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = 0.0
    order = list(range(len(batches)))
    if training:
        random.shuffle(order)
    with torch.set_grad_enabled(training):
        for i in order:
            key, targets = batches[i]
            batch, y = series[key].gather(targets)
            _, main, objective = loss_terms(model, batch, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                objective.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total += main.item()
    return total / max(len(batches), 1)


def make_batches(keys, series, stage, split):
    batches, ranges = [], {}
    for key in keys:
        items, ranges[key] = build_split_batches(key, stage, split, series[key].length)
        batches += [(key, t) for t in items]
    return batches, ranges


def train(args, stage, keys, save_dir, init_state=None):
    config = model_config(args)
    series, periods = load_series(stage, keys, args.days, DEVICE, config['neighbours'])
    train_batches, train_ranges = make_batches(keys, series, stage, 'train')
    val_batches, val_ranges = make_batches(keys, series, stage, 'val')
    model = build_model(config)
    if init_state is not None:
        model.load_state_dict(init_state)
    groups = model.param_groups(args.lr) if hasattr(model, 'param_groups') else model.parameters()
    optimizer = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)
    # halve the learning rate when the validation loss stops improving
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=args.lr_patience)
                 if args.lr_patience > 0 else None)
    start_epoch, best, wait, history = 0, float('inf'), 0, []
    if args.resume:
        state = torch.load(args.resume, map_location=DEVICE)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        if scheduler is not None and state.get('scheduler'):
            scheduler.load_state_dict(state['scheduler'])
        start_epoch, best, wait, history = state['epoch'] + 1, state['best'], state['wait'], state['history']
        save_dir = Path(args.resume).resolve().parent
        print(f'Resumed at epoch {start_epoch} from {args.resume}', flush=True)
    else:
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / 'run_config.json').write_text(json.dumps({
            'stage': stage, 'datasets': keys, 'periods': periods, 'seed': args.seed,
            'split_protocol': 'official_source', 'normalization': 'pretest_minmax' if pretest_scaling() else 'full_array_global_minmax',
            'batch_size': 16, 'partial_batch_policy': 'drop_all_splits',
            'train_windows': {k: v[1] for k, v in train_ranges.items()},
            'val_windows': {k: v[1] for k, v in val_ranges.items()},
            'lr': args.lr, 'weight_decay': args.weight_decay, 'epochs': args.epochs,
            'patience': args.patience, 'lr_patience': args.lr_patience, 'aux_weight': AUX_WEIGHT,
            'stage1_checkpoint': str(args.stage1) if stage == 'finetune' else None,
            'model': config}, indent=2), encoding='utf-8')
    print(f'{stage}: {sum(p.numel() for p in model.parameters()):,} params, {len(train_batches)} train / '
          f'{len(val_batches)} val batches, periods={periods}, neighbours={config["neighbours"]}', flush=True)
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        train_loss = run_epoch(model, series, train_batches, optimizer)
        val_loss = run_epoch(model, series, val_batches)
        history.append((train_loss, val_loss))
        if scheduler is not None:
            scheduler.step(val_loss)
        improved = val_loss < best
        if improved:
            best, wait = val_loss, 0
            torch.save(model.state_dict(), save_dir / 'best_model.pth')
        else:
            wait += 1
        with open(save_dir / 'loss_log.txt', 'a', encoding='utf-8') as log:
            log.write(f'Epoch: {epoch + 1}, Train_Loss: {train_loss:.8f}, Val_Loss: {val_loss:.8f}'
                      f'{" *" if improved else ""}\n')
        print(f'Epoch {epoch + 1:4d} train {train_loss:.8f} val {val_loss:.8f} '
              f'best {best:.8f} wait {wait} lr {optimizer.param_groups[-1]["lr"]:.1e} '
              f'({time.time() - t0:.1f}s)', flush=True)
        torch.save({'epoch': epoch, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict() if scheduler is not None else None,
                    'best': best, 'wait': wait, 'history': history}, save_dir / 'latest_checkpoint.pth')
        if wait >= args.patience:
            print('Early stopping', flush=True)
            break
    return save_dir / 'best_model.pth'


def load_checkpoint(checkpoint):
    """Rebuild a bundled model or a newly trained model from its saved config."""
    checkpoint = Path(checkpoint).resolve()
    local_config = checkpoint.parent / 'run_config.json'
    if local_config.is_file():
        config = json.loads(local_config.read_text(encoding='utf-8'))
    else:
        # All supplied weights use the default compact PARF architecture.
        defaults = inspect.signature(PATModel.__init__).parameters
        config = {'model': {name: parameter.default for name, parameter in defaults.items()
                            if name != 'self'}}
    model = build_model(config['model'])
    model.load_state_dict(torch.load(checkpoint, map_location=DEVICE))
    return model.eval(), config


@torch.no_grad()
def evaluate(members, key, split):
    """Official metrics in original units on the Stage 2 'val' or 'test' windows.

    members: [(model, series)]; several members are averaged (ensemble).
    """
    stage = 'predict' if split == 'test' else 'finetune'
    length = members[0][1][key].length
    batches, (start, count) = build_split_batches(key, stage, split, length)
    raw = load_stage2_raw_data(key)
    preds, truths = [], []
    for targets in batches:
        outs = []
        for model, series in members:
            model.eval()
            outs.append(model(series[key].gather(targets)[0]).float().cpu().numpy())
        preds.append(np.mean(outs, axis=0))
        truths.append(raw[:, targets.numpy(), 0].T)
    pred = np.concatenate(preds).astype(np.float64)
    if pretest_scaling():  # exact inverse of the pre-test Min-Max, then the same clip at zero
        s = members[0][1][key]
        pred = np.clip(pred * (s.max_value - s.min_value) + s.min_value, 0, None)
    else:
        pred = restore_source_predictions(pred, DATASET_REGISTRY[key]['finetune']['max_inflow'])
    rmse, r2, mae, wmape = Metrics(np.concatenate(truths), pred).evaluate_performance()
    return dict(MAE=float(mae), RMSE=float(rmse), WMAPE=float(wmape), R2=float(r2),
                start=int(start), windows=int(count))


def predict(key, checkpoints):
    """Test one checkpoint, or the average of several (each rebuilt from its own config)."""
    checkpoints = [checkpoints] if isinstance(checkpoints, (str, Path)) else list(checkpoints)
    members, periods = [], None
    for checkpoint in checkpoints:
        model, config = load_checkpoint(checkpoint)
        m = config['model']
        series, periods = load_series('finetune', [key], m['num_days'], DEVICE, m.get('neighbours', 0))
        members.append((model, series))
    val, test = evaluate(members, key, 'val'), evaluate(members, key, 'test')
    result = {'dataset': key, 'MAE': test['MAE'], 'RMSE': test['RMSE'], 'WMAPE': test['WMAPE'],
              'R2': test['R2'], 'test_start': test['start'], 'test_windows': test['windows'],
              'val_MAE': val['MAE'], 'val_RMSE': val['RMSE'], 'val_WMAPE': val['WMAPE'],
              'checkpoints': [str(c) for c in checkpoints], 'period': periods[key]}
    text = json.dumps(result, indent=2)
    folder = ROOT / 'outputs' / 'evaluation'
    folder.mkdir(parents=True, exist_ok=True)
    prefix = 'ensemble' if len(checkpoints) > 1 else 'checkpoint'
    out = folder / f'{prefix}_{key}_{time.strftime("%Y-%m-%d-%H.%M.%S")}.json'
    out.write_text(text, encoding='utf-8')
    label = 'ensemble of %d' % len(checkpoints) if len(checkpoints) > 1 else ''
    print(f'{key}: MAE {test["MAE"]:.3f}  RMSE {test["RMSE"]:.3f}  WMAPE {test["WMAPE"] * 100:.3f}%  '
          f'R2 {test["R2"]:.4f}  | val MAE {val["MAE"]:.3f}  {label}', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=['stage1', 'stage2', 'predict', 'all'])
    parser.add_argument('--dataset', default='hz', help='dataset key, comma list or "all" (stage2/predict)')
    parser.add_argument('--stage1', type=Path, help='Stage 1 best_model.pth, or "scratch" (stage2)')
    parser.add_argument('--stage1-datasets', default='all', help='comma list for a reduced Stage 1')
    parser.add_argument('--checkpoint', type=Path, nargs='+',
                        help='best_model.pth for predict; several = averaged ensemble')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--tag', default='')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--epochs', type=int, default=120)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--lr-patience', type=int, default=5,
                        help='halve the lr after this many epochs without improvement (0 = constant lr)')
    parser.add_argument('--days', type=int, default=7)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--routes', type=int, default=16)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--prototypes', type=int, default=32)
    parser.add_argument('--harmonics', type=int, default=8)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--neighbours', type=int, default=0,
                        help='upstream sensors in the space-time memory (0 = temporal analogs only)')
    parser.add_argument('--neighbour-read', choices=['retrieve', 'input'], default='retrieve')
    parser.add_argument('--llm', action='store_true', help='PARF-LLM: add the LLM dynamics forecaster')
    parser.add_argument('--llm-random-init', action='store_true',
                        help='PARF-LLM with randomly initialized GPT-2 blocks (no language pretraining)')
    parser.add_argument('--no-prototypes', action='store_true')
    parser.add_argument('--no-analogs', action='store_true')
    parser.add_argument('--no-transport', action='store_true')
    parser.add_argument('--no-level-shift', action='store_true',
                        help='ablation: analogs use the retrieved values V without the endpoint shift')
    parser.add_argument('--recent-only', action='store_true',
                        help='only the 12 recent steps of each sensor (no analogs, phase, neighbours)')
    args = parser.parse_args()
    if args.recent_only:
        args.no_analogs = True
    os.chdir(ROOT)
    seed_everything(args.seed)
    stamp = time.strftime('%Y-%m-%d-%H.%M.%S')
    tag = f'_{args.tag}' if args.tag else ''
    keys = DATASETS if args.dataset == 'all' else args.dataset.split(',')

    if args.stage in {'stage1', 'all'}:
        stage1_keys = DATASETS if args.stage1_datasets == 'all' else args.stage1_datasets.split(',')
        args.stage1 = train(args, 'pretrain', stage1_keys, ROOT / 'save_model' / f'pat_stage1{tag}_{stamp}')
        args.resume = None
        print(f'Stage 1 best: {args.stage1}', flush=True)
    if args.stage in {'stage2', 'all'}:
        if args.stage1 is None:
            parser.error('--stage1 is required for stage2 (or "scratch")')
        scratch = str(args.stage1) == 'scratch'
        args.lr *= 0.3
        results = []
        for key in keys:
            seed_everything(args.seed)
            init = None if scratch else torch.load(args.stage1, map_location=DEVICE)
            best = train(args, 'finetune', [key], ROOT / 'save_model' / f'pat_stage2_{key}{tag}_{stamp}', init)
            results.append(predict(key, best))
        summary = ROOT / 'save_model' / f'pat_summary{tag}_{stamp}.json'
        summary.write_text(json.dumps(results, indent=2), encoding='utf-8')
        print(f'Summary: {summary}', flush=True)
    if args.stage == 'predict':
        if args.checkpoint is None:
            parser.error('predict needs --checkpoint')
        for key in keys:
            predict(key, args.checkpoint)  # one or several checkpoints


if __name__ == '__main__':
    main()
