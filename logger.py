"""Running averages, wandb logging and checkpoints (a minimal version of ModeFlowGraph/logger.py)."""
import os
import time

import torch
import wandb


class RunningMetric:
    """Running averages of named metrics, logged to wandb under `<key>/` and reset at each log."""

    def __init__(self, metric_names):
        self.metric_names = metric_names
        self.sums = {key: dict.fromkeys(metric_names, 0.) for key in ('train', 'iter', 'val')}
        self.counts = {key: 0 for key in self.sums}

    def step(self, values, train):
        for key in (('train', 'iter') if train else ('val',)):
            for name, value in zip(self.metric_names, values):
                self.sums[key][name] += float(value)
            self.counts[key] += 1

    def log(self, step, key, times=None, epoch=None):
        count = max(self.counts[key], 1)
        metrics = {name: value / count for name, value in self.sums[key].items()}
        if times is not None:
            metrics['clock_time'] = time.time() - times[0]
            metrics['process_time'] = time.process_time() - times[1]
            metrics['step'] = step
        if epoch is not None:
            metrics['epoch'] = epoch
        print(f'{key} after {step} steps' + (f' / {epoch} epochs' if epoch is not None else ''), metrics)
        wandb.log({f'{key}/': metrics}, step=step)
        self.sums[key] = dict.fromkeys(self.metric_names, 0.)
        self.counts[key] = 0
        return metrics


_local_save_dir = None


def get_save_dir():
    """The wandb run directory, or ./checkpoints/<timestamp> when wandb is disabled (its run dir is never created)."""
    global _local_save_dir
    if not wandb.run.disabled:
        save_dir = wandb.run.dir
    else:
        if _local_save_dir is None:
            _local_save_dir = os.path.join('checkpoints', time.strftime('%Y%m%d_%H%M%S'))
            print(f'wandb is disabled: checkpoints are saved in {_local_save_dir}')
        save_dir = _local_save_dir
    os.makedirs(save_dir, exist_ok=True)
    return save_dir


def checkpoint(model, model_ema, opt, meta, step, epoch, best_run=None):
    return {'iteration': step, 'epoch': epoch, 'model': model.state_dict(), 'model_ema': model_ema.state_dict(),
            'optimizer': opt.state_dict(), 'meta': meta, 'best_run': dict(best_run or {})}


def save_model(metric, best_run, state, save_name, minimize=True):
    """Saves best_run_<save_name>.pt when `metric` improves on the best value so far."""
    if save_name not in best_run:
        best_run[save_name] = metric
    if (metric <= best_run[save_name]) if minimize else (metric >= best_run[save_name]):
        best_run[save_name] = metric
        print(f'New best {save_name}: {metric}')
        state = dict(state, metric=float(metric), best_run=dict(best_run))
        torch.save(state, os.path.join(get_save_dir(), f'best_run_{save_name}.pt'))
    return best_run


def save_last(state):
    torch.save(state, os.path.join(get_save_dir(), 'last.pt'))
