"""
Disk cache of the reference-side statistics of the metrics (the canonical test smiles, the FCD mean and
covariance and the MOSES statistics of the test set).

The test sets are fixed (test_idx_<dataset>.json) and their subsets are seeded, so
these statistics only depend on the dataset and the reference size: they are computed once and saved to
`./data/<dataset>/raw/ref_stats/<name>.pkl`, then reused by every run (and kept in memory within a run).
Delete that directory to recompute them, e.g. after changing the test set or a metric's reference computation;
VERSION is bumped when the content of the cache changes.
"""
import os
import pickle
import time

VERSION = 3

_memory = {}


DATA_ROOT = os.environ.get('MOL_FORMER_DATA', './data')


def set_data_root(path):
    """Use `path` as the data directory (main.py --data_dir), instead of $MOL_FORMER_DATA or ./data."""
    global DATA_ROOT
    DATA_ROOT = path


def raw_dir(dataset):
    """Directory of the raw files of a dataset (the smiles csv and the test indices), <data root>/<dataset>/raw.
    The data root is --data_dir, else $MOL_FORMER_DATA (e.g. another repository's data directory), else ./data."""
    return os.path.join(DATA_ROOT, dataset, 'raw')


def cache_path(dataset, name):
    return os.path.join(raw_dir(dataset), 'ref_stats', f'{name}.pkl')


def load_or_compute(dataset, name, compute):
    """The cached value of `name` for `dataset`, or compute() (then saved) if missing or outdated."""
    path = cache_path(dataset, name)
    if path in _memory:
        return _memory[path]
    value, found = None, False
    if os.path.exists(path):
        with open(path, 'rb') as f:
            stored = pickle.load(f)
        if stored.get('version') == VERSION:
            value, found = stored['value'], True
        else:
            print(f'{path} is outdated (version {stored.get("version")}, expected {VERSION}): recomputing it')
    if not found:
        start = time.time()
        print(f'Computing the reference statistics {path} (once for all runs)')
        value = compute()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f'{path}.{os.getpid()}.tmp'   # atomic: several jobs may write the same file
        with open(tmp, 'wb') as f:
            pickle.dump({'version': VERSION, 'value': value}, f)
        os.replace(tmp, path)
        print(f'Saved {path} ({time.time() - start:.1f} s)')
    _memory[path] = value
    return value
