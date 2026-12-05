"""
The qm9 and zinc250k molecules, with the same train / validation / test split as ModeFlowGraph, so that the metrics
are computed on the same molecules and against the same references.

The split is the one of `ModeFlowGraph/data/datasets.py` and `ModeFlowGraph/dataset.py`:
    test        the fixed test indices of `test_idx_<dataset>.json`,
    val         qm9: the first `log.n_val_samples` training molecules after a shuffle with seed 42,
                zinc: 10,000 training molecules drawn with seed 0,
    train       the remaining molecules.
The molecules are canonicalized with RDKit, as the references are (see eval/mol_metrics.py).

This module gives the split as canonical SMILES; `graph/data.py` turns them into the graphs the denoiser is trained
on. The SMILES language model that used to live here, which consumes the same split, is now in ../molFormer.
"""
import os
import urllib.request

import torch

from eval.mol_metrics import reference_smiles
from eval.ref_cache import raw_dir

# Raw files of each dataset (ModeFlowGraph/data/datasets.py), downloaded on first use
URLS = {
    'qm9': {'smiles_qm9.csv': 'https://drive.switch.ch/index.php/s/sDQbTunpQqjD1oI/download',
            'test_idx_qm9.json': 'https://drive.switch.ch/index.php/s/jFUHlWB9xsVY9R3/download'},
    'zinc': {'smiles_zinc.csv': 'https://drive.switch.ch/index.php/s/5pVdYfx4e2TwLah/download',
             'test_idx_zinc.json': 'https://drive.switch.ch/index.php/s/bBQ5ZHJwlaIKMnL/download'},
}


def download(dataset):
    directory = raw_dir(dataset)
    os.makedirs(directory, exist_ok=True)
    for name, url in URLS[dataset].items():
        path = os.path.join(directory, name)
        if not os.path.exists(path):
            print(f'Downloading {name} to {path}')
            urllib.request.urlretrieve(url, path)


def split_smiles(dataset, n_val):
    """The canonical train / val / test smiles of the dataset (see the module docstring for the split)."""
    download(dataset)
    smiles = reference_smiles(dataset)    # {'train': train + val, 'test': test}, canonical, cached on disk
    train_val, test = smiles['train'], smiles['test']

    if dataset == 'qm9':
        perm = torch.randperm(len(train_val), generator=torch.Generator().manual_seed(42))
    elif dataset == 'zinc':
        perm = torch.randperm(len(train_val), generator=torch.Generator().manual_seed(0))
        n_val = 10_000
    else:
        raise NotImplementedError(f'Unknown dataset {dataset}. Available: qm9, zinc')

    val_idx, train_idx = perm[:n_val].tolist(), perm[n_val:].tolist()
    train = [train_val[i] for i in train_idx]
    val = [train_val[i] for i in val_idx]
    print(f'{dataset}: {len(train)} train, {len(val)} val, {len(test)} test molecules')
    return train, val, test
