"""
Molecular graphs built from the canonical SMILES of dataset.py (same train / val / test split as the SMILES model and
ModeFlowGraph).

Each molecule is parsed from its canonical SMILES and kekulized. RDKit numbers the atoms of a parsed SMILES in their
order of appearance in the string, so node i is the i-th atom of the canonical string. As in ModeFlowGraph, hydrogens
are implicit and the formal charges are dropped (the conversion back to a molecule adds the usual +1 charges,
eval/graph_mol.py).

The graphs are then relabelled by `model.order` (graph/order.py), which fixes what the positional encoding of the
denoiser refers to (graph/model.py): 'smiles' keeps the canonical SMILES order, the others are defined for any graph.

    node classes: the heavy atom types of the dataset (qm9: C N O F, zinc: C N O F P S Cl Br I),
    edge classes: 0 no bond, 1 single, 2 double, 3 triple.

Batches are dense, padded to their largest graph (the denoiser does not depend on the padding):
    x (bs, n) node classes, a (bs, n, n) edge classes, node_mask (bs, n).
"""
import os

import torch
from rdkit import Chem, RDLogger
from torch.utils.data import DataLoader, Dataset

from dataset import split_smiles
from eval.ref_cache import raw_dir
from graph.order import ORDERS, reorder

RDLogger.DisableLog('rdApp.*')

ATOMIC_NUMBERS = {'qm9': [6, 7, 8, 9], 'zinc': [6, 7, 8, 9, 15, 16, 17, 35, 53]}
BOND_CLASSES = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2, Chem.BondType.TRIPLE: 3}
N_EDGE_TYPES = 4
CACHE_VERSION = 1


def smiles_to_graph(smiles, atom_class):
    """Node classes (n,) and edges (m, 3) [i, j, bond class], i < j, of a smiles, nodes in the order of the string."""
    mol = Chem.MolFromSmiles(smiles)
    Chem.Kekulize(mol, clearAromaticFlags=True)
    x = torch.tensor([atom_class[atom.GetAtomicNum()] for atom in mol.GetAtoms()], dtype=torch.uint8)
    edges = [(min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()), max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
              BOND_CLASSES[b.GetBondType()]) for b in mol.GetBonds()]
    return x, torch.tensor(edges, dtype=torch.uint8).view(-1, 3)


class GraphSet(Dataset):
    """Graphs stored as concatenated node classes and edge lists, with their offsets."""

    def __init__(self, graphs):
        xs, es = zip(*graphs)
        self.x, self.e = torch.cat(xs), torch.cat(es)
        self.n = torch.tensor([len(x) for x in xs])
        self.m = torch.tensor([len(e) for e in es])
        self.x_off = torch.cat((torch.zeros(1, dtype=torch.long), self.n.cumsum(0)))
        self.e_off = torch.cat((torch.zeros(1, dtype=torch.long), self.m.cumsum(0)))

    def __len__(self):
        return len(self.n)

    def __getitem__(self, i):
        return self.x[self.x_off[i]:self.x_off[i + 1]], self.e[self.e_off[i]:self.e_off[i + 1]]


def collate(graphs):
    """Dense batch padded to its largest graph: x (bs, n), a (bs, n, n) long classes and node_mask (bs, n)."""
    n = max(len(x) for x, _ in graphs)
    x = torch.zeros(len(graphs), n, dtype=torch.long)
    a = torch.zeros(len(graphs), n, n, dtype=torch.long)
    mask = torch.zeros(len(graphs), n, dtype=torch.bool)
    for b, (xb, eb) in enumerate(graphs):
        x[b, :len(xb)] = xb.long()
        mask[b, :len(xb)] = True
        if len(eb):
            i, j, t = eb.long().unbind(-1)
            a[b, i, j] = t
            a[b, j, i] = t
    return x, a, mask


def load_graphs(dataset, n_val, order='smiles'):
    """The train / val / test GraphSets of the dataset, with the nodes in the given order (graph/order.py), built
    once and cached in <data>/<dataset>/graphs[_<order>].pt."""
    if order not in ORDERS:
        raise NotImplementedError(f'Unknown node order {order}. Available: {ORDERS}')
    name = 'graphs.pt' if order == 'smiles' else f'graphs_{order}.pt'
    path = os.path.join(os.path.dirname(raw_dir(dataset)), name)
    if os.path.exists(path):
        cached = torch.load(path, weights_only=False)
        if cached.get('version') == CACHE_VERSION and cached.get('n_val') == n_val:
            return cached['splits']
    splits = dict(zip(('train', 'val', 'test'), split_smiles(dataset, n_val)))
    atom_class = {z: i for i, z in enumerate(ATOMIC_NUMBERS[dataset])}
    print(f'Building the {dataset} graphs ({order} order)...')
    splits = {k: GraphSet(reorder([smiles_to_graph(s, atom_class) for s in v], order))
              for k, v in splits.items()}
    torch.save({'version': CACHE_VERSION, 'n_val': n_val, 'order': order, 'splits': splits}, path)
    return splits


def marginals(graphs, n_node_types):
    """Node and edge class distributions of a GraphSet (edges over the ordered pairs of distinct nodes, class 0:
    no bond), and the distribution of the number of nodes (index n: probability of n nodes)."""
    nodes = torch.bincount(graphs.x.long(), minlength=n_node_types).double()
    bonds = torch.bincount(graphs.e[:, 2].long(), minlength=N_EDGE_TYPES).double() * 2   # both directions
    bonds[0] = (graphs.n * (graphs.n - 1)).sum() - bonds[1:].sum()
    num_nodes = torch.bincount(graphs.n).double()
    return (nodes / nodes.sum()).float(), (bonds / bonds.sum()).float(), (num_nodes / num_nodes.sum()).float()


def get_graph_dataset(config):
    """Loaders of the train / val graphs, and the dataset statistics (classes, marginals, sizes)."""
    splits = load_graphs(config.dataset, config.log.n_val_samples, config.model.get('order', 'smiles'))
    n_node_types = len(ATOMIC_NUMBERS[config.dataset])
    node_marginals, edge_marginals, num_nodes = marginals(splits['train'], n_node_types)
    max_num_nodes = int(max(s.n.max() for s in splits.values()))
    info = {'n_node_types': n_node_types, 'n_edge_types': N_EDGE_TYPES, 'max_num_nodes': max_num_nodes,
            'node_marginals': node_marginals, 'edge_marginals': edge_marginals,
            'num_nodes_distribution': torch.nn.functional.pad(num_nodes, (0, max_num_nodes + 1 - len(num_nodes)))}
    print(f'{config.dataset}: {len(splits["train"])} train, {len(splits["val"])} val graphs, '
          f'up to {max_num_nodes} nodes, {n_node_types} atom types')
    loaders = {
        'train': DataLoader(splits['train'], batch_size=config.training.batch_size, shuffle=True, drop_last=True,
                            collate_fn=collate),
        'val': DataLoader(splits['val'], batch_size=config.training.batch_size, collate_fn=collate),
    }
    return loaders, info
