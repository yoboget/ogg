"""
Metrics of generated molecular graphs, as ModeFlowGraph (eval/mol_metrics.py: gen_mol and mol_metric, without NSPDK
and PGD).

Each graph is turned into a molecule (construct_mol: +1 formal charge on N, O, S with one bond too many), its valency
is corrected (correct_mol: lowers the order of the highest-order bond of an over-valent atom until the molecule
sanitizes) and the largest connected component is kept.
    valid: fraction of the generated graphs that need no correction (graphs with a NaN state count as invalid),
    valid_with_corr: fraction of the graphs that give a molecule after the correction,
    unique, novel, fcd (+ its terms), SNN / Frag / Scaf: on the corrected molecules, as in ModeFlowGraph.
"""
import re

import numpy as np
import torch
from rdkit import Chem, rdBase

from eval.mol_metrics import (FragMetric, ScafMetric, SNNMetric, fcd_with_terms, fraction_unique, novelty,
                              reference_smiles, reference_stats, remove_invalid)
from graph.data import ATOMIC_NUMBERS

ATOM_VALENCY = {6: 4, 7: 3, 8: 2, 9: 1, 15: 3, 16: 2, 17: 1, 35: 1, 53: 1}
BOND_DECODER = {1: Chem.rdchem.BondType.SINGLE, 2: Chem.rdchem.BondType.DOUBLE, 3: Chem.rdchem.BondType.TRIPLE}


def check_valency(mol):
    try:
        Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_PROPERTIES)
        return True, None
    except ValueError as e:
        e = str(e)
        return False, list(map(int, re.findall(r'\d+', e[e.find('#'):])))


def construct_mol(atoms, adj, atomic_numbers):
    mol = Chem.RWMol()
    for atom in atoms:
        mol.AddAtom(Chem.Atom(int(atomic_numbers[atom])))
    for start, end in zip(*np.nonzero(adj)):
        if start > end:
            mol.AddBond(int(start), int(end), BOND_DECODER[int(adj[start, end])])
            # formal charge for one bond too many on N, O, S: [N+], [O+], [S+]
            ok, atomid_valence = check_valency(mol)
            if not ok:
                assert len(atomid_valence) == 2
                idx, v = atomid_valence
                an = mol.GetAtomWithIdx(idx).GetAtomicNum()
                if an in (7, 8, 16) and (v - ATOM_VALENCY[an]) == 1:
                    mol.GetAtomWithIdx(idx).SetFormalCharge(1)
    return mol


def correct_mol(mol):
    """Lowers bond orders until the molecule is valid. Returns it and whether it was valid without correction."""
    no_correct = check_valency(mol)[0]
    while True:
        ok, atomid_valence = check_valency(mol)
        if ok:
            break
        assert len(atomid_valence) == 2
        queue = sorted(((b.GetIdx(), int(b.GetBondType()), b.GetBeginAtomIdx(), b.GetEndAtomIdx())
                        for b in mol.GetAtomWithIdx(atomid_valence[0]).GetBonds()), key=lambda b: b[1], reverse=True)
        if queue:
            _, order, start, end = queue[0]
            t = 1 if order == 12 else order - 1
            mol.RemoveBond(start, end)
            if t >= 1:
                mol.AddBond(start, end, BOND_DECODER[t])
    return mol, no_correct


def largest_component(mol):
    sm = Chem.MolToSmiles(mol, isomericSmiles=True)
    if '.' in sm:
        sm = max(sm.split('.'), key=len)
    return Chem.MolFromSmiles(sm)


def graphs_to_mols(x, a, node_mask, dataset, invalid=None):
    """Corrected molecules of the graphs (None where it fails) and the number of graphs valid without correction."""
    atomic_numbers = ATOMIC_NUMBERS[dataset]
    x, a, node_mask = x.cpu().numpy(), a.cpu().numpy(), node_mask.cpu().numpy()
    invalid = np.zeros(len(x), dtype=bool) if invalid is None else invalid.cpu().numpy()
    mols, n_valid = [], 0
    for xb, ab, mb, bad in zip(x, a, node_mask, invalid):
        if bad:
            mols.append(None)
            continue
        mol, no_correct = correct_mol(construct_mol(xb[mb], ab[mb][:, mb], atomic_numbers))
        n_valid += no_correct
        mols.append(largest_component(mol))
    return mols, n_valid


def graph_metrics(x, a, node_mask, dataset, invalid=None, ref_size=None):
    rdBase.DisableLog('rdApp.*')
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    n_samples = len(x)
    mols, n_valid = graphs_to_mols(x, a, node_mask, dataset, invalid)
    mols = [m for m in mols if m is not None]
    gen_smiles = [Chem.MolToSmiles(m) for m in mols]
    gen_valid = remove_invalid(gen_smiles)

    metrics = {'valid': n_valid / n_samples, 'valid_with_corr': len(gen_valid) / n_samples,
               'unique': fraction_unique(gen_valid) if gen_valid else 0.,
               'novel': novelty(gen_valid, reference_smiles(dataset)['train']) if gen_valid else 0.}
    ref = reference_stats(dataset, ref_size)
    fcd_terms = fcd_with_terms(ref['fcd'], gen_smiles, device)
    metrics['fcd'] = fcd_terms.pop('fcd')
    metrics.update({f'fcd_{k}': v for k, v in fcd_terms.items()})
    if mols:
        kwargs = {'n_jobs': 1, 'device': device, 'batch_size': len(mols)}
        metrics['SNN/Test'] = SNNMetric(**kwargs)(gen=mols, pref=ref['moses']['SNN'])
        metrics['Frag/Test'] = FragMetric(**kwargs)(gen=mols, pref=ref['moses']['Frag'])
        metrics['Scaf/Test'] = ScafMetric(**kwargs)(gen=mols, pref=ref['moses']['Scaf'])
    else:
        metrics.update({f'{m}/Test': float('nan') for m in ('SNN', 'Frag', 'Scaf')})
    if invalid is not None:
        metrics['nan_graphs'] = float(invalid.float().mean())
    return metrics, gen_smiles
