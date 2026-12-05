"""
Metrics of generated SMILES, following the protocol of ModeFlowGraph (eval/mol_metrics.py): the same train / test
split, the same canonicalization and the same reference statistics, restricted to what applies to strings rather than
graphs (no NSPDK, no PolyGraph Discrepancy, no valency correction).
"""
from eval.ref_cache import load_or_compute, raw_dir
import fcd_torch.fcd
from fcd_torch import FCD
import os
import torch
import random
import numpy as np
import pandas as pd
import json

from multiprocessing import Pool
from collections import Counter
from functools import partial
from rdkit.Chem import AllChem, MACCSkeys
from rdkit.Chem.AllChem import GetMorganFingerprintAsBitVect as Morgan
from rdkit.Chem.Scaffolds import MurckoScaffold
import scipy
import scipy.linalg
from scipy.spatial.distance import cosine as cos_distance

from rdkit import Chem, RDLogger, rdBase

RDLogger.DisableLog('rdApp.*')

# fcd_torch still calls np.row_stack, which newer NumPy releases removed (it was an alias of np.vstack)
if not hasattr(np, 'row_stack'):
    np.row_stack = np.vstack


def frechet_terms(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """
    Frechet distance between N(mu1, sigma1) (reference) and N(mu2, sigma2) (generated) with its four terms:
        fcd = mean + var_ref + var_gen - 2 cross_cov,
        mean      = ||mu1 - mu2||^2                 (mean term),
        var_ref   = Tr sigma1, var_gen = Tr sigma2  (total variances),
        cross_cov = Tr (sigma1 sigma2)^(1/2)        (cross-covariance / fidelity term).
    var_ref + var_gen - 2 cross_cov is the squared Bures distance between the covariances.
    Without `sqrtm(..., disp=False)` of fcd_torch, which newer SciPy releases removed.
    """
    mu1, mu2 = np.atleast_1d(mu1), np.atleast_1d(mu2)
    sigma1, sigma2 = np.atleast_2d(sigma1), np.atleast_2d(sigma2)
    diff = mu1 - mu2

    # product might be almost singular
    covmean = scipy.linalg.sqrtm(sigma1.dot(sigma2))
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = scipy.linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

    # numerical error might give slight imaginary component
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            raise ValueError(f'Imaginary component {np.max(np.abs(covmean.imag))}')
        covmean = covmean.real

    terms = {'mean': float(diff.dot(diff)), 'var_ref': float(np.trace(sigma1)), 'var_gen': float(np.trace(sigma2)),
             'cross_cov': float(np.trace(covmean))}
    terms['fcd'] = terms['mean'] + terms['var_ref'] + terms['var_gen'] - 2 * terms['cross_cov']
    return terms


def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """fcd_torch's Frechet distance (see frechet_terms)."""
    return frechet_terms(mu1, sigma1, mu2, sigma2, eps)['fcd']


def fcd_with_terms(pref, gen_smiles, device):
    """FCD of the generated smiles against the reference statistics pref (FCD.precalc of the reference smiles), with
    its terms (frechet_terms), nan if it fails."""
    pgen = FCD(n_jobs=0, device=device).precalc(gen_smiles)
    if 'mu' not in pref or 'mu' not in pgen:   # fewer than 2 molecules
        return {k: float('nan') for k in ('fcd', 'mean', 'var_ref', 'var_gen', 'cross_cov')}
    return frechet_terms(pref['mu'], pref['sigma'], pgen['mu'], pgen['sigma'])


def reference_smiles(dataset):
    """Canonical train and test smiles of the dataset ({'train': list, 'test': list}), cached on disk."""
    def compute():
        train_smiles, test_smiles = load_smiles(dataset=dataset)
        return {'train': canonicalize_smiles(train_smiles), 'test': canonicalize_smiles(test_smiles)}
    return load_or_compute(dataset, 'smiles', compute)


def load_smiles(dataset='qm9'):
    """Raw train / test smiles of the dataset, split by `test_idx_<dataset>.json` (as in ModeFlowGraph)."""
    col = {'qm9': 'SMILES1', 'zinc': 'smiles'}[dataset]
    df = pd.read_csv(os.path.join(raw_dir(dataset), f'smiles_{dataset}.csv'))
    with open(os.path.join(raw_dir(dataset), f'test_idx_{dataset}.json')) as f:
        test_idx = json.load(f)
    if dataset == 'qm9':
        test_idx = [int(i) for i in test_idx['valid_idxs']]
    test_idx_set = set(test_idx)
    train_idx = [i for i in range(len(df)) if i not in test_idx_set]
    return list(df[col].loc[train_idx]), list(df[col].loc[test_idx])


def reference_stats(dataset, ref_size=None):
    """
    Test-set side of the metrics, cached on disk (eval/ref_cache.py):
        - smiles: the canonical test smiles (a seeded random subset of size ref_size if given),
        - fcd: ChemNet mean and covariance ('mu', 'sigma') of the test smiles,
        - moses: SNN / Frag / Scaf statistics of the test smiles.
    """
    def compute():
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        test_smiles = reference_smiles(dataset)['test']
        if ref_size is not None:   # the same random subset of molecules for every metric
            idx = random.Random(42).sample(range(len(test_smiles)), min(ref_size, len(test_smiles)))
            test_smiles = [test_smiles[i] for i in idx]
        print(f'Test reference: {len(test_smiles)} smiles')
        return {'smiles': test_smiles,
                'fcd': FCD(n_jobs=0, device=device).precalc(test_smiles),
                'moses': compute_intermediate_statistics(test_smiles, n_jobs=1, device=device, batch_size=512,
                                                         pool=1)}
    return load_or_compute(dataset, f'ref_smiles_{ref_size or "all"}', compute)


def smiles_metrics(gen_smiles, dataset, ref_size=None, test_metrics=True):
    """
    Metrics of a list of generated smiles strings (one per sample, '' for an empty generation).

    valid: fraction of generated strings that RDKit parses and sanitizes (no valency correction is possible on a
    string, so this is also `valid_with_corr` of the graph models),
    unique: fraction of distinct canonical smiles among the valid ones,
    novel: fraction of the distinct valid molecules absent from the training set,
    fcd (+ its terms), SNN/Test, Frag/Test, Scaf/Test: against the test reference, as in ModeFlowGraph. They are
    computed on the valid molecules only (the graph models evaluate every generated graph, but there a graph always
    yields a molecule after the valency correction, whereas an invalid string has no molecule at all).
    """
    rdBase.DisableLog('rdApp.*')
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    n_samples = len(gen_smiles)

    gen_valid = remove_invalid(gen_smiles)       # canonical smiles of the valid molecules
    metrics = {'valid': len(gen_valid) / n_samples}
    metrics['unique'] = fraction_unique(gen_valid) if gen_valid else 0.
    if not test_metrics:
        return metrics

    ref = reference_stats(dataset, ref_size)
    metrics['novel'] = novelty(gen_valid, reference_smiles(dataset)['train']) if gen_valid else 0.

    # fcd and its terms fcd_mean, fcd_var_ref, fcd_var_gen, fcd_cross_cov (frechet_terms)
    fcd_terms = fcd_with_terms(ref['fcd'], gen_valid, device)
    metrics['fcd'] = fcd_terms.pop('fcd')
    metrics.update({f'fcd_{k}': v for k, v in fcd_terms.items()})

    gen_mols = [get_mol(s) for s in gen_valid]
    if gen_mols:
        kwargs = {'n_jobs': 1, 'device': device, 'batch_size': len(gen_mols)}
        ptest = ref['moses']
        metrics['SNN/Test'] = SNNMetric(**kwargs)(gen=gen_mols, pref=ptest['SNN'])
        metrics['Frag/Test'] = FragMetric(**kwargs)(gen=gen_mols, pref=ptest['Frag'])
        metrics['Scaf/Test'] = ScafMetric(**kwargs)(gen=gen_mols, pref=ptest['Scaf'])
    else:
        metrics.update({f'{m}/Test': float('nan') for m in ('SNN', 'Frag', 'Scaf')})
    return metrics





def get_mol(smiles_or_mol):
    '''
    Loads SMILES/molecule into RDKit's object
    '''
    if isinstance(smiles_or_mol, str):
        if len(smiles_or_mol) == 0:
            return None
        mol = Chem.MolFromSmiles(smiles_or_mol)
        if mol is None:
            return None
        try:
            Chem.SanitizeMol(mol)
        except ValueError:
            return None
        return mol
    return smiles_or_mol


def canonic_smiles(smiles_or_mol):
    mol = get_mol(smiles_or_mol)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)

def fraction_unique(gen, k=None, check_validity=True):
    """
    Computes a number of unique molecules
    Parameters:
        gen: list of SMILES
        k: compute unique@k
        n_jobs: number of threads for calculation
        check_validity: raises ValueError if invalid molecules are present
    """
    if k is not None:
        if len(gen) < k:
            raise ValueError(f"Can't compute unique@{k} gen contains only {len(gen)} molecules")
        gen = gen[:k]
    canonic = set(map(canonic_smiles, gen))
    if None in canonic and check_validity:
        raise ValueError("Invalid molecule passed to unique@k")
    return len(canonic) / len(gen)

def remove_invalid(gen, canonize=True):
    """
    Removes invalid molecules from the dataset
    """
    return [x for x in map(canonic_smiles, gen) if x is not None]

def novelty(gen, train):
    gen_smiles = []
    for smiles in gen:
        gen_smiles.append(canonic_smiles(smiles))
    gen_smiles_set = set(gen_smiles) - {None}
    train_set = set(train)
    return len(gen_smiles_set - train_set) / len(gen_smiles_set)





def canonicalize_smiles(smiles):
    return [Chem.MolToSmiles(Chem.MolFromSmiles(smi)) for smi in smiles]



def compute_intermediate_statistics(smiles, n_jobs=1, device='cpu',
                                    batch_size=512, pool=None):
    """
    The function precomputes statistics such as mean and variance for FCD, etc.
    It is useful to compute the statistics for test and scaffold test sets to
        speedup metrics calculation.
    """
    close_pool = False
    if pool is None:
        if n_jobs != 1:
            pool = Pool(n_jobs)
            close_pool = True
        else:
            pool = 1
    statistics = {}
    mols = mapper(pool)(get_mol, smiles)
    kwargs = {'n_jobs': pool, 'device': device, 'batch_size': batch_size}
    statistics['SNN'] = SNNMetric(**kwargs).precalc(mols)
    statistics['Frag'] = FragMetric(**kwargs).precalc(mols)
    statistics['Scaf'] = ScafMetric(**kwargs).precalc(mols)
    if close_pool:
        pool.terminate()
    return statistics

class Metric:
    def __init__(self, n_jobs=1, device='cpu', batch_size=512, **kwargs):
        self.n_jobs = n_jobs
        self.device = device
        self.batch_size = batch_size
        for k, v in kwargs.items():
            setattr(self, k, v)

    def __call__(self, ref=None, gen=None, pref=None, pgen=None):
        assert (ref is None) != (pref is None), "specify ref xor pref"
        assert (gen is None) != (pgen is None), "specify gen xor pgen"
        if pref is None:
            pref = self.precalc(ref)
        if pgen is None:
            pgen = self.precalc(gen)
        return self.metric(pref, pgen)

    def precalc(self, moleclues):
        raise NotImplementedError

    def metric(self, pref, pgen):
        raise NotImplementedError

class ScafMetric(Metric):
    def precalc(self, mols):
        return {'scaf': compute_scaffolds(mols, n_jobs=self.n_jobs)}

    def metric(self, pref, pgen):
        return cos_similarity(pref['scaf'], pgen['scaf'])


class FragMetric(Metric):
    def precalc(self, mols):
        return {'frag': compute_fragments(mols, n_jobs=self.n_jobs)}

    def metric(self, pref, pgen):
        return cos_similarity(pref['frag'], pgen['frag'])

class SNNMetric(Metric):
    """
    Computes average max similarities of gen SMILES to ref SMILES
    """

    def __init__(self, fp_type='morgan', **kwargs):
        self.fp_type = fp_type
        super().__init__(**kwargs)

    def precalc(self, mols):
        return {'fps': fingerprints(mols, n_jobs=self.n_jobs,
                                    fp_type=self.fp_type)}

    def metric(self, pref, pgen):
        return average_agg_tanimoto(pref['fps'], pgen['fps'],
                                    device=self.device)

def cos_similarity(ref_counts, gen_counts):
    """
    Computes cosine similarity between
     dictionaries of form {name: count}. Non-present
     elements are considered zero:

     sim = <r, g> / ||r|| / ||g||
    """
    if len(ref_counts) == 0 or len(gen_counts) == 0:
        return np.nan
    keys = np.unique(list(ref_counts.keys()) + list(gen_counts.keys()))
    ref_vec = np.array([ref_counts.get(k, 0) for k in keys])
    gen_vec = np.array([gen_counts.get(k, 0) for k in keys])
    return 1 - cos_distance(ref_vec, gen_vec)

def mapper(n_jobs):
    '''
    Returns function for map call.
    If n_jobs == 1, will use standard map
    If n_jobs > 1, will use multiprocessing pool
    If n_jobs is a pool object, will return its map function
    '''
    if n_jobs == 1:
        def _mapper(*args, **kwargs):
            return list(map(*args, **kwargs))

        return _mapper
    if isinstance(n_jobs, int):
        pool = Pool(n_jobs)

        def _mapper(*args, **kwargs):
            try:
                result = pool.map(*args, **kwargs)
            finally:
                pool.terminate()
            return result

        return _mapper
    return n_jobs.map

def compute_scaffolds(mol_list, n_jobs=1, min_rings=2):
    """
    Extracts a scafold from a molecule in a form of a canonic SMILES
    """
    map_ = mapper(n_jobs)
    scaffolds = Counter(
        map_(partial(compute_scaffold, min_rings=min_rings), mol_list))
    if None in scaffolds:
        scaffolds.pop(None)
    return scaffolds


def compute_scaffold(mol, min_rings=2):
    mol = get_mol(mol)
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    except (ValueError, RuntimeError):
        return None
    n_rings = get_n_rings(scaffold)
    scaffold_smiles = Chem.MolToSmiles(scaffold)
    if scaffold_smiles == '' or n_rings < min_rings:
        return None
    return scaffold_smiles


def fingerprint(smiles_or_mol, fp_type='maccs', dtype=None, morgan__r=2,
                morgan__n=1024, *args, **kwargs):
    """
    Generates fingerprint for SMILES
    If smiles is invalid, returns None
    Returns numpy array of fingerprint bits

    Parameters:
        smiles: SMILES string
        type: # type of fingerprint: [MACCS|morgan]
        dtype: if not None, specifies the dtype of returned array
    """
    fp_type = fp_type.lower()
    molecule = get_mol(smiles_or_mol, *args, **kwargs)
    if molecule is None:
        return None
    if fp_type == 'maccs':
        keys = MACCSkeys.GenMACCSKeys(molecule)
        keys = np.array(keys.GetOnBits())
        fingerprint = np.zeros(166, dtype='uint8')
        if len(keys) != 0:
            fingerprint[keys - 1] = 1  # We drop 0-th key that is always zero
    elif fp_type == 'morgan':
        fingerprint = np.asarray(Morgan(molecule, morgan__r, nBits=morgan__n),
                                 dtype='uint8')
    else:
        raise ValueError("Unknown fingerprint type {}".format(fp_type))
    if dtype is not None:
        fingerprint = fingerprint.astype(dtype)
    return fingerprint


def fingerprints(smiles_mols_array, n_jobs=1, already_unique=False, *args,
                 **kwargs):
    '''
    Computes fingerprints of smiles np.array/list/pd.Series with n_jobs workers
    e.g.fingerprints(smiles_mols_array, type='morgan', n_jobs=10)
    Inserts np.NaN to rows corresponding to incorrect smiles.
    IMPORTANT: if there is at least one np.NaN, the dtype would be float
    Parameters:
        smiles_mols_array: list/array/pd.Series of smiles or already computed
            RDKit molecules
        n_jobs: number of parralel workers to execute
        already_unique: flag for performance reasons, if smiles array is big
            and already unique. Its value is set to True if smiles_mols_array
            contain RDKit molecules already.
    '''
    if isinstance(smiles_mols_array, pd.Series):
        smiles_mols_array = smiles_mols_array.values
    else:
        smiles_mols_array = np.asarray(smiles_mols_array)
    if not isinstance(smiles_mols_array[0], str):
        already_unique = True

    if not already_unique:
        smiles_mols_array, inv_index = np.unique(smiles_mols_array,
                                                 return_inverse=True)

    fps = mapper(n_jobs)(
        partial(fingerprint, *args, **kwargs), smiles_mols_array
    )

    length = 1
    for fp in fps:
        if fp is not None:
            length = fp.shape[-1]
            first_fp = fp
            break
    fps = [fp if fp is not None else np.array([np.NaN]).repeat(length)[None, :]
           for fp in fps]
    if scipy.sparse.issparse(first_fp):
        fps = scipy.sparse.vstack(fps).tocsr()
    else:
        fps = np.vstack(fps)
    if not already_unique:
        return fps[inv_index]
    return fps


def get_n_rings(mol):
    """
    Computes the number of rings in a molecule
    """
    return mol.GetRingInfo().NumRings()


def fragmenter(mol):
    """
    fragment mol using BRICS and return smiles list
    """
    fgs = AllChem.FragmentOnBRICSBonds(get_mol(mol))
    fgs_smi = Chem.MolToSmiles(fgs).split(".")
    return fgs_smi


def compute_fragments(mol_list, n_jobs=1):
    """
    fragment list of mols using BRICS and return smiles list
    """
    fragments = Counter()
    for mol_frag in mapper(n_jobs)(fragmenter, mol_list):
        fragments.update(mol_frag)
    return fragments

def average_agg_tanimoto(stock_vecs, gen_vecs,
                         batch_size=5000, agg='max',
                         device='cpu', p=1):
    """
    For each molecule in gen_vecs finds closest molecule in stock_vecs.
    Returns average tanimoto score for between these molecules

    Parameters:
        stock_vecs: numpy array <n_vectors x dim>
        gen_vecs: numpy array <n_vectors' x dim>
        agg: max or mean
        p: power for averaging: (mean x^p)^(1/p)
    """
    assert agg in ['max', 'mean'], "Can aggregate only max or mean"
    agg_tanimoto = np.zeros(len(gen_vecs))
    total = np.zeros(len(gen_vecs))
    for j in range(0, stock_vecs.shape[0], batch_size):
        x_stock = torch.tensor(stock_vecs[j:j + batch_size]).to(device).float()
        for i in range(0, gen_vecs.shape[0], batch_size):
            y_gen = torch.tensor(gen_vecs[i:i + batch_size]).to(device).float()
            y_gen = y_gen.transpose(0, 1)
            tp = torch.mm(x_stock, y_gen)
            jac = (tp / (x_stock.sum(1, keepdim=True) +
                         y_gen.sum(0, keepdim=True) - tp)).cpu().numpy()
            jac[np.isnan(jac)] = 1
            if p != 1:
                jac = jac ** p
            if agg == 'max':
                agg_tanimoto[i:i + y_gen.shape[1]] = np.maximum(
                    agg_tanimoto[i:i + y_gen.shape[1]], jac.max(0))
            elif agg == 'mean':
                agg_tanimoto[i:i + y_gen.shape[1]] += jac.sum(0)
                total[i:i + y_gen.shape[1]] += jac.shape[0]
    if agg == 'mean':
        agg_tanimoto /= total
    if p != 1:
        agg_tanimoto = (agg_tanimoto) ** (1 / p)
    return np.mean(agg_tanimoto)
