"""
Node orderings: the permutation applied to each training graph, which fixes what the positional encoding of the
denoiser refers to (graph/model.py).

A one-shot denoiser predicts every node and edge independently given G_t, so the permutation symmetry of graphs makes
the target p(G_1 | G_t) multimodal (the same graph under n! / |Aut| labellings) and a factorized predictor averages
over those modes. Ordering the nodes by a function of the graph removes them: the data becomes supported on
canonically ordered adjacency matrices. The residual ties between nodes of the same automorphism orbit are harmless,
since permuting them leaves the adjacency matrix unchanged.

What makes an ordering useful is how much a node's position says about where its bonds are, measured as
I(bond class ; |i - j|) on the training set (qm9 + zinc, H(bond) = 0.58 bits per node pair):

    smiles   0.259 bits   canonical SMILES order (molecules only): a canonical DFS, 74% of bonds are (i, i+1)
    fiedler  0.237        sorting by the Fiedler vector: the spectral relaxation of minimum linear arrangement
    wl_dfs   ~0.20        the general-graph analogue of the SMILES order (invariant ranking, then a DFS)
    rcm      0.186        reverse Cuthill-McKee, bandwidth minimizing, the most stable under small edge changes
    bfs      0.142        breadth-first: a node's neighbours are spread over a whole level, not chained
    random   0.001        no ordering (the equivariant baseline, to run with --no-pos_node --no-pos_edge)

The orderings are computed on the binary adjacency (bond orders ignored) and applied once, offline. 'wl_dfs', 'bfs'
and 'fiedler' rank the nodes by Weisfeiler-Lehman colour refinement from the node types, an invariant ranking, and
break the remaining ties by the stored index (itself canonical for molecules). Disconnected graphs are ordered
component by component, largest first.

The sign of the Fiedler vector is not a canonical choice (a single bond change reverses the ordering in ~30% of
molecules, whatever the convention), so no convention is relied on: the edge positional encoding |p_i - p_j| is
invariant to reversing the order, and the node encoding is trained with random reversal (`pos_reverse`). The
skewness rule below only keeps the ordering reproducible.
"""
import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, reverse_cuthill_mckee

ORDERS = ('smiles', 'wl_dfs', 'rcm', 'fiedler', 'bfs', 'random')


def _adj(e, n):
    """(n, n) binary adjacency of an edge list (m, 3) [i, j, bond class]."""
    a = np.zeros((n, n), dtype=np.int64)
    if len(e):
        i, j, _ = np.asarray(e, dtype=np.int64).T
        a[i, j] = 1
        a[j, i] = 1
    return a


def wl_ranks(a, x, rounds=3):
    """Weisfeiler-Lehman colour refinement from the node types: an invariant ranking of the nodes (equal ranks for
    nodes the refinement cannot tell apart, which includes every automorphism orbit)."""
    c = np.asarray(x, dtype=np.int64)
    for _ in range(rounds):
        signatures = [(int(c[i]), tuple(sorted(c[a[i] > 0].tolist()))) for i in range(len(c))]
        lookup = {s: k for k, s in enumerate(sorted(set(signatures)))}
        c = np.array([lookup[s] for s in signatures], dtype=np.int64)
    return c


def _components(a):
    """The connected components as arrays of node indices, largest first then by their smallest node."""
    n_comp, labels = connected_components(csr_matrix(a), directed=False)
    comps = [np.flatnonzero(labels == k) for k in range(n_comp)]
    comps.sort(key=lambda c: (-len(c), int(c[0])))
    return comps


def _fiedler(a):
    """Eigenvector of the second smallest eigenvalue of the Laplacian D - A of a connected component, oriented by
    the sign of its third moment (see the module docstring: reproducibility only, not a canonical orientation)."""
    if len(a) < 2:
        return np.zeros(len(a))
    w, v = np.linalg.eigh(np.diag(a.sum(1).astype(float)) - a)
    v = v[:, 1]
    skew = float((v ** 3).sum())
    if skew < 0 or (skew == 0 and v[np.argmax(np.abs(v))] < 0):
        v = -v
    return v


def _traversal(a, ranks, bfs):
    """Depth- or breadth-first order, starting at the highest-ranked node of each component and visiting the
    neighbours of a node in rank order (ties by index)."""
    order = []
    for comp in _components(a):
        key = lambda v: (int(ranks[v]), int(v))
        root = min(comp.tolist(), key=key)
        seen = {root}
        if bfs:
            order.append(root)
            queue = [root]
            while queue:
                u = queue.pop(0)
                for v in sorted((v for v in np.flatnonzero(a[u]).tolist() if v not in seen), key=key):
                    seen.add(v)
                    order.append(v)
                    queue.append(v)
        else:
            seen, stack = set(), [root]
            while stack:
                u = stack.pop()
                if u in seen:
                    continue
                seen.add(u)
                order.append(u)
                # pushed in reverse order, so the highest-ranked neighbour is visited first
                stack += sorted((v for v in np.flatnonzero(a[u]).tolist() if v not in seen), key=key, reverse=True)
    return np.array(order, dtype=np.int64)


def node_order(x, e, name, rng=None):
    """The permutation to apply to a graph: `order[k]` is the node that becomes node k."""
    n = len(x)
    if name == 'smiles':
        return np.arange(n)
    if name not in ORDERS:
        raise NotImplementedError(f'Unknown node order {name}. Available: {ORDERS}')
    if name == 'random':
        return (rng or np.random.default_rng(0)).permutation(n)
    a = _adj(e, n)
    if name == 'rcm':
        return np.asarray(reverse_cuthill_mckee(csr_matrix(a), symmetric_mode=True), dtype=np.int64)
    ranks = wl_ranks(a, x)
    if name == 'fiedler':
        order = []
        for comp in _components(a):
            v = _fiedler(a[np.ix_(comp, comp)])
            order.append(comp[np.lexsort((comp, ranks[comp], np.round(v, 9)))])
        return np.concatenate(order) if order else np.arange(n)
    return _traversal(a, ranks, bfs=name == 'bfs')


def permute(x, e, order):
    """A graph (node classes (n,), edges (m, 3) with i < j) relabelled by `order`."""
    order = torch.as_tensor(np.asarray(order), dtype=torch.long)
    position = torch.empty_like(order)
    position[order] = torch.arange(len(order))
    if not len(e):
        return x[order], e
    i, j, t = e.long().T
    i, j = position[i], position[j]
    edges = torch.stack((torch.minimum(i, j), torch.maximum(i, j), t), dim=-1)
    return x[order], edges.to(e.dtype)


def reorder(graphs, name, seed=0):
    """Applies `name` to a list of (node classes, edges) graphs."""
    if name == 'smiles':
        return graphs
    rng = np.random.default_rng(seed)
    return [permute(x, e, node_order(x, e, name, rng)) for x, e in graphs]
