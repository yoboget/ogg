"""
Denoiser p(G_1 | G_t) over dense molecular graphs: the 'GPS' DenseGNN of ModeFlowGraph (models/models.py and
models/nn.py, layer norm, single mode), with a positional encoding of the nodes.

Positional encoding: the nodes are ordered by `model.order` (graph/data.py, graph/order.py). Node i of a graph with n
nodes has the relative position
    p_i = 1 - 2 i / (n - 1)    (the first node 1, the last -1, evenly spaced; p = 1 for a single node),
and the denoiser is given, each with the Fourier features sin(pi 2^j .), cos(pi 2^j .), j = 0, ..., pos_freqs - 1:
    pos_node: p_i, appended to the node input,
    pos_edge: d_ij = |p_i - p_j|, appended to the edge input.
At sampling, n is drawn first, so the positions of the generated nodes are known.

Almost all of what the position says about a graph is in d_ij (on qm9 + zinc, I(bond class ; |i - j|) is 0.24 - 0.26
bits per node pair, against 0.02 - 0.05 bits of I(node type ; p_i) per node), and d_ij is invariant to reversing the
order, p -> -p. The node encoding is not, and for the orderings whose direction is not canonical ('fiedler' above all,
reversed by a single edge change in ~30% of molecules) that direction is noise: `pos_reverse` therefore flips the sign
of p on half the training graphs, so that the denoiser cannot rely on it. Validation and sampling use p unflipped.

Input (ModelInput, as ModeFlowGraph/utils/model_input.py):
    'state':      the noisy state (one-hot classes or points on the simplex) and the noise level (two node features),
    'sufficient': the sufficient statistics phi(z_t, t) of every node and edge (graph/noising.py), no time input:
                  the same denoiser works for any noising process.
plus the extra features of the noisy graph: the graph size n / max_num_nodes and, when `rrwp` is on, the RRWP (random
walk probabilities, rrwp_k steps) of its soft adjacency, computed from the state ('state') or from the single-element
posterior
p(z_1 | z_t) ∝ m phi ('sufficient').
"""
import math

import torch
import torch.nn as nn

from graph.noising import get_edge_mask, sufficient_stat

INPUTS = ('state', 'sufficient')


def relative_position(node_mask):
    """(bs, n): p_i = 1 - 2 i / (n - 1), the first node 1 and the last -1 (1 for a single node)."""
    n = node_mask.sum(1, keepdim=True).float()
    i = torch.arange(node_mask.size(1), device=node_mask.device).float().unsqueeze(0)
    return 1 - 2 * i / (n - 1).clamp_min(1)


def _fourier(v, n_freqs):
    """(..., 1 + 2 n_freqs): v and its Fourier features sin / cos(pi 2^j v)."""
    v = v.unsqueeze(-1)
    freqs = math.pi * 2. ** torch.arange(n_freqs, device=v.device).float()
    return torch.cat((v, torch.sin(v * freqs), torch.cos(v * freqs)), dim=-1)


def node_positional_encoding(node_mask, n_freqs, reverse=None):
    """(bs, n, 1 + 2 n_freqs) from p_i, zeros on the padding. reverse: (bs,) bool, the graphs whose order is
    flipped (p -> -p, the encoding of the reversed node order)."""
    p = relative_position(node_mask)
    if reverse is not None:
        p = torch.where(reverse.view(-1, 1), -p, p)
    return _fourier(p, n_freqs) * node_mask.unsqueeze(-1)


def edge_positional_encoding(node_mask, n_freqs):
    """(bs, n, n, 1 + 2 n_freqs) from d_ij = |p_i - p_j|, zeros off the node pairs. Unchanged by reversing the
    order, so it needs no `reverse` and gives no direction away."""
    p = relative_position(node_mask)
    d = (p.unsqueeze(1) - p.unsqueeze(2)).abs()
    return _fourier(d, n_freqs) * get_edge_mask(node_mask).unsqueeze(-1)


def rrwp(adj, k):
    """(bs, n, n, k) random walk probabilities of the steps 0, ..., k - 1 of the (soft) adjacency (bs, n, n)."""
    deg = adj.sum(-1)
    # nodes of degree < 1e-15 (soft adjacency: almost surely isolated) are isolated: 1 / d would overflow
    inv = torch.where(deg > 1e-15, 1 / deg.clamp_min(1e-15), torch.zeros_like(deg))
    walk = inv.unsqueeze(-1) * adj
    out = [torch.eye(adj.size(-1), device=adj.device).expand_as(adj)]
    for _ in range(k - 1):
        out.append(out[-1] @ walk)
    return torch.stack(out, -1)


class ModelInput:
    def __init__(self, noiser, input_type, node_marginals, edge_marginals, max_num_nodes, rrwp=True, rrwp_k=5):
        if input_type not in INPUTS:
            raise NotImplementedError(f'Unknown model input {input_type}. Available: {INPUTS}')
        self.noiser, self.input_type = noiser, input_type
        self.node_marginals, self.edge_marginals = node_marginals, edge_marginals
        self.max_num_nodes = max_num_nodes
        self.rrwp, self.rrwp_k = rrwp, rrwp_k

    @staticmethod
    def sizes(n_node_types, n_edge_types, input_type, rrwp=True, rrwp_k=5):
        """Node and edge input sizes (without the positional encoding). The node input always carries the graph size,
        and both carry the rrwp_k random walk features when `rrwp` is on."""
        time = 2 if input_type == 'state' else 0
        walks = rrwp_k if rrwp else 0
        return n_node_types + time + 1 + walks, n_edge_types + walks

    def __call__(self, x_t, a_t, node_mask, t):
        adj_mask = get_edge_mask(node_mask)
        if self.input_type == 'state':
            level = self.noiser.time_feature(t).to(x_t.device).view(-1, 1, 1).expand(*x_t.shape[:2], 1)
            x_in = torch.cat((x_t, level, 1 - level), dim=-1)
            a_in, soft_a = a_t, a_t
        else:
            x_in = sufficient_stat(self.noiser, x_t, t, 'node', node_mask)
            a_in = sufficient_stat(self.noiser, a_t, t, 'edge', adj_mask)
            soft_a = a_in * self.edge_marginals.to(a_in.device)
            soft_a = soft_a / soft_a.sum(-1, keepdim=True).clamp_min(1e-30) * adj_mask.unsqueeze(-1)
        size = (node_mask.sum(1).float() / self.max_num_nodes).view(-1, 1, 1).expand(*x_t.shape[:2], 1)
        x_extra, a_extra = [x_in, size], [a_in]
        if self.rrwp:
            walks = rrwp(soft_a[..., 1:].sum(-1), self.rrwp_k)
            diag = torch.arange(x_t.size(1), device=x_t.device)
            x_extra.append(walks[:, diag, diag])     # the k-step return probabilities of each node
            a_extra.append(walks)
        x_in = torch.cat(x_extra, dim=-1) * node_mask.unsqueeze(-1)
        a_in = torch.cat(a_extra, dim=-1) * adj_mask.unsqueeze(-1)
        return x_in, a_in


class Mlp(nn.Module):
    def __init__(self, in_, out_, hidden):
        super().__init__()
        layers = [nn.Linear(in_, hidden[0]), nn.ReLU()]
        for h_in, h_out in zip(hidden[:-1], hidden[1:]):
            layers += [nn.Linear(h_in, h_out), nn.ReLU()]
        self.layers = nn.Sequential(*layers, nn.Linear(hidden[-1], out_))

    def forward(self, x):
        return self.layers(x)


class DenseLayer(nn.Module):
    """Message passing on the complete graph with edge features (ModeFlowGraph's DenseLayer2, layer norm)."""

    def __init__(self, nhf, mlp_n_layers, fact):
        super().__init__()
        nef = nhf // fact
        self.w_source, self.w_target, self.w_edge = nn.Linear(nhf, nef), nn.Linear(nhf, nef), nn.Linear(nef, nef)
        self.mlp_a = Mlp(nef, nef, [nef] * (mlp_n_layers - 1))
        self.mlp_x = Mlp(nef, nhf, [nhf] * (mlp_n_layers - 1))
        self.mlp_node = Mlp(nhf, nhf, [nhf] * (mlp_n_layers - 1))
        self.edge_norm, self.node_norm, self.node_norm2 = nn.LayerNorm(nef), nn.LayerNorm(nhf), nn.LayerNorm(nhf)

    def forward(self, x, a, node_mask):
        h = torch.relu(self.w_source(x).unsqueeze(1) + self.w_target(x).unsqueeze(2) + self.w_edge(a))
        a = self.mlp_a(h)
        messages = self.mlp_x(h) * get_edge_mask(node_mask).unsqueeze(-1)
        x_new = self.mlp_node(self.node_norm(messages.sum(2) + x))
        return self.node_norm2(x_new + x), self.edge_norm(a)


class GraphDenoiser(nn.Module):
    def __init__(self, nnf_in, nef_in, n_node_types, n_edge_types, nhf=64, n_layers=5, mlp_n_layers=3,
                 edge_node_ratio=1, n_heads=16, pos_enc=True, pos_node=True, pos_edge=True, pos_freqs=6):
        super().__init__()
        # pos_enc is the master switch of both encodings
        self.pos_node, self.pos_edge = pos_enc and pos_node, pos_enc and pos_edge
        self.pos_freqs = pos_freqs
        if self.pos_node:
            nnf_in += 1 + 2 * pos_freqs
        if self.pos_edge:
            nef_in += 1 + 2 * pos_freqs
        nef = nhf // edge_node_ratio
        self.linear_in_x = nn.Sequential(nn.Linear(nnf_in, nhf), nn.ReLU(), nn.Linear(nhf, nhf))
        self.linear_in_e = nn.Linear(nef_in, nef)
        self.layers = nn.ModuleList([DenseLayer(nhf, mlp_n_layers, edge_node_ratio) for _ in range(n_layers)])
        self.attention = nn.ModuleList([nn.MultiheadAttention(nhf, n_heads, batch_first=True)
                                        for _ in range(n_layers)])
        self.node_norm = nn.LayerNorm(nhf)
        self.linear_out_x = nn.Sequential(nn.Linear(nhf, nhf), nn.ReLU(), nn.Linear(nhf, n_node_types))
        self.linear_out_e = nn.Linear(nef, n_edge_types)

    def forward(self, x, a, node_mask, reverse=None):
        """x (bs, n, nnf_in), a (bs, n, n, nef_in) -> node logits (bs, n, dx), symmetric edge logits (bs, n, n, de).
        reverse: (bs,) bool, the graphs whose node encoding is flipped (reversal augmentation)."""
        if self.pos_node:
            x = torch.cat((x, node_positional_encoding(node_mask, self.pos_freqs, reverse)), dim=-1)
        if self.pos_edge:
            a = torch.cat((a, edge_positional_encoding(node_mask, self.pos_freqs)), dim=-1)
        x, a = self.linear_in_x(x), self.linear_in_e(a)
        for layer, attention in zip(self.layers, self.attention):
            x_new, a_new = layer(x, a, node_mask)
            x, a = x + x_new, a + a_new
            x = x + attention(x, x, x, key_padding_mask=~node_mask, need_weights=False)[0]
            x = self.node_norm(x)
        a = self.linear_out_e(a)
        return self.linear_out_x(x), (a + a.transpose(1, 2)) * 0.5
