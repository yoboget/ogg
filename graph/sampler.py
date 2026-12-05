"""
Graph generation with a trained denoiser (ModeFlowGraph/sample.py, restricted to three samplers). The number of nodes
of each graph is drawn from the training distribution; the time grid is t_k = k / T, k = 0, ..., T, and each step goes
from t = t_k to u = t_{k+1}.

    'sid'          simple iterative denoising (both priors): predict G_1 from G_t, draw it, and noise it again at u.
    'diffusion'    ancestral sampling of the discrete diffusion ('marginal' prior):
                   G_u ~ sum_{G_1} q(G_u | G_t, G_1) p(G_1 | G_t).
    'quantile_map' deterministic transport along the Dirichlet path ('dirichlet' prior):
                   z_u = sum_i p(z_1 = i | G_t) T_i(z_t) (graph/noising.py).

At the last step each element is drawn from the prediction p(z_1 | G_t), or set to its most likely class with
greedy_last_step. temperature tau: p(z_1 | G_t) -> p(z_1 | G_t)^(1 / tau), renormalized.
"""
import torch
from torch.distributions.categorical import Categorical

from graph.noising import (BetaQuantileTable, argmax_edges, argmax_nodes, get_edge_mask, quantile_map, sample_edges,
                           sample_nodes, symmetrize_upper)

SAMPLERS = {'marginal': ('sid', 'diffusion'), 'dirichlet': ('sid', 'quantile_map')}


class Sampler:
    def __init__(self, noiser, model_input, num_nodes_distribution, n_node_types, n_edge_types, batch_size, device,
                 greedy_last_step=True, temperature=1.):
        assert temperature > 0, f'The sampling temperature must be positive, got {temperature}'
        self.noiser, self.model_input, self.T = noiser, model_input, noiser.T
        self.num_nodes_distribution = num_nodes_distribution.to(device)
        self.max_num_nodes = len(num_nodes_distribution) - 1
        self.n_node_types, self.n_edge_types = n_node_types, n_edge_types
        self.batch_size, self.device = batch_size, device
        self.greedy_last_step, self.temperature = greedy_last_step, temperature
        self.tables = None      # quantile tables, built on the first 'quantile_map' call
        self.model = None

    @torch.no_grad()
    def __call__(self, n_samples, model, method):
        """
        Returns x (n_samples, n) node classes, a (n_samples, n, n) edge classes, node_mask (n_samples, n) and
        invalid (n_samples,) bool: graphs whose state became NaN / infinite (to count as invalid).
        """
        if method not in SAMPLERS[self.noiser.prior]:
            raise NotImplementedError(f"Sampler {method} with the '{self.noiser.prior}' prior. "
                                      f'Available: {SAMPLERS[self.noiser.prior]}')
        sample = {'sid': self.sample_sid, 'diffusion': self.sample_diffusion,
                  'quantile_map': self.sample_quantile_map}[method]
        was_training = model.training
        self.model = model.eval()
        xs, as_, masks, invalid = [], [], [], []
        for start in range(0, n_samples, self.batch_size):
            node_mask = self.sample_node_mask(min(self.batch_size, n_samples - start))
            x, a, bad = sample(node_mask)
            xs.append(x.argmax(-1) * node_mask)
            as_.append(a.argmax(-1) * get_edge_mask(node_mask))
            masks.append(node_mask)
            invalid.append(bad)
        model.train(was_training)
        invalid = torch.cat(invalid).cpu()
        if invalid.any():
            print(f'WARNING: {int(invalid.sum())} / {n_samples} graphs with a NaN / infinite state ({method})')
        return torch.cat(xs), torch.cat(as_), torch.cat(masks), invalid

    def sample_node_mask(self, n_graphs):
        """The number of nodes of each graph is drawn from the training distribution; its nodes are the first ones."""
        n_nodes = Categorical(probs=self.num_nodes_distribution).sample((n_graphs,))
        return torch.arange(int(n_nodes.max()), device=self.device).unsqueeze(0) < n_nodes.unsqueeze(1)

    def predict(self, x_t, a_t, node_mask, t):
        """p(z_1 | G_t) of the nodes and the edges, tempered."""
        t = torch.full((node_mask.size(0),), float(t), device=self.device)
        x_logits, a_logits = self.model(*self.model_input(x_t, a_t, node_mask, t), node_mask)
        return (x_logits / self.temperature).softmax(-1), (a_logits / self.temperature).softmax(-1)

    def draw(self, p_x, p_a, node_mask, last):
        if last and self.greedy_last_step:
            return argmax_nodes(p_x, node_mask), argmax_edges(p_a, get_edge_mask(node_mask))
        return sample_nodes(p_x, node_mask), sample_edges(p_a, get_edge_mask(node_mask))

    def no_nan(self, node_mask):
        return torch.zeros(node_mask.size(0), dtype=torch.bool, device=node_mask.device)

    def sample_sid(self, node_mask):
        x_t, a_t = self.noiser.sample_prior(node_mask, self.n_node_types, self.n_edge_types)
        for k in range(self.T):
            x_1, a_1 = self.draw(*self.predict(x_t, a_t, node_mask, k / self.T), node_mask, last=k == self.T - 1)
            if k < self.T - 1:
                x_t, a_t = self.noiser(x_1, a_1, node_mask, torch.tensor((k + 1) / self.T))
        return x_1, a_1, self.no_nan(node_mask)

    def sample_diffusion(self, node_mask):
        x_t, a_t = self.noiser.sample_prior(node_mask, self.n_node_types, self.n_edge_types)
        for k in range(self.T):
            p_x1, p_a1 = self.predict(x_t, a_t, node_mask, k / self.T)
            alpha_t, alpha_u = (float(self.noiser.get_alpha_bar(s / self.T)) for s in (k, k + 1))
            p_xu = self.posterior(x_t, p_x1, alpha_t, alpha_u, 'node')
            p_au = self.posterior(a_t, p_a1, alpha_t, alpha_u, 'edge')
            x_t, a_t = self.draw(p_xu, p_au, node_mask, last=k == self.T - 1)
        return x_t, a_t, self.no_nan(node_mask)

    def posterior(self, z_t, p_z1, alpha_t, alpha_u, kind):
        """
        p(z_u | z_t) = sum_{z_1} q(z_u | z_t, z_1) p(z_1 | G_t), with q(z_u | z_t, z_1) = q(z_t | z_u) q(z_u | z_1) /
        q(z_t | z_1). At the last step (alpha_u = 1), this is p(z_1 | G_t).
        """
        Q_tu = self.noiser.transition(alpha_t / alpha_u, kind).to(z_t)   # Q_tu[i, j] = q(z_t = j | z_u = i)
        Q_u = self.noiser.transition(alpha_u, kind).to(z_t)              # Q_u[i, j] = q(z_u = j | z_1 = i)
        Q_t = self.noiser.transition(alpha_t, kind).to(z_t)              # Q_t[i, j] = q(z_t = j | z_1 = i)
        q_zt_given_zu = (z_t @ Q_tu.T).unsqueeze(-2)                    # (..., 1, k_u)
        q_zt_given_z1 = (z_t @ Q_t.T).unsqueeze(-1).clamp_min(1e-6)     # (..., k_1, 1)
        p_zu = (p_z1.unsqueeze(-1) * q_zt_given_zu * Q_u / q_zt_given_z1).sum(-2)
        p_zu[p_zu.sum(-1) == 0] = 1e-5                                    # padding
        return p_zu / p_zu.sum(-1, keepdim=True)

    def sample_quantile_map(self, node_mask):
        if self.tables is None:
            self.tables = (BetaQuantileTable(self.noiser, self.n_node_types, device=self.device),
                           BetaQuantileTable(self.noiser, self.n_edge_types, device=self.device))
        node_table, edge_table = self.tables
        adj_mask = get_edge_mask(node_mask)
        x_t, a_t = self.noiser.sample_prior(node_mask, self.n_node_types, self.n_edge_types)
        nan = self.no_nan(node_mask)
        for k in range(self.T):
            p_x1, p_a1 = self.predict(x_t, a_t, node_mask, k / self.T)
            nan |= (~torch.isfinite(p_x1).all(-1) & node_mask).any(1)
            nan |= (~torch.isfinite(p_a1).all(-1) & adj_mask).flatten(1).any(1)
            if k == self.T - 1:
                x_1, a_1 = self.draw(finite(p_x1), finite(p_a1), node_mask, last=True)
                return x_1, a_1, nan
            x_t = quantile_map(x_t, p_x1, node_table, k) * node_mask.unsqueeze(-1)
            a_t = symmetrize_upper(quantile_map(a_t, p_a1, edge_table, k)) * adj_mask.unsqueeze(-1)


def finite(p):
    """Rows of p with a NaN / infinite value replaced by the uniform distribution (their graphs are flagged invalid)."""
    ok = torch.isfinite(p).all(-1, keepdim=True)
    return torch.where(ok, p, torch.full_like(p, 1. / p.size(-1)))
