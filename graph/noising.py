"""
Forward (noising) processes on dense graphs, ported from ModeFlowGraph/utils/noising.py (priors 'marginal' and
'dirichlet', without the masking prior and the Beta clock).

Graphs are dense one-hot tensors (or points on the simplex for 'dirichlet'):
    x: (bs, n, dx) nodes, a: (bs, n, n, de) edges (class 0: no edge), node_mask: (bs, n), adj_mask: (bs, n, n).
Time runs from t = 0 (pure noise, the prior) to t = 1 (data); every node and edge is noised independently, edges on
the upper triangle and mirrored. All the methods take the time t (scalar or (bs,)).

'marginal' (NoiserMarginal), discrete: z_t ~ alpha_bar(t) z_1 + (1 - alpha_bar(t)) m, with m the class marginals of
the training set and the schedule 'cosine' alpha_bar(t) = cos(pi (1 - t) / 2)^c (c = schedule_c) or 'linear' t.

'dirichlet' (NoiserDirichlet), continuous: z_t | z_1 = i ~ Dir(b(t) + (a(t) - b(t)) e_i), with
    'cosine':  a = 1 + alpha(t), b = 1, alpha(t) = -scale log(1 - t)   (uniform at t = 0, -> e_i as t -> 1),
    'linear':  a = 1 + alpha(t), b = 1, alpha(t) = scale t             (Dirichlet flow matching, alpha_max = 1 + scale),
    'sparse':  a = 1, b = (1 - t)^scale                                 (uniform at t = 0, exactly e_i at t = 1).
In all cases log q(z_t | z_1 = i) = alpha(t) log z_i + const, alpha = a - b (get_concentration).
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import betaincinv
from torch.distributions.categorical import Categorical
from torch.distributions.dirichlet import Dirichlet

PRIORS = ('marginal', 'dirichlet')
SCHEDULES = {'marginal': ('cosine', 'linear'), 'dirichlet': ('cosine', 'linear', 'sparse')}


def get_edge_mask(node_mask):
    """(bs, n, n) pairs of distinct existing nodes."""
    eye = torch.eye(node_mask.size(1), dtype=torch.bool, device=node_mask.device)
    return node_mask.unsqueeze(1) & node_mask.unsqueeze(2) & ~eye


def expand_time(t, z):
    """t (scalar or (bs,)) broadcastable against z (bs, ...)."""
    t = torch.as_tensor(t, dtype=z.dtype, device=z.device)
    return t.view(-1, *[1] * (z.ndim - 1)) if t.ndim == 1 else t


def symmetrize_upper(a):
    """(bs, n, n, k): keeps the strict upper triangle and mirrors it."""
    a = a.permute(0, 3, 1, 2).triu(1)
    return (a + a.transpose(-1, -2)).permute(0, 2, 3, 1)


def sample_nodes(probs, node_mask):
    """One-hot samples of probs (bs, n, k) for the existing nodes, zeros elsewhere."""
    idx = torch.zeros(probs.shape[:-1], dtype=torch.long, device=probs.device)
    idx[node_mask] = Categorical(probs=probs[node_mask]).sample()
    return F.one_hot(idx, probs.size(-1)).float() * node_mask.unsqueeze(-1)


def sample_edges(probs, adj_mask):
    """Symmetric one-hot samples of probs (bs, n, n, k): the upper triangle is sampled and mirrored."""
    idx = torch.zeros(probs.shape[:-1], dtype=torch.long, device=probs.device)
    idx[adj_mask] = Categorical(probs=probs[adj_mask]).sample()
    idx = idx.triu(1)
    return F.one_hot(idx + idx.transpose(1, 2), probs.size(-1)).float() * adj_mask.unsqueeze(-1)


def argmax_nodes(probs, node_mask):
    return F.one_hot(probs.argmax(-1), probs.size(-1)).float() * node_mask.unsqueeze(-1)


def argmax_edges(probs, adj_mask):
    idx = probs.argmax(-1).triu(1)
    return F.one_hot(idx + idx.transpose(1, 2), probs.size(-1)).float() * adj_mask.unsqueeze(-1)


class NoiserMarginal:
    prior = 'marginal'

    def __init__(self, T, node_marginals, edge_marginals, schedule='cosine', schedule_c=2.):
        if schedule not in SCHEDULES['marginal']:
            raise NotImplementedError(f"Schedule {schedule} for 'marginal'. Available: {SCHEDULES['marginal']}")
        self.T, self.schedule, self.schedule_c = T, schedule, schedule_c
        self.node_prior, self.edge_prior = node_marginals, edge_marginals

    def get_alpha_bar(self, t):
        """Probability that an element is clean at time t."""
        t = torch.as_tensor(t, dtype=torch.float)
        if self.schedule == 'linear':
            return t.clamp(0, 1)
        # clamp: cos(pi / 2) is slightly negative in float, NaN for a non-integer c
        return torch.cos(0.5 * np.pi * (1 - t)).clamp(min=0) ** self.schedule_c

    def time_feature(self, t):
        """Noise level given to a denoiser with the input 'state': alpha_bar(t)."""
        return self.get_alpha_bar(t)

    def __call__(self, x, a, node_mask, t):
        """G_t ~ q(G_t | G_1): one-hot x (bs, n, dx), a (bs, n, n, de)."""
        alpha_bar = self.get_alpha_bar(t).to(x.device)
        p_x = expand_time(alpha_bar, x) * x + (1 - expand_time(alpha_bar, x)) * self.node_prior.to(x.device)
        p_a = expand_time(alpha_bar, a) * a + (1 - expand_time(alpha_bar, a)) * self.edge_prior.to(a.device)
        return sample_nodes(p_x, node_mask), sample_edges(p_a, get_edge_mask(node_mask))

    def sample_prior(self, node_mask, n_node_types, n_edge_types):
        bs, n = node_mask.shape
        x = sample_nodes(self.node_prior.to(node_mask.device).expand(bs, n, -1), node_mask)
        a = sample_edges(self.edge_prior.to(node_mask.device).expand(bs, n, n, -1), get_edge_mask(node_mask))
        return x, a

    def log_likelihood(self, z_t, t, kind):
        """log q(z_t | z_1 = b) for every class b: log(alpha_bar delta(z_t, b) + (1 - alpha_bar) m(z_t))."""
        prior = (self.node_prior if kind == 'node' else self.edge_prior).to(z_t.device)
        alpha_bar = expand_time(self.get_alpha_bar(t), z_t)
        m_zt = (z_t * prior).sum(-1, keepdim=True)
        return torch.log((alpha_bar * z_t + (1 - alpha_bar) * m_zt).clamp_min(1e-20))

    def transition(self, alpha, kind):
        """Q(alpha) = alpha I + (1 - alpha) 1 m^T: q(z_s | z_1) = Q(alpha_bar(s)), q(z_s | z_u) = Q(alpha_bar(s) /
        alpha_bar(u)) for s <= u. Rows: from, columns: to."""
        prior = self.node_prior if kind == 'node' else self.edge_prior
        alpha = float(alpha)
        return alpha * torch.eye(len(prior)) + (1 - alpha) * prior.expand(len(prior), -1)


class NoiserDirichlet:
    prior = 'dirichlet'

    def __init__(self, T, scale=3., schedule='cosine'):
        if schedule not in SCHEDULES['dirichlet']:
            raise NotImplementedError(f"Schedule {schedule} for 'dirichlet'. Available: {SCHEDULES['dirichlet']}")
        self.T, self.scale, self.schedule = T, scale, schedule

    def get_concentration(self, t):
        """alpha(t) = a(t) - b(t), the coefficient of log q(z_t | z_1 = i) = alpha(t) log z_i + const."""
        if self.schedule == 'linear':
            return self.scale * t
        if self.schedule == 'sparse':
            return 1 - (1 - t).clamp_min(0) ** self.scale
        return -self.scale * torch.log1p(-t)

    def get_dirichlet_params(self, t):
        """(a(t), b(t)): concentration a on the data class, b on the others."""
        if self.schedule == 'sparse':
            b = (1 - t).clamp_min(0) ** self.scale
            return torch.ones_like(b), b
        return 1 + self.get_concentration(t), torch.ones_like(t)

    def time_feature(self, t):
        """Noise level given to a denoiser with the input 'state': t."""
        return torch.as_tensor(t, dtype=torch.float)

    def _concentrations(self, z1, t):
        """b + (a - b) z_1 for one-hot z_1 (bs, ..., k); padding rows (z_1 = 0) get 1 and b is kept > 0 ('sparse'
        at t -> 1), so that the Dirichlet is always defined."""
        a, b = self.get_dirichlet_params(t)
        shape = (-1,) + (1,) * (z1.ndim - 1)
        a, b = a.view(shape), b.clamp_min(1e-20).view(shape)
        conc = b + (a - b) * z1
        return torch.where(z1.sum(-1, keepdim=True) > 0, conc, torch.ones_like(conc))

    def __call__(self, x, a, node_mask, t):
        """G_t ~ q(G_t | G_1): points on the simplex, zeros on the padding."""
        t = torch.as_tensor(t, dtype=torch.float, device=a.device).expand(a.size(0))
        x = Dirichlet(self._concentrations(x, t)).sample() * node_mask.unsqueeze(-1)
        a = symmetrize_upper(Dirichlet(self._concentrations(a, t)).sample())
        return x, a * get_edge_mask(node_mask).unsqueeze(-1)

    def sample_prior(self, node_mask, n_node_types, n_edge_types):
        """G_0: every node and edge uniform on the simplex."""
        bs, n = node_mask.shape
        x = Dirichlet(torch.ones(bs, n, n_node_types, device=node_mask.device)).sample()
        a = symmetrize_upper(Dirichlet(torch.ones(bs, n, n, n_edge_types, device=node_mask.device)).sample())
        return x * node_mask.unsqueeze(-1), a * get_edge_mask(node_mask).unsqueeze(-1)

    def log_likelihood(self, z_t, t, kind=None):
        """log q(z_t | z_1 = b) = alpha(t) log z_{t,b} + const for every class b."""
        return self.get_concentration(expand_time(t, z_t)) * z_t.clamp_min(1e-30).log()


def get_noiser(prior, T, node_marginals, edge_marginals, schedule='cosine', schedule_c=2., dirichlet_scale=3.):
    if prior == 'marginal':
        return NoiserMarginal(T, node_marginals, edge_marginals, schedule, schedule_c)
    if prior == 'dirichlet':
        return NoiserDirichlet(T, dirichlet_scale, schedule)
    raise NotImplementedError(f'Unknown prior {prior}. Available: {PRIORS}')


def sufficient_stat(noiser, z_t, t, kind, mask):
    """phi(z_t, t)_b ∝ q(z_t | z_1 = b), normalized over the classes b (zeros on padding). p(G_1 | G_t) depends on
    G_t only through the phi's of its elements, whatever the noising process and the time.
        'marginal':  r e_c + (1 - r) u, c the observed class, r = alpha_bar / (alpha_bar + k (1 - alpha_bar) m_c),
        'dirichlet': softmax(alpha(t) log z_t)."""
    return noiser.log_likelihood(z_t, t, kind).softmax(-1) * mask.unsqueeze(-1)


# ---------------------------------------------------------------------------------------------------------------------
# Quantile map of the Dirichlet path (the 'cdf_trick' of Dirichlet flow matching)
# ---------------------------------------------------------------------------------------------------------------------

LOGIT_MAX = 700.     # |logit| bound of the quantile tables (float64 exponent range)


def beta_logit_quantiles(p, q, v):
    """
    logit F^{-1}(u) of Beta(p, q) at the levels u = sigmoid(v) (v increasing), accurate at both ends (log x from
    betaincinv(p, q, u) when x < 1/2, log(1 - x) from betaincinv(q, p, 1 - u) otherwise). Where betaincinv fails or
    underflows, the tails are extrapolated linearly in v (logit x ~ (v + c) / p as u -> 0, (v + c') / q as u -> 1).
    Clipped to [-LOGIT_MAX, LOGIT_MAX] and made non-decreasing.
    """
    with np.errstate(divide='ignore', under='ignore', invalid='ignore', over='ignore'):
        u, u_c = 1 / (1 + np.exp(-v)), 1 / (1 + np.exp(v))
        x = betaincinv(p, q, u)
        w = betaincinv(q, p, u_c)
        log_x = np.where(x < 0.5, np.log(x), np.log1p(-w))
        log_w = np.where(w < 0.5, np.log(w), np.log1p(-x))
        logit = log_x - log_w
    valid = np.isfinite(logit)
    assert valid.sum() >= 4, (p, q)
    idx = np.flatnonzero(valid)
    lo, hi = idx[:2], idx[-2:]
    left, right = np.arange(len(v)) < idx[0], np.arange(len(v)) > idx[-1]
    slope_lo = (logit[lo[1]] - logit[lo[0]]) / (v[lo[1]] - v[lo[0]])
    slope_hi = (logit[hi[1]] - logit[hi[0]]) / (v[hi[1]] - v[hi[0]])
    logit = np.where(left, logit[lo[0]] + (v - v[lo[0]]) * slope_lo, logit)
    logit = np.where(right, logit[hi[1]] + (v - v[hi[1]]) * slope_hi, logit)
    inside = ~np.isfinite(logit)
    if inside.any():
        logit[inside] = np.interp(v[inside], v[~inside], logit[~inside])
    return np.maximum.accumulate(np.clip(logit, -LOGIT_MAX, LOGIT_MAX))


class BetaQuantileTable:
    """
    CDF / inverse CDF of the Beta marginals of the Dirichlet path on the sampling grid t_s = s / T, s = 0, ..., T - 1.
    With z_t | z_1 = i ~ Dir(b_s + (a_s - b_s) e_i):
        family 0: z_i ~ Beta(a_s, (k - 1) b_s), what the quantile map transports;
        family r = 1, ..., k - 2 ('sparse' only, b varies): the stick-breaking fractions of the other coordinates
                  y = z_{-i} / (1 - z_i) ~ Dir(b_s, ..., b_s), Beta(b_s, r b_s).
    Both variables are logits (logit x as a function of logit u, on a sinh-spaced grid), so that values within 1e-300
    of 0 or 1 are resolved; piecewise-linear interpolation, extrapolated linearly beyond. float64.
    """

    def __init__(self, noiser, k, n_grid=4096, v_max=LOGIT_MAX, sinh_rate=13., device='cpu'):
        t = torch.arange(noiser.T, dtype=torch.float64) / noiser.T
        a, b = (v.numpy() for v in noiser.get_dirichlet_params(t))
        b = np.maximum(b, 1e-300)
        u = v_max * np.sinh(sinh_rate * np.linspace(-1., 1., n_grid)) / np.sinh(sinh_rate)
        self.sticks = bool(np.any(b != 1.)) and k > 2
        families = [(a, (k - 1) * b)] + ([(b, r * b) for r in range(1, k - 1)] if self.sticks else [])
        logit = np.stack([np.stack([beta_logit_quantiles(p, q, u) for p, q in zip(ps, qs)]) for ps, qs in families])
        assert np.isfinite(logit).all()
        self.u = torch.as_tensor(u, device=device)
        self.logit = torch.as_tensor(logit, device=device)      # (families, T, grid)

    @staticmethod
    def _interp(q, xs, ys):
        right = torch.searchsorted(xs, q.contiguous(), right=True).clamp(1, xs.numel() - 1)
        x_l, x_r, y_l, y_r = xs[right - 1], xs[right], ys[right - 1], ys[right]
        dx = x_r - x_l
        slope = torch.where(dx > 0, (y_r - y_l) / dx.clamp_min(1e-300), torch.zeros_like(dx))
        return y_l + (q - x_l) * slope

    def transport(self, logit, s, family=0):
        """Quantile map from t_s to t_{s+1} in logit space: logit F_{s+1}^{-1}(F_s(x))."""
        level = self._interp(logit, self.logit[family, s], self.u)
        return self._interp(level, self.u, self.logit[family, s + 1]).clamp(-LOGIT_MAX, LOGIT_MAX)


def _log(x):
    return x.clamp_min(1e-300).log()


def _stick_map(y, table, s):
    """Maps y ~ Dir(b_s, ..., b_s) (..., m) onto Dir(b_{s+1}, ...) through its stick-breaking fractions
    v_l = y_l / (y_l + ... + y_m) ~ Beta(b, (m - l) b), each moved by its quantile map."""
    m = y.size(-1)
    suffix = y.flip(-1).cumsum(-1).flip(-1)
    out = torch.zeros_like(y)
    rest = torch.ones_like(y[..., 0])
    for l in range(m - 1):
        logit_next = table.transport(_log(y[..., l]) - _log(suffix[..., l + 1]), s, m - 1 - l)
        out[..., l] = rest * torch.sigmoid(logit_next)
        rest = rest * torch.sigmoid(-logit_next)
    out[..., m - 1] = rest
    return out


def quantile_map(z_t, p_z1, table, s):
    """
    Deterministic step of the Dirichlet path from t_s to t_{s+1}: z_u = sum_i p(z_1 = i | G_t) T_i(z_t), where T_i maps
    Dir(b_s + (a_s - b_s) e_i) exactly onto the same law at t_{s+1}: T_i(z)_i = F_{s+1}^{-1}(F_s(z_i)) and
    T_i(z)_{-i} = (1 - T_i(z)_i) S(y), y = z_{-i} / (1 - z_i), S the identity when b = 1 and the stick-breaking quantile
    maps otherwise ('sparse'). Computed in logit space, 1 - z_i as the sum of the other coordinates.
    z_t, p_z1: (..., k). Returns (..., k), same dtype as z_t.
    """
    z = z_t.double().clamp_min(0)
    k = z.size(-1)
    z_u = torch.zeros_like(z)
    p = p_z1.double()
    for i in range(k):
        others = [j for j in range(k) if j != i]
        rest = z[..., others].sum(-1, keepdim=True)
        logit_next = table.transport(_log(z[..., i:i + 1]) - _log(rest), s)
        y = z[..., others] / rest.clamp_min(1e-300)
        if table.sticks:
            y = _stick_map(y, table, s)
        map_i = torch.zeros_like(z)
        map_i[..., others] = torch.sigmoid(-logit_next) * y
        map_i[..., i] = torch.sigmoid(logit_next[..., 0])
        z_u = z_u + p[..., i:i + 1] * map_i
    z_u = z_u / z_u.sum(-1, keepdim=True).clamp_min(1e-300)
    return z_u.to(z_t.dtype)
