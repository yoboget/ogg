"""Training of the graph denoiser (the 'denoiser' method of ModeFlowGraph: cross-entropy of G_1 given G_t)."""
import copy
import time

import torch
import torch.nn.functional as F
import wandb

from eval.graph_mol import graph_metrics
from graph.model import GraphDenoiser, ModelInput
from graph.noising import get_edge_mask, get_noiser
from graph.sampler import Sampler
from logger import RunningMetric, checkpoint, save_last, save_model

# Checkpoint metadata that must match the configuration to load a model: the architecture, and the node ordering the
# positional encoding was trained against
SETUP_KEYS = ('dataset', 'input', 'nhf', 'n_layers', 'mlp_n_layers', 'edge_node_ratio', 'n_heads', 'pos_enc',
              'pos_node', 'pos_edge', 'pos_freqs', 'order', 'rrwp', 'rrwp_k', 'max_num_nodes')


class GraphTrainer:
    def __init__(self, loaders, info, config):
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        print(f'Run on {self.device}')
        self.loaders, self.info, self.config = loaders, info, config
        self.dataset = config.dataset
        self.sampling = config.work_type == 'sample'
        m = config.model

        self.noiser = get_noiser(m.prior, m.T, info['node_marginals'], info['edge_marginals'], m.schedule,
                                 m.schedule_c, m.dirichlet_scale)
        self.model_input = ModelInput(self.noiser, m.input, info['node_marginals'], info['edge_marginals'],
                                      info['max_num_nodes'], rrwp=m.rrwp, rrwp_k=m.rrwp_k)
        nnf_in, nef_in = ModelInput.sizes(info['n_node_types'], info['n_edge_types'], m.input, m.rrwp, m.rrwp_k)
        self.model = GraphDenoiser(nnf_in, nef_in, info['n_node_types'], info['n_edge_types'], nhf=m.nhf,
                                   n_layers=m.n_layers, mlp_n_layers=m.mlp_n_layers, edge_node_ratio=m.edge_node_ratio,
                                   n_heads=m.n_heads, pos_enc=m.pos_enc, pos_node=m.pos_node, pos_edge=m.pos_edge,
                                   pos_freqs=m.pos_freqs).to(self.device)
        # Reversal augmentation: only the node encoding has a direction to forget (graph/model.py)
        self.pos_reverse = m.pos_reverse and self.model.pos_node
        print(f'{sum(p.numel() for p in self.model.parameters()) / 1e6:.2f}M parameters')
        # The EMA model is only used for validation and sampling, never trained directly
        self.model_ema = copy.deepcopy(self.model).eval()
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=config.training.learning_rate, amsgrad=True,
                                     weight_decay=1e-11)
        # Saved with each checkpoint and checked when it is loaded (load_graph_model)
        self.meta = {'dataset': self.dataset, 'max_num_nodes': info['max_num_nodes'],
                     **{k: m[k] for k in ('prior', 'input', 'schedule', 'schedule_c', 'dirichlet_scale', 'order',
                                          'nhf', 'n_layers', 'mlp_n_layers', 'edge_node_ratio', 'n_heads', 'pos_enc',
                                          'pos_node', 'pos_edge', 'pos_reverse', 'pos_freqs', 'rrwp', 'rrwp_k')}}

        self.sampler_id = config.sampling.id
        self.sampler = Sampler(self.noiser, self.model_input, info['num_nodes_distribution'], info['n_node_types'],
                               info['n_edge_types'], config.log.sampling_batch_size, self.device,
                               greedy_last_step=config.sampling.greedy_last_step,
                               temperature=config.sampling.temperature)

        self.epochs = config.training.epochs
        self.metrics = RunningMetric(['loss', 'node', 'edge'])
        self.n_logging_steps = config.log.n_loggin_steps
        self.n_logging_epochs = config.log.n_loggin_epochs
        self.val_size = config.log.n_val_samples
        self.best_run = {}
        self.step, self.epoch = 0, 0

    def train(self):
        print(f'The training set contains {len(self.loaders["train"])} batches '
              f'with size {self.loaders["train"].batch_size}')
        starting_time = time.time(), time.process_time()
        print('Training starts...')
        for self.epoch in range(1, self.epochs + 1):
            for batch in self.loaders['train']:
                self.step += 1
                self.fit(batch, train=True)
                if self.step % self.n_logging_steps == 0:
                    self.metrics.log(self.step, key='iter', times=starting_time)
            self.metrics.log(self.step, key='train', times=starting_time)

            # VAL (EMA model)
            with torch.no_grad():
                for batch in self.loaders['val']:
                    self.fit(batch, train=False)
                val_metrics = self.metrics.log(self.step, key='val', times=starting_time, epoch=self.epoch)
                self.best_run = save_model(val_metrics['loss'], self.best_run, self.state(), 'loss')

                if self.epoch % self.n_logging_epochs == 0:
                    sampling_metrics, _ = self.sample_and_eval(self.val_size)
                    self.best_run = save_model(sampling_metrics['fcd'], self.best_run, self.state(), 'fcd_ema')
                    self.best_run = save_model(sampling_metrics['valid'], self.best_run, self.state(), 'valid_ema',
                                               minimize=False)
                    save_last(self.state())

    def state(self):
        return checkpoint(self.model, self.model_ema, self.opt, self.meta, self.step, self.epoch, self.best_run)

    def fit(self, batch, train=True):
        x, a, node_mask = (v.to(self.device) for v in batch)
        adj_mask = get_edge_mask(node_mask)
        x1 = F.one_hot(x, self.info['n_node_types']).float() * node_mask.unsqueeze(-1)
        a1 = F.one_hot(a, self.info['n_edge_types']).float() * adj_mask.unsqueeze(-1)

        t = torch.rand(x.size(0), device=self.device)
        x_t, a_t = self.noiser(x1, a1, node_mask, t)
        model = self.model if train else self.model_ema
        model.train(train)
        # half the training graphs get the reversed node encoding; validation and sampling never do
        reverse = torch.rand(x.size(0), device=self.device) < 0.5 if train and self.pos_reverse else None
        x_logits, a_logits = model(*self.model_input(x_t, a_t, node_mask, t), node_mask, reverse)

        # cross-entropy of every node and every (ordered) pair of nodes, weighted by their numbers
        loss_x = F.cross_entropy(x_logits[node_mask], x[node_mask])
        loss_a = F.cross_entropy(a_logits[adj_mask], a[adj_mask])
        n, m = int(node_mask.sum()), int(adj_mask.sum())
        loss = (n * loss_x + m * loss_a) / (n + m)
        if train:
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            update_ema(self.model, self.model_ema)
        self.metrics.step([loss.item(), loss_x.item(), loss_a.item()], train)

    def sample(self, n):
        return self.sampler(n, self.model_ema, method=self.sampler_id)

    def sample_and_eval(self, n, log_suffix=''):
        """Generates n graphs with the EMA model and evaluates them against the test reference. Returns the metrics and
        the smiles of the (corrected) molecules."""
        x, a, node_mask, invalid = self.sample(n)
        metrics, gen_smiles = graph_metrics(x, a, node_mask, self.dataset, invalid)
        metrics['mean_num_nodes'] = float(node_mask.sum(1).float().mean())
        if not self.sampling:
            metrics['epoch'] = self.epoch
        print(f'sampling_ema{log_suffix}: ', metrics)
        wandb.log({f'sampling_ema{log_suffix}/': metrics}, step=self.step or None)
        return metrics, gen_smiles


@torch.no_grad()
def update_ema(model, ema_model, ema_decay=0.999):
    """The EMA weights, used for validation and sampling only (never trained directly)."""
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data = ema_decay * ema_param.data + (1.0 - ema_decay) * param.data
    for ema_buffer, buffer in zip(ema_model.buffers(), model.buffers()):
        ema_buffer.data = buffer.data.clone()


def load_graph_model(trainer, path):
    """
    Loads the weights of a checkpoint into a trainer. The architecture must match; with the input 'state' the denoiser
    gets the noise level as input, so the prior must match too, and for 'dirichlet' the schedule and its scale (the
    input t means alpha(t)). With 'sufficient', the checkpoint can be sampled with any noising process.
    """
    state = torch.load(path, map_location=trainer.device, weights_only=False)
    saved, current = state.get('meta', {}), trainer.meta
    keys = list(SETUP_KEYS)
    if current['input'] == 'state':
        keys.append('prior')
        if current['prior'] == 'dirichlet':
            keys += ['schedule', 'dirichlet_scale']
    mismatch = {k: (saved.get(k), current[k]) for k in keys if saved.get(k) != current[k]}
    if mismatch:
        raise ValueError(f'{path} was trained with a different setup (checkpoint vs config): {mismatch}')
    trainer.model.load_state_dict(state['model'])
    trainer.model_ema.load_state_dict(state['model_ema'])
    print(f'Loaded {path} (epoch {state.get("epoch")}, step {state.get("iteration")}); trained with '
          f'{ {k: saved.get(k) for k in ("prior", "input", "schedule", "schedule_c", "dirichlet_scale", "order")} }')
