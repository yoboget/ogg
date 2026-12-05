"""
Entry point of the graph version: a denoising model over molecular graphs whose nodes carry a positional encoding of
their position in the canonical SMILES (graph/model.py), trained and evaluated as ModeFlowGraph.

    python main.py --dataset qm9 --work_type train --prior dirichlet --input sufficient
    python main.py --dataset qm9 --data_dir /scratch/data
    python main.py --dataset qm9 --work_type sample --model_dir <checkpoint dir> --sampler quantile_map --T 64

The options override config/graph_<dataset>.yaml when given.
"""
import argparse
import os
import time

import torch
import wandb
import yaml
from easydict import EasyDict as edict

from eval.ref_cache import DATA_ROOT, set_data_root
from graph.data import get_graph_dataset
from graph.noising import PRIORS
from graph.model import INPUTS
from graph.order import ORDERS
from graph.sampler import SAMPLERS
from graph.trainer import GraphTrainer, load_graph_model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='zinc', help='Name of the dataset. Available: qm9, zinc')
    parser.add_argument('--data_dir', type=str, default=DATA_ROOT,
                        help='Data directory: the raw files are downloaded to <data_dir>/<dataset>/raw on first use, and '
                             'the graphs and reference statistics are cached there (default: $MOL_FORMER_DATA or ./data)')
    parser.add_argument('--work_type', type=str, default='train', help='Options: train or sample')
    parser.add_argument('--wandb', type=str, default='on', help='If W&B is online (on), offline (off) or disabled (no)')
    parser.add_argument('--model_dir', type=str, default=None, help='work_type sample: directory of the trained model')
    parser.add_argument('--model_file', type=str, default='best_run_fcd_ema.pt',
                        help='--model_dir: the checkpoint file, e.g. best_run_fcd_ema.pt or last.pt')
    parser.add_argument('--n_samples', type=int, default=None,
                        help='work_type sample: number of graphs to generate (default: log.n_samples_generation)')
    # noising process (model.*)
    parser.add_argument('--prior', type=str, choices=PRIORS,
                        default='marginal',
                        help="'marginal' (discrete diffusion to the class marginals) or 'dirichlet'")
    parser.add_argument('--schedule', type=str, choices=['cosine', 'linear', 'sparse'], default='cosine',
                        help="'marginal': alpha_bar(t) = cos(pi (1 - t) / 2)^schedule_c ('cosine') or t ('linear'). "
                             "'dirichlet': Dir(1 + alpha(t) z_1) with alpha(t) = -scale log(1 - t) ('cosine') or "
                             "scale t ('linear'), or Dir(z_1 + (1 - t)^scale (1 - z_1)) ('sparse')")
    parser.add_argument('--schedule_c', type=float, default=0.5, help="'marginal', cosine: the exponent c")
    parser.add_argument('--dirichlet_scale', type=float, default=None, help="'dirichlet': the scale of the schedule")
    parser.add_argument('--input', type=str, choices=INPUTS, default='sufficient',
                        help="Denoiser input: the noisy 'state' with the noise level, or the 'sufficient' statistics "
                             "(no time input: a 'sufficient' model can be sampled with any noising process)")
    parser.add_argument('--T', type=int, default=128, help='Number of sampling steps')
    parser.add_argument('--order', type=str, choices=ORDERS, default='fiedler',
                        help="Node ordering the positional encoding refers to (graph/order.py): 'smiles' (canonical "
                             "SMILES order, molecules only), 'wl_dfs' (invariant ranking then a DFS, the general-graph "
                             "analogue of it), 'rcm' (reverse Cuthill-McKee), 'fiedler' (sorted by the Fiedler "
                             "vector), 'bfs', or 'random' (no ordering: the equivariant baseline, to run with "
                             "--no-pos_node --no-pos_edge)")
    parser.add_argument('--pos_enc', type=bool, default=True,
                        help='Positional encoding of the nodes (their position in the canonical SMILES)')
    parser.add_argument('--edge_node_ratio', type=int, default=None,
                        help='The edge channels of the denoiser are nhf / edge_node_ratio wide (default: the config)')
    parser.add_argument('--rrwp', type=bool, default=None,
                        help='Extra features: the random walk probabilities of the noisy graph, on the nodes and the '
                             'edges (default: the config)')
    parser.add_argument('--rrwp_k', type=int, default=None,
                        help='--rrwp: the number of random walk steps (default: the config)')
    parser.add_argument('--pos_node', action=argparse.BooleanOptionalAction, default=None,
                        help='Node positional encoding: the relative position p_i of each node (default: the config)')
    parser.add_argument('--pos_edge', action=argparse.BooleanOptionalAction, default=None,
                        help='Edge positional encoding: |p_i - p_j| of each node pair, invariant to reversing the '
                             'order and where almost all of the information is (default: the config)')
    parser.add_argument('--pos_reverse', type=bool, default=True,
                        help='Reversal augmentation: flip the node encoding (p -> -p) on half the training graphs, so '
                             'that the denoiser cannot rely on the direction of the order (default: the config)')
    # sampling (sampling.*)
    # default None: the config's sampling.id is used, and falls back to the prior's own default if it does not apply
    parser.add_argument('--sampler', type=str, choices=['sid', 'diffusion', 'quantile_map'],
                        default='sid',
                        help="'quantile_map' sid (both priors), 'diffusion' ('marginal'), 'quantile_map' ('dirichlet')")
    parser.add_argument('--greedy_last_step', type=bool, default=True,
                        help='Last step: the most likely class of each element instead of a draw')
    parser.add_argument('--temperature', type=float, default=1,
                        help='Sampling temperature: the logits of p(z_1 | G_t) are divided by it (< 1 sharper)')
    return parser.parse_args()


def update_config(config, args):
    for key in ('prior', 'schedule', 'schedule_c', 'dirichlet_scale', 'input', 'T', 'order', 'pos_enc', 'pos_node',
                'pos_edge', 'pos_reverse', 'edge_node_ratio', 'rrwp', 'rrwp_k'):
        if getattr(args, key) is not None:
            config.model[key] = getattr(args, key)
    for key, arg in (('id', 'sampler'), ('greedy_last_step', 'greedy_last_step'), ('temperature', 'temperature')):
        if getattr(args, arg) is not None:
            config.sampling[key] = getattr(args, arg)
    if config.sampling.id not in SAMPLERS[config.model.prior]:
        if args.sampler is not None:
            raise ValueError(f"Sampler {args.sampler} with the '{config.model.prior}' prior. "
                             f'Available: {SAMPLERS[config.model.prior]}')
        # the config's sampler does not apply to this prior: its default
        config.sampling.id = 'quantile_map' if config.model.prior == 'dirichlet' else 'diffusion'
    return config


def run_name(config):
    """e.g. dirichlet_sufficient_cosine_scale3_smiles_pe-ner, marginal_state_cosine_c2_fiedler_pe-none."""
    m = config.model
    param = f'scale{m.dirichlet_scale:g}' if m.prior == 'dirichlet' else f'c{m.schedule_c:g}'
    pe = ''.join(k for k, on in (('n', m.pos_node), ('e', m.pos_edge), ('r', m.pos_reverse and m.pos_node))
                 if on and m.pos_enc) or 'none'
    return f'{m.prior}_{m.input}_{m.schedule}_{param}_{m.order}_pe-{pe}'


def main():
    args = parse_args()
    set_data_root(args.data_dir)
    mode = {'no': 'disabled', 'on': 'online', 'off': 'offline'}.get(args.wandb, args.wandb)
    config = edict(yaml.load(open(f'./config/graph_{args.dataset}.yaml'), Loader=yaml.FullLoader))
    config.dataset, config.work_type = args.dataset, args.work_type
    config = update_config(config, args)

    suffix = '_sample' if args.work_type == 'sample' else ''
    wandb.init(project=f'MolFormerGraph_{args.dataset}{suffix}', config=config, mode=mode, name=run_name(config))

    loaders, info = get_graph_dataset(config)
    trainer = GraphTrainer(loaders, info, config)

    if args.work_type == 'train':
        trainer.train()

    elif args.work_type == 'sample':
        if args.model_dir is None:
            raise ValueError('--model_dir is required with --work_type sample')
        torch.manual_seed(42)
        load_graph_model(trainer, os.path.join(args.model_dir, args.model_file))
        n_samples = args.n_samples or config.log.n_samples_generation
        start_time = time.time()
        metrics, gen_smiles = trainer.sample_and_eval(n_samples)
        metrics['sampling_time'] = time.time() - start_time
        print(f'{n_samples} graphs generated and evaluated in {metrics["sampling_time"]:.1f} s '
              f'({config.sampling.id}, T = {config.model.T})')
        with open(os.path.join(args.model_dir, f'samples_{args.dataset}_{config.sampling.id}_T{config.model.T}.txt'),
                  'w') as f:
            f.write('\n'.join(gen_smiles))
        print(f'${100 * metrics["valid"]:.2f}$ & ${metrics["fcd"]:.3f}$ & ${100 * metrics["unique"]:.2f}$ & '
              f'${100 * metrics["novel"]:.2f}$ \\\\')
    else:
        raise NotImplementedError(f'Unknown work_type {args.work_type}. Available: train, sample')

    wandb.finish()


if __name__ == '__main__':
    main()
