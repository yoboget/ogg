# mol_former

A denoising generative model over molecular graphs (the setup of [ModeFlowGraph](../ModeFlowGraph), reduced), whose
nodes carry a positional encoding of their position in a canonical ordering. Trained on qm9 and zinc250k and
evaluated with ModeFlowGraph's protocol, so that its numbers are comparable to the other graph generative models.

The SMILES language model this repository grew out of is now next to it, in [../molFormer](../molFormer). Both share
this data directory (`MOL_FORMER_DATA=../mol_former/data`), hence the same split, the same canonicalization and the
same cached references, so their numbers are directly comparable.

## Data

`dataset.py` downloads the SMILES files of qm9 and zinc250k and uses **the same split as ModeFlowGraph**: the fixed
test indices of `test_idx_<dataset>.json`, and the validation molecules drawn from the training set with the same
seeds (qm9: 1,000 with seed 42; zinc: 10,000 with seed 0). The molecules are canonicalized with RDKit, as the
references are. The data directory is `./data` by default; `--data_dir` (e.g. `--data_dir /scratch/data` on a cluster)
or the `MOL_FORMER_DATA` environment variable points it elsewhere (e.g. `../ModeFlowGraph/data`). The raw files are
downloaded there on first use, and the graphs and reference statistics are cached there.

`graph/data.py` parses and kekulizes each canonical SMILES; RDKit numbers the atoms in their order in the string, so
node i is the i-th atom of the canonical SMILES before any reordering. Node classes: the heavy atoms (qm9: C N O F;
zinc: C N O F P S Cl Br I), edge classes: none, single, double, triple. Formal charges are dropped, as in
ModeFlowGraph. The graphs are cached in `<data_dir>/<dataset>/graphs[_<order>].pt`.

## Model

* **Node ordering** (`graph/order.py`, `--order`): the permutation applied to each training graph, which is what the
  positional encoding refers to. Ordering the nodes by a function of the graph removes the `n! / |Aut|` permutation
  modes of `p(G_1 | G_t)` that a factorized denoiser would otherwise average over. Measured on qm9 + zinc by how much
  a node's position says about its bonds, `I(bond class ; |i - j|)`, out of `H(bond) = 0.58` bits per node pair:

  | `--order` | bits | | stability (Kendall τ, one bond removed) |
  |---|---|---|---|
  | `smiles` | 0.259 | canonical SMILES order (molecules only): a canonical DFS, 74% of bonds are `(i, i+1)` | — |
  | `fiedler` | 0.237 | sorted by the Fiedler vector: the spectral relaxation of minimum linear arrangement | 0.19 / 0.47 |
  | `wl_dfs` | ~0.20 | invariant WL ranking, then a DFS: the general-graph analogue of the SMILES order | — |
  | `rcm` | 0.186 | reverse Cuthill–McKee, bandwidth minimizing; the most stable | 0.84 / 0.95 |
  | `bfs` | 0.142 | breadth-first: a node's neighbours are spread over a level, not chained | 0.67 / 0.93 |
  | `random` | 0.001 | no ordering — the equivariant baseline, to run with `--no-pos_node --no-pos_edge` | — |

  `wl_dfs`, `bfs` and `fiedler` rank the nodes by Weisfeiler–Lehman colour refinement (invariant) and break the
  remaining ties by the stored index; disconnected graphs are ordered component by component. Each ordering is
  applied once and cached in `data/<dataset>/graphs_<order>.pt`.
* **Positional encoding** (`graph/model.py`): node i of a graph with n nodes has `p_i = 1 - 2 i / (n - 1)` (first
  node 1, last -1, evenly spaced). The denoiser gets, each with its Fourier features `sin / cos(pi 2^j .)`,
  `j < pos_freqs`:
  * `pos_node`: `p_i`, on the node input,
  * `pos_edge`: `d_ij = |p_i - p_j|`, on the edge input.

  Almost all of the signal is in `d_ij` (0.24–0.26 bits per node pair, against 0.02–0.05 bits of
  `I(node type ; p_i)` per node), and `d_ij` is invariant to reversing the order. The node encoding is not, and the
  direction of an ordering is often not canonical — a single bond change reverses the Fiedler order in ~30% of
  molecules, under any sign convention — so `pos_reverse` flips the sign of `p` on half the training graphs, and the
  denoiser cannot come to rely on it. Validation and sampling use `p` unflipped. At sampling, n is drawn first, so the
  positions are known. `--no-pos_node` / `--no-pos_edge` / `--no-pos_reverse` ablate the parts; with both encodings
  off the denoiser is permutation-equivariant again. (`pos_enc` is a master switch over both, but as `--pos_enc` is
  currently declared in `main.py` — `type=bool, default=True` — it cannot be set from the command line and
  always overrides the config; use the two flags above, or see the note at the end of this section.)
* **Noising** (`graph/noising.py`): `--prior marginal` (discrete diffusion to the class marginals, schedule
  `cosine` with exponent `--schedule_c`, or `linear`) or `--prior dirichlet` (schedules `cosine` / `linear` with
  `--dirichlet_scale`, or `sparse`).
* **Denoiser**: ModeFlowGraph's DenseGNN ('GPS', layer norm, single mode), trained with the cross-entropy of G_1
  (the 'denoiser' method). Input `--input state` (noisy state and noise level) or `sufficient` (sufficient statistics,
  no time input: such a model can be sampled with any prior / schedule). Extra features: the graph size, and the RRWP
  random walk probabilities of the noisy graph on the nodes and the edges (`rrwp`, over `rrwp_k` steps). The width of
  the denoiser's edge channels is `nhf / edge_node_ratio`. All three are config keys, with `--rrwp` / `--no-rrwp`,
  `--rrwp_k` and `--edge_node_ratio` to override them.
* **Samplers** (`graph/sampler.py`): `sid` (both priors), `diffusion` (marginal), `quantile_map` (dirichlet), with
  `--T` steps, `--greedy_last_step` and `--temperature`.
* **Evaluation** (`eval/graph_mol.py`): as ModeFlowGraph: `valid` is the fraction of graphs that are valid molecules
  without valency correction; `unique`, `novel`, FCD, SNN / Frag / Scaf on the corrected molecules (largest
  component), against the same test references. No NSPDK / PGD.

```sh
python main.py --dataset qm9 --work_type train --prior dirichlet --input sufficient --wandb on
python main.py --dataset qm9 --work_type train --prior marginal --input state --schedule_c 2
python main.py --dataset qm9 --work_type train --order fiedler     # a general-graph ordering
python main.py --dataset qm9 --work_type train --order random --no-pos_node --no-pos_edge   # baseline
python main.py --dataset qm9 --work_type sample --model_dir <checkpoint dir> --sampler quantile_map --T 64
```

A note on what the graph representation can hold: it is lossless on the molecules it can represent (100% of neutral,
stereochemistry-free test molecules of both datasets are recovered exactly), but, following ModeFlowGraph, it drops
formal charges and has no stereochemistry. On qm9 that costs almost nothing (1% of molecules are charged, none carry
stereochemistry: 99.1% round-trip exactly), on zinc a great deal (33% charged, 62% with stereochemistry: 29.1%
round-trip exactly). The SMILES model in [../molFormer](../molFormer) has neither limitation, so on zinc it is solving
a strictly harder problem than this one, which is worth keeping in mind when comparing their numbers.

The options override `config/graph_<dataset>.yaml`. Checkpoints (`best_run_loss.pt`, `best_run_fcd_ema.pt`,
`best_run_valid_ema.pt`, `last.pt`) are written to the wandb run directory, or to `checkpoints/<timestamp>` when
wandb is disabled (`--wandb no`); `work_type sample` writes the SMILES of the generated molecules to
`samples_<dataset>_<sampler>_T<T>.txt` in the model directory.
