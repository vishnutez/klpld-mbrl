"""Run MBRL-Lib's MBPO with its default per-environment configuration, the dynamics model
swapped for PenalizedGaussianMLP (see penalized.py). The config is assembled from the
library's own YAML files, so only the model's penalty differs from stock MBPO.

  python -m mbpo_probe.run_mbpo --env hopper --kind fisher_exact --lam0 1e-6 --seed 0 \
      --out ../runs/mbpo/hopper/fisher_exact_1e-6__s0

Writes results.csv (MBRL-Lib: env_step, episode_reward per epoch), penalty.csv (monitors)
and config.yaml to --out.
"""
import argparse
import os
import pathlib
import time
import types
import warnings

import numpy as np
import omegaconf
import torch

warnings.filterwarnings('ignore', category=DeprecationWarning)

OVERRIDES = {'hopper': 'mbpo_hopper', 'walker2d': 'mbpo_walker', 'ant': 'mbpo_ant',
             'halfcheetah': 'mbpo_halfcheetah', 'inv_pendulum': 'mbpo_inv_pendulum',
             'pusher': 'mbpo_pusher'}


def action_space(low, high, shape):
  """What SAC reads from its action-space config: low, high and shape."""
  return types.SimpleNamespace(low=list(low), high=list(high), shape=tuple(shape))


def build_cfg(args):
  import mbrl
  conf = pathlib.Path(mbrl.__file__).parent / 'examples' / 'conf'
  L = lambda p: omegaconf.OmegaConf.load(conf / p)
  main = L('main.yaml')
  for k in ('defaults', 'hydra'):
    main.pop(k, None)
  dm = L('dynamics_model/gaussian_mlp_ensemble.yaml')
  dm._target_ = 'mbpo_probe.penalized.PenalizedGaussianMLP'
  dm._recursive_ = False     # as in Hydra 1.0: the model instantiates its own activation
  dm.pen_kind, dm.pen_lam0, dm.pen_c = args.kind, args.lam0, args.c
  dm.pen_frac = args.frac
  dm.pen_log = str(pathlib.Path(args.out).resolve() / 'penalty.csv')
  dm.pen_log_every = args.log_every
  cfg = omegaconf.OmegaConf.merge(main, {
      'algorithm': L('algorithm/mbpo.yaml'), 'dynamics_model': dm,
      'overrides': L(f'overrides/{OVERRIDES[args.env]}.yaml')})
  # MBRL-Lib targets 'gym.env.Box' for SAC's action space, which Hydra 1.0 passed on as a
  # plain config; Hydra 1.3 instantiates nested targets, so build the same plain object.
  cfg.algorithm.agent.action_space._target_ = 'mbpo_probe.run_mbpo.action_space'
  cfg.algorithm.agent.action_space._convert_ = 'all'
  cfg.seed, cfg.device = args.seed, 'cuda:0' if torch.cuda.is_available() else 'cpu'
  cfg.experiment = 'klpld'
  if args.num_steps:
    cfg.overrides.num_steps = args.num_steps
  return cfg


def main():
  ap = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('--env', default='hopper', choices=list(OVERRIDES))
  ap.add_argument('--kind', default='none',
                  choices=['none', 'gp_hutch', 'gp_exact', 'fisher_exact', 'fisher_joint',
                           'fisher_full'])
  ap.add_argument('--lam0', type=float, default=0.0)
  ap.add_argument('--c', type=float, default=1000.0)
  ap.add_argument('--frac', type=float, default=0.5)
  ap.add_argument('--seed', type=int, default=0)
  ap.add_argument('--out', required=True)
  ap.add_argument('--num-steps', type=int, default=0, help='override run length (tests)')
  ap.add_argument('--log-every', type=int, default=250)
  args = ap.parse_args()
  out = pathlib.Path(args.out)
  out.mkdir(parents=True, exist_ok=True)

  import mbrl.algorithms.mbpo as mbpo
  import mbrl.util
  cfg = build_cfg(args)
  # obs size is needed by the model; set it once the env exists.
  handler = mbrl.util.create_handler(cfg)
  env, term_fn, reward_fn = handler.make_env(cfg)
  test_env, *_ = handler.make_env(cfg)
  cfg.dynamics_model.obs_size = int(env.observation_space.shape[0])
  omegaconf.OmegaConf.save(cfg, out / 'config.yaml')
  np.random.seed(args.seed)
  torch.manual_seed(args.seed)
  t0 = time.time()
  best = mbpo.train(env, test_env, term_fn, cfg, silent=False, work_dir=str(out))
  (out / 'DONE').write_text(f'best {best}\nseconds {time.time() - t0:.0f}\n')
  print(f'done: best eval {best:.1f} in {(time.time() - t0) / 3600:.2f} h', flush=True)


if __name__ == '__main__':
  main()
