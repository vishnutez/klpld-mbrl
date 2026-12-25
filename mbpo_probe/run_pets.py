"""Run MBRL-Lib's PETS (CEM planning over the Gaussian ensemble, 20 particles, trajectory
sampling) with the dynamics model swapped for PenalizedGaussianMLP (penalized.py). The
penalty weight is fixed (lambda = lam0 throughout), or with --decay data follows the tabular
shrinkage weight lam0 * c / (c + N), N = transitions in the buffer at each refit.

HalfCheetah and Hopper use MBRL-Lib's own PETS overrides. MBRL-Lib has none for Walker2d or
Ant; those reuse the Hopper PETS settings (learned rewards, termination function, model and
CEM settings) with the env and termination of MBRL-Lib's MBPO overrides.
Ant also takes the model-training schedule of the HalfCheetah override.

Besides MBRL-Lib's results.csv (episode return per episode), it logs the model's one-step
error on every real transition *before* the model trains on it: model_err.npz holds, per
episode, the squared error of the elite-mean prediction per target dim, the mean r^2/sigma^2,
and the variance of the targets in the buffer so far (for normalization).

Runs checkpoint (out/ckpt.pt: model, optimizer, buffer, logs, RNG states) at the end of an
episode at most every --ckpt-min minutes, and resume from it when restarted with the same
--out, so a run can span several SLURM jobs. The checkpoint is removed when the run is done.

  python -m mbpo_probe.run_pets --env halfcheetah --kind fisher_full --lam0 1e-5 --seed 0 \
      --out ../runs/pets/halfcheetah/fisher_full_1e-5__s0
"""
import argparse
import csv
import os
import pathlib
import time
import warnings

import numpy as np
import omegaconf
import torch

warnings.filterwarnings('ignore')
OVERRIDES = {'halfcheetah': ('pets_halfcheetah', {}),
             'hopper': ('pets_hopper', {}),
             'walker2d': ('pets_hopper', {'env': 'gym___Walker2d-v4', 'term_fn': 'walker2d',
                                          'num_steps': 300000}),
             # Ant: the Hopper schedule (refit every 250 steps for 25 epochs) takes ~6 days for
             # 300k steps; use the HalfCheetah schedule (every 1000 steps, 12 epochs).
             'ant': ('pets_hopper', {'env': 'ant_truncated_obs', 'num_steps': 300000,
                                     'freq_train_model': 1000, 'num_epochs_train_model': 12,
                                     'patience': 12})}
CEM = {'_target_': 'mbrl.planning.CEMOptimizer',
       'num_iterations': '${overrides.cem_num_iters}',
       'elite_ratio': '${overrides.cem_elite_ratio}',
       'population_size': '${overrides.cem_population_size}',
       'alpha': '${overrides.cem_alpha}', 'lower_bound': '???', 'upper_bound': '???',
       'return_mean_elites': True, 'device': '${device}',
       'clipped_normal': '${overrides.cem_clipped_normal}'}


def _patch_halfcheetah():
  """The pip wheel of MBRL-Lib omits the PETS HalfCheetah model file; use a copy of it
  (mbpo_probe/assets/half_cheetah.xml, from the MBRL-Lib repository)."""
  import mbrl.env.mujoco_envs
  from gymnasium import utils
  from gymnasium.envs.mujoco import mujoco_env
  from gymnasium.spaces import Box
  from mbrl.env.pets_halfcheetah import HalfCheetahEnv
  asset = pathlib.Path(__file__).parent / 'assets' / 'half_cheetah.xml'

  class Env(HalfCheetahEnv):
    def __init__(self, render_mode=None):
      self.prev_qpos = None
      mujoco_env.MujocoEnv.__init__(self, str(asset), 5,
                                    Box(-np.inf, np.inf, (18,), np.float64), render_mode)
      utils.EzPickle.__init__(self)

    # MBRL-Lib takes prev_qpos = np.copy(self.data.qpos.flat), which with current numpy and
    # mujoco is a view of qpos: the forward velocity (obs[0], the reward) is then always 0.
    def step(self, action):
      self.prev_qpos = np.array(self.data.qpos, copy=True)
      self.do_simulation(action, self.frame_skip)
      ob = self._get_obs()
      return ob, HalfCheetahEnv.get_reward(ob, action), False, False, {}

    def reset_model(self):
      ob = super().reset_model()
      self.prev_qpos = np.array(self.data.qpos, copy=True)
      return ob

  mbrl.env.mujoco_envs.HalfCheetahEnv = Env


def build_cfg(args):
  import mbrl
  conf = pathlib.Path(mbrl.__file__).parent / 'examples' / 'conf'
  L = lambda p: omegaconf.OmegaConf.load(conf / p)
  main = L('main.yaml')
  for k in ('defaults', 'hydra'):
    main.pop(k, None)
  dm = L('dynamics_model/gaussian_mlp_ensemble.yaml')
  dm._target_ = 'mbpo_probe.penalized.PenalizedGaussianMLP'
  dm._recursive_ = False
  kind = 'fisher_full_w' if args.kind == 'fisher_cnt' else args.kind
  dm.pen_kind, dm.pen_lam0, dm.pen_frac = kind, args.lam0, 0.5
  if args.decay == 'data':     # lam = lam0 * c / (c + N), N = transitions in the buffer
    dm.pen_decay, dm.pen_c = 'data', args.c
  else:                        # fixed: lam = lam0 throughout
    dm.pen_c = 1e30
  dm.pen_log = str(pathlib.Path(args.out).resolve() / 'penalty.csv')
  dm.pen_log_every = 500
  name, extra = OVERRIDES[args.env]
  ov = L(f'overrides/{name}.yaml')
  for k, v in extra.items():
    ov[k] = v
  cfg = omegaconf.OmegaConf.merge(main, {'algorithm': L('algorithm/pets.yaml'),
                                         'dynamics_model': dm, 'overrides': ov,
                                         'action_optimizer': CEM})
  # Hydra 1.3 instantiates nested targets; the agent sets the CEM bounds and builds it itself.
  cfg.algorithm.agent._recursive_ = False
  cfg.seed, cfg.device = args.seed, 'cuda:0' if torch.cuda.is_available() else 'cpu'
  cfg.experiment = 'klpld'
  if args.num_steps:
    cfg.overrides.num_steps = args.num_steps
  return cfg


def _restore_csv(out, steps, n_updates):
  """Before resuming: keep results.csv rows up to the checkpoint (returned, to be re-logged),
  move model_train.csv aside (appending to model_train.prev.csv), and drop penalty.csv rows
  written after the checkpoint."""
  out = pathlib.Path(out)
  rows = []
  if (out / 'results.csv').exists():
    with open(out / 'results.csv') as f:
      rows = [r for r in csv.DictReader(f) if int(float(r['env_step'])) <= steps]
  if (out / 'model_train.csv').exists():
    with open(out / 'model_train.prev.csv', 'a') as f:
      f.write((out / 'model_train.csv').read_text())
    (out / 'model_train.csv').unlink()
  pen = out / 'penalty.csv'
  if pen.exists():
    lines = pen.read_text().splitlines(keepends=True)
    keep = lines[:1] + [l for l in lines[1:] if int(float(l.split(',')[0])) < n_updates]
    pen.write_text(''.join(keep))
  return rows


@torch.no_grad()
def count_weights(buf, alpha, wmax, kbw=1.0, nq=2000, nref=20000, seed=0):
  """Count weights of offline_minari's fisher_cnt, on the buffer: N(x) = Gaussian-kernel count
  in normalized (s, a), bandwidth kbw times the median distance to the 32nd neighbour (from nq
  query points against the whole buffer); N is summed over a random subsample of nref buffer
  points (scaled by n / nref, which leaves the weights unchanged). w = clip((median N / N)^alpha,
  0, wmax), repeated over the state dims."""
  from mbpo_probe.offline_minari import kernel_counts
  n = buf.num_stored
  x = np.concatenate([buf.obs[:n], buf.action[:n]], 1)
  x = (x - x.mean(0)) / (x.std(0) + 1e-8)
  dev = 'cuda' if torch.cuda.is_available() else 'cpu'
  X = torch.as_tensor(x, dtype=torch.float32, device=dev)
  rng = np.random.default_rng(seed)
  qi = rng.choice(n, size=min(nq, n), replace=False)
  k = min(33, n)
  r32 = float(torch.cat([torch.cdist(X[qi[i:i + 500]], X).topk(k, largest=False).values[:, -1]
                         for i in range(0, len(qi), 500)]).median())
  ri = rng.choice(n, size=min(nref, n), replace=False)
  N = kernel_counts(X, X[ri], kbw * r32).cpu().numpy() * (n / len(ri))
  N = np.maximum(N, 1.0)
  w = np.clip((np.median(N) / N) ** alpha, 0.0, wmax)
  return np.repeat(w[:, None], buf.obs.shape[1], 1), dict(r32=r32, w_mean=float(w.mean()),
                                                          frac_clip=float((w >= wmax).mean()))


def train(env, term_fn, reward_fn, cfg, out, ckpt_min=30.0, cnt=None):
  """mbrl.algorithms.pets.train, plus the pre-training one-step error of each transition,
  with checkpoint and resume at episode boundaries."""
  import mbrl.constants
  import mbrl.models
  import mbrl.planning
  import mbrl.util
  import mbrl.util.common
  obs_shape, act_shape = env.observation_space.shape, env.action_space.shape
  ck = pathlib.Path(out) / 'ckpt.pt'
  st = torch.load(ck, map_location=cfg.device, weights_only=False) if ck.exists() else None
  gen = torch.Generator(device=cfg.device)
  gen.manual_seed(cfg.seed)
  old_rows = _restore_csv(out, st['steps'], st['dyn'].model.n_updates) if st else []
  logger = mbrl.util.Logger(out)
  logger.register_group(mbrl.constants.RESULTS_LOG_NAME, mbrl.constants.EVAL_LOG_FORMAT,
                        color='green')
  for r in old_rows:
    logger.log_data(mbrl.constants.RESULTS_LOG_NAME,
                    {'env_step': int(float(r['env_step'])),
                     'episode_reward': float(r['episode_reward'])})
  if st:
    dyn, buf = st['dyn'], st['buf']
    gen.set_state(st['gen'].cpu())
    np.random.set_state(st['np'])
    torch.set_rng_state(st['torch'].cpu())
    if st['cuda'] is not None and torch.cuda.is_available():
      torch.cuda.set_rng_state_all([x.cpu() for x in st['cuda']])
    env.unwrapped.np_random = st['env_rng']
    print(f"resumed from {ck} at step {st['steps']} ({buf.num_stored} transitions, "
          f"{dyn.model.n_updates} updates)", flush=True)
  else:
    rng = np.random.default_rng(seed=cfg.seed)
    dyn = mbrl.util.common.create_one_dim_tr_model(cfg, obs_shape, act_shape)
    buf = mbrl.util.common.create_replay_buffer(cfg, obs_shape, act_shape, rng=rng,
                                                obs_type=np.double, action_type=np.double,
                                                reward_type=np.double)
    mbrl.util.common.rollout_agent_trajectories(env, cfg.algorithm.initial_exploration_steps,
                                                mbrl.planning.RandomAgent(env), {},
                                                replay_buffer=buf)
  model_env = mbrl.models.ModelEnv(env, dyn, term_fn, reward_fn, generator=gen)
  trainer = mbrl.models.ModelTrainer(dyn, optim_lr=cfg.overrides.model_lr,
                                     weight_decay=cfg.overrides.model_wd, logger=logger)
  if st:
    trainer.optimizer.load_state_dict(st['opt'])
    trainer._train_iteration = st['it']
  agent = mbrl.planning.create_trajectory_optim_agent_for_model(
      model_env, cfg.algorithm.agent, num_particles=cfg.algorithm.num_particles)
  gm, nodelta = dyn.model, list(dyn.no_delta_list)

  def target(o, o2):
    t = o2 - o
    t[nodelta] = o2[nodelta]
    return t

  def predict(o, a):
    x = dyn._get_model_input(o[None], a[None])
    with torch.no_grad():
      m, lv = gm.forward(x[None].expand(len(gm), -1, -1).contiguous(), use_propagation=False)
    el = list(gm.elite_models) if gm.elite_models is not None else list(range(len(gm)))
    m, v = m[el, 0, :len(o)], torch.exp(lv[el, 0, :len(o)])
    return m.cpu().numpy(), v.cpu().numpy()

  def save():
    tmp = ck.with_suffix('.tmp')
    torch.save(dict(dyn=dyn, buf=buf, opt=trainer.optimizer.state_dict(),
                    it=trainer._train_iteration, gen=gen.get_state(), log=log, steps=steps,
                    best=best, elapsed=time.time() - T0, np=np.random.get_state(),
                    torch=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    env_rng=env.unwrapped.np_random), tmp)
    os.replace(tmp, ck)

  if st:
    T0 = time.time() - st['elapsed']
    log, steps, best = st['log'], st['steps'], st['best']
  else:
    T0 = time.time()
    log = dict(env_step=[], ret=[], sqerr=[], z2=[], tvar=[])
    steps, best = 0, -np.inf
  last_ck = time.time()
  while steps < cfg.overrides.num_steps:
    obs, _ = env.reset()
    agent.reset()
    done, ret, se, z2 = False, 0.0, [], []
    while not done:
      if steps % cfg.algorithm.freq_train_model == 0:
        gm.pen_ndata = buf.num_stored
        if cnt is None:
          mbrl.util.common.train_model_and_save_model_and_data(dyn, trainer, cfg.overrides, buf,
                                                              work_dir=None)
        else:                 # same MBRL-Lib training, with per-transition count weights
          from mbpo_probe.offline_minari import train_ensemble
          n = buf.num_stored
          W, info = count_weights(buf, cnt['alpha'], cnt['wmax'], seed=cfg.seed + steps)
          train_ensemble(dyn, trainer, cfg.overrides,
                         dict(obs=buf.obs[:n], act=buf.action[:n], nxt=buf.next_obs[:n],
                              rew=buf.reward[:n]), cfg.seed + steps, W=W)
          with open(pathlib.Path(out) / 'weights.csv', 'a') as f:
            f.write(f"{steps},{n},{info['r32']:.4g},{info['w_mean']:.4g},"
                    f"{info['frac_clip']:.4g}\n")
        print(f'step {steps}: model trained ({time.time() - T0:.0f} s)', flush=True)
      nxt, r, term, trunc, _ = mbrl.util.common.step_env_and_add_to_buffer(env, obs, agent, {},
                                                                          buf)
      m, v = predict(obs, buf.action[(buf.cur_idx - 1) % buf.capacity])
      t = target(obs, nxt)
      se.append((m.mean(0) - t) ** 2)
      z2.append(float((((m - t) ** 2) / v).mean()))
      obs, ret, steps, done = nxt, ret + r, steps + 1, term or trunc
    logger.log_data(mbrl.constants.RESULTS_LOG_NAME, {'env_step': steps, 'episode_reward': ret})
    n = buf.num_stored
    T = buf.next_obs[:n] - buf.obs[:n]
    T[:, nodelta] = buf.next_obs[:n][:, nodelta]
    for k, x in (('env_step', steps), ('ret', ret), ('sqerr', np.mean(se, 0)),
                 ('z2', np.mean(z2)), ('tvar', T.var(0))):
      log[k].append(x)
    np.savez(pathlib.Path(out) / 'model_err.npz', **{k: np.array(x) for k, x in log.items()})
    best = max(best, ret)
    print(f'step {steps} return {ret:.1f} one-step err (norm) '
          f'{np.mean(log["sqerr"][-1] / np.maximum(log["tvar"][-1], 1e-8)):.4f} '
          f'z2 {log["z2"][-1]:.2f}', flush=True)
    if steps < cfg.overrides.num_steps and time.time() - last_ck >= 60 * ckpt_min:
      save()
      last_ck = time.time()
      print(f'step {steps}: checkpoint saved', flush=True)
  return best


def main():
  ap = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('--env', default='halfcheetah', choices=list(OVERRIDES))
  ap.add_argument('--kind', default='none',
                  choices=['none', 'gp_exact', 'fisher_exact', 'fisher_joint', 'fisher_full',
                           'fisher_cnt'])
  ap.add_argument('--alpha', type=float, default=0.5, help='fisher_cnt: weight exponent')
  ap.add_argument('--wmax', type=float, default=10.0, help='fisher_cnt: weight cap')
  ap.add_argument('--lam0', type=float, default=0.0)
  ap.add_argument('--seed', type=int, default=0)
  ap.add_argument('--out', required=True)
  ap.add_argument('--decay', default='none', choices=['none', 'data'])
  ap.add_argument('--c', type=float, default=30000.0, help="pseudo-count for --decay data")
  ap.add_argument('--num-steps', type=int, default=0, help='override run length (tests)')
  ap.add_argument('--ckpt-min', type=float, default=30.0,
                  help='minimum minutes between checkpoints (taken at episode ends)')
  args = ap.parse_args()
  out = pathlib.Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  if (out / 'DONE').exists():
    print(f'{out} is done; nothing to do', flush=True)
    return
  if not (out / 'ckpt.pt').exists():     # fresh start
    (out / 'penalty.csv').unlink(missing_ok=True)
  import mbrl.util
  _patch_halfcheetah()
  cfg = build_cfg(args)
  env, term_fn, reward_fn = mbrl.util.create_handler(cfg).make_env(cfg)
  env.reset(seed=args.seed)
  cfg.dynamics_model.obs_size = int(env.observation_space.shape[0])
  omegaconf.OmegaConf.save(cfg, out / 'config.yaml')
  np.random.seed(args.seed)
  torch.manual_seed(args.seed)
  t0 = time.time()
  cnt = dict(alpha=args.alpha, wmax=args.wmax) if args.kind == 'fisher_cnt' else None
  best = train(env, term_fn, reward_fn, cfg, str(out), args.ckpt_min, cnt)
  (out / 'ckpt.pt').unlink(missing_ok=True)
  (out / 'DONE').write_text(f'best {best}\nseconds {time.time() - t0:.0f}\n')
  print(f'done: best {best:.1f} in {(time.time() - t0) / 3600:.2f} h', flush=True)


if __name__ == '__main__':
  main()
