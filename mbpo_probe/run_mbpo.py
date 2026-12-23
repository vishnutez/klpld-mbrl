"""Run MBRL-Lib's MBPO with its default per-environment configuration, the dynamics model
swapped for PenalizedGaussianMLP (see penalized.py). The config is assembled from the
library's own YAML files, so only the model's penalty differs from stock MBPO.

  python -m mbpo_probe.run_mbpo --env hopper --kind fisher_exact --lam0 1e-6 --seed 0 \
      --out ../runs/mbpo/hopper/fisher_exact_1e-6__s0

Writes results.csv (MBRL-Lib: env_step, episode_reward per epoch), penalty.csv (monitors)
and config.yaml to --out.

The penalty weight decays as lam0 / sqrt(1 + updates / c) (--decay updates, GPLD's schedule;
a huge c gives a fixed weight), or as lam0 * c / (c + N), N = transitions in the real
buffer at each refit (--decay data).

The training loop is MBRL-Lib's mbpo.train, plus a checkpoint (out/ckpt.pt: model, SAC agent,
both buffers, optimizers, RNG states) at the end of an epoch at most every --ckpt-min
minutes; restarted with the same --out, a run resumes from it. Removed when the run is done.
"""
import argparse
import csv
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
  dm.pen_decay = args.decay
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
  # MBRL-Lib's mbpo_halfcheetah still names the mujoco-py HalfCheetah-v2, which gymnasium no
  # longer has; v4 has the same observation, reward and dynamics on the mujoco bindings.
  if cfg.overrides.env == 'gym___HalfCheetah-v2':
    cfg.overrides.env = 'gym___HalfCheetah-v4'
  cfg.seed, cfg.device = args.seed, 'cuda:0' if torch.cuda.is_available() else 'cpu'
  cfg.experiment = 'klpld'
  if args.num_steps:
    cfg.overrides.num_steps = args.num_steps
  return cfg


def _restore_csv(out, epoch, n_updates):
  """Before resuming: keep results.csv rows of finished epochs (returned, to be re-logged),
  move the other MBRL-Lib logs aside (appending to <name>.prev.csv), and drop penalty.csv
  rows written after the checkpoint."""
  out = pathlib.Path(out)
  rows = []
  if (out / 'results.csv').exists():
    with open(out / 'results.csv') as f:
      rows = [r for r in csv.DictReader(f) if int(float(r['epoch'])) < epoch]
  for f in out.glob('*.csv'):
    if f.name in ('results.csv', 'penalty.csv') or f.name.endswith('.prev.csv'):
      continue
    with open(f.with_name(f.stem + '.prev.csv'), 'a') as g:
      g.write(f.read_text())
    f.unlink()
  pen = out / 'penalty.csv'
  if pen.exists():
    lines = pen.read_text().splitlines(keepends=True)
    keep = lines[:1] + [l for l in lines[1:] if int(float(l.split(',')[0])) < n_updates]
    pen.write_text(''.join(keep))
  return rows


def train(env, test_env, termination_fn, cfg, work_dir, ckpt_min=30.0):
  """mbrl.algorithms.mbpo.train (silent=False, no video), with checkpoint and resume at
  epoch ends, and the buffer size passed to the model for --decay data."""
  from typing import cast
  import hydra.utils
  import mbrl.constants
  import mbrl.models
  import mbrl.planning
  import mbrl.third_party.pytorch_sac_pranz24 as pytorch_sac_pranz24
  import mbrl.util
  import mbrl.util.common
  import mbrl.util.math
  from mbrl.algorithms.mbpo import (MBPO_LOG_FORMAT, evaluate, maybe_replace_sac_buffer,
                                    rollout_model_and_populate_sac_buffer)
  from mbrl.planning.sac_wrapper import SACAgent
  from mbrl.third_party.pytorch_sac import VideoRecorder

  obs_shape, act_shape = env.observation_space.shape, env.action_space.shape
  ck = pathlib.Path(work_dir) / 'ckpt.pt'
  st = torch.load(ck, map_location=cfg.device, weights_only=False) if ck.exists() else None
  old_rows = _restore_csv(work_dir, st['epoch'], st['dyn'].model.n_updates) if st else []
  logger = mbrl.util.Logger(work_dir, enable_back_compatible=True)
  logger.register_group(mbrl.constants.RESULTS_LOG_NAME, MBPO_LOG_FORMAT, color='green',
                        dump_frequency=1)
  for r in old_rows:
    logger.log_data(mbrl.constants.RESULTS_LOG_NAME,
                    {'epoch': int(float(r['epoch'])), 'env_step': int(float(r['env_step'])),
                     'episode_reward': float(r['episode_reward']),
                     'rollout_length': int(float(r['rollout_length']))})
  video_recorder = VideoRecorder(None)
  torch_generator = torch.Generator(device=cfg.device)
  torch_generator.manual_seed(cfg.seed)
  if st:
    agent, dynamics_model, replay_buffer = st['agent'], st['dyn'], st['buf']
    sac_buffer, rng = st['sac_buf'], st['rng']
    torch_generator.set_state(st['gen'].cpu())
    np.random.set_state(st['np'])
    torch.set_rng_state(st['torch'].cpu())
    if st['cuda'] is not None and torch.cuda.is_available():
      torch.cuda.set_rng_state_all([x.cpu() for x in st['cuda']])
    env.unwrapped.np_random, test_env.unwrapped.np_random = st['env_rng']
    print(f"resumed from {ck} at epoch {st['epoch']} (step {st['env_steps']})", flush=True)
  else:
    mbrl.planning.complete_agent_cfg(env, cfg.algorithm.agent)
    agent = SACAgent(cast(pytorch_sac_pranz24.SAC,
                          hydra.utils.instantiate(cfg.algorithm.agent)))
    rng = np.random.default_rng(seed=cfg.seed)
    dynamics_model = mbrl.util.common.create_one_dim_tr_model(cfg, obs_shape, act_shape)
    dtype = np.double if cfg.algorithm.get('normalize_double_precision', False) else np.float32
    replay_buffer = mbrl.util.common.create_replay_buffer(
        cfg, obs_shape, act_shape, rng=rng, obs_type=dtype, action_type=dtype,
        reward_type=dtype)
    random_explore = cfg.algorithm.random_initial_explore
    mbrl.util.common.rollout_agent_trajectories(
        env, cfg.algorithm.initial_exploration_steps,
        mbrl.planning.RandomAgent(env) if random_explore else agent,
        {} if random_explore else {'sample': True, 'batched': False},
        replay_buffer=replay_buffer)
    sac_buffer = None

  rollout_batch_size = (cfg.overrides.effective_model_rollouts_per_step
                        * cfg.algorithm.freq_train_model)
  trains_per_epoch = int(np.ceil(cfg.overrides.epoch_length / cfg.overrides.freq_train_model))
  model_env = mbrl.models.ModelEnv(env, dynamics_model, termination_fn, None,
                                   generator=torch_generator)
  model_trainer = mbrl.models.ModelTrainer(dynamics_model, optim_lr=cfg.overrides.model_lr,
                                           weight_decay=cfg.overrides.model_wd, logger=logger)
  if st:
    model_trainer.optimizer.load_state_dict(st['opt'])
    model_trainer._train_iteration = st['it']
    updates_made, env_steps, epoch, best_eval_reward = (st['updates_made'], st['env_steps'],
                                                        st['epoch'], st['best'])
  else:
    updates_made, env_steps, epoch, best_eval_reward = 0, 0, 0, -np.inf

  def save():
    tmp = ck.with_suffix('.tmp')
    torch.save(dict(agent=agent, dyn=dynamics_model, buf=replay_buffer, sac_buf=sac_buffer,
                    rng=rng, opt=model_trainer.optimizer.state_dict(),
                    it=model_trainer._train_iteration, gen=torch_generator.get_state(),
                    updates_made=updates_made, env_steps=env_steps, epoch=epoch,
                    best=best_eval_reward, np=np.random.get_state(),
                    torch=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    env_rng=(env.unwrapped.np_random, test_env.unwrapped.np_random)), tmp)
    os.replace(tmp, ck)

  last_ck = time.time()
  while env_steps < cfg.overrides.num_steps:
    rollout_length = int(mbrl.util.math.truncated_linear(
        *(cfg.overrides.rollout_schedule + [epoch + 1])))
    sac_buffer_capacity = rollout_length * rollout_batch_size * trains_per_epoch
    sac_buffer_capacity *= cfg.overrides.num_epochs_to_retain_sac_buffer
    sac_buffer = maybe_replace_sac_buffer(sac_buffer, obs_shape, act_shape,
                                          sac_buffer_capacity, cfg.seed)
    obs, terminated, truncated = None, False, False
    for steps_epoch in range(cfg.overrides.epoch_length):
      if steps_epoch == 0 or terminated or truncated:
        obs, _ = env.reset()
        terminated, truncated = False, False
      next_obs, reward, terminated, truncated, _ = mbrl.util.common.step_env_and_add_to_buffer(
          env, obs, agent, {}, replay_buffer)
      if (env_steps + 1) % cfg.overrides.freq_train_model == 0:
        dynamics_model.model.pen_ndata = replay_buffer.num_stored
        mbrl.util.common.train_model_and_save_model_and_data(
            dynamics_model, model_trainer, cfg.overrides, replay_buffer, work_dir=None)
        rollout_model_and_populate_sac_buffer(
            model_env, replay_buffer, agent, sac_buffer, cfg.algorithm.sac_samples_action,
            rollout_length, rollout_batch_size)
      for _ in range(cfg.overrides.num_sac_updates_per_step):
        use_real_data = rng.random() < cfg.algorithm.real_data_ratio
        which_buffer = replay_buffer if use_real_data else sac_buffer
        if ((env_steps + 1) % cfg.overrides.sac_updates_every_steps != 0
            or len(which_buffer) < cfg.overrides.sac_batch_size):
          break
        agent.sac_agent.update_parameters(which_buffer, cfg.overrides.sac_batch_size,
                                          updates_made, logger, reverse_mask=True)
        updates_made += 1
        if updates_made % cfg.log_frequency_agent == 0:
          logger.dump(updates_made, save=True)
      if (env_steps + 1) % cfg.overrides.epoch_length == 0:
        avg_reward = evaluate(test_env, agent, cfg.algorithm.num_eval_episodes, video_recorder)
        logger.log_data(mbrl.constants.RESULTS_LOG_NAME,
                        {'epoch': epoch, 'env_step': env_steps, 'episode_reward': avg_reward,
                         'rollout_length': rollout_length})
        if avg_reward > best_eval_reward:
          best_eval_reward = avg_reward
          agent.sac_agent.save_checkpoint(ckpt_path=os.path.join(work_dir, 'sac.pth'))
        epoch += 1
      env_steps += 1
      obs = next_obs
    if env_steps < cfg.overrides.num_steps and time.time() - last_ck >= 60 * ckpt_min:
      save()
      last_ck = time.time()
      print(f'epoch {epoch}: checkpoint saved', flush=True)
  return np.float32(best_eval_reward)


def main():
  ap = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('--env', default='hopper', choices=list(OVERRIDES))
  ap.add_argument('--kind', default='none',
                  choices=['none', 'gp_hutch', 'gp_exact', 'fisher_exact', 'fisher_joint',
                           'fisher_full'])
  ap.add_argument('--lam0', type=float, default=0.0)
  ap.add_argument('--c', type=float, default=1000.0)
  ap.add_argument('--decay', default='updates', choices=['updates', 'data'])
  ap.add_argument('--frac', type=float, default=0.5)
  ap.add_argument('--seed', type=int, default=0)
  ap.add_argument('--out', required=True)
  ap.add_argument('--num-steps', type=int, default=0, help='override run length (tests)')
  ap.add_argument('--log-every', type=int, default=250)
  ap.add_argument('--ckpt-min', type=float, default=30.0,
                  help='minimum minutes between checkpoints (taken at epoch ends)')
  args = ap.parse_args()
  out = pathlib.Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  if (out / 'DONE').exists():
    print(f'{out} is done; nothing to do', flush=True)
    return
  if not (out / 'ckpt.pt').exists():     # fresh start
    (out / 'penalty.csv').unlink(missing_ok=True)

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
  best = train(env, test_env, term_fn, cfg, str(out), args.ckpt_min)
  (out / 'ckpt.pt').unlink(missing_ok=True)
  (out / 'DONE').write_text(f'best {best}\nseconds {time.time() - t0:.0f}\n')
  print(f'done: best eval {best:.1f} in {(time.time() - t0) / 3600:.2f} h', flush=True)


if __name__ == '__main__':
  main()
