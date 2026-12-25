"""Offline DreamerV3 world-model test: train only the world model, from scratch, on one fixed
dataset of trajectories, and measure held-out open-loop prediction error.

The analogue of the MBPO offline test (mbpo_probe/offline_minari.py) for DreamerV3. Data comes
from rolling out the saved checkpoints of one run, since the runs keep no replay on disk.

  data     Roll out the given checkpoints of one run (stochastic 'train' or 'eval' policy) for
           --episodes each, with env seeds from --env-seed (distinct seeds give held-out
           episodes), and pickle the transitions in order (full episodes).
  batches  Turn a transitions pickle into fixed report batches (the held-out sets).
  train    One arm, one seed: build the agent from the run's config with the arm's posterior
           penalty and the paper's schedule (lambda0 / sqrt(1 + n / 1000), n = optimizer updates,
           rho = 0.5, all 32 rows), zero the policy, value and repval losses, train from random
           initialization on the training transitions, and at every --measure step call report()
           with open-loop on every held-out set (fresh carry per batch). Writes measure.csv.

Arms: none | gp | fisher-score | fisher-weighted | fisher-logit. --lam is the posterior
lambda0 (GP at the paper's 0.25, Fisher at lambda0 / 4 by the project convention).

  python offline_wm.py data    --run <run dir> --steps 62512 125008 187504 --episodes 100 \
                               --env-seed 3000 --out <dir>/train.pkl
  python offline_wm.py batches --run <run dir> --data <dir>/heldout.pkl --batches 32 \
                               --out <dir>/heldout_batches.pkl
  python offline_wm.py train   --run <run dir> --data <dir>/train.pkl \
                               --heldout in=<...pkl> shift=<...pkl> --arm gp --lam 0.25 \
                               --seed 0 --updates 60000 --out <dir>
"""
import argparse
import csv
import itertools
import pathlib
import pickle
import sys
import tempfile
import time
from collections import defaultdict
from functools import partial as bind

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))

import elements  # noqa: E402
import embodied  # noqa: E402
from dreamerv3 import main as dmain  # noqa: E402
from branch_wm import run_entry  # noqa: E402
from score_ckpts import load, make_config, neutral_context, scalarise  # noqa: E402


def arm_config(logdir, tmp, arm, lam, seed):
  config = make_config(logdir, tmp, openloop=True)
  upd = {
      'seed': seed,
      'agent.loss_scales.policy': 0.0, 'agent.loss_scales.value': 0.0,
      'agent.loss_scales.repval': 0.0,
      'agent.dyn.rssm.gp.post_lam': 0.0, 'agent.dyn.rssm.fisher.post_lam': 0.0,
      'agent.dyn.rssm.gp.prior_lam': 0.0, 'agent.dyn.rssm.fisher.prior_lam': 0.0,
  }
  for P in ('agent.dyn.rssm.gp', 'agent.dyn.rssm.fisher'):
    upd.update({f'{P}.decay': 'sqrt_time', f'{P}.min_lam': 0.001, f'{P}.sample_frac': 0.5,
                f'{P}.start_step': 0})
  upd['agent.dyn.rssm.gp.gp_rows'] = 32
  upd['agent.dyn.rssm.fisher.rows'] = 32
  if arm == 'none':
    upd['agent.dyn.rssm.reg.typ'] = 'none'
  elif arm == 'gp':
    upd['agent.dyn.rssm.reg.typ'] = 'gp'
    upd['agent.dyn.rssm.gp.post_lam'] = lam
  elif arm.startswith('fisher-'):
    upd['agent.dyn.rssm.reg.typ'] = 'fisher'
    upd['agent.dyn.rssm.fisher.post_lam'] = lam
    upd['agent.dyn.rssm.fisher.estimator'] = arm.split('-', 1)[1]
    upd['agent.dyn.rssm.fisher.weight_grad'] = True
  else:
    raise ValueError(arm)
  return config.update(upd)


def cmd_data(args):
  name, _, _, logdir, ckpts = run_entry(args.run)
  ckpts = dict(ckpts)
  tmp = pathlib.Path(tempfile.mkdtemp(prefix='offwm_'))
  config = make_config(logdir, tmp)
  agent = dmain.make_agent(config)
  trans = []
  for i, step in enumerate(args.steps):
    t0 = time.time()
    load(agent, ckpts[step])
    driver = embodied.Driver([bind(dmain.make_env, config, args.env_seed + i)], parallel=False)
    driver.on_step(lambda tran, worker: trans.append({k: np.asarray(v) for k, v in tran.items()}))
    driver.reset(agent.init_policy)
    driver(lambda *a: agent.policy(*a, mode=args.mode), episodes=args.episodes)
    driver.close()
    ret = sum(float(t['reward']) for t in trans[-args.episodes * 500:]) / args.episodes
    print(f'{name} step {step}: {args.episodes} episodes, {len(trans)} transitions, '
          f'~return/episode {ret:.1f}, {time.time() - t0:.0f}s', flush=True)
  out = pathlib.Path(args.out)
  out.parent.mkdir(parents=True, exist_ok=True)
  with open(out, 'wb') as f:
    pickle.dump(trans, f)
  print(f'wrote {out}: {len(trans)} transitions')


def cmd_batches(args):
  _, _, _, logdir, _ = run_entry(args.run)
  tmp = pathlib.Path(tempfile.mkdtemp(prefix='offwm_'))
  config = make_config(logdir, tmp)
  with open(args.data, 'rb') as f:
    trans = pickle.load(f)
  length = config.consec_report * config.report_length + config.replay_context
  replay = embodied.replay.Replay(length, capacity=int(1e7), seed=args.seed)
  for t in trans:
    replay.add(t, 0)
  stream = iter(dmain.make_stream(config, replay, 'report'))
  batches = [neutral_context(next(stream)) for _ in range(args.batches)]
  with open(args.out, 'wb') as f:
    pickle.dump(batches, f)
  print(f'wrote {args.out}: {len(batches)} batches, '
        f'{ {k: v.shape for k, v in batches[0].items()} }')


def cmd_train(args):
  name, _, _, logdir, _ = run_entry(args.run)
  tmp = pathlib.Path(tempfile.mkdtemp(prefix='offwm_'))
  config = arm_config(logdir, tmp, args.arm, args.lam, args.seed)
  agent = dmain.make_agent(config)

  with open(args.data, 'rb') as f:
    trans = pickle.load(f)
  length = config.consec_train * config.batch_length + config.replay_context
  replay = embodied.replay.Replay(length, capacity=int(1e7), seed=args.seed)
  for t in trans:
    replay.add(t, 0)
  stream_train = iter(agent.stream(dmain.make_stream(config, replay, 'train')))
  sets = {}
  for spec in args.heldout:
    key, path = spec.split('=', 1)
    with open(path, 'rb') as f:
      b = [neutral_context(x) for x in pickle.load(f)][:args.heldout_batches]
    sets[key] = (b, iter(agent.stream(itertools.cycle(b))))
  B = next(iter(sets.values()))[0][0]['is_first'].shape[0]

  out = pathlib.Path(args.out) / f'{args.arm}_{args.lam:g}__s{args.seed}'
  out.mkdir(parents=True, exist_ok=True)
  rows = []

  def measure(u, train_mets):
    row = dict(arm=args.arm, lam=args.lam, seed=args.seed, updates=u)
    row.update({f'train/{k}': float(np.mean(v)) for k, v in sorted(train_mets.items())})
    for key, (b, stream) in sets.items():
      acc = defaultdict(list)
      for _ in range(len(b)):
        _, mets = agent.report(agent.init_report(B), next(stream))
        for k, v in scalarise(mets).items():
          acc[k].append(v)
      row.update({f'{key}/{k}': float(np.mean(v)) for k, v in sorted(acc.items())
                  if k.startswith(('openloop', 'loss/'))})
    rows.append(row)
    ol = ' '.join(f'{k}={row[k]:.3f}' for k in row
                  if k.startswith(tuple(f'{s}/openloop_loss/' for s in sets)))
    print(f'[{args.arm} {args.lam:g} s{args.seed}] u={u} {ol}', flush=True)

  carry = agent.init_train(config.batch_size)
  todo = sorted(set(args.measure))
  tm = defaultdict(list)
  t0 = time.time()
  for u in range(args.updates + 1):
    if todo and u == todo[0]:
      measure(u, tm)
      tm = defaultdict(list)
      todo.pop(0)
    if u == args.updates:
      break
    carry, outs, mets = agent.train(carry, next(stream_train))
    if 'replay' in outs:
      replay.update(outs['replay'])
    if u % 100 == 0:
      for k, v in mets.items():
        if k.endswith(('_lam',)) or k.startswith('loss/'):
          if np.ndim(v) == 0:
            tm[k].append(float(v))
    if u and u % 2000 == 0:
      print(f'[{args.arm} {args.lam:g} s{args.seed}] {u} updates, '
            f'{u / (time.time() - t0):.1f}/s', flush=True)
  keys = []
  for r in rows:
    keys += [k for k in r if k not in keys]
  with open(out / 'measure.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
  (out / 'DONE').touch()
  print(f'wrote {out}')


def main():
  ap = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = ap.add_subparsers(dest='cmd', required=True)
  p = sub.add_parser('data')
  p.add_argument('--run', required=True)
  p.add_argument('--steps', type=int, nargs='+', required=True)
  p.add_argument('--episodes', type=int, default=100)
  p.add_argument('--mode', default='train', choices=['train', 'eval'])
  p.add_argument('--env-seed', type=int, default=3000)
  p.add_argument('--out', required=True)
  p = sub.add_parser('batches')
  p.add_argument('--run', required=True)
  p.add_argument('--data', required=True)
  p.add_argument('--batches', type=int, default=32)
  p.add_argument('--seed', type=int, default=0)
  p.add_argument('--out', required=True)
  p = sub.add_parser('train')
  p.add_argument('--run', required=True)
  p.add_argument('--data', required=True)
  p.add_argument('--heldout', nargs='+', required=True, help='name=batches.pkl ...')
  p.add_argument('--heldout-batches', type=int, default=32)
  p.add_argument('--arm', required=True,
                 choices=['none', 'gp', 'fisher-score', 'fisher-weighted', 'fisher-logit'])
  p.add_argument('--lam', type=float, default=0.0)
  p.add_argument('--seed', type=int, default=0)
  p.add_argument('--updates', type=int, default=60000)
  p.add_argument('--measure', type=int, nargs='+',
                 default=[0, 2500, 5000, 10000, 20000, 40000, 60000])
  p.add_argument('--out', required=True)
  args = ap.parse_args()
  {'data': cmd_data, 'batches': cmd_batches, 'train': cmd_train}[args.cmd](args)


if __name__ == '__main__':
  main()
