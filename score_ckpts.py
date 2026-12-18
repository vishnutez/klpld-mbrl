"""Score saved checkpoints for held-out world-model error on one common dataset.

The training runs do not keep their replay on disk, so the held-out data is made here:

  collect  Roll out the eval-mode policy of every checkpoint of the given runs (one episode
           each) into one replay, then sample a fixed list of report batches and pickle them.
           Using every checkpoint, not only the final ones, covers the state distribution seen
           across training, and every arm contributes the same number of episodes.
  score    For every run and every step_* checkpoint, load the agent (built from the run's own
           config.yaml, so each arm keeps its loss) and call report() with open-loop on, on the
           same batches with a fresh carry each. Scalar metrics and the open-loop error by
           horizon are averaged over batches and written one row per checkpoint.

Usage:
  python score_ckpts.py collect --runs ../runs/phase1 --out ../runs/phase1/modelerr
  python score_ckpts.py score   --runs ../runs/phase1 --out ../runs/phase1/modelerr
Runs are the directories <runs>/<task>__<arm>__s<seed>/logdir/<stamp>/ckpt/step_*.
Checkpoint folder steps are agent steps; env steps = steps * action repeat.
"""
import argparse
import csv
import itertools
import pathlib
import pickle
import re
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

CKPT = re.compile(r'step_(\d+)_(step|final)$')


def discover(runs_root):
  """[(run_name, arm, seed, logdir, [(agent_step, ckpt_dir), ...])], one entry per run."""
  out = []
  for run in sorted(pathlib.Path(runs_root).glob('*__*__s*')):
    logdirs = sorted(run.glob('logdir/*/ckpt'))
    if not logdirs:
      continue
    logdir = logdirs[-1].parent
    _, arm, seed = run.name.split('__')
    ckpts = {}
    for d in (logdir / 'ckpt').iterdir():
      m = CKPT.match(d.name)
      if m and (d / 'done').exists() and (d / 'agent.pkl').exists():
        ckpts.setdefault(int(m.group(1)), d)  # step and final at the same step are equal
    out.append((run.name, arm, int(seed[1:]), logdir, sorted(ckpts.items())))
  return out


def make_config(logdir, tmp):
  config = elements.Config.load(str(logdir / 'config.yaml'))
  return config.update({
      'logdir': str(tmp), 'agent.report_openloop': True, 'jax.prealloc': False,
      'run.envs': 1, 'run.eval_envs': 1})


def repeat_of(config):
  return config.env.get(config.task.split('_')[0], {}).get('repeat', 1)


def load(agent, ckpt):
  with open(ckpt / 'agent.pkl', 'rb') as f:
    agent.load(pickle.load(f))


def collect(args):
  runs = discover(args.runs)
  out = pathlib.Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  tmp = pathlib.Path(tempfile.mkdtemp(prefix='scorectx_'))
  replay = None
  by_arm = defaultdict(list)
  for r in runs:
    by_arm[r[1]].append(r)
  for arm, rs in sorted(by_arm.items()):
    config = make_config(rs[0][3], tmp)
    agent = dmain.make_agent(config)
    if replay is None:
      length = config.consec_report * config.report_length + config.replay_context
      replay = embodied.replay.Replay(length, capacity=int(1e7), seed=args.seed)
      base_config = config
    for name, _, seed, logdir, ckpts in rs:
      for step, ckpt in ckpts:
        if args.max_step and step > args.max_step:
          continue
        t0 = time.time()
        load(agent, ckpt)
        driver = embodied.Driver([bind(dmain.make_env, config, 1000 + i) for i in range(1)],
                                 parallel=False)
        driver.on_step(replay.add)
        driver.reset(agent.init_policy)
        driver(lambda *a: agent.policy(*a, mode='eval'), episodes=args.episodes)
        driver.close()
        print(f'{name} step {step}: {args.episodes} episode(s), replay {len(replay)} items, '
              f'{time.time() - t0:.0f}s', flush=True)
    del agent
  stream = dmain.make_stream(base_config, replay, 'report')
  stream = iter(stream)
  batches = [neutral_context(next(stream)) for _ in range(args.batches)]
  with open(out / 'batches.pkl', 'wb') as f:
    pickle.dump(batches, f)
  shapes = {k: v.shape for k, v in batches[0].items()}
  print(f'wrote {out / "batches.pkl"}: {len(batches)} batches, {shapes}')


def neutral_context(batch):
  """Zero the stored latents (enc/dyn/dec entries) the collecting agent wrote into the
  replay. report() seeds its first step from them, so each scored model would otherwise start
  from another model's state. Zeros are the models' own initial state."""
  return {k: (np.zeros_like(v) if k.split('/')[0] in ('enc', 'dyn', 'dec') else v)
          for k, v in batch.items()}


def scalarise(mets):
  row = {}
  for k, v in mets.items():
    v = np.asarray(v)
    if not np.issubdtype(v.dtype, np.number):
      continue
    if v.size == 1:
      row[k] = float(v.reshape(()))
    elif k.startswith('openloop_loss_by_horizon/') and v.ndim == 1:
      for h, x in enumerate(v):
        row[f'{k}/h{h + 1:02d}'] = float(x)
  return row


def score(args):
  runs = discover(args.runs)
  out = pathlib.Path(args.out)
  with open(out / 'batches.pkl', 'rb') as f:
    batches = [neutral_context(b) for b in pickle.load(f)]
  B = batches[0]['is_first'].shape[0]
  tmp = pathlib.Path(tempfile.mkdtemp(prefix='scorectx_'))
  rows = []
  by_arm = defaultdict(list)
  for r in runs:
    by_arm[r[1]].append(r)
  for arm, rs in sorted(by_arm.items()):
    config = make_config(rs[0][3], tmp)
    rep = repeat_of(config)
    agent = dmain.make_agent(config)
    # One endless stream per agent: any len(batches) consecutive items of the cycle are each
    # batch exactly once. (A finite iterator makes the prefetch thread raise StopIteration.)
    stream = iter(agent.stream(itertools.cycle(batches)))
    for name, _, seed, logdir, ckpts in rs:
      for step, ckpt in ckpts:
        t0 = time.time()
        load(agent, ckpt)
        acc = defaultdict(list)
        for _ in range(len(batches)):
          _, mets = agent.report(agent.init_report(B), next(stream))
          for k, v in scalarise(mets).items():
            acc[k].append(v)
        row = dict(run=name, arm=arm, seed=seed, agent_step=step, env_step=step * rep,
                   n_batches=len(batches))
        row.update({k: float(np.mean(v)) for k, v in sorted(acc.items())})
        rows.append(row)
        print(f'{name} step {step}: dyn {row.get("loss/dyn", np.nan):.3f} '
              f'openloop ' + ' '.join(f'{k.split("/")[-1]}={row[k]:.3f}' for k in row
                                      if k.startswith('openloop_loss/')) +
              f' ({time.time() - t0:.0f}s)', flush=True)
    del agent
  keys = []
  for r in rows:
    keys += [k for k in r if k not in keys]
  with open(out / 'scores.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
  print(f'wrote {out / "scores.csv"}: {len(rows)} checkpoints')


def main():
  p = argparse.ArgumentParser(description=__doc__,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument('mode', choices=['collect', 'score'])
  p.add_argument('--runs', required=True)
  p.add_argument('--out', required=True)
  p.add_argument('--episodes', type=int, default=1, help='per checkpoint (collect)')
  p.add_argument('--batches', type=int, default=32, help='report batches to keep (collect)')
  p.add_argument('--seed', type=int, default=0)
  p.add_argument('--max-step', type=int, default=0,
                 help='collect only from checkpoints at or below this agent step (0: all), '
                      'so every run contributes the same checkpoints while some are unfinished')
  args = p.parse_args()
  {'collect': collect, 'score': score}[args.mode](args)


if __name__ == '__main__':
  main()
