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


def discover(runs_root, task=None):
  """[(run_name, arm, seed, logdir, [(agent_step, ckpt_dir), ...])], one entry per run.
  With task, only runs of that task (one replay cannot mix observation spaces)."""
  out = []
  for run in sorted(pathlib.Path(runs_root).glob(f'{task}__*__s*' if task else '*__*__s*')):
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


def make_config(logdir, tmp, openloop=True, penprobe=0, gradprobe=0, estprobe=0):
  config = elements.Config.load(str(logdir / 'config.yaml'))
  # Runs older than a report option lack its key, which update() rejects.
  d = dict(config)
  d['agent'] = dict(d['agent'])
  d['agent'].setdefault('report_penprobe', 0)
  d['agent'].setdefault('report_gradprobe', 0)
  d['agent'].setdefault('report_estprobe', 0)
  return elements.Config(d).update({
      'logdir': str(tmp), 'agent.report_openloop': openloop,
      'agent.report_penprobe': penprobe, 'agent.report_gradprobe': gradprobe,
      'agent.report_estprobe': estprobe,
      'jax.prealloc': False,
      'run.envs': 1, 'run.eval_envs': 1})


def repeat_of(config):
  return config.env.get(config.task.split('_')[0], {}).get('repeat', 1)


def load(agent, ckpt):
  with open(ckpt / 'agent.pkl', 'rb') as f:
    agent.load(pickle.load(f))


def collect(args):
  runs = discover(args.runs, args.task)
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
  runs = discover(args.runs, args.task)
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


def spearman(a, b):
  ra = np.argsort(np.argsort(a)).astype(np.float64)
  rb = np.argsort(np.argsort(b)).astype(np.float64)
  return float(np.corrcoef(ra, rb)[0, 1])


def penalty_stats(logp, g, confident=0.9, tail=0.05):
  """Compare the GP and Fisher penalties from exact per-class sensitivities.

  logp, g: [points, rows, classes]; g_k = ||d log p_k / d u||^2.
  Per row, GP = sum_k p^2 g and Fisher = sum_k p g (see RSSM.penalty_probe).
  """
  p = np.exp(logp)
  K = p.shape[-1]
  gp_k, f_k = p ** 2 * g, p * g
  gp, f = gp_k.sum(-1), f_k.sum(-1)                   # [points, rows]
  ratio = f / np.maximum(gp, 1e-30)
  maxp = p.max(-1)
  ent = -(p * logp).sum(-1)
  conf = maxp > confident
  tailk = p < tail
  share = lambda x, m: float(x[m].sum() / x.sum())
  return {
      'gp_row': float(gp.mean()), 'fisher_row': float(f.mean()),
      'ratio_of_means': float(f.mean() / gp.mean()), 'K': K,
      'ratio_q10': float(np.quantile(ratio, 0.1)),
      'ratio_q50': float(np.quantile(ratio, 0.5)),
      'ratio_q90': float(np.quantile(ratio, 0.9)),
      'spearman_rows': spearman(gp.ravel(), f.ravel()),
      'spearman_points': spearman(gp.sum(-1), f.sum(-1)),
      'pearson_log_points': float(np.corrcoef(
          np.log(gp.sum(-1)), np.log(f.sum(-1)))[0, 1]),
      'entropy': float(ent.mean()), 'entropy_max': float(np.log(K)),
      'maxp_q50': float(np.median(maxp)),
      'frac_confident_rows': float(conf.mean()),
      'gp_share_confident': share(gp, conf), 'fisher_share_confident': share(f, conf),
      'gp_share_tail': share(gp_k, tailk), 'fisher_share_tail': share(f_k, tailk),
      'frac_tail_entries': float(tailk.mean()),
  }


def penalties(args):
  """Exact GP and Fisher penalty values of every checkpoint on the held-out batches."""
  runs = discover(args.runs, args.task)
  out = pathlib.Path(args.out)
  with open(out / 'batches.pkl', 'rb') as f:
    batches = [neutral_context(b) for b in pickle.load(f)]
  batches = batches[:args.probe_batches]
  B = batches[0]['is_first'].shape[0]
  tmp = pathlib.Path(tempfile.mkdtemp(prefix='scorectx_'))
  rows = []
  by_arm = defaultdict(list)
  for r in runs:
    by_arm[r[1]].append(r)
  for arm, rs in sorted(by_arm.items()):
    config = make_config(rs[0][3], tmp, openloop=False, penprobe=args.probe_points,
                         gradprobe=args.grad_points, estprobe=args.est_draws)
    rep = repeat_of(config)
    agent = dmain.make_agent(config)
    stream = iter(agent.stream(itertools.cycle(batches)))
    for name, _, seed, logdir, ckpts in rs:
      for step, ckpt in ckpts:
        t0 = time.time()
        load(agent, ckpt)
        acc = defaultdict(list)
        for _ in range(len(batches)):
          _, mets = agent.report(agent.init_report(B), next(stream))
          for k, v in mets.items():
            if k.startswith(('penprobe/', 'gradprobe/')):
              acc[k].append(np.asarray(v, np.float64))
        for head in ('prior', 'post'):
          st = penalty_stats(np.concatenate(acc[f'penprobe/{head}_logp']),
                             np.concatenate(acc[f'penprobe/{head}_g']))
          row = dict(run=name, arm=arm, seed=seed, agent_step=step, env_step=step * rep,
                     head=head, n_points=len(batches) * args.probe_points, **st)
          pre = f'gradprobe/{head}_'
          row.update({k[len(pre):]: float(np.mean(v)) for k, v in sorted(acc.items())
                      if k.startswith(pre)})
          rows.append(row)
          print(f'{name} step {step} {head}: ratio {st["ratio_of_means"]:.1f} '
                f'[{st["ratio_q10"]:.1f}, {st["ratio_q90"]:.1f}] '
                f'rho_pts {st["spearman_points"]:.2f} conf {st["frac_confident_rows"]:.2f} '
                f'cos_gp_f {row.get("cos_gp__fisher", np.nan):.2f} '
                f'cos_gp_semi {row.get("cos_gp__fisher_semi", np.nan):.2f} '
                f'({time.time() - t0:.0f}s)', flush=True)
    del agent
  with open(out / 'penalties.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
  print(f'wrote {out / "penalties.csv"}: {len(rows)} rows')


def main():
  p = argparse.ArgumentParser(description=__doc__,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument('mode', choices=['collect', 'score', 'penalties'])
  p.add_argument('--runs', required=True)
  p.add_argument('--out', required=True)
  p.add_argument('--task', default=None, help='only runs of this task, e.g. dmc_hopper_hop')
  p.add_argument('--episodes', type=int, default=1, help='per checkpoint (collect)')
  p.add_argument('--batches', type=int, default=32, help='report batches to keep (collect)')
  p.add_argument('--seed', type=int, default=0)
  p.add_argument('--probe-batches', type=int, default=16, help='batches to probe (penalties)')
  p.add_argument('--probe-points', type=int, default=64,
                 help='(batch, time) points per batch to probe (penalties)')
  p.add_argument('--grad-points', type=int, default=0,
                 help='points per batch for the parameter-gradient cosines of the exact '
                      'GP and Fisher penalties (penalties; 0: skip)')
  p.add_argument('--est-draws', type=int, default=0,
                 help='with --grad-points: one-probe draws per training estimator (gp_hutch, '
                      'score, weighted, logit) for their gradient cosines and relative error '
                      'against the exact GP and Fisher gradients (penalties; 0: skip)')
  p.add_argument('--max-step', type=int, default=0,
                 help='collect only from checkpoints at or below this agent step (0: all), '
                      'so every run contributes the same checkpoints while some are unfinished')
  args = p.parse_args()
  {'collect': collect, 'score': score, 'penalties': penalties}[args.mode](args)


if __name__ == '__main__':
  main()
