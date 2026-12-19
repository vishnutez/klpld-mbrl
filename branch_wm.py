"""Branching test: do the GP and Fisher penalties steer a world model to different places?

From one checkpoint, train only the world model on one fixed dataset in several branches
that differ only in the posterior penalty, and in the batch order (the noise floor):

  data     Roll out the stochastic (training) policy of the given checkpoints of one run
           into a list of transitions and pickle it. Every branch trains on exactly this.
  train    One branch: load the checkpoint into an agent built with the branch's penalty
           (fixed lambda, no decay), zero the policy, value and repval loss scales so only
           world-model losses and the penalty shape the representation, and train on the
           fixed data with replay and agent seed = --order. At every --measure step run
           report() on the held-out batches with a fresh carry each and save posterior and
           prior log-probs, latent features (deter, tokens), exact posterior penalties and
           the open-loop errors, plus the parameter distance from the checkpoint.
  compare  Pairwise divergences between branches at each measured step: symmetric KL of
           posteriors and priors (summed over latent rows), linear CKA of features. Pairs
           of different arms on the same order are the signal; the same arm on different
           orders is the noise floor.

Arms: none | gp | fisher-weighted | fisher-score; --lam is the posterior lambda as used
(GP at lambda_paper, Fisher at lambda_paper / 4 by the project convention).

Usage (see runs/branch/*/branch.sbatch):
  python branch_wm.py data    --run <run dir> --steps 500000 1000000 1500000 2000000 \
                              --episodes 50 --out <dir>/train_data.pkl
  python branch_wm.py train   --run <run dir> --ckpt-step 1000000 --data <...pkl> \
                              --heldout <batches.pkl> --arm gp --lam 0.25 --order 0 \
                              --updates 10000 --measure 0 1000 2500 5000 10000 --out <dir>
  python branch_wm.py compare --root <dir>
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
from score_ckpts import (discover, load, make_config, neutral_context,  # noqa: E402
                         scalarise)

WM_PREFIXES = ('enc', 'dyn', 'dec', 'rew', 'con')


def run_entry(run_dir):
  runs = discover(pathlib.Path(run_dir).parent, pathlib.Path(run_dir).name.split('__')[0])
  match = [r for r in runs if r[0] == pathlib.Path(run_dir).name]
  assert match, run_dir
  return match[0]


def branch_config(logdir, tmp, arm, lam, order, dump):
  config = make_config(logdir, tmp, openloop=True)
  d = dict(config)
  d['agent'] = dict(d['agent'])
  d['agent'].setdefault('report_dump', 0)
  config = elements.Config(d)
  upd = {
      'seed': order, 'agent.report_dump': dump,
      'agent.loss_scales.policy': 0.0, 'agent.loss_scales.value': 0.0,
      'agent.loss_scales.repval': 0.0,
      'agent.dyn.rssm.gp.post_lam': 0.0, 'agent.dyn.rssm.fisher.post_lam': 0.0,
      'agent.dyn.rssm.gp.decay': 'none', 'agent.dyn.rssm.fisher.decay': 'none',
      'agent.dyn.rssm.gp.sample_frac': 0.5, 'agent.dyn.rssm.fisher.sample_frac': 0.5,
  }
  if arm == 'none':
    upd['agent.dyn.rssm.reg.typ'] = 'none'
  elif arm == 'gp':
    upd['agent.dyn.rssm.reg.typ'] = 'gp'
    upd['agent.dyn.rssm.gp.post_lam'] = lam
  elif arm.startswith('fisher-'):
    upd['agent.dyn.rssm.reg.typ'] = 'fisher'
    upd['agent.dyn.rssm.fisher.post_lam'] = lam
    upd['agent.dyn.rssm.fisher.estimator'] = arm.split('-', 1)[1]
  else:
    raise ValueError(arm)
  return config.update(upd)


def cmd_data(args):
  name, arm, seed, logdir, ckpts = run_entry(args.run)
  ckpts = dict(ckpts)
  tmp = pathlib.Path(tempfile.mkdtemp(prefix='branchctx_'))
  config = make_config(logdir, tmp)
  agent = dmain.make_agent(config)
  trans = []
  for step in args.steps:
    t0 = time.time()
    load(agent, ckpts[step])
    driver = embodied.Driver([bind(dmain.make_env, config, 2000 + step // 1000)], parallel=False)
    driver.on_step(lambda tran, worker: trans.append({k: np.asarray(v) for k, v in tran.items()}))
    driver.reset(agent.init_policy)
    driver(lambda *a: agent.policy(*a, mode='train'), episodes=args.episodes)
    driver.close()
    print(f'{name} step {step}: {args.episodes} episodes, {len(trans)} transitions, '
          f'{time.time() - t0:.0f}s', flush=True)
  out = pathlib.Path(args.out)
  out.parent.mkdir(parents=True, exist_ok=True)
  with open(out, 'wb') as f:
    pickle.dump(trans, f)
  print(f'wrote {out}: {len(trans)} transitions')


def param_dist(params, ref):
  sq, n = 0.0, 0
  for k, v in params.items():
    if k.split('/')[0] in WM_PREFIXES:   # not opt/state/..., whose keys repeat module names
      a, b = np.asarray(v, np.float32), np.asarray(ref[k], np.float32)
      sq += float(np.sum((a - b) ** 2))
      n += a.size
  return np.sqrt(sq), n


def cmd_train(args):
  name, _, _, logdir, ckpts = run_entry(args.run)
  ckpt = dict(ckpts)[args.ckpt_step]
  tmp = pathlib.Path(tempfile.mkdtemp(prefix='branchctx_'))
  config = branch_config(logdir, tmp, args.arm, args.lam, args.order, args.dump)
  agent = dmain.make_agent(config)
  load(agent, ckpt)
  ref = {k: np.asarray(v) for k, v in agent.save()['params'].items()}

  with open(args.data, 'rb') as f:
    trans = pickle.load(f)
  length = config.consec_train * config.batch_length + config.replay_context
  replay = embodied.replay.Replay(length, capacity=int(1e7), seed=args.order)
  for t in trans:
    replay.add(t, 0)
  stream_train = iter(agent.stream(dmain.make_stream(config, replay, 'train')))
  with open(args.heldout, 'rb') as f:
    heldout = [neutral_context(b) for b in pickle.load(f)][:args.heldout_batches]
  B = heldout[0]['is_first'].shape[0]
  stream_report = iter(agent.stream(itertools.cycle(heldout)))

  out = pathlib.Path(args.out) / f'{args.arm}__o{args.order}'
  out.mkdir(parents=True, exist_ok=True)
  rows = []

  def measure(u):
    acc, dumps = defaultdict(list), defaultdict(list)
    for _ in range(len(heldout)):
      _, mets = agent.report(agent.init_report(B), next(stream_report))
      for k, v in mets.items():
        if k.startswith('dump/') and np.ndim(v) > 0:
          dumps[k[5:]].append(np.asarray(v))
      for k, v in scalarise(mets).items():
        acc[k].append(v)
    np.savez_compressed(out / f'dump_u{u:06d}.npz',
                        **{k: np.concatenate(v).astype(np.float16 if k in ('deter', 'tokens')
                                                       else np.float32)
                           for k, v in dumps.items()})
    dist, n = param_dist(agent.save()['params'], ref)
    row = dict(arm=args.arm, lam=args.lam, order=args.order, updates=u, param_dist=dist,
               param_count=n, **{k: float(np.mean(v)) for k, v in sorted(acc.items())})
    rows.append(row)
    ol = ' '.join(f'{k.split("/")[-1]}={row[k]:.3f}' for k in row
                  if k.startswith('openloop_loss/'))
    print(f'[{args.arm} o{args.order}] u={u} dist={dist:.3f} pen_gp={row.get("dump/pen_gp", np.nan):.4f} '
          f'pen_f={row.get("dump/pen_fisher", np.nan):.4f} {ol}', flush=True)

  carry = agent.init_train(config.batch_size)
  todo = sorted(set(args.measure))
  t0 = time.time()
  for u in range(args.updates + 1):
    if todo and u == todo[0]:
      measure(u)
      todo.pop(0)
    if u == args.updates:
      break
    carry, outs, _ = agent.train(carry, next(stream_train))
    if 'replay' in outs:
      replay.update(outs['replay'])
    if u and u % 1000 == 0:
      print(f'[{args.arm} o{args.order}] {u} updates, {u / (time.time() - t0):.1f}/s', flush=True)
  keys = []
  for r in rows:
    keys += [k for k in r if k not in keys]
  with open(out / 'measure.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
  print(f'wrote {out}')


def sym_kl(la, lb):
  """Symmetric KL between categorical rows given log-probs [n, rows, K]; summed over rows."""
  pa, pb = np.exp(la), np.exp(lb)
  kl = (pa * (la - lb)).sum(-1) + (pb * (lb - la)).sum(-1)
  return float(0.5 * kl.sum(-1).mean())


def cka(x, y):
  x = x - x.mean(0)
  y = y - y.mean(0)
  xty = np.linalg.norm(x.T @ y) ** 2
  return float(xty / (np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)))


def cmd_compare(args):
  root = pathlib.Path(args.root)
  branches = {}
  for d in sorted(root.glob('*__o*')):
    arm, order = d.name.rsplit('__o', 1)
    for f in sorted(d.glob('dump_u*.npz')):
      branches[(arm, int(order), int(f.stem[6:]))] = f
  arms = sorted({k[0] for k in branches})
  orders = sorted({k[1] for k in branches})
  steps = sorted({k[2] for k in branches})
  cache = {}

  def get(k):
    if k not in cache:
      z = np.load(branches[k])
      cache[k] = {n: z[n].astype(np.float64) for n in z.files}
    return cache[k]

  rows = []
  for u in steps:
    for a, b in itertools.combinations_with_replacement(arms, 2):
      for oa, ob in itertools.product(orders, orders):
        if (a, oa) >= (b, ob):
          continue
        if a != b and oa != ob:
          continue   # signal pairs share the batch order; noise pairs share the arm
        ka, kb = (a, oa, u), (b, ob, u)
        if ka not in branches or kb not in branches:
          continue
        x, y = get(ka), get(kb)
        feat = lambda z: np.concatenate([z['deter'], z['tokens']], -1)
        rows.append(dict(
            updates=u, arm_a=a, order_a=oa, arm_b=b, order_b=ob,
            kind='noise' if a == b else 'signal',
            kl_post=sym_kl(x['post_logit'], y['post_logit']),
            kl_prior=sym_kl(x['prior_logit'], y['prior_logit']),
            cka_feat=cka(feat(x), feat(y)),
            cka_tokens=cka(x['tokens'], y['tokens'])))
    cache.clear()
  with open(root / 'compare.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
  for u in steps:
    print(f'\n== {u} updates')
    for r in rows:
      if r['updates'] == u:
        print(f"  {r['kind']:6s} {r['arm_a']:>15s} o{r['order_a']}  vs {r['arm_b']:>15s} o{r['order_b']}: "
              f"KLpost {r['kl_post']:.4f} KLprior {r['kl_prior']:.4f} "
              f"CKA {r['cka_feat']:.4f} CKAtok {r['cka_tokens']:.4f}")
  print(f'wrote {root / "compare.csv"}')


def main():
  ap = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = ap.add_subparsers(dest='cmd', required=True)
  p = sub.add_parser('data')
  p.add_argument('--run', required=True)
  p.add_argument('--steps', type=int, nargs='+', required=True)
  p.add_argument('--episodes', type=int, default=50)
  p.add_argument('--out', required=True)
  p = sub.add_parser('train')
  p.add_argument('--run', required=True)
  p.add_argument('--ckpt-step', type=int, required=True)
  p.add_argument('--data', required=True)
  p.add_argument('--heldout', required=True)
  p.add_argument('--heldout-batches', type=int, default=16)
  p.add_argument('--dump', type=int, default=128, help='held-out points per batch')
  p.add_argument('--arm', required=True,
                 choices=['none', 'gp', 'fisher-weighted', 'fisher-score'])
  p.add_argument('--lam', type=float, default=0.0)
  p.add_argument('--order', type=int, default=0)
  p.add_argument('--updates', type=int, default=10000)
  p.add_argument('--measure', type=int, nargs='+', default=[0, 1000, 2500, 5000, 10000])
  p.add_argument('--out', required=True)
  p = sub.add_parser('compare')
  p.add_argument('--root', required=True)
  args = ap.parse_args()
  {'data': cmd_data, 'train': cmd_train, 'compare': cmd_compare}[args.cmd](args)


if __name__ == '__main__':
  main()
