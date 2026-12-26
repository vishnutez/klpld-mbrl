"""Contact separation on real DreamerV3 checkpoints: does a posterior penalty make the
latents jump further across contact switches than within a contact regime?

The deep-run follow-up to toy/contact_switch.py (notes/toy_contact_switch.md).

  collect  Roll out the eval policy of every checkpoint of the chosen arms (one episode
           each) and pickle the full episodes. Every model is then scored on these same
           episodes, so the contact events are common to all arms.
  score    For each run's chosen checkpoint, run report() with report_trace on each batch
           of whole episodes (fresh carry, reset at the episode start) and reduce the
           per-step trace to step distances between consecutive time steps:
             post_skl  symmetric KL between consecutive posteriors, summed over latents
             post_l2   sum over latents of ||p_t - p_{t-1}||^2 (GP's geometry)
             flip      fraction of latents whose argmax class changes
             tok, det  ||e_t - e_{t-1}||, ||h_t - h_{t-1}||, over the run's median norm
             obs       ||o_t - o_{t-1}|| of the standardized physical state (position,
                       velocity; touch left out because it jumps at contact by definition)
           and per step: kl_pp = KL(post || prior) summed over latents (surprise),
           ent = mean latent entropy, conf = share of latents with max p > 0.9.
           Steps are labeled from the touch sensors: switch (contact set changes),
           stance (in contact at both steps), flight (no contact at either).
           Writes steps_<run>.npz and summary.csv (one row per run and category).

Usage:
  python contact_sep.py collect --runs ../runs/hopper_hop --task dmc_hopper_hop \
      --arms baseline gpld-0.25 fisher-logit-0.25 --out ../runs/hopper_hop/contact_sep
  python contact_sep.py score   --runs ../runs/hopper_hop --task dmc_hopper_hop \
      --arms baseline gpld-0.25 fisher-logit-0.25 --out ../runs/hopper_hop/contact_sep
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
from score_ckpts import discover, load, make_config  # noqa: E402

LATENT = ('enc', 'dyn', 'dec')
WARMUP = 5  # steps after reset left out (the recurrent state is still settling)


def trace_config(logdir, tmp, shape=None):
  """shape = (batch, steps after the context): report() is compiled for the config's
  batch_size and consec_report * report_length + replay_context, so match them."""
  config = make_config(logdir, tmp, openloop=False)
  d = dict(config)
  d['agent'] = dict(d['agent'])
  d['agent'].setdefault('report_trace', False)
  upd = {'agent.report_trace': True}
  if shape:
    upd.update({'batch_size': shape[0], 'report_length': shape[1], 'consec_report': 1})
  return elements.Config(d).update(upd)


def config_context(logdir, tmp):
  return int(make_config(logdir, tmp).replay_context)


def select(runs, arms):
  return [r for r in runs if r[1] in arms]


def collect(args):
  runs = select(discover(args.runs, args.task), args.arms)
  out = pathlib.Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  tmp = pathlib.Path(tempfile.mkdtemp(prefix='csep_'))
  episodes, meta, shapes = [], [], {}
  by_arm = defaultdict(list)
  for r in runs:
    by_arm[r[1]].append(r)
  for arm, rs in sorted(by_arm.items()):
    config = trace_config(rs[0][3], tmp)
    agent = dmain.make_agent(config)
    for name, _, seed, logdir, ckpts in rs:
      for step, ckpt in ckpts:
        t0 = time.time()
        load(agent, ckpt)
        cur = []

        def on_step(tran, worker, cur=cur):
          step_ = {}
          for k, v in tran.items():
            if k.startswith('log/'):
              continue
            v = np.asarray(v)
            if k.split('/')[0] in LATENT:
              shapes.setdefault(k, (v.shape, v.dtype))
              continue
            step_[k] = v
          cur.append(step_)

        driver = embodied.Driver([bind(dmain.make_env, config, 2000 + len(episodes))],
                                 parallel=False)
        driver.on_step(on_step)
        driver.reset(agent.init_policy)
        driver(lambda *a: agent.policy(*a, mode='eval'), episodes=1)
        driver.close()
        ep = {k: np.stack([s[k] for s in cur]) for k in cur[0]}
        episodes.append(ep)
        ret = float(ep['reward'].sum())
        meta.append(dict(run=name, arm=arm, seed=seed, agent_step=step, ret=ret,
                         length=len(cur)))
        print(f'{name} step {step}: length {len(cur)} return {ret:.1f} '
              f'({time.time() - t0:.0f}s)', flush=True)
    del agent
  with open(out / 'episodes.pkl', 'wb') as f:
    pickle.dump(dict(episodes=episodes, meta=meta, latent_shapes=shapes), f)
  print(f'wrote {out / "episodes.pkl"}: {len(episodes)} episodes')


def make_batches(data, bsize):
  """Whole episodes, bsize per batch, each with one context step in front (a copy of the
  first step; the zeroed latent entries make the carry the model's initial state)."""
  eps, shapes = data['episodes'], data['latent_shapes']
  L = min(len(e['is_first']) for e in eps)
  eps = [{k: v[:L] for k, v in e.items()} for e in eps]
  n = len(eps) - len(eps) % bsize
  if n < len(eps):
    print(f'dropping {len(eps) - n} episodes to fill batches of {bsize}')
  batches = []
  for i in range(0, n, bsize):
    group = eps[i:i + bsize]
    b = {k: np.stack([np.concatenate([e[k][:1], e[k]]) for e in group])
         for k in group[0]}
    b['stepid'] = np.zeros((bsize, L + 1, 20), np.uint8)
    b['consec'] = np.zeros((bsize, L + 1), np.int32)
    for k, (shape, dtype) in shapes.items():
      b[k] = np.zeros((bsize, L + 1, *shape), dtype)
    batches.append(b)
  return batches, n


def kl_rows(lp, lq):
  """sum over latents of KL(p || q) from log-probs [..., latents, classes]."""
  return (np.exp(lp) * (lp - lq)).sum(-1).sum(-1)


def reduce_trace(tr, phys_keys, obs_std, contact_thr):
  """Per-step distances for one batch; all outputs [B, T-1] (transition t-1 -> t)."""
  lp = tr['trace/post_logp']
  lq = tr['trace/prior_logp']
  p = np.exp(lp)
  o = np.concatenate([tr[f'trace/obs/{k}'].reshape(*lp.shape[:2], -1) for k in phys_keys],
                     -1) / obs_std
  touch = tr['trace/obs/touch'].reshape(*lp.shape[:2], -1)
  c = (touch > contact_thr).any(-1)
  cset = touch > contact_thr
  first = tr['trace/obs/is_first'].astype(bool)
  out = dict(
      post_skl=kl_rows(lp[:, 1:], lp[:, :-1]) + kl_rows(lp[:, :-1], lp[:, 1:]),
      post_l2=((p[:, 1:] - p[:, :-1]) ** 2).sum(-1).sum(-1),
      flip=(lp[:, 1:].argmax(-1) != lp[:, :-1].argmax(-1)).mean(-1),
      tok=np.linalg.norm(np.diff(tr['trace/tokens'], axis=1), axis=-1),
      det=np.linalg.norm(np.diff(tr['trace/deter'], axis=1), axis=-1),
      obs=np.linalg.norm(np.diff(o, axis=1), axis=-1),
      kl_pp=kl_rows(lp, lq)[:, 1:],
      ent=(-(p * lp).sum(-1)).mean(-1)[:, 1:],
      conf=(p.max(-1) > 0.9).mean(-1)[:, 1:],
      cat=np.where((cset[:, 1:] != cset[:, :-1]).any(-1), 2,
                   np.where(c[:, 1:] & c[:, :-1], 1, 0)),
  )
  tok_n = np.median(np.linalg.norm(tr['trace/tokens'], axis=-1))
  det_n = np.median(np.linalg.norm(tr['trace/deter'], axis=-1))
  out['tok'] = out['tok'] / tok_n
  out['det'] = out['det'] / det_n
  # Valid transitions: not across a reset, and past the warm-up.
  t = np.arange(lp.shape[1])[None].repeat(lp.shape[0], 0)
  since = np.zeros_like(t)
  for b in range(lp.shape[0]):
    last = 0
    for i in range(lp.shape[1]):
      if first[b, i]:
        last = i
      since[b, i] = i - last
  out['valid'] = (since[:, 1:] >= WARMUP) & ~first[:, 1:]
  return out


CATS = {0: 'flight', 1: 'stance', 2: 'switch'}
DIST = ('post_skl', 'post_l2', 'flip', 'tok', 'det')


def score(args):
  runs = select(discover(args.runs, args.task), args.arms)
  out = pathlib.Path(args.out)
  with open(out / 'episodes.pkl', 'rb') as f:
    data = pickle.load(f)
  batches, n = make_batches(data, args.bsize)
  phys = [k for k in ('position', 'velocity') if k in data['episodes'][0]]
  allobs = np.concatenate([np.concatenate([e[k].reshape(len(e[k]), -1) for k in phys], -1)
                           for e in data['episodes'][:n]])
  obs_std = allobs.std(0) + 1e-6
  B = batches[0]['is_first'].shape[0]
  tmp = pathlib.Path(tempfile.mkdtemp(prefix='csep_'))
  rows = []
  by_arm = defaultdict(list)
  for r in runs:
    by_arm[r[1]].append(r)
  for arm, rs in sorted(by_arm.items()):
    shape = batches[0]['is_first'].shape
    config = trace_config(rs[0][3], tmp, (shape[0], shape[1] - config_context(rs[0][3], tmp)))
    agent = dmain.make_agent(config)
    stream = iter(agent.stream(itertools.cycle(batches)))
    for name, _, seed, logdir, ckpts in rs:
      ckd = dict(ckpts)
      step = args.ckpt_step if args.ckpt_step else max(ckd)
      if step not in ckd:
        print(f'{name}: no checkpoint at {step}, skipped')
        continue
      t0 = time.time()
      load(agent, ckd[step])
      acc = defaultdict(list)
      for _ in range(len(batches)):
        _, mets = agent.report(agent.init_report(B), next(stream))
        tr = {k: np.asarray(v, np.float32) for k, v in mets.items()
              if k.startswith('trace/')}
        for k, v in reduce_trace(tr, phys, obs_std, args.contact_thr).items():
          acc[k].append(v)
      st = {k: np.concatenate(v) for k, v in acc.items()}
      np.savez_compressed(out / f'steps_{name}__{step}.npz', **st)
      m = st['valid']
      cat = st['cat']
      base = dict(run=name, arm=arm, seed=seed, agent_step=step)
      for ci, cname in list(CATS.items()) + [(-1, 'nonswitch')]:
        sel = m & ((cat != 2) if ci == -1 else (cat == ci))
        row = dict(base, cat=cname, n=int(sel.sum()))
        for k in DIST + ('obs',):
          row[k] = float(np.median(st[k][sel]))
        for k in DIST:
          row[f'{k}_per_obs'] = float(np.median(st[k][sel] / np.maximum(st['obs'][sel], 1e-6)))
        for k in ('kl_pp', 'ent', 'conf'):
          row[k] = float(np.mean(st[k][sel]))
        rows.append(row)
      sw = [r for r in rows[-4:] if r['cat'] == 'switch'][0]
      ns = [r for r in rows[-4:] if r['cat'] == 'nonswitch'][0]
      print(f'{name} @ {step}: switch/nonswitch  post_skl {sw["post_skl"] / ns["post_skl"]:.2f} '
            f'tok {sw["tok"] / ns["tok"]:.2f} obs {sw["obs"] / ns["obs"]:.2f}  '
            f'kl_pp switch {sw["kl_pp"]:.2f} nonswitch {ns["kl_pp"]:.2f} '
            f'({time.time() - t0:.0f}s)', flush=True)
    del agent
  with open(out / 'summary.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
  print(f'wrote {out / "summary.csv"}: {len(rows)} rows')


def main():
  p = argparse.ArgumentParser(description=__doc__,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument('mode', choices=['collect', 'score'])
  p.add_argument('--runs', required=True)
  p.add_argument('--out', required=True)
  p.add_argument('--task', required=True)
  p.add_argument('--arms', nargs='+', required=True)
  p.add_argument('--bsize', type=int, default=10, help='episodes per batch (score)')
  p.add_argument('--ckpt-step', type=int, default=0, help='agent step to score (0: last)')
  p.add_argument('--contact-thr', type=float, default=0.0,
                 help='touch value above which a sensor counts as in contact')
  main_args = p.parse_args()
  {'collect': collect, 'score': score}[main_args.mode](main_args)


if __name__ == '__main__':
  main()
