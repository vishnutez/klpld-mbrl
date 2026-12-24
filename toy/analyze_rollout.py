"""Rollout scores of the Stage 0 sweep (toy/split_wall.py --horizon > 0).

  python -m toy.analyze_rollout ../runs/toy/split_wall/oracle/r2/noise0 [--mode mean|ts]

Per N and arm, lambda is chosen by log(validation rollout error / unpenalized), the error
being the normalized state error averaged over the horizon and the rollouts. Test rollouts are
reported relative to the unpenalized arm: all, trajectories that never touch the wall,
those that do, and the last step. Then one lambda across N.
"""
import argparse
import collections
import glob
import json
import pathlib

import numpy as np

KINDS = ['gp_exact', 'kde_true0.3', 'kde_true0.3f', 'kde_sig0.3', 'kde_sig0.3b',
         'kde_sig0.3bm-16.0', 'kde_oob0.3', 'kde_one0.3']
PARTS = ['all', 'nowall', 'wall', 'final']


def tag(d):
  kind = d['kind']
  if kind.startswith('kde_'):
    kind += f"{d['bw']}" + ('b' if d.get('balance') else '')
    if d.get('knn', 32) != 32:
      kind += f"k{d['knn']}"
    if d.get('true_hmin', 0) > 0:
      kind += 'f'
    if d.get('meas_min_logvar') is not None:
      kind += f"m{d['meas_min_logvar']}"
  return kind


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('root')
  ap.add_argument('--mode', default='mean')
  ap.add_argument('--score', default='all',
                  help="all: pooled error; balanced: mean of log ratios of wall / nowall")
  a = ap.parse_args()
  runs = collections.defaultdict(list)
  for f in glob.glob(f'{a.root}/n*/*/metrics.json'):
    d = json.loads(pathlib.Path(f).read_text())
    if 'rollout_val' in d:
      runs[(d['n'], tag(d), d['lam'])].append(d)
  ns = sorted({k[0] for k in runs})
  mean = lambda v, s, p: np.mean([d[s][a.mode][p] for d in v])
  parts = ['all'] if a.score == 'all' else ['wall', 'nowall']
  vscore = lambda n, v: np.mean([np.log(mean(v, 'rollout_val', p)
                                        / mean(runs[(n, 'none', 0.0)], 'rollout_val', p))
                                 for p in parts])
  for n in ns:
    base = runs[(n, 'none', 0.0)]
    print(f'\nN = {n}  (unpenalized test: ' + ', '.join(
        f'{p} {mean(base, "rollout_test", p):.3g}' for p in PARTS) +
        f'; {np.mean([d["rollout_test"][a.mode]["frac_wall"] for d in base]):.0%} touch the wall)')
    print(f"  {'arm':18s} {'lam':>7s} {'vscore':>7s} " + ' '.join(f'{p:>7s}' for p in PARTS)
          + '   (test / unpenalized)')
    for kind in KINDS:
      cands = [(vscore(n, v), lam) for (nn, k, lam), v in runs.items() if nn == n and k == kind]
      if not cands:
        continue
      s, lam = min(cands)
      grid = sorted(k[2] for k in runs if k[0] == n and k[1] == kind)
      edge = '*' if lam in (grid[0], grid[-1]) else ' '
      v = runs[(n, kind, lam)]
      rel = [mean(v, 'rollout_test', p) / mean(base, 'rollout_test', p) for p in PARTS]
      print(f'  {kind:18s} {lam:7.0e}{edge}{s:+7.3f} ' + ' '.join(f'{r:7.2f}' for r in rel))
  print('\nOne lambda across N (mean over N of the validation log ratio):')
  for kind in KINDS:
    lams = sorted({k[2] for k in runs if k[1] == kind})
    res = {}
    for lam in lams:
      if all((n, kind, lam) in runs for n in ns):
        per = [vscore(n, runs[(n, kind, lam)]) for n in ns]
        res[lam] = (float(np.mean(per)), per)
    if res:
      lam = min(res, key=lambda l: res[l][0])
      print(f'  {kind:18s} lam {lam:.0e}: mean {res[lam][0]:+.3f}, per N '
            + ' '.join(f'{x:+.3f}' for x in res[lam][1]))


if __name__ == '__main__':
  main()
