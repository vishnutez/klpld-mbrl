"""Summarize the offline model-quality test (offline_fit.py) and apply the decision rule.

Per env, arm and lambda: mean +- SEM over seeds of
  in      held-out one-step error on logged actions, all state dims (dims-weighted)
  flight / stance / switch   the same, velocity dims, by contact category
  n0.3, sac                  one-step error under off-data actions (noise 0.3; SAC policy)
  h5, h15                    open-loop error at h = 5 and 15
  z2sw                       calibration r^2/sigma^2 at switches, limb velocities (1 = ok)
Lambda is selected per arm by 'in' alone (what one would tune on); the decision rule is
then checked at the selected lambdas: a Fisher variant beats GP if its off-data ('n0.3' or
'sac') or h-step ('h15') error is below GP's by more than the two SEMs combined, and its
stance error is at most 10% above GP's.

  python -m mbpo_probe.analyze_offline --root ../runs/mbpo/offline
"""
import argparse
import collections
import glob
import json
import math
import os

ARMS = ['none', 'gp_exact', 'fisher_exact', 'fisher_joint', 'fisher_full']
DIMS = {'hopper': {'pos': 5, 'body_vel': 3, 'limb_vel': 3},
        'walker2d': {'pos': 8, 'body_vel': 3, 'limb_vel': 6}}


def wmean(g, dims, keys=('pos', 'body_vel', 'limb_vel')):
  return sum(g[k] * dims[k] for k in keys) / sum(dims[k] for k in keys)


def scalars(r):
  d = DIMS[r['env']]
  vel = ('body_vel', 'limb_vel')
  out = {'in': wmean(r['onestep']['all'], d)}
  for c in ('flight', 'stance', 'switch'):
    out[c] = wmean(r['onestep'][c], d, vel) if c in r['onestep'] else float('nan')
  out['n0.3'] = wmean(r['offdata']['noise0.3']['all'], d)
  out['sac'] = wmean(r['offdata']['sac']['all'], d)
  out['h5'] = r['hstep'][4]['all']
  out['h15'] = r['hstep'][14]['all']
  out['z2sw'] = r['calib_z2'].get('switch', {}).get('limb_vel', float('nan'))
  return out


def ms(v):
  v = [x for x in v if not math.isnan(x)]
  if not v:
    return float('nan'), float('nan')
  m = sum(v) / len(v)
  s = (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5 / len(v) ** 0.5 if len(v) > 1 else 0
  return m, s


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--root', default='../runs/mbpo/offline')
  args = ap.parse_args()
  keys = ['in', 'flight', 'stance', 'switch', 'n0.3', 'sac', 'h5', 'h15', 'z2sw']
  report = {}
  for env in DIMS:
    runs = collections.defaultdict(list)
    for f in glob.glob(os.path.join(args.root, env, '*', 'metrics.json')):
      r = json.load(open(f))
      runs[(r['kind'], r['lam'])].append(scalars(r))
    if not runs:
      continue
    print(f'\n=== {env}   (mean +- SEM over seeds; errors normalized by target variance)')
    print(f"{'arm':14s}{'lam':>8s} n " + ''.join(f'{k:>16s}' for k in keys))
    table = {}
    for arm in ARMS:
      for (k, lam) in sorted(x for x in runs if x[0] == arm):
        rows = runs[(k, lam)]
        st = {key: ms([r[key] for r in rows]) for key in keys}
        table[(k, lam)] = st
        print(f'{k:14s}{lam:8.0e} {len(rows)} ' + ''.join(
            f'{st[key][0]:9.4g}±{st[key][1]:<6.2g}' for key in keys))
    best = {}
    for arm in ARMS:
      cand = [(st['in'][0], key) for key, st in table.items() if key[0] == arm]
      if cand:
        best[arm] = min(cand)[1]
    print('\nselected by held-out one-step error:', {a: b[1] for a, b in best.items()})
    print(f"{'arm':14s}" + ''.join(f'{k:>16s}' for k in keys))
    for arm, key in best.items():
      st = table[key]
      print(f'{arm:14s}' + ''.join(f'{st[k][0]:9.4g}±{st[k][1]:<6.2g}' for k in keys))
    if 'gp_exact' in best:
      g = table[best['gp_exact']]
      print('\ndecision rule vs GP:')
      for arm in ('fisher_exact', 'fisher_joint', 'fisher_full'):
        if arm not in best:
          continue
        f = table[best[arm]]
        wins = [k for k in ('n0.3', 'sac', 'h15')
                if f[k][0] < g[k][0] - (f[k][1] + g[k][1])]
        stance_ok = f['stance'][0] <= 1.1 * g['stance'][0]
        verdict = 'PASS' if wins and stance_ok else 'fail'
        print(f'  {arm:14s} better on {wins or "nothing"}; stance {f["stance"][0]:.4g} vs '
              f'{g["stance"][0]:.4g} ({"ok" if stance_ok else "worse >10%"}) -> {verdict}')
    report[env] = {f'{k}|{l}': {m: v for m, v in st.items()} for (k, l), st in table.items()}
  json.dump(report, open(os.path.join(args.root, 'summary.json'), 'w'), indent=1)


if __name__ == '__main__':
  main()
