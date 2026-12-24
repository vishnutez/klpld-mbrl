"""Summarize the Minari offline test (runs/mbpo/offline_minari): per task and arm, pick
lambda by held-out-medium one-step error (in distribution), then report mean +- SEM over
seeds of the shifted-data metrics. Writes runs/mbpo/offline_minari/summary.json."""
import collections, glob, json, pathlib
import numpy as np
R = pathlib.Path(__file__).resolve().parents[2] / 'runs' / 'mbpo' / 'offline_minari'
runs = collections.defaultdict(list)
for f in glob.glob(str(R / '*/*/metrics.json')):
  r = json.load(open(f))
  if r['kind'] == 'fisher_dens':
    r['kind'] = f"fisher_dens_k{r['kbw']}b{r['balance']}"
  runs[(r['env'], r['kind'], r['lam'])].append(r)

def scal(r):
  o = {'in': r['medium_ho']['onestep']['all']['all'],
       'in_h15': r['medium_ho']['hstep']['15']}
  for q in ('simple', 'expert'):
    if q in r:
      o[q] = r[q]['onestep']['all']['all']; o[q + '_h15'] = r[q]['hstep']['15']
  if 'noise0.3' in r['medium_ho']:
    o['n0.3'] = r['medium_ho']['noise0.3']['all']['all']
  for c in ('stance', 'switch', 'flight'):
    if c in r['medium_ho']['onestep']:
      o['in_' + c] = r['medium_ho']['onestep'][c]['all']
  return o

out = {}
for env in sorted({k[0] for k in runs}):
  out[env] = {}
  for kind in ['none', 'gp_exact', 'fisher_exact', 'fisher_joint', 'fisher_full',
               'fisher_dens_k1.0b1', 'fisher_dens_k2.0b1']:
    cands = {k[2]: [scal(r) for r in v] for k, v in runs.items() if k[0] == env and k[1] == kind}
    if not cands:
      continue
    lam = min(cands, key=lambda l: np.mean([s['in'] for s in cands[l]]))
    S = cands[lam]
    out[env][kind] = {'lam': lam, 'n': len(S), **{m: [float(np.mean([s[m] for s in S])),
        float(np.std([s[m] for s in S], ddof=1) / np.sqrt(len(S)))] for m in S[0]}}
json.dump(out, open(R / 'summary.json', 'w'), indent=1)
for env, A in out.items():
  ms = [m for m in A['none'] if m not in ('lam', 'n')]
  print(f'\n== {env}  (lower is better; mean over seeds, SEM in brackets)')
  print(f'{"arm":<14}{"lam":>7}' + ''.join(f'{m:>14}' for m in ms))
  for k, a in A.items():
    print(f'{k:<14}{a["lam"]:>7.0e}' + ''.join(f'{a[m][0]:>8.4f}({a[m][1]:.3f})' for m in ms))
