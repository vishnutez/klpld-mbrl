#!/usr/bin/env python3
"""Score and compare the runs of one or more slurm/launch.py sweeps.

Runs are found from the sweep specs, so nothing is parsed out of logdir names:
each run directory <root>/<sweep>/<task>__<arm>__s<seed>/ holds a logdir whose
evaluation_score.jsonl gives (environment step, eval return).

Per run (the paper's protocol, App. H):
  final  mean eval return over the last `--final-window` env steps before the
         horizon (default 100k)
  nAUC   trapezoidal area under the eval curve from `--nauc-start` env steps
         (default 10k) to the horizon, divided by the steps elapsed, so it is
         on the return scale

Across seeds and tasks:
  per (task, arm): mean and SEM over seeds
  --ref ARM: each arm's per-task mean divided by ARM's ("normalized"),
             averaged (mean and median) over tasks, with a 95% stratified
             bootstrap CI that resamples seeds within each task for both arms
  --compare A:B: the same ratio of A to B, plus the number of tasks where A's
             mean is higher and a two-sided sign test

  python analyze_sweep.py slurm/sweeps/phase1.toml --ref baseline \\
      --compare fisher-score:gpld --out ../runs/phase1/analysis

Writes runs.csv, curves.csv, summary.csv and aggregate.json to --out, and
prints the tables. Only runs marked DONE are scored unless
--include-incomplete is given (useful for watching a sweep in progress).
"""

import argparse
import csv
import json
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / 'slurm'))
import launch  # noqa: E402  (sweep spec loading and run layout)

RUN_ARM_DEFAULTS = dict(STEPS=500000, REPEAT=2)   # as in run_arm.sh
METRICS = ('final', 'nauc')


def read_curve(run_dir):
  """(steps, returns) from the newest logdir; evals at one step are averaged."""
  logdirs = sorted(
      p.parent for p in (pathlib.Path(run_dir) / 'logdir').glob(
          '*/evaluation_score.jsonl'))
  if not logdirs:
    return None, 0
  rows = {}
  with open(logdirs[-1] / 'evaluation_score.jsonl') as f:
    for line in f:
      line = line.strip()
      if not line:
        continue
      d = json.loads(line)
      if 'eval_episode/score' in d:
        rows.setdefault(int(d['step']), []).append(float(d['eval_episode/score']))
  steps = np.array(sorted(rows), dtype=np.float64)
  returns = np.array([np.mean(rows[s]) for s in sorted(rows)])
  return (steps, returns), len(logdirs)


def score_run(steps, returns, horizon, final_window, nauc_start):
  """final return and nAUC of one eval curve; None where undefined."""
  inside = steps <= horizon
  steps, returns = steps[inside], returns[inside]
  out = dict(final=None, nauc=None, last_step=float(steps[-1]) if len(steps) else 0.0)
  last = steps > horizon - final_window
  if last.any():
    out['final'] = float(returns[last].mean())
  keep = steps >= nauc_start
  if keep.sum() >= 2:
    x, y = steps[keep], returns[keep]
    area = float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2))
    out['nauc'] = area / float(x[-1] - x[0])
  return out


def collect(sweep_paths, args):
  """One record per scored run, plus a list of runs left out and why."""
  records, skipped, arm_env = [], [], {}
  for path in sweep_paths:
    spec = launch.load_sweep(path)
    env = {**RUN_ARM_DEFAULTS, **spec['env']}
    horizon = int(env['STEPS']) * int(env['REPEAT'])
    for arm in spec['arms']:
      prev = arm_env.setdefault(arm['name'], arm['env'])
      if prev != arm['env']:
        print(f'warning: arm {arm["name"]!r} has different settings in '
              f'{path}: {arm["env"]} vs {prev}', file=sys.stderr)
    for run in launch.expand_runs(spec):
      task, arm, seed = run['id'].split('__')
      state = launch.run_state(run)
      if state != 'done' and not args.include_incomplete:
        skipped.append((run['id'], state))
        continue
      curve, n_logdirs = read_curve(run['dir'])
      if curve is None or not len(curve[0]):
        skipped.append((run['id'], f'{state}, no eval scores'))
        continue
      if n_logdirs > 1:
        print(f'note: {run["id"]} has {n_logdirs} logdirs (retries); '
              'using the newest', file=sys.stderr)
      steps, returns = curve
      scores = score_run(steps, returns, horizon, args.final_window,
                         args.nauc_start)
      records.append(dict(
          sweep=spec['name'], task=task, arm=arm, seed=int(seed[1:]),
          state=state, horizon=horizon, steps=steps, returns=returns,
          **scores))
  return records, skipped


def by_task_arm(records, metric):
  """{task: {arm: array of per-seed values}}, dropping undefined values."""
  table = {}
  for r in records:
    if r[metric] is not None:
      table.setdefault(r['task'], {}).setdefault(r['arm'], []).append(r[metric])
  return {t: {a: np.array(v) for a, v in arms.items()} for t, arms in table.items()}


def ratio_stats(table, num, den, boot, rng):
  """Per-task ratio of mean(num) / mean(den), aggregated over tasks.

  The CI is a stratified bootstrap: within each task, seeds of each arm are
  resampled with replacement and the task's ratio recomputed.
  """
  tasks = sorted(t for t in table if num in table[t] and den in table[t])
  if not tasks:
    return None
  ratios, draws, ahead, ties = [], [], 0, 0
  for t in tasks:
    a, b = table[t][num], table[t][den]
    ratios.append(a.mean() / b.mean())
    ia = rng.integers(0, len(a), (boot, len(a)))
    ib = rng.integers(0, len(b), (boot, len(b)))
    draws.append(a[ia].mean(1) / b[ib].mean(1))
    ahead += a.mean() > b.mean()
    ties += a.mean() == b.mean()
  ratios, draws = np.array(ratios), np.stack(draws, 1)   # draws: [boot, tasks]
  ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
  n = len(tasks) - ties
  k = min(ahead, n - ahead)
  sign_p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
  return dict(
      tasks=tasks, per_task=dict(zip(tasks, ratios.tolist())),
      mean=float(ratios.mean()), mean_ci=ci(draws.mean(1)),
      median=float(np.median(ratios)), median_ci=ci(np.median(draws, 1)),
      ahead=int(ahead), ties=int(ties), n_tasks=len(tasks), sign_p=float(sign_p))


def write_outputs(out, records, tables):
  out.mkdir(parents=True, exist_ok=True)
  with open(out / 'runs.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['sweep', 'task', 'arm', 'seed', 'state', 'horizon', 'last_step',
                'final', 'nauc'])
    for r in records:
      w.writerow([r['sweep'], r['task'], r['arm'], r['seed'], r['state'],
                  r['horizon'], int(r['last_step']), r['final'], r['nauc']])
  with open(out / 'curves.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['task', 'arm', 'seed', 'env_step', 'eval_return'])
    for r in records:
      for s, y in zip(r['steps'], r['returns']):
        w.writerow([r['task'], r['arm'], r['seed'], int(s), y])
  with open(out / 'summary.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['task', 'arm', 'metric', 'n_seeds', 'mean', 'sem'])
    for metric, table in tables.items():
      for task in sorted(table):
        for arm in sorted(table[task]):
          v = table[task][arm]
          w.writerow([task, arm, metric, len(v), v.mean(), sem(v)])


def sem(v):
  return float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else float('nan')


def print_tables(tables):
  for metric, table in tables.items():
    arms = sorted({a for t in table.values() for a in t})
    print(f'\n{metric} (mean ± SEM over seeds, n in brackets)')
    print(f'  {"task":28s}' + ''.join(f'{a:>24s}' for a in arms))
    for task in sorted(table):
      cells = []
      for a in arms:
        v = table[task].get(a)
        cells.append(f'{v.mean():9.1f} ± {sem(v):6.1f} [{len(v)}]'
                     if v is not None else ' ' * 22 + '—')
      print(f'  {task:28s}' + ''.join(f'{c:>24s}' for c in cells))


def print_ratio(label, stats):
  if stats is None:
    print(f'  {label}: no task has both arms')
    return
  print(f'  {label}: mean {stats["mean"]:.3f} '
        f'[{stats["mean_ci"][0]:.3f}, {stats["mean_ci"][1]:.3f}], '
        f'median {stats["median"]:.3f} '
        f'[{stats["median_ci"][0]:.3f}, {stats["median_ci"][1]:.3f}], '
        f'ahead on {stats["ahead"]}/{stats["n_tasks"]} '
        f'(ties {stats["ties"]}), sign test p={stats["sign_p"]:.3g}')


def main(argv=None):
  p = argparse.ArgumentParser(
      description=__doc__.split('\n')[0],
      formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
  p.add_argument('sweeps', nargs='+', help='sweep TOML files')
  p.add_argument('--ref', help='arm to normalise by, e.g. baseline')
  p.add_argument('--compare', action='append', default=[], metavar='A:B',
                 help='head-to-head ratio of arm A to arm B (repeatable)')
  p.add_argument('--out', help='output directory (default: <first sweep>/analysis)')
  p.add_argument('--final-window', type=float, default=100_000)
  p.add_argument('--nauc-start', type=float, default=10_000)
  p.add_argument('--boot', type=int, default=10_000)
  p.add_argument('--seed', type=int, default=0, help='bootstrap RNG seed')
  p.add_argument('--include-incomplete', action='store_true',
                 help='also score runs that are not DONE (partial curves)')
  args = p.parse_args(argv)

  records, skipped = collect(args.sweeps, args)
  out = pathlib.Path(args.out) if args.out else (
      launch.sweep_dir(launch.load_sweep(args.sweeps[0])) / 'analysis')
  print(f'scored {len(records)} runs; left out {len(skipped)}')
  for run_id, why in skipped:
    print(f'  - {run_id}: {why}')
  if not records:
    return
  tables = {m: by_task_arm(records, m) for m in METRICS}
  write_outputs(out, records, tables)
  print_tables(tables)

  rng = np.random.default_rng(args.seed)
  aggregate = {}
  arms = sorted({r['arm'] for r in records})
  pairs = [(a, args.ref, f'normalized {a} / {args.ref}')
           for a in arms if args.ref and a != args.ref]
  for spec in args.compare:
    a, b = spec.split(':')
    pairs.append((a, b, f'{a} vs {b}'))
  for metric, table in tables.items():
    if pairs:
      print(f'\n{metric} ratios (95% stratified bootstrap CI, {args.boot} resamples)')
    for a, b, label in pairs:
      stats = ratio_stats(table, a, b, args.boot, rng)
      print_ratio(label, stats)
      aggregate.setdefault(metric, {})[f'{a}/{b}'] = stats
  (out / 'aggregate.json').write_text(json.dumps(dict(
      sweeps=[str(pathlib.Path(s).resolve()) for s in args.sweeps],
      final_window=args.final_window, nauc_start=args.nauc_start,
      boot=args.boot, seed=args.seed, ratios=aggregate,
      skipped=[dict(run=r, reason=w) for r, w in skipped]), indent=1))
  print(f'\nwrote {out}/{{runs,curves,summary}}.csv and aggregate.json')


if __name__ == '__main__':
  main()
