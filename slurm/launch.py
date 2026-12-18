#!/usr/bin/env python3
"""Launch a sweep of run_arm.sh runs as a SLURM job array.

A sweep is a TOML file (see slurm/sweeps/). Its runs are the product
arms x tasks x seeds. Each array task gets one GPU and runs `pack` of them
side by side, each through run_arm.sh with its own LOGDIR_ROOT.

  python slurm/launch.py plan   slurm/sweeps/pilot_pack1.toml   # show, write nothing
  python slurm/launch.py submit slurm/sweeps/pilot_pack1.toml   # write files, sbatch
  python slurm/launch.py status slurm/sweeps/pilot_pack1.toml

Each run's directory, <root>/<sweep>/<run_id>/, holds run_arm.sh's logdir,
train.log, and status markers: STARTED, then DONE or FAILED (with the exit
code). submit only takes runs that have never started; add --retry-failed or
--retry-incomplete to resubmit those. "Incomplete" means STARTED with no
outcome, e.g. a job that hit its time limit -- check squeue before retrying,
since a still-running job looks the same.

Stdlib only (needs Python >= 3.11 for tomllib), so it runs before the
training environment is activated.
"""

import argparse
import datetime
import itertools
import json
import os
import pathlib
import shlex
import subprocess
import sys
import tomllib

REPO = pathlib.Path(__file__).resolve().parents[1]

DEFAULTS = dict(
    root=str(REPO.parent / 'runs'),
    account=None,
    qos='standard',
    partition=None,
    exclude=[],           # nodes to avoid, e.g. ones with a broken /scratch view
    time='06:00:00',
    pack=1,
    cpus_per_run=24,      # 16 train + 4 eval env processes + headroom
    mem_per_run_gb=48,
    max_concurrent=None,  # cap on simultaneously running array tasks
    setup=[],             # shell lines run before training, e.g. conda activate
    env={},               # run_arm.sh variables shared by every run
    wandb=None,           # {project, entity}: also log each run to wandb
)


def load_sweep(path):
  path = pathlib.Path(path)
  with open(path, 'rb') as f:
    spec = tomllib.load(f)
  spec = {**DEFAULTS, **spec}
  spec.setdefault('name', path.stem)
  for key in ('tasks', 'seeds', 'arms'):
    if not spec.get(key):
      raise SystemExit(f'{path}: "{key}" must be a non-empty list')
  names = [arm['name'] for arm in spec['arms']]
  if len(set(names)) != len(names):
    raise SystemExit(f'{path}: arm names must be unique, got {names}')
  for arm in spec['arms']:
    if 'ARM' not in arm.get('env', {}):
      raise SystemExit(f'{path}: arm {arm["name"]!r} has no env.ARM')
  if int(spec['pack']) < 1:
    raise SystemExit(f'{path}: pack must be >= 1')
  return spec


def sweep_dir(spec):
  return pathlib.Path(spec['root']) / spec['name']


def expand_runs(spec):
  """One dict per run: id, directory and the run_arm.sh environment."""
  runs = []
  for task, arm, seed in itertools.product(
      spec['tasks'], spec['arms'], spec['seeds']):
    run_id = f'{task}__{arm["name"]}__s{seed}'
    run_dir = sweep_dir(spec) / run_id
    env = {k: str(v) for k, v in spec['env'].items()}
    env.update({k: str(v) for k, v in arm['env'].items()})
    env.update(
        ENV_NAME=task, SEEDS=str(seed), LOGDIR_ROOT=str(run_dir / 'logdir'))
    if spec['wandb']:
      # One wandb run per launcher run, grouped by sweep; run_arm.sh turns on
      # the wandb logger output when WANDB=1.
      env.update(
          WANDB='1', WANDB_PROJECT=spec['wandb']['project'],
          WANDB_RUN_GROUP=spec['name'], WANDB_NAME=run_id,
          WANDB_JOB_TYPE=arm['name'], WANDB_DIR=str(run_dir),
          WANDB_TAGS=f'{task},{arm["name"]},{spec["name"]}')
      if spec['wandb'].get('entity'):
        env['WANDB_ENTITY'] = spec['wandb']['entity']
    if int(spec['pack']) > 1:
      # Several runs share one GPU: allocate on demand instead of grabbing it.
      env['PREALLOC'] = 'False'
    runs.append(dict(id=run_id, dir=str(run_dir), env=env))
  return runs


def run_state(run):
  d = pathlib.Path(run['dir'])
  if (d / 'DONE').exists():
    return 'done'
  if (d / 'FAILED').exists():
    return 'failed'
  if (d / 'STARTED').exists():
    return 'incomplete'
  return 'new'


def select(runs, retry_failed, retry_incomplete):
  wanted = {'new'}
  if retry_failed:
    wanted.add('failed')
  if retry_incomplete:
    wanted.add('incomplete')
  return [r for r in runs if run_state(r) in wanted]


def chunks(runs, pack):
  return [runs[i:i + pack] for i in range(0, len(runs), pack)]


def sbatch_script(spec, manifest, num_chunks):
  pack = int(spec['pack'])
  array = f'0-{num_chunks - 1}'
  if spec['max_concurrent']:
    array += f'%{int(spec["max_concurrent"])}'
  logs = sweep_dir(spec) / 'slurm'
  lines = [
      '#!/bin/bash',
      f'#SBATCH --job-name=klpld-{spec["name"]}',
      '#SBATCH --gres=gpu:1',
      f'#SBATCH --cpus-per-task={pack * int(spec["cpus_per_run"])}',
      f'#SBATCH --mem={pack * int(spec["mem_per_run_gb"])}G',
      f'#SBATCH --time={spec["time"]}',
      f'#SBATCH --array={array}',
      f'#SBATCH --output={logs}/%A_%a.out',
  ]
  if spec['account']:
    lines.append(f'#SBATCH --account={spec["account"]}')
  if spec['qos']:
    lines.append(f'#SBATCH --qos={spec["qos"]}')
  if spec['partition']:
    lines.append(f'#SBATCH --partition={spec["partition"]}')
  if spec['exclude']:
    lines.append(f'#SBATCH --exclude={",".join(spec["exclude"])}')
  lines += ['', 'set -eo pipefail', *spec['setup'], f'cd {shlex.quote(str(REPO))}',
            'python3 slurm/launch.py run-chunk '
            f'{shlex.quote(str(manifest))} "$SLURM_ARRAY_TASK_ID"', '']
  return '\n'.join(lines)


def cmd_plan(args, submit=False):
  spec = load_sweep(args.sweep)
  runs = expand_runs(spec)
  todo = select(runs, args.retry_failed, args.retry_incomplete)
  groups = chunks(todo, int(spec['pack']))
  states = [run_state(r) for r in runs]
  print(f'sweep {spec["name"]}: {len(runs)} runs '
        f'({len(spec["tasks"])} tasks x {len(spec["arms"])} arms x '
        f'{len(spec["seeds"])} seeds)')
  for s in ('new', 'done', 'failed', 'incomplete'):
    print(f'  {s:10s} {states.count(s)}')
  print(f'to launch: {len(todo)} runs in {len(groups)} array tasks '
        f'(pack={spec["pack"]}, one GPU each)')
  if not todo:
    print('nothing to do.')
    return
  stamp = datetime.datetime.now().strftime('%Y%m%dT%H%M%S')
  manifest = sweep_dir(spec) / f'manifest_{stamp}.json'
  script = sbatch_script(spec, manifest, len(groups))
  if not submit:
    for i, group in enumerate(groups):
      print(f'  task {i}: ' + ', '.join(r['id'] for r in group))
    print('\n--- sbatch script (not written) ---\n' + script)
    return
  (sweep_dir(spec) / 'slurm').mkdir(parents=True, exist_ok=True)
  manifest.write_text(json.dumps(dict(
      sweep=spec['name'], source=str(pathlib.Path(args.sweep).resolve()),
      chunks=groups), indent=1))
  script_path = sweep_dir(spec) / f'job_{stamp}.sbatch'
  script_path.write_text(script)
  out = subprocess.run(['sbatch', str(script_path)], capture_output=True,
                       text=True)
  print(out.stdout.strip() or out.stderr.strip())
  if out.returncode != 0:
    raise SystemExit(out.returncode)
  print(f'manifest: {manifest}\nscript:   {script_path}')


def cmd_status(args):
  spec = load_sweep(args.sweep)
  runs = expand_runs(spec)
  for r in runs:
    state = run_state(r)
    extra = ''
    if state == 'failed':
      extra = ' rc=' + (pathlib.Path(r['dir']) / 'FAILED').read_text().strip()
    print(f'{state:10s} {r["id"]}{extra}')
  states = [run_state(r) for r in runs]
  print(', '.join(f'{s}={states.count(s)}'
                  for s in ('done', 'failed', 'incomplete', 'new')))


def cmd_run_chunk(args):
  """Runs one array task's group of runs in parallel on its GPU."""
  manifest = json.loads(pathlib.Path(args.manifest).read_text())
  group = manifest['chunks'][int(args.index)]
  job = os.environ.get('SLURM_JOB_ID', 'local')
  procs = []
  for run in group:
    d = pathlib.Path(run['dir'])
    d.mkdir(parents=True, exist_ok=True)
    for marker in ('DONE', 'FAILED'):
      (d / marker).unlink(missing_ok=True)
    (d / 'STARTED').write_text(
        f'{job} {datetime.datetime.now().isoformat(timespec="seconds")}\n')
    log = open(d / 'train.log', 'a')
    env = {**os.environ, **run['env']}
    print(f'[{run["id"]}] starting', flush=True)
    procs.append((run, log, subprocess.Popen(
        ['bash', 'run_arm.sh'], cwd=REPO, env=env, stdout=log,
        stderr=subprocess.STDOUT)))
  failed = 0
  for run, log, proc in procs:
    rc = proc.wait()
    log.close()
    d = pathlib.Path(run['dir'])
    if rc == 0:
      (d / 'DONE').write_text(
          datetime.datetime.now().isoformat(timespec='seconds') + '\n')
    else:
      (d / 'FAILED').write_text(f'{rc}\n')
      failed += 1
    print(f'[{run["id"]}] exit {rc}', flush=True)
  sys.exit(1 if failed else 0)


def main():
  parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  sub = parser.add_subparsers(dest='cmd', required=True)
  for name in ('plan', 'submit'):
    p = sub.add_parser(name)
    p.add_argument('sweep')
    p.add_argument('--retry-failed', action='store_true')
    p.add_argument('--retry-incomplete', action='store_true')
  p = sub.add_parser('status')
  p.add_argument('sweep')
  p = sub.add_parser('run-chunk')
  p.add_argument('manifest')
  p.add_argument('index')
  args = parser.parse_args()
  if args.cmd == 'plan':
    cmd_plan(args)
  elif args.cmd == 'submit':
    cmd_plan(args, submit=True)
  elif args.cmd == 'status':
    cmd_status(args)
  else:
    cmd_run_chunk(args)


if __name__ == '__main__':
  main()
