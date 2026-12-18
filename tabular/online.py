"""Online stage: GPLD's protocol (ICLR App. G), where each estimator steers its own data.

One interaction of 131,072 steps per seed. The agent acts epsilon-greedily on the policy from
policy iteration on its current estimate; epsilon falls linearly from 1 to 0.05 over the first 20%
of steps and then stays. At T = 256 * 2^i the estimate is refit from all transitions so far and
scored by the Wasserstein-1 distance to P* (observed pairs) and the regret of its greedy policy,
computed exactly (planning.expected_return) rather than from 10 sampled episodes.

Usage:
  python -m tabular.online --out OUT --methods mle sg gpld kl --schedules per_state global \\
      --kappas 0.316 1 3.16 10 --jobs 112
runs every (method, schedule, kappa) x seed as one unit (mle once, as const) and writes
<out>/online/rows/<method>__<schedule>__k<kappa>__s<seed>.csv, one row per refit.
Finished units are skipped unless --overwrite. Summarise with tabular.analyze_online.
"""
import tabular  # noqa: F401
import argparse
import csv
import os
import pathlib
import time

import numpy as np

from . import estimators as est
from .metrics import evaluate
from .offline import borrowed_mass
from .planning import expected_return, policy_iteration
from .smoothing import theta_bar
from .vargaus import VarGaus, circle_graph, greedy_colouring


def run_seed(env, W, colours, method, schedule, kappa, seed, steps, probes, opt):
    rng = np.random.default_rng(seed)
    S, A = env.S, env.A
    cdf = np.cumsum(env.P, -1)
    refits = {256 * 2 ** i for i in range(20) if 256 * 2 ** i <= steps}
    c = np.zeros(env.P.shape)
    pi = np.zeros(S, dtype=int)
    s = int(rng.integers(S))
    explore = int(0.2 * steps)
    rows = []
    for t in range(steps):
        eps = max(0.05, 1 - 0.95 * t / explore)
        a = int(rng.integers(A)) if rng.random() < eps else int(pi[s])
        s2 = min(int(np.searchsorted(cdf[a, s], rng.random(), side='right')), S - 1)
        c[a, s, s2] += 1
        s = s2
        T = t + 1
        if T in refits:
            t0 = time.time()
            P, own, warm, info = est.fit(method, c, W, schedule, kappa, colours=colours)
            fit_s = time.time() - t0
            tb = np.nan
            if own is not None or probes > 0:
                tb, _ = theta_bar(method, c, W, schedule, kappa, P, own, warm, env.P, K=probes,
                                  rng=np.random.default_rng(seed), colours=colours)
            pi, _ = policy_iteration(P, env.R, env.gamma)
            ret = expected_return(env.P, env.R, pi)
            m = evaluate(P, env.P, c.sum(-1))
            rows.append(dict(method=method, schedule=schedule, kappa=kappa, seed=seed, T=T,
                             epsilon=eps, borrow=borrowed_mass(P, c)[0], theta_bar=tb, ret=ret,
                             regret=opt - ret,
                             w1_obs=m['w1_obs'], tv_obs=m['tv_obs'], kl_obs=m['kl_obs'],
                             supp_obs=m['supp_obs'], n_obs=m['n_obs'], fit_s=round(fit_s, 3)))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', required=True)
    p.add_argument('--methods', nargs='+', default=['mle', 'sg', 'gpld', 'kl'], choices=est.METHODS)
    p.add_argument('--schedules', nargs='+', default=['per_state'], choices=est.SCHEDULES)
    p.add_argument('--kappas', nargs='+', type=float, default=[1.0])
    p.add_argument('--seeds', nargs='+', type=int, default=list(range(20)))
    p.add_argument('--steps', type=int, default=131_072)
    p.add_argument('--probes', type=int, default=0, help='probe refits for theta-bar (gpld, kl); 0 = skip')
    p.add_argument('--reward-seed', type=int, default=0)
    p.add_argument('--jobs', type=int, default=1)
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args()

    env = VarGaus(reward_seed=args.reward_seed)
    W = circle_graph(env.S)
    colours = greedy_colouring(W)
    opt = expected_return(env.P, env.R, policy_iteration(env.P, env.R, env.gamma)[0])
    rows_dir = pathlib.Path(args.out) / 'online' / 'rows'
    rows_dir.mkdir(parents=True, exist_ok=True)
    configs = []
    for m in args.methods:
        if m == 'mle':
            configs.append((m, 'const', 0.0))
        else:
            configs += [(m, sch, k) for sch in args.schedules for k in args.kappas]
    cost = {'kl': 0, 'gpld': 1, 'sg': 2, 'dirichlet': 3, 'mle': 4}
    units = []
    for m, sch, k in sorted(configs, key=lambda c: cost[c[0]]):
        for sd in args.seeds:
            f = rows_dir / f'{m}__{sch}__k{k:g}__s{sd}.csv'
            if args.overwrite or not f.exists():
                units.append((f, (env, W, colours, m, sch, k, sd, args.steps, args.probes, opt)))
    print(f'{len(units)} units ({len(configs)} configs x {len(args.seeds)} seeds, finished ones skipped); '
          f'optimal return {opt:.1f}', flush=True)
    if args.jobs > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(args.jobs) as ex:
            futs = {ex.submit(_star, j): f for f, j in units}
            for fu in as_completed(futs):
                _write(futs[fu], fu.result())
    else:
        for f, j in units:
            _write(f, _star(j))


def _write(f, rows):
    tmp = f.with_suffix('.tmp')
    with open(tmp, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, f)
    print(f'{f.stem} done, {sum(r["fit_s"] for r in rows):.0f}s fitting', flush=True)


def _star(j):
    return run_seed(*j)


if __name__ == '__main__':
    main()
