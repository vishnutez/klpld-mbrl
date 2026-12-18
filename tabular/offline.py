"""Offline stage: every estimator sees the same transitions.

Dataset `seed` is the first T transitions of one trajectory under the uniform random policy (so the
datasets for different T are nested). A unit of work is one (method, schedule, T, seed): it walks
the kappa grid upward (warm-starting each fit from the previous one) and writes

  <out>/rows/<method>__<schedule>__T<T>__s<seed>.csv  one row per kappa: smoothing, errors, strata
  <out>/est/<method>__<schedule>__T<T>__s<seed>.npz   the estimates (float32), for bias/variance

`analyze.py` aggregates both. MLE does not depend on the schedule and runs under `const` only.

Smoothing strength is recorded two ways:
  borrow     mean over visited rows of TV(P_hat_s, p_hat_s): the mass each row moved away from its own
             empirical distribution. Method-neutral and does not use the truth: the headline axis.
  theta_bar  1 - the own-data weight (exact for linear smoothers, probed for gpld and kl). For gpld it
             is not a weight: a count at a low-probability successor moves GPLD's estimate by more
             than it moves the MLE (own > 1), because the L2 penalty's curvature is absolute while
             the likelihood's grows as c / P^2.

The grid stops early once smoothing saturates: two consecutive kappa steps that raise `borrow` by
less than 1% (with borrow > 0.05). Those fits carry no information and are the slowest.

Usage:
  python -m tabular.offline --out OUT [--methods ...] [--jobs 32]     # all units, local pool
  python -m tabular.offline --out OUT --list                          # number of units
"""
import tabular  # noqa: F401  (pins BLAS threads before numpy loads)
import argparse
import csv
import itertools
import os
import pathlib
import time

import numpy as np

from . import estimators as est
from .metrics import evaluate, n_bin_means
from .smoothing import theta_bar
from .vargaus import VarGaus, circle_graph, counts_from, greedy_colouring

T_GRID = [256 * 2 ** i for i in range(10)]                     # 256 ... 131072, as in the paper
KAPPAS = list(np.round(np.logspace(-2, 4, 13), 6))             # half-decade grid
SOLVER_KW = dict(gpld=dict(tol=1e-10), kl=dict(tol=1e-10))


def dataset(env, seed, T):
    """First T transitions of the uniform-policy trajectory `seed` (nested in T)."""
    rng = np.random.default_rng(10_000 + seed)
    acts = rng.integers(env.A, size=max(T_GRID))
    tr = env.trajectory(T, lambda t, s, r: acts[t], np.random.default_rng(20_000 + seed))
    return counts_from(tr, env.S, env.A)


def borrowed_mass(P, c):
    """Mean over visited (s, a) of TV(P_s, p_hat_s), and the per-row values."""
    N = c.sum(-1)
    tv = 0.5 * np.abs(P - est.mle(c)).sum(-1)
    return tv[N > 0].mean(), tv


def units(args):
    return [(m, sch, T, s) for m, sch, T, s in itertools.product(args.methods, args.schedules, args.T, args.seeds)
            if not (m == 'mle' and sch != args.schedules[0])]


def run_unit(args, method, schedule, T, seed):
    out = pathlib.Path(args.out)
    tag = f'{method}__{schedule}__T{T}__s{seed}'
    rows_f, est_f = out / 'rows' / f'{tag}.csv', out / 'est' / f'{tag}.npz'
    if rows_f.exists() and not args.overwrite:
        return tag, 'skip'
    env = VarGaus(reward_seed=args.reward_seed)
    W = circle_graph(env.S)
    colours = greedy_colouring(W)
    kappas = [0.0] if method == 'mle' else args.kappas
    c = dataset(env, seed, T)
    N = c.sum(-1)
    rows, Ps, warm, prev = [], [], None, []
    for kappa in kappas:                                        # ascending: warm-start along the grid
        t0 = time.time()
        P, own, warm, info = est.fit(method, c, W, schedule, kappa, warm=warm, colours=colours,
                                     **SOLVER_KW.get(method, {}))
        t_fit = time.time() - t0
        tb, own = theta_bar(method, c, W, schedule, kappa, P, own, warm, env.P, K=args.probes,
                            eps=args.eps, rng=np.random.default_rng(seed), colours=colours,
                            **SOLVER_KW.get(method, {}))
        b, tv = borrowed_mass(P, c)
        r = dict(method=method, schedule=schedule, T=T, seed=seed, kappa=kappa, borrow=b, theta_bar=tb,
                 fit_s=round(t_fit, 3), probe_s=round(time.time() - t0 - t_fit, 3),
                 iters=info.get('iters', info.get('sweeps', 0)),
                 resid=max(info.get('r', 0), info.get('s', 0), info.get('dP', 0)))
        r.update({f'borrow_{k}': v for k, v in n_bin_means(tv, N).items()})
        r.update({f'theta_{k}': 1 - v for k, v in n_bin_means(own, N).items()})
        r.update(evaluate(P, env.P, N))
        rows.append(r)
        Ps.append(P.astype(np.float32))
        prev.append(b)
        if len(prev) >= 3 and b > 0.05 and all(prev[-i] - prev[-i - 1] < 0.01 * prev[-i] for i in (1, 2)):
            break                                               # saturated
    for f in (rows_f, est_f):
        f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(est_f.with_suffix('.tmp.npz'), P=np.stack(Ps), kappa=np.array(kappas[:len(Ps)]), N=N)
    os.replace(est_f.with_suffix('.tmp.npz'), est_f)
    tmp = rows_f.with_suffix('.tmp')
    with open(tmp, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, rows_f)                                     # written last: marks the unit done
    return tag, f'{len(rows)} fits, {sum(x["fit_s"] + x["probe_s"] for x in rows):.0f}s'


def _run_star(au):
    args, u = au
    return run_unit(args, *u)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', required=True)
    p.add_argument('--methods', nargs='+', default=list(est.METHODS), choices=est.METHODS)
    p.add_argument('--schedules', nargs='+', default=list(est.SCHEDULES), choices=est.SCHEDULES)
    p.add_argument('--T', nargs='+', type=int, default=T_GRID)
    p.add_argument('--seeds', nargs='+', type=int, default=list(range(20)))
    p.add_argument('--kappas', nargs='+', type=float, default=KAPPAS)
    p.add_argument('--probes', type=int, default=4, help='probe refits per fit for theta-bar (gpld, kl)')
    p.add_argument('--eps', type=float, default=1e-3)
    p.add_argument('--reward-seed', type=int, default=0)
    p.add_argument('--jobs', type=int, default=1)
    p.add_argument('--list', action='store_true', help='print the number of units and exit')
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args()
    args.kappas = sorted(args.kappas)
    U = units(args)
    # slowest first (kl, then gpld; small T is slowest), so the pool's tail is short
    cost = {'kl': 3, 'gpld': 2}
    U.sort(key=lambda u: (-cost.get(u[0], 0), u[2]))
    if args.list:
        print(len(U))
        return
    if args.jobs > 1 and len(U) > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(args.jobs) as ex:
            for f in as_completed([ex.submit(_run_star, (args, u)) for u in U]):
                print(*f.result(), flush=True)
    else:
        for u in U:
            print(*run_unit(args, *u), flush=True)


if __name__ == '__main__':
    main()
