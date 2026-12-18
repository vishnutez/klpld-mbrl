"""Error metrics against the true transitions, overall and by stratum.

Rows are (a, s) pairs. "obs" means visited at least once in the dataset (N > 0); the paper averages
the Wasserstein distance over these.
"""
import numpy as np

N_BINS = [(0, 0), (1, 2), (3, 8), (9, 32), (33, np.inf)]          # visit-count strata
P_BINS = [(0, 0), (1e-12, 1e-3), (1e-3, 1e-2), (1e-2, 1.0)]       # true-successor-probability strata
FLOOR = 1e-6                                                       # for KL(P* || P_hat)


def w1_circle(P, Q):
    """Wasserstein-1 between rows of P and Q on S equally spaced points of the unit circle, in
    radians: (2 pi / S) min_c sum_i |D_i - c| with D the cumulative difference; c = median(D)."""
    S = P.shape[-1]
    D = np.cumsum(P - Q, -1)
    med = np.median(D, -1, keepdims=True)
    return (2 * np.pi / S) * np.abs(D - med).sum(-1)


def evaluate(P, Pstar, N):
    """Scalar summaries. P, Pstar (A, S, C); N (A, S)."""
    obs = N > 0
    w1 = w1_circle(P, Pstar)
    tv = 0.5 * np.abs(P - Pstar).sum(-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        kl = np.where(Pstar > 0, Pstar * (np.log(Pstar) - np.log(np.maximum(P, FLOOR))), 0).sum(-1)
    true_succ = Pstar > 1e-3
    supp = ((P < FLOOR) & true_succ).sum(-1) / true_succ.sum(-1)
    out = dict(w1_obs=w1[obs].mean(), w1_all=w1.mean(), tv_obs=tv[obs].mean(),
               kl_obs=kl[obs].mean(), supp_obs=supp[obs].mean(), n_obs=int(obs.sum()))
    for lo, hi in N_BINS:
        m = (N >= lo) & (N <= hi)
        tag = f'N{lo}' if lo == hi else (f'N{lo}+' if np.isinf(hi) else f'N{lo}-{int(hi)}')
        out[f'w1_{tag}'] = w1[m].mean() if m.any() else np.nan
        out[f'frac_{tag}'] = m.mean()
    err = np.abs(P - Pstar)                                        # absolute error mass by P* stratum
    for lo, hi in P_BINS:
        m = (Pstar >= lo) & (Pstar <= hi) & obs[..., None]
        tag = 'p0' if hi == 0 else f'p{lo:g}-{hi:g}'
        out[f'abserr_{tag}'] = err[m].sum() / max(obs.sum(), 1)    # per observed row
    return out


def n_bin_means(x, N):
    """Mean of a per-row quantity x[a, s] within each visit-count stratum."""
    out = {}
    for lo, hi in N_BINS:
        m = (N >= lo) & (N <= hi) & np.isfinite(x)
        tag = f'N{lo}' if lo == hi else (f'N{lo}+' if np.isinf(hi) else f'N{lo}-{int(hi)}')
        out[tag] = x[m].mean() if m.any() else np.nan
    return out
