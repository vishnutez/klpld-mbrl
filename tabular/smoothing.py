"""Smoothing strength theta-bar: the average weight a visited row puts on its neighbours.

A row puts 1 - theta_s on its own data. For the linear smoothers (mle, dirichlet, sg) the own weight
is exact: own_s = S_ss of P = S P_hat. For gpld and kl it is measured by a masked finite-difference
probe:

  * pick a direction per visited row, d_s = e_x - p_hat_s with x ~ P*_s restricted to successors
    observed under the action (for a linear smoother any direction gives S_ss);
  * draw a mask sigma_s ~ Bernoulli(1/2) and refit with counts c_s + eps N_s sigma_s d_s, which keeps
    N_s and stays nonnegative;
  * estimate own_s = 2 (2 sigma_s - 1) <P'_s - P_s, d_s> / (eps ||d_s||^2).

With dP_s = sum_k sigma_k J_sk d_k, E[(2 sigma_s - 1) sigma_k] = 1/2 if k = s and 0 otherwise, so the
estimate is unbiased for <J_ss d_s, d_s>/||d_s||^2 (up to O(eps) curvature); the other rows' effects
average out. Each probe costs one warm-started refit.
"""
import numpy as np

from . import estimators as est


def theta_bar_exact(own, N):
    return 1.0 - own[N > 0].mean()


def probe_own(method, c, W, schedule, kappa, P, warm, Pstar, K=8, eps=1e-3, rng=None,
              colours=None, **kw):
    """Per-row own-weight estimates (A, S), NaN on unvisited rows, averaged over K probes."""
    rng = np.random.default_rng(0) if rng is None else rng
    A, S, C = c.shape
    N = c.sum(-1)
    vis = N > 0
    phat = est.mle(c)
    acc = np.zeros((A, S))
    cnt = np.zeros((A, S))
    # Successors are drawn from P*_s restricted to those observed somewhere under the action, so
    # the probe never creates a new successor (which would also invalidate the warm start).
    seen = c.sum(1) > 0                                        # (A, C)
    # A row with one observed successor y has d = 0 at x = y, so y is excluded there.
    allowed = np.broadcast_to(seen[:, None, :], (A, S, C)) & ~(phat >= 1 - 1e-12)
    q = Pstar * allowed
    qs = q.sum(-1, keepdims=True)
    q = np.where(qs > 0, q / np.maximum(qs, 1e-300),
                 allowed / np.maximum(allowed.sum(-1, keepdims=True), 1))
    q[q.sum(-1) == 0] = 1.0 / C                                # nothing allowed (rare): any successor
    for _ in range(K):
        x = np.array([[rng.choice(C, p=q[a, s]) for s in range(S)] for a in range(A)])
        d = -phat.copy()
        d[np.arange(A)[:, None], np.arange(S)[None, :], x] += 1.0
        nd = (d * d).sum(-1)
        sig = (rng.random((A, S)) < 0.5) & vis & (nd > 1e-12)
        c2 = c + eps * (N * sig)[..., None] * d
        P2 = est.fit(method, c2, W, schedule, kappa, warm=warm, colours=colours, **kw)[0]
        inner = ((P2 - P) * d).sum(-1)
        ok = nd > 1e-12                                        # d = 0 when x is the row's only successor
        acc += np.where(ok, 2 * (2 * sig - 1) * inner / (eps * np.maximum(nd, 1e-300)), 0)
        cnt += ok
    own = acc / np.maximum(cnt, 1)
    own[~vis | (cnt == 0)] = np.nan
    return own


def theta_bar(method, c, W, schedule, kappa, P, own, warm, Pstar, K=8, eps=1e-3, rng=None,
              colours=None, **kw):
    """Returns (theta_bar, own per row). Exact for linear methods, probed otherwise."""
    N = c.sum(-1)
    if own is None:
        own = probe_own(method, c, W, schedule, kappa, P, warm, Pstar, K, eps, rng, colours, **kw)
    return 1.0 - np.nanmean(np.where(N > 0, own, np.nan)), own
