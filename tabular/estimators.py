"""Transition estimators for the tabular comparison (notes/experiment_plan_klpld.md).

All work on counts c[a, s, x] = N(s, a, x) and the shared graph W (S, S). The coefficient enters as
a per-row lambda_s (from a schedule) and, for the graph methods, as edge weights
Wl[s, k] = W[s, k] (lambda_s + lambda_k) / 2 (GPLD App. G; symmetric). Actions are independent.

  mle        N(s,a,x)/N(s,a); uniform where N(s,a) = 0.
  dirichlet  (c + alpha_s / C) / (N + alpha_s), alpha_s = lambda_s: shrinkage toward uniform
             with no neighbours.
  sg         stop-gradient KL equilibrium, eq. (4) of the draft: (N + L) P = c, L the Laplacian
             of Wl. One linear solve per action.
  gpld       GPLD's exact estimator (ICLR App. F, eq. 11):
             min -sum c log P + sum_{unordered s,k} Wl_sk ||P_s - P_k||^2. Default solver: exact
             block-coordinate descent (gpld_bcd_action); solver='admm' runs App. F's ADMM. Both
             reach the same minimizer (tested); ADMM is slow when data are sparse.
  kl         joint KL smoothing (notes/joint_kl_smoothing_solver.md):
             min -sum c log P + sum_s sum_k Wl_sk KL(P_k || P_s)  (Jeffreys per edge),
             solved by exact block-coordinate descent (Lambert W rows), warm-started from sg.

Convention check: per row, sg's stationarity is N_s p_s + sum_k Wl_sk P_k = (N_s + S_s) P_s, so
its mixing weight is theta_s = S_s / (N_s + S_s) with S_s = sum_k Wl_sk (Prop. 3.1).
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .vargaus import greedy_colouring

METHODS = ('mle', 'dirichlet', 'sg', 'gpld', 'kl')
SCHEDULES = ('const', 'global', 'per_state')
NEG = -1e250                       # stands in for log 0 inside weighted sums (avoids 0 * -inf)


# ----------------------------------------------------------------------------- coefficients

def lam_rows(N, schedule, kappa):
    """Per-row coefficient lambda[a, s] for visit counts N[a, s]."""
    A, S = N.shape
    T = N.sum()
    if schedule == 'const':
        return np.full((A, S), float(kappa))
    if schedule == 'global':                                   # kappa sqrt(|S||A| / T)
        return np.full((A, S), kappa * np.sqrt(S * A / max(T, 1)))
    if schedule == 'per_state':                                # kappa / sqrt(N); kappa if unvisited
        return kappa / np.sqrt(np.maximum(N, 1))
    raise ValueError(schedule)


def edge_weights(W, lam):
    """Wl[a] = W * (lam[a, s] + lam[a, k]) / 2, shape (A, S, S)."""
    return W[None] * 0.5 * (lam[:, :, None] + lam[:, None, :])


def laplacian(Wl):
    return np.diag(Wl.sum(1)) - Wl


# ----------------------------------------------------------------------------- closed forms

def mle(c):
    N = c.sum(-1, keepdims=True)
    C = c.shape[-1]
    return np.where(N > 0, c / np.maximum(N, 1e-300), 1.0 / C)


def dirichlet(c, lam):
    """Returns (P, own) with own[a, s] = N / (N + alpha), the weight on the row's own data."""
    N = c.sum(-1)
    C = c.shape[-1]
    den = N + lam
    P = np.where(den[..., None] > 0, (c + lam[..., None] / C) / np.maximum(den, 1e-300)[..., None], 1.0 / C)
    own = np.where(den > 0, N / np.maximum(den, 1e-300), 1.0)
    return P, own


def sg_action(c, Wl):
    """eq. (4) for one action. Returns (P, own) with own_s = [(N + L)^{-1} N]_ss."""
    S, C = c.shape
    N = c.sum(1)
    if N.sum() == 0:
        return np.full((S, C), 1.0 / C), np.ones(S)
    if Wl.sum() == 0:
        return mle(c), np.ones(S)
    M = np.diag(N) + laplacian(Wl)
    Minv = np.linalg.inv(M)                                    # S = 256: dense is fine
    P = Minv @ c
    P = np.maximum(P, 0)
    P /= P.sum(1, keepdims=True)
    own = np.diag(Minv) * N
    return P, own


def sg(c, Wl):
    out = [sg_action(c[a], Wl[a]) for a in range(c.shape[0])]
    return np.stack([o[0] for o in out]), np.stack([o[1] for o in out])


# ----------------------------------------------------------------------------- GPLD: ADMM

def _theta_step(a, c, rho, tol=1e-14, max_iter=200):
    """Row-wise argmin_{theta in simplex} -sum c log theta + rho/2 ||theta - a||^2 (App. F, eq. 12).
    theta(eta) = [(rho a - eta) + sqrt((rho a - eta)^2 + 4 rho c)] / (2 rho), with eta per row the
    root of sum theta = 1. That sum is convex and decreasing in eta, so Newton started left of the
    root (eta = rho (max a - 1), where the sum is >= 1) converges monotonically."""
    rho = np.broadcast_to(np.asarray(rho, float), a.shape[:1])[:, None]     # scalar or per row
    eta = rho[:, 0] * (a.max(1) - 1.0)
    for _ in range(max_iter):
        v = rho * a - eta[:, None]
        r = np.sqrt(v * v + 4 * rho * c)
        rs = np.maximum(r, 1e-300)
        th = np.where(v >= 0, (v + r) / (2 * rho), 2 * c / np.maximum(r - v, 1e-300))
        dq = np.where(v >= 0, 1 + v / rs, 4 * rho * c / np.maximum(rs * (r - v), 1e-300))
        g = th.sum(1) - 1
        if np.abs(g).max() < tol:
            break
        dg = -(dq / (2 * rho)).sum(1)                          # d(sum theta)/d eta < 0
        eta = eta - g / np.minimum(dg, -1e-300)
    return th


def gpld_objective(P, c, Wl):
    with np.errstate(divide='ignore', invalid='ignore'):
        nll = -np.where(c > 0, c * np.log(P), 0).sum()
    return nll + np.einsum('sx,st,tx->', P, laplacian(Wl), P)


def gpld_action(c, Wl, tol=1e-10, max_iter=20000, rho=None, fixed_iters=None, state=None):
    """ADMM of App. F for one action. Theta-step (12): per-row simplex prox; Z-step (13):
    Z = rho (2L + rho I)^{-1} (Theta + U); dual U += Theta - Z.
    Default: adaptive rho (residual balancing) until the primal and dual residuals < tol.
    `fixed_iters`: run exactly that many iterations at fixed rho (the paper uses 200; it does not
    give rho). Returns (P, state) with state reusable as a warm start."""
    S, C = c.shape
    N = c.sum(1)
    L = laplacian(Wl)
    if state is not None:
        Th, Z, U, rho = (x.copy() if isinstance(x, np.ndarray) else x for x in state)
    else:
        Th = mle(c)
        Z, U = Th.copy(), np.zeros_like(Th)
        if rho is None:
            rho = max(1.0, float(np.median(N[N > 0])) if (N > 0).any() else 1.0)
    fac = cho_factor(2 * L + rho * np.eye(S))
    n_it = fixed_iters if fixed_iters is not None else max_iter
    info = dict(iters=0, r=np.nan, s=np.nan)
    for it in range(n_it):
        Th = _theta_step(Z - U, c, rho)
        Z_old = Z
        Z = rho * cho_solve(fac, Th + U)
        U = U + Th - Z
        r = np.linalg.norm(Th - Z)
        s = rho * np.linalg.norm(Z - Z_old)
        info.update(iters=it + 1, r=r, s=s)
        if fixed_iters is None:
            if r < tol and s < tol:
                break
            if it % 10 == 9:                                   # residual balancing (Boyd et al. 3.4.1)
                if r > 10 * s:
                    rho *= 2; U /= 2; fac = cho_factor(2 * L + rho * np.eye(S))
                elif s > 10 * r:
                    rho /= 2; U *= 2; fac = cho_factor(2 * L + rho * np.eye(S))
    return Th, (Th, Z, U, rho), info


def _edges(Wl):
    si, ki = np.nonzero(Wl)
    return si, ki, Wl[si, ki]


def gpld_objective_sparse(P, c, E):
    si, ki, w = E
    with np.errstate(divide='ignore', invalid='ignore'):
        nll = -np.where(c > 0, c * np.log(P), 0).sum()
    return nll + 0.5 * (w * ((P[si] - P[ki]) ** 2).sum(1)).sum()       # ordered pairs, halved


def kl_objective_sparse(P, c, E):
    """-sum c log P + sum over ordered edges (s, k) of w KL(P_k || P_s)."""
    si, ki, w = E
    with np.errstate(divide='ignore', invalid='ignore'):
        logP = np.log(P)
        nll = -np.where(c > 0, c * logP, 0).sum()
        Pk = P[ki]
        t = np.where(Pk > 0, Pk * (logP[ki] - logP[si]), 0)
    return nll + (w * t.sum(1)).sum()


def _accelerated(P, sweep, obj, log_space, tol, max_sweeps, mem=5):
    """Safeguarded Anderson acceleration (type II, memory `mem`) of a block-coordinate sweep map.
    Each iteration runs one exact sweep P -> G(P); the Anderson extrapolate of the recent
    (P, G(P)) pairs replaces G(P) only if it has a lower objective, so the objective still
    decreases every iteration. KL extrapolates log P on its (fixed) support, which keeps every
    entry positive; GPLD extrapolates P and clips at 0. Rows are renormalized after extrapolating.
    Stops when one plain sweep changes no entry by more than tol."""
    sup = P > 0

    def enc(Q):
        return np.log(np.maximum(Q[sup], 1e-300)) if log_space else Q.ravel().copy()

    def dec(x):
        if log_space:
            Y = np.full(P.shape, -np.inf)
            Y[sup] = x
            Q = np.exp(Y - Y.max(1, keepdims=True))
        else:
            Q = np.maximum(x.reshape(P.shape), 0)
        return Q / Q.sum(1, keepdims=True)

    X, G, acc = [], [], 0
    dP = np.inf
    for it in range(max_sweeps):
        Pg, dP = sweep(P)
        if dP < tol:
            P = Pg
            break
        X.append(enc(P)); G.append(enc(Pg))
        X, G = X[-(mem + 1):], G[-(mem + 1):]
        P = Pg
        if len(X) >= 2:
            Gm = np.stack(G, 1)
            Fm = Gm - np.stack(X, 1)
            gam = np.linalg.lstsq(np.diff(Fm, axis=1), Fm[:, -1], rcond=None)[0]
            Pa = dec(Gm[:, -1] - np.diff(Gm, axis=1) @ gam)
            fa = obj(Pa)
            if np.isfinite(fa) and fa < obj(Pg):
                P = Pa
                acc += 1
            else:
                X, G = X[-1:], G[-1:]                          # restart the history
    return P, dict(sweeps=it + 1, dP=dP, accepted=acc)


def gpld_bcd_action(c, Wl, tol=1e-11, max_sweeps=50000, P0=None, colours=None, accelerate=True):
    """Exact block-coordinate descent on GPLD's objective (eq. 11). The terms holding row s are
    -sum c log P_s + sum_k Wl_sk ||P_s - P_k||^2 = -sum c log P_s + S_s ||P_s - a||^2 + const with
    a = (Wl P)_s / S_s, i.e. the ADMM theta-step with rho = 2 S_s centred on the neighbour average.
    Gauss-Seidel over colour classes; the objective decreases monotonically."""
    S, C = c.shape
    if c.sum() == 0:
        return np.full((S, C), 1.0 / C), dict(sweeps=0, dP=0.0)
    P = sg_action(c, Wl)[0] if P0 is None else P0.copy()
    if colours is None:
        colours = greedy_colouring(Wl)
    Ssum = Wl.sum(1)
    vis = c.sum(1) > 0
    U = np.nonzero(~vis)[0]
    # Unvisited rows hold no likelihood, so jointly (given the visited rows) their objective is the
    # quadratic sum_edges w ||P_s - P_k||^2: the exact block minimizer is the harmonic extension
    # L_UU P_U = W_UV P_V, a convex combination of visited rows, hence on the simplex. Solving
    # that block at once removes the slow diffusion through runs of unvisited states.
    if len(U):
        V = np.nonzero(vis)[0]
        L_UU = laplacian(Wl)[np.ix_(U, U)]
        W_UV = Wl[np.ix_(U, V)]
        LU = cho_factor(L_UU)
    vis_colours = [R[vis[R]] for R in colours]
    vis_colours = [R for R in vis_colours if len(R)]

    def sweep(P):
        P = P.copy()
        dP = 0.0
        for R in vis_colours:
            new = _theta_step((Wl[R] @ P) / Ssum[R, None], c[R], 2 * Ssum[R])
            dP = max(dP, np.abs(new - P[R]).max())
            P[R] = new
        if len(U):
            new = cho_solve(LU, W_UV @ P[V])
            dP = max(dP, np.abs(new - P[U]).max())
            P[U] = new
        return P, dP

    E = _edges(Wl)
    if not accelerate:
        for it in range(max_sweeps):
            P, dP = sweep(P)
            if dP < tol:
                break
        return P, dict(sweeps=it + 1, dP=dP)
    return _accelerated(P, sweep, lambda Q: gpld_objective_sparse(Q, c, E), False, tol, max_sweeps)


def gpld(c, Wl, states=None, **kw):
    out = [gpld_action(c[a], Wl[a], state=None if states is None else states[a], **kw)
           for a in range(c.shape[0])]
    return (np.stack([o[0] for o in out]), [o[1] for o in out],
            dict(iters=max(o[2]['iters'] for o in out), r=max(o[2]['r'] for o in out),
                 s=max(o[2]['s'] for o in out)))


# ----------------------------------------------------------------------------- joint KL: BCD

def lambertw_exp(z, tol=1e-14, max_iter=60):
    """u = W(e^z) for real z, i.e. the root of u + log u = z, by Newton in the log domain."""
    y = np.exp(np.minimum(z, 1.0))
    u = np.where(z > 1, z - np.log(np.maximum(z, 1.0)), y / (1 + y))
    scale = np.maximum(1.0, np.abs(z))                        # f is only accurate to ~eps |z|
    for _ in range(max_iter):
        f = u + np.log(u) - z
        if (np.abs(f) <= tol * scale).all():
            break
        un = u - f * u / (u + 1)
        u = np.where(un > 0, un, u / 2)
    return u


def _kl_rows(m, beta, b, tol=1e-14, max_iter=200):
    """Exact minimizer of -sum m log P + beta sum P log P - sum b P over the simplex, row-wise.
    Stationarity m/P - beta log P = mu + beta - b; P(mu) is decreasing and convex in mu, so
    Newton from mu_lo (where some entry is >= 1) converges monotonically."""
    pos = m > 0
    lm = np.log(np.where(pos, m, 1.0) / beta[:, None])
    mu = (np.where(pos, m, 0) + b).max(1) - beta               # some entry has P >= 1 here
    for _ in range(max_iter):
        cc = mu[:, None] + beta[:, None] - b
        u = lambertw_exp(lm + cc / beta[:, None])
        P = np.where(pos, m / (beta[:, None] * u), np.exp(np.minimum(-cc / beta[:, None], 700)))
        g = P.sum(1) - 1
        if np.abs(g).max() < tol:
            break
        dg = -(P * P / (m + beta[:, None] * P + 1e-300)).sum(1)
        mu = mu - g / np.minimum(dg, -1e-300)
    return P


def kl_objective(P, c, Wl):
    with np.errstate(divide='ignore', invalid='ignore'):
        logP = np.log(P)
        nll = -np.where(c > 0, c * logP, 0).sum()
        # sum_s sum_k Wl_sk KL(P_k || P_s) = sum_{s,k} Wl_sk sum_x P_k (log P_k - log P_s)
        ent = np.where(P > 0, P * logP, 0).sum(1)              # sum_x P_k log P_k
        cross = np.where(P[None] > 0, P[None] * logP[:, None], 0)   # [s, k, x] = P_k log P_s
    pen = (Wl * (ent[None, :] - cross.sum(-1))).sum()
    return nll + pen


def kl_action(c, Wl, tol=1e-11, max_sweeps=20000, P0=None, colours=None, accelerate=True):
    """Gauss-Seidel over colour classes (rows in a class share no edge, so their exact block
    updates are independent and F decreases monotonically), with safeguarded Anderson
    acceleration of the sweeps. Stops when one sweep changes no entry by more than tol."""
    S, C = c.shape
    if c.sum() == 0:
        return np.full((S, C), 1.0 / C), dict(sweeps=0, dP=0.0)
    if P0 is not None and (P0[:, c.sum(0) > 0] <= 0).any():
        # A warm start with zero mass on an observed successor is invalid: the reverse-KL terms
        # would pin that entry near 0 (b = log 0) and the sweeps would stall there.
        P0 = None
    P = sg_action(c, Wl)[0] if P0 is None else P0.copy()
    if colours is None:
        colours = greedy_colouring(Wl)
    beta_all = Wl.sum(1)

    def sweep(P):
        P = P.copy()
        dP = 0.0
        for R in colours:
            with np.errstate(divide='ignore'):
                logP = np.where(P > 0, np.log(P), NEG)
            m = c[R] + Wl[R] @ P
            b = Wl[R] @ logP
            new = _kl_rows(m, beta_all[R], b)
            dP = max(dP, np.abs(new - P[R]).max())
            P[R] = new
        return P, dP

    E = _edges(Wl)
    if not accelerate:
        for it in range(max_sweeps):
            P, dP = sweep(P)
            if dP < tol:
                break
        return P, dict(sweeps=it + 1, dP=dP)
    return _accelerated(P, sweep, lambda Q: kl_objective_sparse(Q, c, E), True, tol, max_sweeps)


def kl(c, Wl, P0=None, colours=None, **kw):
    out = [kl_action(c[a], Wl[a], P0=None if P0 is None else P0[a], colours=colours, **kw)
           for a in range(c.shape[0])]
    return (np.stack([o[0] for o in out]),
            dict(sweeps=max(o[1]['sweeps'] for o in out), dP=max(o[1]['dP'] for o in out)))


# ----------------------------------------------------------------------------- one entry point

def fit(method, c, W, schedule='const', kappa=1.0, warm=None, colours=None, **kw):
    """Returns (P, own, warm, info). `own[a, s]` is the exact weight on the row's own data for the
    linear methods (mle, dirichlet, sg) and None for gpld and kl (use smoothing.probe_own)."""
    N = c.sum(-1)
    lam = lam_rows(N, schedule, kappa)
    if method == 'mle':
        return mle(c), np.ones_like(N), None, {}
    if method == 'dirichlet':
        P, own = dirichlet(c, lam)
        return P, own, None, {}
    Wl = edge_weights(W, lam)
    if method == 'sg':
        P, own = sg(c, Wl)
        return P, own, None, {}
    if method == 'gpld':
        if kw.pop('solver', 'bcd') == 'admm':
            P, st, info = gpld(c, Wl, states=warm, **kw)
            return P, None, st, info
        out = [gpld_bcd_action(c[a], Wl[a], P0=None if warm is None else warm[a], colours=colours, **kw)
               for a in range(c.shape[0])]
        P = np.stack([o[0] for o in out])
        return P, None, P, dict(sweeps=max(o[1]['sweeps'] for o in out), dP=max(o[1]['dP'] for o in out))
    if method == 'kl':
        P, info = kl(c, Wl, P0=warm, colours=colours, **kw)
        return P, None, P, info
    raise ValueError(method)
