"""Tests for the tabular comparison (tabular/). Run: python -m pytest tests/test_tabular.py -q"""
import tabular  # noqa: F401
import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import lambertw

from tabular import estimators as est
from tabular.metrics import w1_circle
from tabular.planning import expected_return, policy_iteration
from tabular.smoothing import probe_own
from tabular.vargaus import VarGaus, circle_graph, counts_from, greedy_colouring


def small_instance(seed=1, S=8, C=5):
    rng = np.random.default_rng(seed)
    W = np.zeros((S, S))
    for s in range(S):
        W[s, (s + 1) % S] = W[(s + 1) % S, s] = rng.uniform(0.5, 2)
    c = rng.poisson(2.0, (S, C)).astype(float)
    c[3] = 0                     # an unvisited row
    c[5, :3] = 0                 # zero counts inside a visited row
    return W, c


def simplex_min(f, S, C, x0):
    cons = [{'type': 'eq', 'fun': (lambda x, s=s: x.reshape(S, C)[s].sum() - 1)} for s in range(S)]
    r = minimize(f, x0.ravel(), method='SLSQP', bounds=[(1e-12, 1)] * (S * C), constraints=cons,
                 options=dict(ftol=1e-15, maxiter=5000))
    return r.x.reshape(S, C), r.fun


# ----------------------------------------------------------------------------- environment

def test_env_rows_and_optimal_return():
    env = VarGaus()
    assert np.allclose(env.P.sum(-1), 1) and (env.P >= 0).all()
    assert (env.R == 1).sum() == 1 and (env.R == 0.5).sum() == 16
    assert (env.R == 0.1).sum() == 25 and (env.R == -0.8).sum() == 25
    opt = expected_return(env.P, env.R, policy_iteration(env.P, env.R, env.gamma)[0])
    assert 2900 < opt < 3150                       # the paper reports 3031 (placement seed unknown)


def test_graph_and_colouring():
    W = circle_graph(256)
    assert np.allclose(W, W.T) and np.isclose(W.sum(1).mean(), 1) and ((W > 0).sum(1) == 8).all()
    for R in greedy_colouring(W):
        assert W[np.ix_(R, R)].sum() == 0


def test_policy_iteration_matches_value_iteration():
    env = VarGaus()
    pi, V = policy_iteration(env.P, env.R, env.gamma)
    U = np.zeros(env.S)
    for _ in range(5000):
        U = (env.R[None] + env.gamma * env.P @ U).max(0)
    assert np.abs(U - V).max() < 1e-6


# ----------------------------------------------------------------------------- estimators

def test_sg_is_eq4_and_prop31():
    W, c = small_instance()
    Wl = 0.7 * W
    P, own = est.sg_action(c, Wl)
    N = c.sum(1)
    assert np.allclose((np.diag(N) + est.laplacian(Wl)) @ P, c)
    assert np.allclose(P.sum(1), 1)
    # Prop. 3.1 at the equilibrium: P_s = (1 - theta) p_hat_s + theta * (neighbour average)
    Ssum = Wl.sum(1)
    for s in np.nonzero(N)[0]:
        th = Ssum[s] / (N[s] + Ssum[s])
        assert np.allclose(P[s], (1 - th) * c[s] / N[s] + th * (Wl[s] @ P) / Ssum[s])
    M = np.diag(N) + est.laplacian(Wl)
    assert np.allclose(own, np.diag(np.linalg.inv(M) @ np.diag(N)))


def test_dirichlet():
    W, c = small_instance()
    lam = np.full((1, c.shape[0]), 2.0)
    P, own = est.dirichlet(c[None], lam)
    N = c.sum(1)
    assert np.allclose(P.sum(-1), 1)
    assert np.allclose(own[0], N / (N + 2.0))


def test_gpld_admm_matches_generic_solver():
    W, c = small_instance()
    Wl = 0.7 * W
    P, _, info = est.gpld_action(c, Wl)
    S, C = c.shape
    Q, fq = simplex_min(lambda x: est.gpld_objective(np.maximum(x.reshape(S, C), 1e-12), c, Wl),
                        S, C, est.mle(c) * 0.9 + 0.02)
    assert est.gpld_objective(P, c, Wl) <= fq + 1e-7
    assert np.abs(P - Q).max() < 1e-5
    assert np.allclose(P.sum(1), 1) and (P >= 0).all()


def test_gpld_fixed_iterations_mode():
    W, c = small_instance()
    P, _, info = est.gpld_action(c, 0.7 * W, fixed_iters=200)
    assert info['iters'] == 200 and np.allclose(P.sum(1), 1)


def test_kl_bcd_matches_generic_solver():
    W, c = small_instance()
    Wl = 0.7 * W
    P, info = est.kl_action(c, Wl)
    S, C = c.shape
    Q, fq = simplex_min(lambda x: est.kl_objective(np.maximum(x.reshape(S, C), 1e-12), c, Wl),
                        S, C, est.sg_action(c, Wl)[0])
    assert est.kl_objective(P, c, Wl) <= fq + 1e-7
    assert np.abs(P - Q).max() < 1e-4
    # the joint minimizer differs from the stop-gradient equilibrium, and has lower objective
    Psg = est.sg_action(c, Wl)[0]
    assert est.kl_objective(P, c, Wl) < est.kl_objective(Psg, c, Wl) - 1e-3


def test_kl_bcd_decreases_objective_every_sweep():
    W, c = small_instance(seed=3)
    Wl = 1.5 * W
    P = est.sg_action(c, Wl)[0]
    f = [est.kl_objective(P, c, Wl)]
    for _ in range(10):
        P, _ = est.kl_action(c, Wl, P0=P, max_sweeps=1)
        f.append(est.kl_objective(P, c, Wl))
    assert all(b <= a + 1e-10 for a, b in zip(f, f[1:]))


def test_kl_warm_start_without_support_is_rejected():
    W, c = small_instance()
    Wl = 0.7 * W
    P_ref, _ = est.kl_action(c, Wl)
    bad = est.mle(c)                                  # zeros on observed successors elsewhere
    P, _ = est.kl_action(c, Wl, P0=bad)
    assert np.abs(P - P_ref).max() < 1e-8


def test_lambertw_exp():
    z = np.array([-700, -50, -1, 0, 0.5, 1, 3, 50, 700, 1e5])
    ref = np.array([lambertw(np.exp(v)).real if v < 700 else np.nan for v in z])
    u = est.lambertw_exp(z)
    ok = ~np.isnan(ref)
    assert np.allclose(u[ok], ref[ok], rtol=1e-12, atol=1e-300)
    assert np.allclose(u + np.log(u), z, rtol=1e-12)


def test_schedules():
    N = np.array([[0, 1, 4, 100]])
    assert np.allclose(est.lam_rows(N, 'per_state', 2.0), [[2, 2, 1, 0.2]])
    assert np.allclose(est.lam_rows(N, 'global', 1.0), np.sqrt(4 / 105))
    assert np.allclose(est.lam_rows(N, 'const', 3.0), 3)


# ----------------------------------------------------------------------------- metrics and probes

def test_w1_circle():
    S = 16
    e = np.eye(S)
    assert np.isclose(w1_circle(e[0], e[1]), 2 * np.pi / S)
    assert np.isclose(w1_circle(e[0], e[S - 1]), 2 * np.pi / S)          # wraps around
    assert np.isclose(w1_circle(e[0], e[S // 2]), np.pi)                  # antipodal
    rng = np.random.default_rng(0)
    p, q = rng.dirichlet(np.ones(S)), rng.dirichlet(np.ones(S))
    assert np.isclose(w1_circle(p, q), w1_circle(np.roll(p, 3), np.roll(q, 3)))


@pytest.mark.parametrize('kappa', [0.3, 3.0])
def test_probe_recovers_exact_own_weight_on_sg(kappa):
    env = VarGaus()
    W = circle_graph(env.S)
    c = counts_from(env.trajectory(2048, lambda t, s, r: r.integers(3), np.random.default_rng(0)), env.S)
    P, own, warm, _ = est.fit('sg', c, W, 'const', kappa)
    probed = probe_own('sg', c, W, 'const', kappa, P, warm, env.P, K=32, eps=1e-3,
                       rng=np.random.default_rng(1))
    vis = c.sum(-1) > 0
    assert abs(np.nanmean(probed[vis]) - own[vis].mean()) < 0.02


def _vargaus_counts(T, seed=0):
    env = VarGaus()
    return env, circle_graph(env.S), counts_from(
        env.trajectory(T, lambda t, s, r: r.integers(3), np.random.default_rng(seed)), env.S)


def test_gpld_bcd_matches_admm_on_sparse_vargaus():
    env, W, c = _vargaus_counts(1024)                 # ~1/3 of the (s, a) rows unvisited
    Wl = est.edge_weights(W, est.lam_rows(c.sum(-1), 'const', 1.0))[0]
    Pb, info = est.gpld_bcd_action(c[0], Wl)
    Pa, _, _ = est.gpld_action(c[0], Wl, tol=1e-11)
    assert np.abs(Pb - Pa).max() < 1e-7
    assert est.gpld_objective(Pb, c[0], Wl) <= est.gpld_objective(Pa, c[0], Wl) + 1e-7


@pytest.mark.parametrize('method', ['gpld', 'kl'])
def test_acceleration_reaches_the_same_minimizer(method):
    env, W, c = _vargaus_counts(1024)
    Wl = est.edge_weights(W, est.lam_rows(c.sum(-1), 'const', 3.0))[0]
    f = est.gpld_bcd_action if method == 'gpld' else est.kl_action
    P1, _ = f(c[0], Wl, accelerate=True)
    P0, _ = f(c[0], Wl, accelerate=False, max_sweeps=100000)
    assert np.abs(P1 - P0).max() < 1e-8
