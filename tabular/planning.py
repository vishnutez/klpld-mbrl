"""Planning on an estimate and exact evaluation on the true MDP.

The paper evaluates a greedy policy over 10 episodes of 5,120 steps on the true MDP. Here the same
quantity is computed exactly, with no sampling noise: the expected undiscounted return over H steps
from a uniform start state (the paper does not give the start distribution).
"""
import numpy as np


def policy_iteration(P, R, gamma, max_iter=1000):
    """Optimal deterministic policy for transitions P (A, S, S) and state reward R (S,)."""
    A, S, _ = P.shape
    pi = np.zeros(S, dtype=int)
    I = np.eye(S)
    for _ in range(max_iter):
        Ppi = P[pi, np.arange(S)]
        V = np.linalg.solve(I - gamma * Ppi, R)
        Q = R[None, :] + gamma * P @ V                         # (A, S)
        best = Q.max(0)
        keep = Q[pi, np.arange(S)] >= best - 1e-10             # keep current action on ties
        new = np.where(keep, pi, Q.argmax(0))
        if np.array_equal(new, pi):
            return pi, V
        pi = new
    return pi, V


def expected_return(Pstar, R, pi, H=5120):
    """E[sum_{t<H} R(s_t)] under pi on the true MDP, s_0 uniform."""
    S = Pstar.shape[1]
    Ppi = Pstar[pi, np.arange(S)]
    mu = np.full(S, 1.0 / S)
    total = 0.0
    for _ in range(H):
        total += mu @ R
        mu = mu @ Ppi
    return total
