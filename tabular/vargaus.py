"""The var-gaus MDP of GPLD (ICLR version, App. G) and its neighbour graph.

S states on a circle, three actions. With k = S/16 and offsets j = 1..k, state s has width
sigma(s) = (k/S)(1 + cos(2 pi s / S)/4) and offset weights
w_j(s) ∝ exp(-(2 pi |j - k/2| / S)^2 / (2 sigma(s)^2)).
Action 0 moves to s+j, action 1 to s-j (mod S) with probability w_j(s). Action 2 stays with
probability 0.8 and moves to s±j with probability 0.1 w_j(s) each.

Rewards depend on the current state: a goal region of 17 states centred at 5S/8 pays 0.5 and its
centre pays 1; floor(S/10) random states pay 0.1 and another floor(S/10) pay -0.8. The paper does
not give the placement seed, or whether random states may overlap the goal region. Here they are
drawn without replacement from outside the goal region with `reward_seed`.

Graph (App. G): each state links to the 4 nearest states on either side, weight 1/(delta^2 + d^2)
for the distance d between their embeddings on the unit circle (chord length), delta = 1e-5,
rescaled so the mean row sum is 1.
"""
import numpy as np

GAMMA = 0.99


class VarGaus:
    def __init__(self, S=256, reward_seed=0):
        self.S, self.A, self.gamma = S, 3, GAMMA
        k = S // 16
        s = np.arange(S)
        sigma = (k / S) * (1 + 0.25 * np.cos(2 * np.pi * s / S))
        j = np.arange(1, k + 1)
        x = 2 * np.pi * np.abs(j - k / 2) / S
        w = np.exp(-x[None, :] ** 2 / (2 * sigma[:, None] ** 2))
        w /= w.sum(1, keepdims=True)                                   # (S, k)
        P = np.zeros((3, S, S))
        for i, jj in enumerate(j):
            P[0, s, (s + jj) % S] += w[:, i]
            P[1, s, (s - jj) % S] += w[:, i]
            P[2, s, (s + jj) % S] += 0.1 * w[:, i]
            P[2, s, (s - jj) % S] += 0.1 * w[:, i]
        P[2, s, s] += 0.8
        assert np.allclose(P.sum(-1), 1)
        self.P = P                                                     # (A, S, S): P[a, s, s']

        R = np.zeros(S)
        c = 5 * S // 8
        goal = (c + np.arange(-8, 9)) % S
        R[goal] = 0.5
        R[c] = 1.0
        n = S // 10
        rng = np.random.default_rng(reward_seed)
        free = np.setdiff1d(s, goal)
        pick = rng.choice(free, size=2 * n, replace=False)
        R[pick[:n]] = 0.1
        R[pick[n:]] = -0.8
        self.R = R                                                     # reward of the current state

    def trajectory(self, T, policy, rng, s0=None):
        """Roll out T transitions. `policy(t, s, rng) -> a`. Returns (s, a, s') int arrays."""
        S = self.S
        cdf = np.cumsum(self.P, -1)
        s = rng.integers(S) if s0 is None else s0
        out = np.empty((T, 3), dtype=np.int64)
        u = rng.random(T)
        for t in range(T):
            a = policy(t, s, rng)
            s2 = min(int(np.searchsorted(cdf[a, s], u[t], side='right')), S - 1)
            out[t] = (s, a, s2)
            s = s2
        return out


def counts_from(transitions, S, A=3):
    c = np.zeros((A, S, S))
    np.add.at(c, (transitions[:, 1], transitions[:, 0], transitions[:, 2]), 1.0)
    return c


def circle_graph(S, k_nn=4, delta=1e-5):
    """Symmetric weights W (S, S) of the ±k_nn circle graph, mean row sum 1."""
    W = np.zeros((S, S))
    for off in range(1, k_nn + 1):
        d = 2 * np.sin(np.pi * off / S)                                # chord length
        for sgn in (1, -1):
            W[np.arange(S), (np.arange(S) + sgn * off) % S] = 1.0 / (delta ** 2 + d ** 2)
    W /= W.sum(1).mean()
    assert np.allclose(W, W.T)
    return W


def greedy_colouring(W):
    """Colour classes such that no two states in a class share an edge."""
    S = W.shape[0]
    colour = -np.ones(S, dtype=int)
    for s in range(S):
        used = set(colour[np.nonzero(W[s])[0]])
        c = 0
        while c in used:
            c += 1
        colour[s] = c
    return [np.nonzero(colour == c)[0] for c in range(colour.max() + 1)]
