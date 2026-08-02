"""
Check two claims about the reachability-capacity problem (RCP).

C1  The assignable target sets form a MATROID.  Consequence: every maximal
    assignment is maximum, so the cardinality objective needs no cleverness at
    all -- any greedy that stops when stuck is optimal.

C2  For the VALUE-WEIGHTED objective the matroid greedy is optimal: process
    targets in decreasing V_k and admit each one iff the augmented set is still
    assignable, tested by the speed-cover condition (29).

C2 matters because the drafting note attached to Proposition 5 asserted that
weights require a min-cost-flow argument and that greedy is only a heuristic
there.  If C2 holds, that concession was unnecessary and Proposition 5 is
greedy in both parts.

Ground truth is brute force over subsets for C1, and max-weight assignment via
scipy for C2.
"""

import itertools

import numpy as np
from scipy.optimize import linear_sum_assignment

rng = np.random.default_rng(11)


def assignable(mask, rho, speed, caps):
    """Speed-cover condition (29): necessary and sufficient on a threshold graph."""
    sel = rho[mask]
    if sel.size == 0:
        return True
    for r in np.unique(sel):
        if (sel >= r).sum() > caps[speed >= r].sum():
            return False
    return True


def brute_max_weight(rho, V, speed, caps):
    slots = np.repeat(np.arange(len(speed)), caps)
    if slots.size == 0:
        return 0.0
    W = np.where(speed[slots][:, None] >= rho[None, :], V[None, :], -1.0)
    pad = max(0, len(V) - len(slots))
    if pad:
        W = np.vstack([W, np.full((pad, len(V)), -1.0)])
    r, c = linear_sum_assignment(-W)
    return float(sum(W[i, j] for i, j in zip(r, c) if W[i, j] > 0))


def matroid_greedy(rho, V, speed, caps):
    order = np.argsort(-V)
    chosen = np.zeros(len(V), dtype=bool)
    for k in order:
        trial = chosen.copy()
        trial[k] = True
        if assignable(trial, rho, speed, caps):
            chosen = trial
    return float(V[chosen].sum())


# --- C1: exchange property, checked exhaustively on small instances ---------
viol_exchange = 0
for _ in range(4000):
    n, m = rng.integers(2, 7), rng.integers(1, 4)
    rho = rng.uniform(0.4, 1.6, n)
    speed = rng.uniform(0.5, 1.5, m)
    caps = rng.integers(1, 3, m)
    ind = [frozenset(s) for r in range(n + 1)
           for s in itertools.combinations(range(n), r)
           if assignable(np.isin(np.arange(n), list(s)), rho, speed, caps)]
    ind_set = set(ind)
    for A in ind:
        for B in ind:
            if len(A) < len(B):
                if not any(frozenset(A | {x}) in ind_set for x in B - A):
                    viol_exchange += 1
                    break
print(f"C1 matroid exchange property: {viol_exchange} violations")

# --- C2: greedy against exact max-weight assignment -------------------------
worst, bad = 0.0, 0
for _ in range(60_000):
    n, m = rng.integers(2, 10), rng.integers(1, 5)
    rho = rng.uniform(0.4, 1.6, n)
    V = rng.uniform(1, 5, n)
    speed = rng.uniform(0.5, 1.5, m)
    caps = rng.integers(1, 4, m)
    g, e = matroid_greedy(rho, V, speed, caps), brute_max_weight(rho, V, speed, caps)
    if g < e - 1e-6:
        bad += 1
        worst = max(worst, e - g)
print(f"C2 weighted greedy suboptimal on {bad} / 60000 (worst shortfall {worst:.4f})")
