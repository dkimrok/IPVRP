"""
Verify the proposed chain-feasibility characterisation.

Claim.  A service vehicle flying 0 -> k_1 -> ... -> k_L admits feasible
engagement times iff, for every pair 1 <= h <= i <= L,

    h = 1 :  D_{p(k_i)} - D_{p(k_1)} >= tau_{0,k_1} + Sigma_{1,i} - Delta_{k_i}
    h >= 2 :  D_{p(k_i)} - D_{p(k_h)} >= Sigma_{h,i} - Delta_{k_i}

with Sigma_{h,i} the travel time from k_h to k_i along the route.

Ground truth is the forward earliest-time recursion, which is exact for a chain
of time windows with a gated release:

    E_1     = D_{p(k_1)} + tau_{0,k_1}
    E_{i+1} = max(E_i + tau_{k_i,k_{i+1}},  D_{p(k_{i+1})})
    feasible iff E_i <= D_{p(k_i)} + Delta_{k_i} for every i.
"""

import numpy as np

rng = np.random.default_rng(7)


def forward_feasible(D, Delta, tau0, tau):
    """Ground truth by forward recursion."""
    L = len(D)
    E = D[0] + tau0
    if E > D[0] + Delta[0] + 1e-9:
        return False
    for i in range(1, L):
        E = max(E + tau[i - 1], D[i])
        if E > D[i] + Delta[i] + 1e-9:
            return False
    return True


def pairwise_feasible(D, Delta, tau0, tau):
    """The proposed system of difference constraints."""
    L = len(D)
    cum = np.zeros((L, L))                      # cum[h][i] = Sigma_{h,i}
    for h in range(L):
        for i in range(h + 1, L):
            cum[h][i] = cum[h][i - 1] + tau[i - 1]
    for i in range(L):
        # h = 1  (index 0)
        if D[i] - D[0] < tau0 + cum[0][i] - Delta[i] - 1e-9:
            return False
        # h >= 2
        for h in range(1, i + 1):
            if D[i] - D[h] < cum[h][i] - Delta[i] - 1e-9:
                return False
    return True


mismatch = 0
for trial in range(200_000):
    L = rng.integers(1, 6)
    D = rng.uniform(0, 20, L)
    Delta = rng.uniform(0.5, 12, L)
    tau0 = rng.uniform(0.5, 10)
    tau = rng.uniform(0.5, 8, max(L - 1, 1))
    a = forward_feasible(D, Delta, tau0, tau)
    b = pairwise_feasible(D, Delta, tau0, tau)
    if a != b:
        mismatch += 1
        if mismatch <= 3:
            print("MISMATCH", L, D.round(2), Delta.round(2),
                  round(tau0, 2), tau.round(2), a, b)

print(f"trials 200000, mismatches {mismatch}")

# Corollary check: when two stops share a parent their D difference is zero and
# the condition collapses to a purely geometric one, Sigma_{h,i} <= Delta_{k_i}.
bad = 0
for _ in range(50_000):
    L = rng.integers(2, 5)
    D = np.full(L, rng.uniform(0, 20))          # every stop shares one parent
    Delta = rng.uniform(0.5, 12, L)
    tau0 = rng.uniform(0.5, 10)
    tau = rng.uniform(0.5, 8, L - 1)
    truth = forward_feasible(D, Delta, tau0, tau)
    cum = np.concatenate([[0.0], np.cumsum(tau)])
    geom = (tau0 <= Delta[0] + 1e-9) and all(
        tau0 + cum[i] <= Delta[i] + 1e-9 for i in range(L))
    if truth != geom:
        bad += 1
print(f"shared-parent corollary: mismatches {bad} / 50000")
