"""
Verify the reduction behind the second hardness result.

Claim.  Build an IP-VRP instance in which
  * the sensing routing alone is trivial -- every permutation of the sensing
    points has the same cost and the budget admits them all, so maximising
    coverage is solved by visiting everything;
  * the service routing alone, once the completion times D are fixed, is O(1)
    -- two zones, one vehicle each, two targets each, one admissible order;
  * yet deciding whether all four targets can be served is NP-hard.

Construction.  Arc costs t(p,q) = w_q depend on the destination only, with
t(p,0) = 0, so any permutation of the sensing points costs the same and the
completion time of the point in position j is the prefix sum of w.  Item points
carry w_i = a_i from a PARTITION instance; two extra points u and v carry
w = 0.  Zone 1's chain requires D_v - D_u >= B and zone 2's requires
D_v - D_u <= B, so all four targets are servable iff some subset of items sums
to exactly B -- which is PARTITION.

This script checks the combinatorial core: that the set of achievable values of
D_v - D_u over permutations is exactly the set of subset sums, so the reduction
is faithful.  It does not rebuild the MILP; the MILP adds nothing to the
argument once the achievable gaps are known.
"""

import itertools

import numpy as np

rng = np.random.default_rng(3)


def achievable_gaps(a):
    """Values of D_v - D_u realisable by some permutation of {items, u, v}."""
    n = len(a)
    out = set()
    labels = list(range(n)) + ["u", "v"]
    for perm in itertools.permutations(labels):
        w = [0.0 if x in ("u", "v") else a[x] for x in perm]
        C = np.cumsum(w)
        iu, iv = perm.index("u"), perm.index("v")
        out.add(round(float(C[iv] - C[iu]), 9))
    return out


def subset_sums(a):
    """Signed subset sums: +S when u precedes v, -S when v precedes u."""
    out = set()
    for r in range(len(a) + 1):
        for s in itertools.combinations(range(len(a)), r):
            tot = round(float(sum(a[i] for i in s)), 9)
            out.add(tot)
            out.add(-tot)
    return out


bad = 0
for trial in range(400):
    n = int(rng.integers(1, 7))
    a = rng.integers(1, 12, n).astype(float)
    if achievable_gaps(a) != subset_sums(a):
        bad += 1
        if bad <= 3:
            print("MISMATCH", a, sorted(achievable_gaps(a)), sorted(subset_sums(a)))
print(f"achievable gaps == signed subset sums: {400 - bad}/400 instances agree")

# End-to-end: does 'all four targets servable' decide PARTITION?
agree = 0
for trial in range(300):
    n = int(rng.integers(2, 8))
    a = rng.integers(1, 15, n).astype(float)
    total = a.sum()
    if total % 2:
        continue
    B = total / 2
    partition_yes = any(
        abs(sum(a[i] for i in s) - B) < 1e-9
        for r in range(n + 1) for s in itertools.combinations(range(n), r))
    # zone 1 needs gap >= B, zone 2 needs gap <= B  =>  gap == B
    instance_yes = any(abs(g - B) < 1e-9 for g in achievable_gaps(a))
    agree += (partition_yes == instance_yes)
print(f"'all targets servable' matches PARTITION on {agree} tested instances")
