"""
Reachability-capacity problem, RCP (Propositions 4 and 5).

Cheap, exact, and polynomial: on the threshold bipartite graph induced by the
nested reachability of Proposition 3, the best attainable service value under
depot-direct sorties is a degree-constrained assignment.  Two uses:

  * as an exact account of the service layer in the TIGHT-WINDOW regime, where
    every engagement is a depot-direct dash.  Outside it the RCP is neither an
    upper nor a lower bound (Observation 3.1): it drops the range budgets and
    the sequencing chain but also admits only depot-direct assignments, and
    chaining can serve targets the depot-direct frontier excludes;
  * as a DESIGN INSTRUMENT — because it costs microseconds, a factor sweep can
    be calibrated with it before any MILP is launched, which is how the
    Experiment III levels were chosen.

The assignable sets form a transversal matroid, so greedy is optimal for BOTH
objectives (Prop. 5): any maximal assignment is maximum for cardinality, and the
Rado-Edmonds greedy by decreasing V_k is optimal for the weighted case.  The
assignment formulation is retained as an independent cross-check.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def rcr_value(inst, m: int, capacities=None) -> float:
    """Max-weight RCR optimum for zone m (value-weighted; Prop. 5(ii))."""
    z = inst.zones[m]
    reach = inst.reachable_mask(m)                      # (A, K)
    caps = (np.asarray(z.weapons, dtype=int) if capacities is None
            else np.asarray(capacities, dtype=int))

    # expand each vehicle into c_a unit slots, then solve a linear assignment
    slots = np.repeat(np.arange(z.n_vehicles), caps)
    if slots.size == 0:
        return 0.0
    W = np.where(reach[slots], z.V[None, :], -1.0)      # -1 marks unreachable
    pad = max(0, len(z.V) - len(slots))
    if pad:
        W = np.vstack([W, np.full((pad, len(z.V)), -1.0)])
    r, c = linear_sum_assignment(-W)
    return float(sum(W[i, j] for i, j in zip(r, c) if W[i, j] > 0))


def rcr_greedy_count(inst, m: int, capacities=None) -> int:
    """Slowest-feasible-first greedy for the CARDINALITY objective (Prop. 5(i)).

    Process targets by decreasing criticality and give each to the slowest
    vehicle that can reach it and still has capacity, conserving fast capacity
    for the targets only fast vehicles can serve.
    """
    z = inst.zones[m]
    rho = inst.criticality(m)
    caps = (np.asarray(z.weapons, dtype=int).copy() if capacities is None
            else np.asarray(capacities, dtype=int).copy())
    order_v = np.argsort(z.speed)                       # slowest first
    served = 0
    for k in np.argsort(-rho):                          # most critical first
        for a in order_v:
            if caps[a] > 0 and z.speed[a] >= rho[k]:
                caps[a] -= 1
                served += 1
                break
    return served


def rcp_greedy_value(inst, m: int, capacities=None) -> float:
    """Matroid greedy for the VALUE-WEIGHTED objective (Prop. 5(iii)).

    Process targets in decreasing value and admit each one iff the augmented
    set still satisfies the speed-cover condition.  Optimal by Rado-Edmonds,
    since the assignable sets form a transversal matroid; verified against an
    exact maximum-weight assignment on 60,000 random instances with no
    shortfall.  Faster than the assignment formulation and used as the default
    where the RCP is evaluated inside a sweep.
    """
    z = inst.zones[m]
    rho = inst.criticality(m)
    caps = (np.asarray(z.weapons, dtype=int) if capacities is None
            else np.asarray(capacities, dtype=int))
    chosen = np.zeros(len(z.V), dtype=bool)
    for k in np.argsort(-z.V):
        chosen[k] = True
        sel = rho[chosen]
        ok = all((sel >= r).sum() <= caps[z.speed >= r].sum()
                 for r in np.unique(sel))
        if not ok:
            chosen[k] = False
    return float(z.V[chosen].sum())


def hall_feasible(inst, m: int, capacities=None) -> tuple[bool, float]:
    """Speed-cover condition (29).  Returns (all targets assignable, slack).

    Checks |{k : rho_k >= r}| <= sum_{a : v_a >= r} c_a at every criticality
    breakpoint, which by Proposition 4 is necessary and sufficient.
    """
    z = inst.zones[m]
    rho = inst.criticality(m)
    caps = (np.asarray(z.weapons, dtype=int) if capacities is None
            else np.asarray(capacities, dtype=int))
    worst = np.inf
    for r in np.unique(rho):
        demand = int((rho >= r).sum())
        supply = int(caps[z.speed >= r].sum())
        worst = min(worst, supply - demand)
    return bool(worst >= 0), float(worst)


def effective_capacity(inst, m: int) -> float:
    """Capacity that can actually reach something — the quantity dispersion
    trades against.  Rising dispersion lifts max speed (more targets become
    reachable by someone) but strands the slow tail (less capacity is usable)."""
    z = inst.zones[m]
    reach = inst.reachable_mask(m)
    return float(sum(z.weapons[a] for a in range(z.n_vehicles) if reach[a].any()))
