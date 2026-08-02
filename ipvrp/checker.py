"""
Independent solution checker.

Re-verifies a service-side solution against the constraint semantics of
Chapter III without using the solver's own model, so that a formulation error
(a wrong Big-M, a missing index) shows up as an infeasibility report rather
than as a plausible-looking number.  Every experiment should run this on a
sample of its solutions before any result is believed.
"""

from __future__ import annotations

import numpy as np

TOL = 1e-5


def check_attack_solution(inst, m, D, assign, routes, times) -> list[str]:
    """Verify one zone's service solution.

    assign : dict a -> list of engaged target indices (0-based within the zone)
    routes : dict a -> ordered list of engaged targets as traversed
    times  : dict (a, k) -> engagement time
    Returns a list of violation strings; empty means feasible.
    """
    z = inst.zones[m]
    d = inst.d_targets(m)
    errs: list[str] = []

    engaged = [k for a in assign for k in assign[a]]
    if len(engaged) != len(set(engaged)):
        errs.append("(13) a target is engaged by more than one vehicle")

    for a, ks in assign.items():
        if len(ks) > z.weapons[a] + TOL:
            errs.append(f"(14) vehicle {a} exceeds weapon load")

        seq = routes.get(a, [])
        if sorted(seq) != sorted(ks):
            errs.append(f"(15) vehicle {a} route does not match its assignment")

        if seq:
            length = d[0][seq[0] + 1] + sum(
                d[seq[i] + 1][seq[i + 1] + 1] for i in range(len(seq) - 1)
            ) + d[seq[-1] + 1][0]
            if length > z.range_cap[a] + TOL:
                errs.append(f"(17) vehicle {a} exceeds range")

        v = z.speed[a]
        for pos, k in enumerate(seq):
            p = int(z.parent[k])
            Dk = float(D[p])

            if Dk <= TOL:
                errs.append(f"(20) target {k} engaged but parent {p} unreconnoitred")

            t = times[(a, k)]
            if pos == 0:                                             # (21)
                if t < Dk + d[0][k + 1] / v - TOL:
                    errs.append(f"(21) vehicle {a} reaches {k} before no-wait "
                                f"departure permits")
            else:                                                    # (22)
                prev = seq[pos - 1]
                if t < times[(a, prev)] + d[prev + 1][k + 1] / v - TOL:
                    errs.append(f"(22) vehicle {a} leg {prev}->{k} violates travel time")

            if t < Dk - TOL:                                         # (23)
                errs.append(f"(23) target {k} engaged before its window opens")
            if t > Dk + z.Delta[k] + TOL:                            # (24)
                errs.append(f"(24) target {k} engaged after its window closes")

    return errs


def check_reachability_consistency(inst, m) -> list[str]:
    """Verify Propositions 2-3 hold numerically on this instance.

    Cheap invariant test: reachability sets must be nested in speed order.
    """
    z = inst.zones[m]
    reach = inst.reachable_mask(m)
    order = np.argsort(z.speed)
    errs = []
    for i in range(len(order) - 1):
        slow, fast = reach[order[i]], reach[order[i + 1]]
        if np.any(slow & ~fast):
            errs.append(f"(Prop 3) reachability not nested between vehicles "
                        f"{order[i]} and {order[i + 1]}")
    return errs
