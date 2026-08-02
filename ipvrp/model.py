"""
IP-VRP mixed-integer programme — Chapter III, constraints (1)-(24).

Solved lexicographically rather than with the scalarising weight Lambda of
eq. (1).  The two are equivalent whenever Lambda > sum_k V_k, but Lambda inflates
the objective range and interacts badly with the Big-M constants, so the passes
are run explicitly:

    pass 1   maximise sensing coverage            -> C*
    pass 2   maximise service value  s.t. coverage >= C* - eps

Note this is still the *joint* model: pass 2 re-optimises the sensing routing
(subject to holding coverage) so that reconnaissance timing and selection are
chosen in the service fleet's interest.  That is exactly what the sequential
baselines cannot do, because they freeze D_p after their own stage 1.

Formulation switches
--------------------
tighten_bigM   node-wise Gamma^A_{ak} = Dbar + Delta_k              (Sec. 4.5)
fix_pairs      sound pairwise fixing h_ak = 0                        (Cor. 2.1)
mtz_attack     MTZ on the service side.  NOTE: redundant given the
               timing chain (22) with strictly positive travel times —
               summing (22) around a cycle of engaged arcs yields
               0 >= sum(tau) > 0.  Kept switchable; see notes in the
               accompanying report.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pulp

EPS = 1e-6


# --------------------------------------------------------------------------
# Solver adapter
# --------------------------------------------------------------------------

def make_solver(name: str = "highs", time_limit: float = 300.0,
                gap: float = 1e-4, msg: bool = False):
    name = name.lower()
    if name == "highs":
        return pulp.HiGHS(msg=msg, timeLimit=time_limit, gapRel=gap)
    if name == "cbc":
        return pulp.PULP_CBC_CMD(msg=msg, timeLimit=time_limit, gapRel=gap)
    raise ValueError(f"unknown solver {name!r} (use 'highs' or 'cbc')")


@dataclass
class Result:
    status: str
    coverage: float
    service_value: float
    n_served: int
    runtime: float
    D: np.ndarray | None = None
    detail: dict | None = None
    max_pass_time: float = 0.0     # longest single solve, to detect truncation


def _timed(prob, solver):
    """Solve and return the wall time, so a time-limit hit can be spotted.

    PuLP's HiGHS wrapper can report 'Optimal' for a run that HiGHS actually
    stopped at its time limit with an incumbent.  Status alone is therefore not
    sufficient evidence of optimality; the caller compares the elapsed time
    against the limit as a second signal, and the experiment driver additionally
    uses the dominance invariant as a certificate (a decomposition beating the
    joint model proves the joint solve was not optimal).
    """
    t = time.time()
    prob.solve(solver)
    return time.time() - t


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------

def recon_arrival_bounds(inst):
    """Per-node upper bound on the arrival time at each sensing point.

    A vehicle that visits p must still return to base, so its route is at least
    d_0p + d_p0 long and its arrival at p is at most (F_R - d_p0)/v_R.  This is
    strictly tighter than the global F_R/v_R used previously, and it cascades:
    it tightens every Big-M that mentions an arrival or a completion time, and
    it makes the sound pairwise fixing of Corollary 2.1 fire far more often,
    since that fixing compares d_0k/v^a against Dbar_p(k) + Delta_k.
    Points with 2*d_0p > F_R cannot be visited at all and are returned as
    unreachable.
    """
    d = inst.d_sensing()
    ub = (inst.range_recon - d[1:, 0]) / inst.v_recon
    reachable = (d[0, 1:] + d[1:, 0]) <= inst.range_recon + 1e-9
    return np.maximum(ub, 0.0), reachable


def _add_recon_block(prob, inst, tighten_bigM=True, mtz_recon=True,
                     break_symmetry=True, no_loiter=True):
    """Constraints (2)-(12): sensing routing, timing, information completion."""
    P = inst.n_sensing
    R = range(inst.n_recon)
    nodes = range(P + 1)                 # 0 = base
    pts = range(1, P + 1)                # sensing points, 1-indexed
    d = inst.d_sensing()
    tt = d / inst.v_recon
    GP = inst.recon_time_bound()
    ub, reachable = recon_arrival_bounds(inst)
    # ub is indexed 0..P-1 for sensing points 1..P
    A_UB = {p: (float(ub[p - 1]) if tighten_bigM else GP) for p in pts}

    x = pulp.LpVariable.dicts("x", (R, nodes, nodes), cat="Binary")
    z = pulp.LpVariable.dicts("z", (R, pts), cat="Binary")
    u = pulp.LpVariable.dicts("u", (R, pts), lowBound=0, upBound=P)
    a = {(r, p): pulp.LpVariable(f"al_{r}_{p}", lowBound=0, upBound=A_UB[p])
         for r in R for p in pts}
    D = {p: pulp.LpVariable(f"D_{p}", lowBound=0, upBound=A_UB[p]) for p in pts}

    for r in R:
        for i in nodes:
            prob += x[r][i][i] == 0

    for p in pts:                                                     # (2)
        prob += pulp.lpSum(z[r][p] for r in R) <= 1

    for r in R:
        for p in pts:                                                 # (3)
            prob += pulp.lpSum(x[r][q][p] for q in nodes if q != p) == z[r][p]
            prob += pulp.lpSum(x[r][p][q] for q in nodes if q != p) == z[r][p]
        prob += pulp.lpSum(x[r][0][p] for p in pts) <= 1              # (4)
        prob += (pulp.lpSum(x[r][0][p] for p in pts)
                 == pulp.lpSum(x[r][p][0] for p in pts))
        prob += pulp.lpSum(d[i][j] * x[r][i][j]                       # (5)
                           for i in nodes for j in nodes if i != j) <= inst.range_recon

        if mtz_recon:
            # MTZ is redundant here for the same reason it is on the service
            # side: summing the timing chain (9) around a cycle of traversed
            # arcs yields 0 >= sum(t) > 0.  It is retained switchably because
            # redundancy for integer solutions does not imply uselessness for
            # the linear relaxation, and which way it cuts is an empirical
            # question that Experiment II settles.
            for p in pts:
                for q in pts:
                    if p != q:                                        # (6)
                        prob += u[r][p] - u[r][q] + P * x[r][p][q] <= P - 1
            for p in pts:                                             # (7)
                prob += u[r][p] >= z[r][p]
                prob += u[r][p] <= P * z[r][p]

        for p in pts:                                                 # (8)
            # valid iff M >= tt_0p (a has lower bound 0)
            prob += a[(r, p)] >= tt[0][p] - tt[0][p] * (1 - x[r][0][p])
            for q in pts:
                if p != q:                                            # (9)
                    # valid iff M >= max(a_p) + tt_pq = GP + tt_pq.  Using the
                    # single constant GP here is UNSOUND: whenever some leg has
                    # tt_pq > GP the deactivated constraint still forces
                    # a_q >= a_p + (tt_pq - GP) > a_p for every pair, and the
                    # resulting positive cycle renders the model infeasible.
                    M = A_UB[p] + tt[p][q]
                    prob += a[(r, q)] >= a[(r, p)] + tt[p][q] \
                            - M * (1 - x[r][p][q])

        if no_loiter:
            # Constraints (8) and (9) bound arrival times only from BELOW, so
            # without these companions the model may inflate alpha (and hence
            # the information-completion time D) at will -- that is, the sensing
            # vehicle may loiter for free.  That is not a harmless slack: it
            # lets the optimizer manufacture the completion-time SPACING that
            # Corollary 2.2 rewards, instead of having to obtain it by routing.
            # The integration value would then be a scheduling decision rather
            # than a routing one, which is not the problem this paper defines.
            # Pinning alpha to the actual arrival makes D a function of the
            # route, as the definition in Section 3.1 intends.
            for p in pts:
                prob += a[(r, p)] <= tt[0][p] + A_UB[p] * (1 - x[r][0][p])
                for q in pts:
                    if p != q:
                        prob += a[(r, q)] <= a[(r, p)] + tt[p][q] \
                                + A_UB[q] * (1 - x[r][p][q])

        for p in pts:                                                 # (10), (11)
            prob += D[p] >= a[(r, p)] - A_UB[p] * (1 - z[r][p])
            prob += D[p] <= a[(r, p)] + A_UB[p] * (1 - z[r][p])

    for p in pts:                                                     # (12)
        prob += D[p] <= A_UB[p] * pulp.lpSum(z[r][p] for r in R)
        if not reachable[p - 1]:      # cannot be visited within the budget
            for r in R:
                prob += z[r][p] == 0

    if break_symmetry and inst.n_recon > 1:
        # The sensing vehicles are identical (shared speed and budget), so any
        # solution has |R|! relabellings.  Requiring earlier-indexed vehicles to
        # cover at least as many points removes the permutation group without
        # removing any optimum.
        for r in range(inst.n_recon - 1):
            prob += (pulp.lpSum(z[r][p] for p in pts)
                     >= pulp.lpSum(z[r + 1][p] for p in pts))

    coverage = pulp.lpSum(inst.pi[p - 1] * z[r][p] for r in R for p in pts)
    return dict(x=x, z=z, D=D, coverage=coverage, GP=GP, dbar=A_UB)


def _add_attack_block(prob, inst, D_expr, tighten_bigM=True,
                      fix_pairs=True, mtz_attack=True, D_fixed=None,
                      dbar=None, speed_cover=False):
    """Constraints (13)-(24) for every zone.

    D_expr[p] is either a decision variable (joint model) or a float
    (sequential stage 2, where reconnaissance timing is frozen).
    """
    # Per-node reconnaissance-completion bounds when available; the global
    # bound otherwise.  Every service-side Big-M and the Corollary 2.1 fixing
    # inherit whatever tightness the sensing side supplies.
    glob = inst.recon_time_bound()
    h_all, y_all, T_all = {}, {}, {}
    served_value = []
    n_fixed = 0

    for m, zone in enumerate(inst.zones):
        K = zone.n_targets
        A = zone.n_vehicles
        nodes = range(K + 1)             # 0 = base
        tgt = range(1, K + 1)
        d = inst.d_targets(m)
        rho = inst.criticality(m)

        y = pulp.LpVariable.dicts(f"y{m}", (range(A), nodes, nodes), cat="Binary")
        h = pulp.LpVariable.dicts(f"h{m}", (range(A), tgt), cat="Binary")
        w = pulp.LpVariable.dicts(f"w{m}", (range(A), tgt), lowBound=0, upBound=K)

        # Engagement time is bounded above by Dbar + Delta_k: no feasible
        # engagement can occur after its window closes (Sec. 4.5).
        def _db(kk):
            p_of = int(zone.parent[kk - 1]) + 1
            return float(dbar[p_of]) if dbar else glob

        Tmax = {(a, k): _db(k) + zone.Delta[k - 1] for a in range(A) for k in tgt}
        if not tighten_bigM:
            big = glob + float(zone.Delta.max())
            Tmax = {key: big for key in Tmax}

        T = {(a, k): pulp.LpVariable(f"T{m}_{a}_{k}", lowBound=0,
                                     upBound=Tmax[(a, k)]) for a in range(A) for k in tgt}

        for a in range(A):
            for i in nodes:
                prob += y[a][i][i] == 0

        def _dbar(kk):
            p_of = int(zone.parent[kk - 1]) + 1
            return float(dbar[p_of]) if dbar else glob

        for k in tgt:                                                 # (13)
            prob += pulp.lpSum(h[a][k] for a in range(A)) <= 1

        for a in range(A):
            tau = d / zone.speed[a]
            prob += pulp.lpSum(h[a][k] for k in tgt) <= zone.weapons[a]   # (14)

            for k in tgt:                                              # (15)
                prob += pulp.lpSum(y[a][i][k] for i in nodes if i != k) == h[a][k]
                prob += pulp.lpSum(y[a][k][j] for j in nodes if j != k) == h[a][k]

            prob += pulp.lpSum(y[a][0][k] for k in tgt) <= 1           # (16)
            prob += (pulp.lpSum(y[a][0][k] for k in tgt)
                     == pulp.lpSum(y[a][k][0] for k in tgt))
            prob += pulp.lpSum(d[i][j] * y[a][i][j]                    # (17)
                               for i in nodes for j in nodes if i != j) <= zone.range_cap[a]

            if mtz_attack:
                for i in tgt:
                    for j in tgt:
                        if i != j:                                     # (18)
                            prob += w[a][i] - w[a][j] + K * y[a][i][j] <= K - 1
                for k in tgt:                                           # (19)
                    prob += w[a][k] >= h[a][k]
                    prob += w[a][k] <= K * h[a][k]

            for k in tgt:
                p_k = int(zone.parent[k - 1]) + 1     # 1-indexed sensing point
                Dk = D_expr[p_k] if D_fixed is None else float(D_fixed[p_k - 1])

                if D_fixed is None:                                   # (20)
                    prob += h[a][k] <= D_expr["_z"][p_k]
                elif D_fixed[p_k - 1] <= EPS:
                    prob += h[a][k] == 0

                # Each Big-M is the smallest constant that deactivates its own
                # constraint; a shared constant is not necessarily valid.
                prob += T[(a, k)] >= Dk + tau[0][k] \
                        - (_db(k) + tau[0][k]) * (1 - y[a][0][k])                     # (21)
                for j in tgt:
                    if j != k:                                                        # (22)
                        prob += T[(a, j)] >= T[(a, k)] + tau[k][j] \
                                - (Tmax[(a, k)] + tau[k][j]) * (1 - y[a][k][j])
                prob += T[(a, k)] >= Dk - _db(k) * (1 - h[a][k])                      # (23)
                prob += T[(a, k)] <= Dk + zone.Delta[k - 1] \
                        + Tmax[(a, k)] * (1 - h[a][k])                                # (24)

                if fix_pairs:                                          # Cor. 2.1
                    if d[0][k] / zone.speed[a] > _db(k) + zone.Delta[k - 1] + EPS:
                        prob += h[a][k] == 0
                        n_fixed += 1

        served_value.append(pulp.lpSum(zone.V[k - 1] * h[a][k]
                                       for a in range(A) for k in tgt))
        if speed_cover:
            # Valid for the tight-windowed model only (Obs. 3.1): chaining can
            # serve targets outside the depot-direct frontier, so this is a
            # regime-limited cut and is reported as such.
            rho_all = rho
            for r_break in np.unique(rho_all):
                fast = [a for a in range(A) if zone.speed[a] >= r_break]
                crit = [k for k in tgt if rho_all[k - 1] >= r_break]
                if fast and crit:
                    prob += pulp.lpSum(h[a][k] for a in fast for k in crit) \
                            <= sum(int(zone.weapons[a]) for a in fast)

        h_all[m], y_all[m], T_all[m] = h, y, T

    return dict(h=h_all, y=y_all, T=T_all, value=pulp.lpSum(served_value),
                n_fixed=n_fixed)


# --------------------------------------------------------------------------
# Joint model
# --------------------------------------------------------------------------

def solve_joint(inst, solver="highs", time_limit=300.0, gap=1e-4,
                tighten_bigM=True, fix_pairs=True, mtz_attack=True,
                mtz_recon=True, break_symmetry=True, speed_cover=False,
                no_loiter=True, coverage_slack=1.0, msg=False) -> Result:
    """Lexicographic solve of the full joint model (1)-(24)."""
    t0 = time.time()

    # ---- pass 1: maximise coverage ---------------------------------------
    p1 = pulp.LpProblem("ipvrp_cov", pulp.LpMaximize)
    rb = _add_recon_block(p1, inst, tighten_bigM, mtz_recon, break_symmetry,
                          no_loiter)
    p1 += rb["coverage"]
    t_p1 = _timed(p1, make_solver(solver, time_limit, gap, msg))
    if pulp.LpStatus[p1.status] not in ("Optimal",):
        return Result(pulp.LpStatus[p1.status], 0.0, 0.0, 0, time.time() - t0)
    cov_star = float(pulp.value(rb["coverage"]))

    # ---- pass 2: maximise service value, coverage held ------------------
    p2 = pulp.LpProblem("ipvrp_val", pulp.LpMaximize)
    rb2 = _add_recon_block(p2, inst, tighten_bigM, mtz_recon, break_symmetry,
                           no_loiter)
    D_expr = dict(rb2["D"])
    D_expr["_z"] = {p: pulp.lpSum(rb2["z"][r][p] for r in range(inst.n_recon))
                    for p in rb2["z"][0]}
    ab = _add_attack_block(p2, inst, D_expr, tighten_bigM, fix_pairs, mtz_attack,
                           dbar=rb2["dbar"] if tighten_bigM else None,
                           speed_cover=speed_cover)
    # coverage_slack = 1.0 reproduces the strict lexicographic objective (1).
    # Values below 1.0 permit trading intelligence coverage for service value,
    # which is what opens the *coverage-selection* channel; see notes.
    p2 += rb2["coverage"] >= coverage_slack * cov_star - 1e-4
    p2 += ab["value"]
    t_p2 = _timed(p2, make_solver(solver, time_limit, gap, msg))
    status = pulp.LpStatus[p2.status]

    if status not in ("Optimal", "Not Solved"):
        return Result(status, cov_star, 0.0, 0, time.time() - t0)

    val = float(pulp.value(ab["value"]) or 0.0)
    n_served = int(round(sum(pulp.value(ab["h"][m][a][k]) or 0.0
                             for m in ab["h"] for a in ab["h"][m]
                             for k in ab["h"][m][a])))
    D = np.array([pulp.value(rb2["D"][p]) or 0.0 for p in sorted(rb2["D"])])
    return Result(status, float(pulp.value(rb2["coverage"])), val, n_served,
                  time.time() - t0, D, detail={"n_fixed": ab["n_fixed"]},
                  max_pass_time=max(t_p1, t_p2))


# --------------------------------------------------------------------------
# Sequential stages
# --------------------------------------------------------------------------

def solve_recon_stage(inst, informed: bool, solver="highs",
                      time_limit=300.0, gap=1e-4, coverage_slack=1.0,
                      no_loiter=True, msg=False):
    """Stage 1 of a decomposition.  Returns (D array, coverage).

    S0  maximise coverage, then break ties by minimising sum_p D_p, i.e.
        'finish reconnaissance as early as possible' — a natural,
        downstream-agnostic secondary criterion.  Using an arbitrary
        solver-chosen optimum instead would make the baseline unreproducible
        and unfairly weak.

    S1  maximise coverage, then among coverage-optimal solutions maximise the
        downstream proxy sum_k V_k * reachable_k * [p(k) visited], then break
        remaining ties by minimising sum_p D_p.  Reachability is computable a
        priori because the depot-direct frontier does not depend on D
        (Proposition 2), so this is a proxy a competent practitioner could
        actually build without a joint model.
    """
    def _fresh():
        pr = pulp.LpProblem("recon", pulp.LpMaximize)
        blk = _add_recon_block(pr, inst, no_loiter=no_loiter)
        return pr, blk

    def _extract(blk):
        return np.array([pulp.value(blk["D"][p]) or 0.0 for p in sorted(blk["D"])])

    # Pass 1 — coverage.  This one MUST solve: without it there is no baseline.
    pr, blk = _fresh()
    pr += blk["coverage"]
    pr.solve(make_solver(solver, time_limit, gap, msg))
    if pulp.LpStatus[pr.status] != "Optimal":
        return None, 0.0, f"coverage:{pulp.LpStatus[pr.status]}"
    cov_star = float(pulp.value(blk["coverage"]))
    D_best = _extract(blk)
    note = "Optimal"

    # Passes 2 and 3 are REFINEMENTS, not correctness requirements: they pick
    # among coverage-optimal plans.  If one times out we keep the last plan that
    # did solve — still coverage-optimal, still a legitimate baseline — and say
    # so, rather than discarding the whole run.  The alternative (treating a
    # failed tie-break as a failed baseline) reports a served value of zero,
    # which the gap statistic reads as a perfect integration benefit.
    proxy_star = None
    if informed:
        pr, blk = _fresh()
        pr += blk["coverage"] >= coverage_slack * cov_star - 1e-4
        pr += _downstream_proxy(inst, blk)
        pr.solve(make_solver(solver, time_limit, gap, msg))
        if pulp.LpStatus[pr.status] == "Optimal":
            proxy_star = float(pulp.value(_downstream_proxy(inst, blk)))
            D_best = _extract(blk)
        else:
            note = f"proxy_fallback:{pulp.LpStatus[pr.status]}"

    pr, blk = _fresh()
    pr += blk["coverage"] >= coverage_slack * cov_star - 1e-4
    if informed and proxy_star is not None:
        pr += _downstream_proxy(inst, blk) >= proxy_star - 1e-4
    pr += -pulp.lpSum(blk["D"][p] for p in blk["D"])
    pr.solve(make_solver(solver, time_limit, gap, msg))
    if pulp.LpStatus[pr.status] == "Optimal":
        return _extract(blk), cov_star, note
    return D_best, cov_star, (note if note != "Optimal"
                              else f"tiebreak_fallback:{pulp.LpStatus[pr.status]}")


def _downstream_proxy(inst, blk):
    """Value-weighted urgency:  -sum_k V_k * D_{p(k)}  (maximised).

    Rationale for this particular proxy.  Under the strict lexicographic
    objective the coverage-optimal *set* of sensing points is essentially
    pinned, so a proxy defined over which points to visit has no freedom and
    the informed baseline collapses onto the naive one.  The freedom that
    remains is over reconnaissance *timing*: which vehicle takes which point,
    and in what order.  The intuitive practitioner heuristic on that freedom is
    to reconnoitre the parents of valuable targets early, which is what this
    proxy encodes.

    It is worth stating that the heuristic is expected to be *weak*.  By
    Proposition 2 a depot-direct engagement's feasibility does not depend on D
    at all, and by Corollary 2.2 a multi-target sortie depends on the
    *differences* between completion times, not their levels.  An earliness
    heuristic therefore optimises a quantity the coupling is insensitive to.
    Showing that a reasonable practitioner heuristic fails for a structurally
    identifiable reason is a stronger result than beating a strawman.
    """
    terms = []
    for m, zone in enumerate(inst.zones):
        for k in range(zone.n_targets):
            p = int(zone.parent[k]) + 1
            terms.append(zone.V[k] * blk["D"][p])
    return -pulp.lpSum(terms) if terms else 0


def solve_attack_given_D(inst, D, solver="highs", time_limit=300.0, gap=1e-4,
                         tighten_bigM=True, fix_pairs=True, mtz_attack=True,
                         msg=False) -> Result:
    """Stage 2: service routing with reconnaissance completion times frozen."""
    t0 = time.time()
    if D is None:
        return Result("Stage1Failed", 0.0, 0.0, 0, 0.0)
    pr = pulp.LpProblem("attack", pulp.LpMaximize)
    ab = _add_attack_block(pr, inst, D_expr={}, tighten_bigM=tighten_bigM,
                           fix_pairs=fix_pairs, mtz_attack=mtz_attack, D_fixed=D)
    pr += ab["value"]
    pr.solve(make_solver(solver, time_limit, gap, msg))
    status = pulp.LpStatus[pr.status]
    if status not in ("Optimal", "Not Solved"):
        return Result(status, 0.0, 0.0, 0, time.time() - t0)
    val = float(pulp.value(ab["value"]) or 0.0)
    n_served = int(round(sum(pulp.value(ab["h"][m][a][k]) or 0.0
                             for m in ab["h"] for a in ab["h"][m]
                             for k in ab["h"][m][a])))
    return Result(status, 0.0, val, n_served, time.time() - t0, D)
