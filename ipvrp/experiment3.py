"""
Experiment III — the value of heterogeneity (Chapter V, Section 5.5).

Holds fleet size and mean speed fixed and sweeps the speed dispersion sigma_v,
so that fleet *composition* varies at constant size and average capability.
This is the experiment no homogeneous or single-vehicle model can produce, and
it is the empirical counterpart of Propositions 3-5.

Anchoring
---------
Instances are generated with theta_anchor='mean'.  Under the 'fleet' anchoring
used by Experiment I, criticalities scale with the realised maximum speed, so a
wider spread also widens the criticality draw, the reachable fraction is held
constant by construction, and the effect under study is cancelled before it can
be measured.  Experiment III therefore fixes the window distribution against the
mean speed and lets dispersion move reachability.  The two experiments need
opposite anchorings for the same reason: one must decouple theta from sigma_v,
the other must couple them.

Predictions
-----------
P1  Under tight windows, service value is non-monotone in sigma_v with an
    interior maximum.  Dispersion raises max_a v^a, which is what decides
    whether critical targets are reachable at all (eq. 26); pushed further, the
    slow tail falls below most criticalities and effective capacity collapses.
P2  Under loose windows, no effect: every vehicle reaches every target, so
    composition cannot matter.  A clean null that makes P1 interpretable.
P3  Under medium windows, monotone decline: nothing to gain in reachability,
    only capacity to strand.
P4  The RCP optimum (Prop. 5) predicts the LOCATION of the interior maximum,
    even though Observation 3.1 forbids treating it as a bound.  The signed
    prediction error is measured; where it is negative, chaining has served
    targets outside the depot-direct reachable set, which is itself the
    quantitative form of Observation 3.1.
P5  Reachability sets are nested in speed order (Prop. 3) on every instance —
    a structural invariant, checked rather than estimated.

Only the joint model is solved: the decompositions play no role here, which
makes each run roughly three times cheaper than in Experiment I.
"""

from __future__ import annotations

import argparse
import itertools
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from . import instance as I
from . import model as M
from . import rcp as R
from .checker import check_reachability_consistency

SIGMA_LEVELS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.45]
FLEET_LEVELS = [(4, 2), (6, 2)]          # (fleet_size, weapons): kappa 1.00, 0.67


def run_one(cfg: dict) -> dict:
    solver = cfg.pop("_solver", "highs")
    tl = cfg.pop("_time_limit", 300.0)
    gap = cfg.pop("_gap", 1e-4)
    no_loiter = cfg.pop("_no_loiter", True)

    inst = I.generate(**cfg)
    rec = dict(cfg)
    rec["total_value"] = inst.total_value()

    # --- structural quantities, all polynomial ---------------------------
    nested_errs, rcr_val, reach, effcap, hall = [], 0.0, [], [], []
    for m in range(len(inst.zones)):
        nested_errs += check_reachability_consistency(inst, m)
        rcr_val += R.rcr_value(inst, m)
        reach.append(inst.reachable_mask(m).any(axis=0).mean())
        effcap.append(R.effective_capacity(inst, m))
        hall.append(R.hall_feasible(inst, m)[0])
    rec.update(rcp_value=rcr_val,
               rcp_frac=rcr_val / rec["total_value"],
               reach_any=float(np.mean(reach)),
               eff_capacity=float(np.mean(effcap)),
               hall_feasible=bool(np.all(hall)),
               nested_ok=(len(nested_errs) == 0))          # P5

    # --- the joint model --------------------------------------------------
    r = M.solve_joint(inst, solver=solver, time_limit=tl, gap=gap,
                      no_loiter=no_loiter)
    rec.update(J_status=r.status, J_val=r.service_value, J_n=r.n_served,
               J_time=r.runtime, J_frac=r.service_value / rec["total_value"],
               J_max_pass=getattr(r, "max_pass_time", 0.0))
    rec["time_limit"] = tl
    rec["no_loiter"] = no_loiter          # provenance: which formulation ran
    # A pass that consumed essentially the whole limit is treated as truncated,
    # since the solver wrapper can report 'Optimal' for a run it stopped.
    rec["truncated"] = bool(getattr(r, "max_pass_time", 0.0) >= 0.95 * tl)
    rec["valid"] = bool(r.status == "Optimal" and not rec["truncated"])

    # The RCP is NOT a bound in general (Observation 3.1): it admits only
    # depot-direct assignments, whereas the full model can reach a target as a
    # later stop on a chained sortie.  The signed error is therefore a measured
    # quantity, not an invariant -- and its sign is informative, since
    # rcp < J witnesses chaining reaching beyond the depot-direct frontier.
    rec["pred_error"] = (rcr_val - r.service_value) / rec["total_value"]
    rec["chaining_beyond_frontier"] = bool(
        rec["valid"] and rcr_val < r.service_value - 1e-6)
    return rec


def build_design(n_rep: int, quick: bool) -> list[dict]:
    sig = [0.0, 0.10, 0.30] if quick else SIGMA_LEVELS
    fleets = [(4, 2)] if quick else FLEET_LEVELS
    thetas = ["loose", "tight"] if quick else ["loose", "medium", "tight"]
    base = dict(n_sensing=8, n_zones=2, n_targets_per_zone=8, n_recon=1,
                fanout=1, pi_value_corr=0.0, recon_budget_ratio=4.0,
                theta_anchor="mean")       # <- essential; see module docstring
    design = []
    for th, sv, (A, W) in itertools.product(thetas, sig, fleets):
        for rep in range(n_rep):
            cfg = dict(base)
            cfg.update(theta=th, sigma_v=sv, fleet_size=A, weapons=W,
                       seed=10_000 + rep)          # common random numbers
            design.append(cfg)
    return design


def main() -> None:
    ap = argparse.ArgumentParser(description="IP-VRP Experiment III")
    ap.add_argument("--out", default="results/experiment3.csv")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--solver", default="highs", choices=["highs", "cbc"])
    ap.add_argument("--time-limit", type=float, default=300.0)
    ap.add_argument("--gap", type=float, default=1e-4)
    ap.add_argument("--allow-loiter", action="store_true",
                    help="reproduce the pre-correction formulation, in which "
                         "sensing arrivals were bounded only from below; for "
                         "the Sec. 5.14 comparison only")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    design = build_design(args.reps, args.quick)
    print(f"[exp3] {len(design) // max(args.reps, 1)} cells x {args.reps} reps "
          f"= {len(design)} runs")
    if args.dry_run:
        return
    for cfg in design:
        cfg["_solver"], cfg["_time_limit"], cfg["_gap"] = \
            args.solver, args.time_limit, args.gap
        cfg["_no_loiter"] = not args.allow_loiter

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, c) for c in design]
        for n, f in enumerate(as_completed(futs), 1):
            try:
                rows.append(f.result())
            except Exception as exc:                       # noqa: BLE001
                rows.append({"error": repr(exc)})
            if n % 20 == 0 or n == len(design):
                el = time.time() - t0
                print(f"  {n}/{len(design)}  {el:6.1f}s  "
                      f"eta {el / n * (len(design) - n):6.1f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"[exp3] wrote {args.out} ({len(df)} rows)")
    if "valid" in df:
        print(f"[exp3] usable {int(df.valid.sum())}/{len(df)}")
    if "nested_ok" in df and not df["nested_ok"].fillna(True).all():
        print("  !! Proposition 3 violated on some instance — reachability sets "
              "are not nested. That is a bug in the generator or the model.")
    if "chaining_beyond_frontier" in df:
        f = df["chaining_beyond_frontier"].fillna(False).mean()
        print(f"[exp3] chaining reached beyond the depot-direct frontier on "
              f"{f:.0%} of runs (Observation 3.1)")


if __name__ == "__main__":
    main()
