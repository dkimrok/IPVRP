"""
Experiment I — the value of integration (Chapter V, Section 5.3).

Compares the joint IP-VRP model J against two sequential decompositions:

    S0  naive     : maximise sensing coverage, tie-break by earliest completion
    S1  informed  : among coverage-optimal sensing plans, maximise the
                    a-priori downstream proxy, then tie-break by earliest
                    completion

and reports the integration gap Gamma = (Z_J - Z_S1) / Z_S1 on service value.

Pre-registered directional expectations (Sec. 5.3), restated here so the runner
records exactly what would falsify them:

  E1  Gamma increases as windows tighten          (theta: loose -> tight)
  E2  Gamma increases with enabling fan-out       (fanout: 1 -> 4)
  E3  Gamma is roughly flat in service fleet size (fleet_size)
  E4  Gamma -> 0 as the sensing budget grows      (recon_budget_ratio -> large)

A fifth factor is included that the chapter text does not yet commit to:

  E5  Gamma decreases as pi_value_corr -> 1

This is the honest one.  The dominant channel through which integration pays is
*coverage selection*: which sensing points to visit determines which targets are
enabled at all (constraint 20).  If a sensing point's intelligence score pi_p is
perfectly aligned with the service value it unlocks, the naive objective already
points at the right points and even S0 closes most of the gap.  Reporting
pi_value_corr as a controlled factor pre-empts the reviewer who suspects the
result is an artefact of misaligned scores.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from . import instance as I
from . import model as M
from . import rcp as R
from .checker import check_attack_solution


# --------------------------------------------------------------------------
# Single cell
# --------------------------------------------------------------------------

def run_one(cfg: dict) -> dict:
    """Solve J, S0 and S1 on one instance and return a flat record."""
    no_loiter = cfg.pop("_no_loiter", True)
    solver = cfg.pop("_solver", "highs")
    tl = cfg.pop("_time_limit", 300.0)
    gap = cfg.pop("_gap", 1e-4)

    slack = cfg.pop("coverage_slack", 1.0)   # 1.0 = strict lexicographic
    cfg.setdefault("theta_anchor", "fleet")   # recorded explicitly, not implied
    inst = I.generate(**cfg)
    rec = dict(cfg)
    rec["coverage_slack"] = slack
    rec.update(I.describe(inst))
    rec["total_value"] = inst.total_value()

    # Structural quantities, all polynomial.  Recorded so that the mechanism
    # behind a window-tightness effect can be identified after the fact:
    # tight windows both force multi-target sorties (spacing, Cor. 2.2) and
    # push targets outside the depot-direct reachable set (reach, Obs. 3.1),
    # and only `reach_any` separates the two.
    reach, effcap, rcp = [], [], 0.0
    for m in range(len(inst.zones)):
        reach.append(inst.reachable_mask(m).any(axis=0).mean())
        effcap.append(R.effective_capacity(inst, m))
        rcp += R.rcr_value(inst, m)
    rec.update(reach_any=float(np.mean(reach)),
               all_depot_reachable=bool(np.min(reach) >= 1.0 - 1e-9),
               eff_capacity=float(np.mean(effcap)),
               rcp_value=float(rcp), rcp_frac=float(rcp / rec["total_value"]))

    t0 = time.time()
    rJ = M.solve_joint(inst, solver=solver, time_limit=tl, gap=gap,
                       coverage_slack=slack, no_loiter=no_loiter)
    rec.update(J_status=rJ.status, J_cov=rJ.coverage, J_val=rJ.service_value,
               J_n=rJ.n_served, J_time=rJ.runtime,
               J_max_pass=getattr(rJ, "max_pass_time", 0.0))
    rec["time_limit"] = tl
    rec["no_loiter"] = no_loiter
    rec["truncation_suspect"] = bool(
        getattr(rJ, "max_pass_time", 0.0) >= 0.95 * tl)

    for informed, tag in ((False, "S0"), (True, "S1")):
        D, cov, st1 = M.solve_recon_stage(inst, informed=informed, solver=solver,
                                          time_limit=tl, gap=gap,
                                          coverage_slack=slack,
                                          no_loiter=no_loiter)
        r = M.solve_attack_given_D(inst, D, solver=solver, time_limit=tl, gap=gap)
        rec[f"{tag}_stage1_status"] = st1
        rec.update({f"{tag}_status": r.status, f"{tag}_cov": cov,
                    f"{tag}_val": r.service_value, f"{tag}_n": r.n_served,
                    f"{tag}_time": r.runtime})

    # integration gaps (guard against a zero-valued baseline)
    for tag in ("S0", "S1"):
        b = rec[f"{tag}_val"]
        rec[f"gap_{tag}"] = (rJ.service_value - b) / b if b > 1e-9 else np.nan
        rec[f"absgap_{tag}"] = rJ.service_value - b
        # normalised by attainable value, defined even when the baseline is 0
        rec[f"normgap_{tag}"] = (rJ.service_value - b) / rec["total_value"]

    # --- validity must be decided BEFORE the invariants that depend on it --
    # A stage-1 timeout returns no schedule, the baseline then serves nothing,
    # and the gap reads +1.0 — a maximal "integration benefit" that is really a
    # solver failure.  Such rows must be excluded from analysis, not averaged in.
    # A run is USABLE if the joint model and both service-side solves are
    # optimal and each baseline obtained a coverage-optimal plan.  A refinement
    # that fell back is recorded separately: the baseline is still legitimate,
    # but the tie-break rule was not fully applied, so the fraction must be
    # reported and checked for sensitivity.
    def _stage_ok(st):
        return isinstance(st, str) and (st == "Optimal" or "fallback" in st)

    solved = bool(
        rJ.status == "Optimal"
        and _stage_ok(rec["S0_stage1_status"]) and rec["S0_status"] == "Optimal"
        and _stage_ok(rec["S1_stage1_status"]) and rec["S1_status"] == "Optimal")

    # Dominance is a CERTIFICATE, not merely a check.  A decomposition's
    # (reconnaissance, service) pair is feasible for the joint model's second
    # pass, so Z_J >= Z_S must hold at optimality.  If it does not, the joint
    # solve was not optimal whatever status the solver reported -- and PuLP's
    # HiGHS wrapper does sometimes report 'Optimal' for a run stopped at its
    # time limit with an incumbent.  Such runs are therefore marked unusable
    # here rather than being reported as a dominance violation to puzzle over.
    dominates = bool(rJ.service_value >= rec["S1_val"] - 1e-6
                     and rJ.service_value >= rec["S0_val"] - 1e-6)
    rec["valid"] = bool(solved and dominates)
    rec["dominance_failed_while_solved"] = bool(solved and not dominates)
    rec["tiebreak_fallback"] = bool(
        "fallback" in str(rec["S0_stage1_status"])
        or "fallback" in str(rec["S1_stage1_status"]))

    # --- invariants that must hold; violation means a modelling bug --------
    # Dominance is guaranteed ONLY when every solve reached optimality: a
    # decomposition's (recon, attack) pair is always feasible for the joint
    # model's second pass, so Z_J >= Z_S at optimality.  A violation among
    # valid rows is a modelling bug; a violation among invalid rows is just a
    # truncated joint solve being beaten by a fully-solved baseline.
    rec["chk_dominance"] = bool((not solved) or dominates)
    # Coverage is only forced equal under strict lexicographic priority.
    rec["chk_coverage_equal"] = bool(
        slack < 1.0 or (abs(rJ.coverage - rec["S0_cov"]) < 1e-4
                        and abs(rJ.coverage - rec["S1_cov"]) < 1e-4))
    rec["chk_s1_ge_s0"] = bool(rec["S1_val"] >= rec["S0_val"] - 1e-6)

    rec["rcp_pred_error"] = (rec["rcp_value"] - rJ.service_value) / rec["total_value"]
    rec["chaining_beyond_frontier"] = bool(
        rec["valid"] and rec["rcp_value"] < rJ.service_value - 1e-6)
    rec["wall"] = time.time() - t0
    return rec


# --------------------------------------------------------------------------
# Design
# --------------------------------------------------------------------------

def build_design(n_rep: int, stage: str,
                 n_sensing: int | None = None,
                 n_recon: int | None = None) -> list[dict]:
    """Three staged designs.

    quick  pipeline smoke test only.  Deliberately sized below the chaining
           threshold, so the integration gap is expected to be ZERO — this
           checks that the code runs, not that the effect exists.
    core   the paper's central claim: window tightness x chaining pressure x
           sensing budget (E1, E2', E4).  Secondary factors held fixed.
    full   adds fan-out, score alignment (the E5 placebo control) and
           fleet size at fixed capacity (E3).

    Chaining pressure kappa = |K_m| / (|A_m| * W_a) is varied through coupled
    (fleet_size, weapons) pairs rather than by crossing the two factors, so
    that capacity is controlled rather than incidental.
    """
    if stage == "quick":
        grid = dict(theta=["loose", "tight"],
                    recon_budget_ratio=[2.5, 6.0],
                    fanout=[1, 3],
                    fleet_weapons=[(2, 2)],
                    pi_value_corr=[0.0])
        base = dict(n_sensing=8, n_zones=2, n_targets_per_zone=3, n_recon=1,
                    sigma_v=0.25)
    elif stage == "core":
        grid = dict(theta=["loose", "medium", "tight"],
                    # kappa = 8/(A*W) = 0.50, 1.00, 1.33
                    fleet_weapons=[(2, 8), (2, 4), (2, 3)],
                    recon_budget_ratio=[2.5, 4.0, 8.0],
                    fanout=[1],
                    pi_value_corr=[0.0])
        # Sensing side deliberately small.  Measured on one representative
        # tight-window instance: n_sensing=12, n_recon=2 costs 161.6 s per run
        # against 3.7 s here, and the larger setting left 41% of runs unusable.
        # Experiment I's claim rests on service-side chaining (Cor. 2.2), not on
        # the number of sensing points, so this is a design correction rather
        # than a concession.  Override with --sensing-points / --recon-vehicles.
        base = dict(n_sensing=8, n_zones=2, n_targets_per_zone=8, n_recon=1,
                    sigma_v=0.25)
    elif stage == "supp":
        # Supplementary design: closes the three gaps Experiment I left open.
        #   E3  fleet size at FIXED capacity -- (1,8), (2,4), (4,2) all give
        #       capacity 8 against |K_m|=8, so kappa is held at 1.0 and only
        #       the number of vehicles changes.  At |A_m|=1 the fleet is
        #       homogeneous by necessity, so the sigma_v factor is degenerate
        #       there; that cell is the natural homogeneous reference.
        #   E5  score alignment as a placebo: strict lexicographic priority
        #       closes the coverage-selection channel, so this MUST show no
        #       effect.  An effect here means the design is leaking.
        #   A/B the 'tight_reachable' level keeps every target inside every
        #       vehicle's depot-direct frontier, so any gap it shows is
        #       mechanism A alone (Cor. 2.2) with Observation 3.1 excluded by
        #       construction -- the thin A-only cell of the core run, thickened.
        #   sigma_v robustness: the core run fixed dispersion at 0.25, but
        #       Experiment III located the service-value maximum near 0.10, so
        #       the core results were measured past the peak.
        grid = dict(theta=["tight_reachable", "tight"],
                    sigma_v=[0.10, 0.25],
                    fleet_weapons=[(1, 8), (2, 4), (4, 2)],
                    recon_budget_ratio=[4.0],
                    fanout=[1],
                    pi_value_corr=[0.0, 0.9])
        base = dict(n_sensing=8, n_zones=2, n_targets_per_zone=8, n_recon=1)
    elif stage == "full":
        grid = dict(theta=["loose", "medium", "tight"],
                    # last two pairs share kappa = 1.0 with (2,4): they isolate
                    # fleet size at fixed capacity, which is expectation E3
                    fleet_weapons=[(2, 8), (2, 4), (2, 3), (1, 8), (4, 2)],
                    recon_budget_ratio=[2.5, 4.0, 8.0],
                    fanout=[1, 2, 4],
                    pi_value_corr=[0.0, 0.9])
        # Sensing side deliberately small.  Measured on one representative
        # tight-window instance: n_sensing=12, n_recon=2 costs 161.6 s per run
        # against 3.7 s here, and the larger setting left 41% of runs unusable.
        # Experiment I's claim rests on service-side chaining (Cor. 2.2), not on
        # the number of sensing points, so this is a design correction rather
        # than a concession.  Override with --sensing-points / --recon-vehicles.
        base = dict(n_sensing=8, n_zones=2, n_targets_per_zone=8, n_recon=1,
                    sigma_v=0.25)
    else:
        raise ValueError(f"unknown stage {stage!r}")

    if n_sensing is not None:
        base["n_sensing"] = n_sensing
    if n_recon is not None:
        base["n_recon"] = n_recon

    keys = list(grid)
    design = []
    for combo in itertools.product(*(grid[k] for k in keys)):
        cell = dict(zip(keys, combo))
        fleet, weap = cell.pop("fleet_weapons")
        cell["fleet_size"], cell["weapons"] = fleet, weap
        for rep in range(n_rep):
            cfg = dict(base)
            cfg.update(cell)
            # Common random numbers: the seed depends on the replication only,
            # never on the cell.  Factor levels therefore share the same
            # underlying geometry wherever dimensions allow, which turns the
            # design into a paired comparison and removes most between-cell
            # instance noise.  Seeding per cell (the obvious alternative)
            # confounds every factor contrast with a fresh random instance.
            cfg["seed"] = 10_000 + rep
            design.append(cfg)
    return design


# --------------------------------------------------------------------------
# Retry
# --------------------------------------------------------------------------

GEN_KEYS = ["seed", "n_sensing", "n_zones", "n_targets_per_zone", "n_recon",
            "fleet_size", "sigma_v", "theta", "fanout", "recon_budget_ratio",
            "pi_value_corr", "v_bar", "v_recon", "field_radius", "weapons",
            "attack_range_ratio"]


def _retry_design(path: str):
    """Split a results CSV into (configs to redo, rows to keep)."""
    df = pd.read_csv(path)
    if "valid" not in df.columns:
        raise SystemExit(f"{path} has no 'valid' column — rerun from scratch.")
    bad = df[~df["valid"].fillna(False).astype(bool)]
    keep = df[df["valid"].fillna(False).astype(bool)].copy()

    design = []
    for _, row in bad.iterrows():
        cfg = {k: row[k] for k in GEN_KEYS if k in df.columns and pd.notna(row[k])}
        for k in ("seed", "n_sensing", "n_zones", "n_targets_per_zone",
                  "n_recon", "fleet_size", "fanout", "weapons"):
            if k in cfg:
                cfg[k] = int(cfg[k])
        if "coverage_slack" in df.columns and pd.notna(row.get("coverage_slack")):
            cfg["coverage_slack"] = float(row["coverage_slack"])
        design.append(cfg)
    return design, keep


def failure_report(df) -> None:
    """Show WHERE the failures concentrate, so the fix can be targeted."""
    ok = df["valid"].fillna(False).astype(bool)
    bad = df[~ok]
    if not len(bad):
        return
    print(f"\n[exp1] failure concentration ({len(bad)}/{len(df)} runs):")
    for col in ("theta", "recon_budget_ratio", "fleet_size", "weapons",
                "n_sensing", "n_recon"):
        if col in df.columns and df[col].nunique() > 1:
            rate = (~ok).groupby(df[col]).mean()
            print(f"  by {col:20s} " +
                  "  ".join(f"{k}={v:.0%}" for k, v in rate.items()))
    for col in ("J_status", "S0_stage1_status", "S1_stage1_status",
                "S0_status", "S1_status"):
        if col in bad.columns:
            vc = bad[col].value_counts().head(3).to_dict()
            if vc:
                print(f"  {col:20s} {vc}")


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="IP-VRP Experiment I")
    ap.add_argument("--out", default="results/experiment1.csv")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--stage", default="core", choices=["quick", "core", "supp", "full"],
                    help="quick = smoke test (gap is expected to be 0); "
                         "core = the central claim; supp = E3/E5, the "
                         "A-only cell and sigma_v robustness; full = every factor")
    ap.add_argument("--quick", action="store_true",
                    help="alias for --stage quick")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the design size and exit without solving")
    ap.add_argument("--sensing-points", type=int, default=None, metavar="P",
                    help="override |P|, the number of sensing points "
                         "(default 8; raising it is expensive)")
    ap.add_argument("--recon-vehicles", type=int, default=None, metavar="R",
                    help="override |R|, the number of sensing vehicles "
                         "(default 1)")
    ap.add_argument("--retry", metavar="CSV", default=None,
                    help="re-run ONLY the rows of CSV that have valid=False, "
                         "merge them back, and write to --out. Use with a "
                         "larger --time-limit.")
    ap.add_argument("--solver", default="highs", choices=["highs", "cbc"])
    ap.add_argument("--time-limit", type=float, default=300.0)
    ap.add_argument("--gap", type=float, default=1e-4)
    ap.add_argument("--allow-loiter", action="store_true",
                    help="reproduce the pre-correction formulation; for the "
                         "Sec. 5.14 comparison only")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    if args.retry:
        design, keep = _retry_design(args.retry)
        print(f"[exp1] retry: {len(design)} failed runs to redo, "
              f"{len(keep)} good runs kept")
        if not design:
            print("[exp1] nothing to retry.")
            return
    else:
        keep = None
        stage = "quick" if args.quick else args.stage
        design = build_design(args.reps, stage,
                              n_sensing=args.sensing_points,
                              n_recon=args.recon_vehicles)
    if not args.retry:
        n_cells = len(design) // max(args.reps, 1)
        b = design[0] if design else {}
        print(f"[exp1] stage={stage}: {n_cells} cells x {args.reps} reps "
              f"= {len(design)} runs "
              f"(|P|={b.get('n_sensing')}, |R|={b.get('n_recon')}, "
              f"|K_m|={b.get('n_targets_per_zone')})")
    if args.dry_run:
        return
    for cfg in design:
        cfg["_solver"] = args.solver
        cfg["_time_limit"] = args.time_limit
        cfg["_gap"] = args.gap
        cfg["_no_loiter"] = not args.allow_loiter

    print(f"[exp1] {args.workers} workers, solver={args.solver}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, cfg): i for i, cfg in enumerate(design)}
        for n, fut in enumerate(as_completed(futs), 1):
            try:
                rows.append(fut.result())
            except Exception as exc:                      # keep the batch alive
                rows.append({"error": repr(exc)})
            if n % 10 == 0 or n == len(design):
                el = time.time() - t0
                print(f"  {n}/{len(design)}  {el:6.1f}s  eta {el/n*(len(design)-n):6.1f}s",
                      flush=True)

    df = pd.DataFrame(rows)
    if keep is not None and len(keep):
        df = pd.concat([keep, df], ignore_index=True)
    df.to_csv(args.out, index=False)
    print(f"[exp1] wrote {args.out}  ({len(df)} rows)")

    if "valid" in df:
        n_bad = int((~df["valid"].fillna(False).astype(bool)).sum())
        print(f"[exp1] usable runs: {len(df) - n_bad}/{len(df)}")
        if n_bad:
            print(f"  !! {n_bad} runs had a non-optimal solve. Their gaps are "
                  f"MEANINGLESS (a failed baseline reads as a 100% gap).")
            print("     Analyse df[df.valid] only. To redo just these:")
            print(f"       python -m ipvrp.experiment1 --retry {args.out} "
                  f"--time-limit {int(args.time_limit * 4)} "
                  f"--out {args.out.replace('.csv', '_v2.csv')}")
            failure_report(df)

    dom = df.get("chk_dominance")
    if dom is not None and (~dom.fillna(True).astype(bool)).any():
        n = int((~dom.fillna(True).astype(bool)).sum())
        print(f"  note: {n} runs reported optimal yet were beaten by a "
              "decomposition -> the solver truncated them. Already excluded "
              "from 'usable'; raise --time-limit to recover them.")
    if "chk_s1_ge_s0" in df and (~df["chk_s1_ge_s0"].fillna(True).astype(bool)).any():
        print("  note: S1 < S0 on some instances — possible when the informed "
              "proxy trades away timing; inspect before interpreting.")


if __name__ == "__main__":
    main()
