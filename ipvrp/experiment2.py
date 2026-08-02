"""
Experiment II — does the formulation strengthening pay for itself?
(Chapter V, Section 5.4, redesigned.)

Why this differs from the first draft
-------------------------------------
The original design tested service-side devices only: the pairwise fixing of
Corollary 2.1, the speed-cover inequalities, and a warm start.  The runs of
Experiments I and III then established that the service side is not where the
difficulty is.  At |P|=12, |R|=2 a single run cost 161.6 s against 3.7 s at
|P|=8, |R|=1, and at a sensing budget ratio of 8.0 the median run cost 375 s
against 26 s at 4.0 — while the service side, with eight targets and up to four
vehicles, solved in seconds throughout.  The bottleneck is the sensing Team
Orienteering block with its timing chain, and a study of service-side cuts
would have measured the wrong thing.

The variants below are therefore led by sensing-side devices, with the
service-side cuts kept as the final increment.  That ordering is itself part of
the result: if the service-side cuts add nothing once the sensing side is
strong, that is worth reporting, because it locates the difficulty of the
IP-VRP in the block that timestamps the information rather than in the block
that consumes it.

Variants (cumulative)
---------------------
F0  baseline: global Big-M, MTZ on both sides, no symmetry breaking
F1  + per-node arrival bounds alpha_p <= (F_R - d_p0)/v_R.  Tighter than the
    global F_R/v_R, and it cascades: every Big-M mentioning an arrival or a
    completion time inherits it, and the Corollary 2.1 fixing fires more often
    because it compares d_0k/v^a against Dbar_p(k) + Delta_k.
F2  + drop MTZ on the service side.  Redundant given the timing chain (22):
    summing it around a cycle of engaged arcs yields 0 >= sum(tau) > 0.
F3  + drop MTZ on the sensing side.  Redundant for the same reason via (9).
    Redundancy for integer solutions does not imply uselessness for the linear
    relaxation, so which way this cuts is exactly what is being measured.
F4  + symmetry breaking among identical sensing vehicles.  With |R| identical
    vehicles every solution has |R|! relabellings; requiring earlier-indexed
    vehicles to cover at least as many points removes the group without
    removing any optimum.  Expected to matter only for |R| > 1.
F5  + service-side pairwise fixing (Cor. 2.1).

All variants are solved with the no-loiter constraints in force, without which
they do not describe the same feasible set (see Sec. 5.14).

Metrics
-------
Wall time, status, longest single pass, objective (which must agree across
variants -- disagreement is a correctness failure, not a performance result),
and the number of (a,k) pairs eliminated by the fixing.
"""

from __future__ import annotations

import argparse
import itertools
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from . import instance as I
from . import model as M

VARIANTS = {
    "F0": dict(tighten_bigM=False, mtz_attack=True, mtz_recon=True,
               break_symmetry=False, fix_pairs=False),
    "F1": dict(tighten_bigM=True, mtz_attack=True, mtz_recon=True,
               break_symmetry=False, fix_pairs=False),
    "F2": dict(tighten_bigM=True, mtz_attack=False, mtz_recon=True,
               break_symmetry=False, fix_pairs=False),
    "F3": dict(tighten_bigM=True, mtz_attack=False, mtz_recon=False,
               break_symmetry=False, fix_pairs=False),
    "F4": dict(tighten_bigM=True, mtz_attack=False, mtz_recon=False,
               break_symmetry=True, fix_pairs=False),
    "F5": dict(tighten_bigM=True, mtz_attack=False, mtz_recon=False,
               break_symmetry=True, fix_pairs=True),
}


def run_one(job: dict) -> dict:
    cfg = dict(job["cfg"])
    tag = job["variant"]
    tl, gap, solver = job["time_limit"], job["gap"], job["solver"]
    inst = I.generate(**cfg)
    t = time.time()
    r = M.solve_joint(inst, solver=solver, time_limit=tl, gap=gap,
                      no_loiter=True, **VARIANTS[tag])
    rec = dict(cfg)
    wall = time.time() - t
    mp = getattr(r, "max_pass_time", 0.0)
    rec.update(variant=tag, status=r.status, obj=r.service_value,
               wall=wall, max_pass=mp,
               n_fixed=(r.detail or {}).get("n_fixed", 0),
               time_limit=tl,
               # PuLP's HiGHS wrapper can report 'Optimal' for a run that HiGHS
               # stopped at its limit with an incumbent, so status alone
               # overstates how much was closed.  A pass that consumed
               # essentially the whole limit is treated as truncated.
               truncated=bool(mp >= 0.95 * tl),
               solved=bool(r.status == "Optimal" and mp < 0.95 * tl))
    return rec


def build_design(n_rep: int, quick: bool) -> list[dict]:
    if quick:
        grid = dict(n_sensing=[8], n_recon=[1, 2], recon_budget_ratio=[4.0])
    else:
        # The hard corner (|P|=12, |R|=2, budget 8.0) is included deliberately:
        # a strengthening study that avoids the instances the compact model
        # cannot close would measure nothing.
        grid = dict(n_sensing=[8, 12], n_recon=[1, 2],
                    recon_budget_ratio=[4.0, 8.0])
    base = dict(n_zones=2, n_targets_per_zone=8, fleet_size=2, weapons=4,
                sigma_v=0.25, theta="tight", fanout=1, pi_value_corr=0.0)
    jobs = []
    keys = list(grid)
    for combo in itertools.product(*(grid[k] for k in keys)):
        cell = dict(zip(keys, combo))
        for rep in range(n_rep):
            cfg = dict(base)
            cfg.update(cell)
            cfg["seed"] = 20_000 + rep          # common random numbers
            for tag in VARIANTS:
                jobs.append(dict(cfg=cfg, variant=tag))
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser(description="IP-VRP Experiment II")
    ap.add_argument("--out", default="results/experiment2.csv")
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--solver", default="highs", choices=["highs", "cbc"])
    ap.add_argument("--time-limit", type=float, default=600.0)
    ap.add_argument("--gap", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    jobs = build_design(args.reps, args.quick)
    print(f"[exp2] {len(jobs)} solves "
          f"({len(jobs) // len(VARIANTS)} instances x {len(VARIANTS)} variants)")
    if args.dry_run:
        return
    for j in jobs:
        j.update(time_limit=args.time_limit, gap=args.gap, solver=args.solver)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, j) for j in jobs]
        for n, f in enumerate(as_completed(futs), 1):
            try:
                rows.append(f.result())
            except Exception as exc:                       # noqa: BLE001
                rows.append({"error": repr(exc)})
            if n % 20 == 0 or n == len(jobs):
                el = time.time() - t0
                print(f"  {n}/{len(jobs)}  {el:6.1f}s  "
                      f"eta {el / n * (len(jobs) - n):6.1f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"[exp2] wrote {args.out} ({len(df)} rows)")
    report(df)


def report(df: pd.DataFrame) -> None:
    key = ["seed", "n_sensing", "n_recon", "recon_budget_ratio"]
    if "truncated" not in df.columns:            # results from an older run
        df = df.assign(truncated=df.max_pass >= 0.95 * df.time_limit)
        df = df.assign(solved=(df.status == "Optimal") & ~df.truncated)

    print("\n-- closed within the limit, and time --")
    base = df[df.variant == "F0"].wall.median()
    t = df.groupby("variant").agg(closed=("solved", "mean"),
                                  truncated=("truncated", "mean"),
                                  median_s=("wall", "median"),
                                  p90_s=("wall", lambda s: s.quantile(0.9)),
                                  fixed=("n_fixed", "mean")).round(3)
    t["vs_F0"] = (base / t.median_s).round(2)
    print(t.to_string())

    print("\n-- median seconds by sensing-side size --")
    print(df.pivot_table(index=["n_sensing", "n_recon", "recon_budget_ratio"],
                         columns="variant", values="wall",
                         aggfunc="median").round(1).to_string())

    print("\n-- paired speed-up against F0 on the same instance (median) --")
    w = df.pivot_table(index=key, columns="variant", values="wall")
    if "F0" in w.columns:
        rel = w.div(w["F0"], axis=0)
        print(rel.median().round(3).to_string())

    # Objectives must agree across variants on each instance.  Compare only
    # runs that actually closed: a truncated incumbent is not an optimum, so
    # including it would flag a solver artefact as a formulation error.
    clean = df[df.solved]
    if len(clean):
        g = clean.groupby(key)["obj"]
        spread = (g.max() - g.min())
        counts = g.size()
        cmp = spread[counts > 1]
        bad = int((cmp > 1e-4).sum())
        print(f"\n-- objective agreement across variants on {len(cmp)} "
              f"instances with >1 closed variant: "
              f"{'OK' if bad == 0 else str(bad) + ' DISAGREE'} --")
        if bad:
            print("   A device that changes the optimum is not a strengthening. "
                  "Fix that before reading any timing.")
            print(cmp[cmp > 1e-4].round(4).head(10).to_string())

    if "n_fixed" in df and df.n_fixed.max() == 0:
        print("\n-- note: the Corollary 2.1 fixing eliminated no pairs on any "
              "instance --")
        print("   The sound form of the fixing compares d_0k/v^a against "
              "Dbar_p(k) + Delta_k, and the sensing-side bound Dbar is still "
              "loose enough that the comparison never bites. That is a result "
              "about the bound, not about the corollary: the fixing is exact "
              "but empty at this scale, and reporting it as such is more "
              "useful than presenting a cut that never fires.")


def main_report() -> None:
    import sys
    path = sys.argv[sys.argv.index("--report") + 1]
    report(pd.read_csv(path))


if __name__ == "__main__":
    import sys
    if "--report" in sys.argv:
        main_report()
    else:
        main()
