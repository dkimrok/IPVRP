"""
Experiment IV — where the compact formulation stops closing.

Scope, and why it is narrow
---------------------------
Experiment II located the bottleneck on the sensing side: at |P|=12, |R|=2 a
run cost two orders of magnitude more than at |P|=8, |R|=1, while the service
block -- eight targets and up to four vehicles -- solved in seconds throughout.
A scaling study should therefore push the axis that binds.  Sweeping the
service side instead would document a block that is not the constraint, and
Experiment I (|K_m|=8) together with the supplementary design (|A_m| in 1,2,4)
already covers what little that axis has to say.

This experiment therefore sweeps |P| at two fleet sizes, holding everything
else at the values used in Experiment II, and runs the strongest formulation
(F5) -- the one a user of the released library would actually run.  The point
is not to compare variants again but to find the size at which the compact
model stops closing within a fixed budget.

Timeouts are expected and are the measurement, not a failure.  A run that hits
the limit still reports its incumbent and its optimality gap, and the frontier
is where that gap stops being small.

The RCP prediction-quality half of the original Experiment IV design is not
here: it is answered by Experiment I, whose runs already record `rcp_value`
alongside the joint optimum on 539 instances across three window levels.
Re-running it would produce the same numbers more expensively.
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


def run_one(job: dict) -> dict:
    cfg = dict(job["cfg"])
    tl, gap, solver = job["time_limit"], job["gap"], job["solver"]
    inst = I.generate(**cfg)
    t = time.time()
    r = M.solve_joint(inst, solver=solver, time_limit=tl, gap=gap, no_loiter=True,
                      tighten_bigM=True, mtz_attack=False, mtz_recon=False,
                      break_symmetry=True, fix_pairs=True)
    wall = time.time() - t
    mp = getattr(r, "max_pass_time", 0.0)
    rec = dict(cfg)
    rec.update(status=r.status, obj=r.service_value, n_served=r.n_served,
               wall=wall, max_pass=mp, time_limit=tl,
               truncated=bool(mp >= 0.95 * tl),
               closed=bool(r.status == "Optimal" and mp < 0.95 * tl))
    # Model size, so the frontier can be read against something other than |P|
    rec["n_sensing_pts"] = cfg["n_sensing"]
    return rec


def build_design(n_rep: int, sizes, fleets) -> list[dict]:
    base = dict(n_zones=2, n_targets_per_zone=8, fleet_size=2, weapons=4,
                sigma_v=0.25, theta="tight", fanout=1, pi_value_corr=0.0,
                recon_budget_ratio=4.0)
    jobs = []
    for P, R, rep in itertools.product(sizes, fleets, range(n_rep)):
        cfg = dict(base)
        cfg.update(n_sensing=P, n_recon=R, seed=30_000 + rep)
        jobs.append(dict(cfg=cfg))
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser(description="IP-VRP Experiment IV (scaling)")
    ap.add_argument("--out", default="results/experiment4.csv")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--sizes", type=int, nargs="+", default=[8, 10, 12, 14, 16])
    ap.add_argument("--fleets", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--solver", default="highs", choices=["highs", "cbc"])
    ap.add_argument("--time-limit", type=float, default=600.0)
    ap.add_argument("--gap", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    jobs = build_design(args.reps, args.sizes, args.fleets)
    print(f"[exp4] {len(jobs)} solves: |P| in {args.sizes} x |R| in {args.fleets} "
          f"x {args.reps} reps, limit {args.time_limit:.0f}s")
    print(f"[exp4] worst case {len(jobs) * args.time_limit / args.workers / 60:.0f} min "
          f"on {args.workers} workers; expect much less, since small cells close fast")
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
            if n % 10 == 0 or n == len(jobs):
                el = time.time() - t0
                print(f"  {n}/{len(jobs)}  {el:6.1f}s  "
                      f"eta {el / n * (len(jobs) - n):6.1f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"[exp4] wrote {args.out} ({len(df)} rows)")
    report(df)


def report(df: pd.DataFrame) -> None:
    print("\n-- closure rate and time by sensing-side size --")
    t = df.pivot_table(index="n_sensing", columns="n_recon",
                       values=["closed", "wall"], aggfunc={"closed": "mean",
                                                           "wall": "median"})
    print(t.round(2).to_string())
    print("\n-- the frontier: largest |P| closing at least half the time --")
    for R, g in df.groupby("n_recon"):
        ok = g.groupby("n_sensing").closed.mean()
        passing = ok[ok >= 0.5]
        edge = passing.index.max() if len(passing) else "none at any size"
        print(f"  |R|={R}: {edge}")


if __name__ == "__main__":
    import sys
    if "--report" in sys.argv:
        report(pd.read_csv(sys.argv[sys.argv.index("--report") + 1]))
    else:
        main()
