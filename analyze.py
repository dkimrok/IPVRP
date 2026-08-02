"""
Experiment I analysis (Chapter V, Sec. 5.3).

    python analyze.py results/core.csv

Reports, in order: how much of the run is usable and whether usability is
independent of the design factors (it must be, or the factor tables are
selection-biased), then the pre-registered expectations E1-E5, then the
head-to-head between the two decompositions.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd


def load(path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(path)
    if "valid" not in df:
        raise SystemExit("no 'valid' column — rerun with the current code")
    ok = df["valid"].fillna(False).astype(bool)
    v = df[ok].copy()
    if {"n_targets_per_zone", "fleet_size", "weapons"} <= set(v.columns):
        v["kappa"] = (v.n_targets_per_zone / (v.fleet_size * v.weapons)).round(2)
    return df, v


def cell(v: pd.DataFrame, by: str) -> pd.DataFrame:
    """Median is the headline: the gap distribution is a spike at zero with a
    right tail, so means are pulled around by a few large instances."""
    g = v.groupby(by)["normgap_S1"]
    out = pd.DataFrame({
        "n": g.size(),
        "frac>0": g.apply(lambda s: (s > 1e-9).mean()).round(3),
        "median": g.median().round(4),
        "mean": g.mean().round(4),
        "p90": g.quantile(0.9).round(4),
    })
    return out


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else "results/core.csv"
    df, v = load(path)
    ok = df["valid"].fillna(False).astype(bool)

    print("=" * 72)
    print(f"Experiment I — {path}")
    print("=" * 72)
    print(f"\nusable {ok.sum()}/{len(df)} ({ok.mean():.0%})")

    # ---- selection bias: usability must not depend on the factors ---------
    print("\n-- usability by factor (must be flat, or the tables below are "
          "selection-biased) --")
    biased = []
    for c in ("theta", "recon_budget_ratio", "kappa", "fanout",
              "pi_value_corr", "weapons"):
        if c in df.columns and df[c].nunique() > 1:
            r = ok.groupby(df[c]).mean()
            flag = "  <-- BIASED" if (r.max() - r.min()) > 0.10 else ""
            if flag:
                biased.append(c)
            print(f"  {c:20s} " + "  ".join(f"{k}={x:.0%}" for k, x in r.items())
                  + flag)
    if biased:
        print(f"\n  !! {', '.join(biased)}: usability varies by more than 10 "
              "points across levels.")
        print("     The surviving instances are the easy ones, so any effect "
              "along these factors is confounded.")
        print("     Re-run these to completion before interpreting them.")

    if not len(v):
        return

    # ---- pre-registered expectations --------------------------------------
    checks = [
        ("E1  window tightness      (expect: gap rises loose->tight)", "theta"),
        ("E2' chaining pressure     (expect: gap rises with kappa)", "kappa"),
        ("E4  sensing budget        (expect: gap falls as budget grows)",
         "recon_budget_ratio"),
        ("E5  score alignment       (placebo: expect NO effect)",
         "pi_value_corr"),
        ("E3  fleet size at fixed capacity (expect: flat)", "fleet_size"),
    ]
    for title, col in checks:
        if col in v.columns and v[col].nunique() > 1:
            print(f"\n-- {title} --")
            print(cell(v, col).to_string())
        elif col in v.columns:
            print(f"\n-- {title} --\n  only one level present; not tested")

    if {"theta", "kappa"} <= set(v.columns):
        print("\n-- theta x kappa (median normalised gap) --")
        print(v.pivot_table(index="theta", columns="kappa",
                            values="normgap_S1", aggfunc="median")
              .round(4).to_string())

    # ---- baselines head to head ------------------------------------------
    print("\n-- decompositions head to head (same instance) --")
    d = v.S1_val - v.S0_val
    print(f"  S1 better {int((d > 1e-6).sum())} | tie {int((abs(d) <= 1e-6).sum())}"
          f" | S1 worse {int((d < -1e-6).sum())}")
    print(f"  mean S1-S0 = {d.mean():+.4f} "
          f"({(d / v.total_value).mean():+.4%} of attainable value)")
    print("  A negative figure means the value-weighted urgency heuristic is a "
          "WORSE\n  baseline than simply finishing reconnaissance early — "
          "consistent with Cor. 2.2,\n  since both optimise levels of D while "
          "the coupling constrains differences.")

    print("\n-- overall --")
    for tag in ("J", "S0", "S1"):
        print(f"  {tag}: served {(v[f'{tag}_val'] / v.total_value).mean():.3f} "
              "of attainable value")
    print(f"  gap>0 on {(v.normgap_S1 > 1e-9).mean():.1%} of instances; "
          f"median {v.normgap_S1.median():+.4f}, p90 {v.normgap_S1.quantile(.9):+.4f}")
    if "tiebreak_fallback" in v:
        print(f"  tie-break fell back on {v.tiebreak_fallback.mean():.1%} of runs")


if __name__ == "__main__":
    main()
