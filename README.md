# IPVRP-Lib

Instances, generators, solvers, and verification scripts for

> **The Information-Precedence Vehicle Routing Problem: complexity, structure, and when integration pays**
> Dongjin Kim, Korea Institute for Defense Analyses

This repository reproduces every computational result in the paper. The Information-Precedence Vehicle Routing Problem (IP-VRP) couples a *sensing* fleet that produces information with a *service* fleet whose departure toward each target is gated by that information under a no-wait rule.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21754084.svg)](https://doi.org/10.5281/zenodo.21754084)

---

## Installation

Requires Python 3.10+.

```bash
git clone https://github.com/USERNAME/ipvrp.git
cd ipvrp
pip install -r requirements.txt
```

The mixed-integer models are built with [PuLP](https://coin-or.github.io/pulp/) and solved with the bundled CBC solver by default. The paper's runs used HiGHS; pass `--solver highs` (or set it in `make_solver`) if a HiGHS binary is on the path. Results are solver-independent up to the reported optimality gap.

---

## Repository layout

```
ipvrp/
  instance.py      instance data structures and the random generator (IP-VRP-Lib)
  model.py         the mixed-integer formulation: joint solve, sequential
                   decompositions, per-constraint Big-M, symmetry breaking
  rcp.py           the reachability-capacity problem: greedy assignment,
                   Hall / speed-cover test, effective-capacity accounting
  checker.py       independent feasibility and reachability-consistency checks
  experiment1.py   Experiment I  — the value of integration
  experiment2.py   Experiment II — does formulation strengthening pay?
  experiment3.py   Experiment III — the value of fleet composition
  experiment4.py   Experiment IV — where the compact formulation stops closing
verify_chain.py      numerical check of Theorem 2 (chain feasibility)
verify_rcp.py        numerical check of Propositions 4–5 (matroid / greedy)
verify_reduction.py  numerical check of the Theorem 1 reduction
analyze.py           summary statistics and tables from a results CSV
results/             the CSV outputs used in the paper (see mapping below)
```

---

## Reproducing the paper

Each experiment is a self-contained module with an `argparse` interface. Defaults reproduce the paper's configuration; runs use common random seeds so results are deterministic.

```bash
# Experiment I — value of integration (Section 5.2)
python -m ipvrp.experiment1 --out results/experiment1.csv --reps 5

# Experiment II — formulation strengthening (Section 5.5; full study in Supplement S4)
python -m ipvrp.experiment2 --out results/experiment2.csv

# Experiment III — fleet composition (Section 5.3)
python -m ipvrp.experiment3 --out results/experiment3.csv

# Experiment IV — scaling frontier (Section 5.4)
python -m ipvrp.experiment4 --out results/experiment4.csv --reps 10
```

Summaries and the paper's tables:

```bash
python analyze.py results/experiment1_integration.csv
```

### Verifying the theorems numerically

The three `verify_*` scripts check the structural results against brute-force enumeration on random instances. They are the checks reported in the paper (e.g. Theorem 2 verified on 200,000 chains, Propositions 4–5 on 60,000 instances):

```bash
python verify_chain.py       # Theorem 2: forward recursion vs. the difference-constraint system
python verify_rcp.py         # Prop. 5: greedy vs. exact max-weight assignment; matroid exchange
python verify_reduction.py   # Theorem 1: realizable gaps vs. signed subset sums; PARTITION predicate
```

---

## Results files

The CSVs under `results/` are the exact outputs behind the paper's tables. Filenames map to the manuscript as follows:

| File | Paper location | Content |
|---|---|---|
| `experiment1_integration.csv` | Section 5.2, Table 2 | Joint vs. sequential integration gap, by window tightness and chain length |
| `experiment2_strengthening.csv` | Section 5.5, Supplement S4 | Six cumulative formulation variants, 720 solves |
| `experiment3_composition.csv` | Section 5.3, Table 3 | Service value vs. speed dispersion |
| `experiment4_scaling.csv` | Section 5.4, Table 5 | Closure rate and solve time by sensing-fleet size |
| `pilot.csv` | Supplement S2 | Pilot study that motivated the final designs |

Column definitions are documented in the header comment of the experiment module that produces each file.

---

## Generating instances

```python
from ipvrp.instance import generate, describe

inst = generate(seed=0, n_sensing=8, n_zones=2, window_tightness=0.6)
print(describe(inst))
```

`generate` exposes the benchmark parameters described in Appendix C of the paper (window-tightness factor, speed dispersion at fixed mean, sensing budget, zone structure). All randomness is seeded.

---

## Citing

If you use this library, please cite the paper and the software archive. See `CITATION.cff` for the software entry. The archived release carries a DOI (to be inserted on publication of the archive).

## License

MIT — see `LICENSE`.
