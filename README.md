# Avellaneda-Stoikov Limit Order Market-Making: Analytical Reproduction

A complete Python implementation reproducing, verifying, and documenting all core analytical derivations and Monte Carlo experiments from **Avellaneda & Stoikov (2008), "High-frequency trading in a limit order book"**.

---

## Overview

This repository contains four interlinked experiments:

| Experiment | Description |
|-----------|-------------|
| **Exp 1** | Symbolic/numerical verification of all paper formulas via `sympy` |
| **Exp 2** | Monte Carlo replication using the table-matching constant spread |
| **Exp 3** | Monte Carlo replication using the equation-(3.18) time-dependent spread |
| **Exp 4** | Arrival-process ambiguity diagnostic: Bernoulli vs Poisson fills |

---

## Repository Structure

```
qca-analytical-reproduction-of-the-avellaneda-stoikov-/
│
├── data/                        # Placeholder (no external data required)
│
├── src/                         # Core implementation
│   ├── __init__.py
│   ├── analytical.py            # All symbolic formulas (sympy)
│   ├── simulation.py            # Monte Carlo engine (SimParams, simulate_paths)
│   ├── diagnostics.py           # Arrival-process comparison utilities
│   └── plotting.py              # All visualizations (matplotlib)
│
├── exp/                         # Experiment scripts
│   ├── exp_1_analytical.py      # Run Exp 1
│   ├── exp_2_table_spread.py    # Run Exp 2
│   ├── exp_3_eq318_spread.py    # Run Exp 3
│   └── exp_4_arrival_diagnostic.py  # Run Exp 4
│
├── tests/                       # pytest test suite (35 tests)
│   ├── __init__.py
│   ├── test_analytical.py
│   ├── test_simulation.py
│   └── test_diagnostics.py
│
├── results/                     # Experiment outputs
│   ├── RESULTS.md               # Summary of all findings
│   ├── exp1_formulas.txt        # Symbolic formula audit trail
│   ├── exp1_results.json        # JSON formula output
│   ├── exp2_results.csv         # Exp 2 P&L table
│   ├── exp2_diagnostics.json    # Exp 2 health metrics
│   ├── exp2_*.png               # Exp 2 plots
│   ├── exp3_results.csv         # Exp 3 P&L table
│   ├── exp3_diagnostics.json    # Exp 3 health metrics
│   ├── exp3_*.png               # Exp 3 plots
│   ├── exp4_results.csv         # Exp 4 comparison table
│   ├── exp4_diagnostics.json    # Exp 4 detailed diagnostics
│   └── exp4_*.png               # Exp 4 comparison plots
│
├── README.md
├── AGENTS.md
└── .gitignore
```

---

## Key Model Formulas

### Inactive-Trader Value Function

```
v(x, s, q, t) = -exp(-γx) · exp(-γqs) · exp(½γ²q²σ²(T-t))
```

### Reservation Prices

```
r^a(s, q, t) = s + (1 - 2q) · γσ²(T-t) / 2
r^b(s, q, t) = s + (-1 - 2q) · γσ²(T-t) / 2
r(s, q, t)   = s - q · γσ²(T-t)
```

### Optimal Quote Distances (exponential intensities λ = A·exp(-k·δ))

```
δ^a = (r^a - s) + (1/γ)·ln(1 + γ/k)
δ^b = (s - r^b) + (1/γ)·ln(1 + γ/k)
```

### Eq. (3.18) — Total Spread

```
δ^a + δ^b = γσ²(T-t) + (2/γ)·ln(1 + γ/k)   [equation-faithful]
           ≈ (2/γ)·ln(1 + γ/k)               [table-reported]
```

**Inconsistency Note**: The analytical derivation implies a time-dependent extra term `γσ²(T-t)`, which is absent from Tables 1–3 of the paper. This is a genuine reproducibility issue documented in `src/analytical.py::spread_inconsistency_note()`.

---

## Parameters

| Symbol | Value | Description |
|--------|-------|-------------|
| S₀     | 100   | Initial mid-price |
| T      | 1     | Horizon (years) |
| σ      | 2     | Mid-price volatility |
| dt     | 0.005 | Time step (200 intervals) |
| A      | 140   | Arrival intensity scale |
| k      | 1.5   | Arrival intensity decay |
| γ      | {0.1, 0.01, 0.5} | Risk-aversion sweep |
| N      | 1000  | Monte Carlo paths |

---

## Installation

```bash
pip install numpy pandas sympy matplotlib scipy
```

All libraries used are standard and pre-installed in the project environment.

---

## Running Experiments

```bash
# Experiment 1: analytical verification
python exp/exp_1_analytical.py

# Experiment 2: table-matching spread Monte Carlo
python exp/exp_2_table_spread.py

# Experiment 3: equation-3.18 spread Monte Carlo
python exp/exp_3_eq318_spread.py

# Experiment 4: Bernoulli vs Poisson arrival diagnostic
python exp/exp_4_arrival_diagnostic.py
```

---

## Running Tests

```bash
python -m pytest tests/ -v
```

Expected: **35 passed**.

---

## Key Findings

### Exp 1 — Analytical Verification

All principal formulas verified. Table spreads confirmed:
- γ = 0.1 → 1.2908
- γ = 0.01 → 1.3289
- γ = 0.5 → 1.1507

**Inconsistency documented**: Eq. (3.18) includes a `γσ²(T-t)` term absent from Tables 1–3.

### Exp 2 — Table-Matching Spread

Inventory strategy vs Symmetric (constant spread, 1000 paths, seed=42):

| γ   | Strategy  | Mean P&L | Std P&L | Mean q | Std q |
|-----|-----------|----------|---------|--------|-------|
| 0.1 | Inventory | 64.00    | 5.99    | 0.11   | 2.89  |
| 0.1 | Symmetric | 68.69    | 13.96   | 0.12   | 9.08  |
| 0.01| Inventory | 68.54    | 9.05    | 0.10   | 5.33  |
| 0.01| Symmetric | 68.67    | 14.09   | 0.17   | 8.96  |
| 0.5 | Inventory | 23.72    | 5.11    | 0.03   | 1.96  |
| 0.5 | Symmetric | 67.96    | 14.48   | 0.05   | 9.48  |

Inventory strategy consistently reduces P&L variance and inventory dispersion.

### Exp 3 — Equation-3.18 Spread

Wider early-horizon spreads reduce fill rates, materially lowering mean P&L for large γ. Qualitative variance-reduction effect preserved.

### Exp 4 — Arrival Ambiguity

- Bernoulli produces `lambda·dt > 1` violations for γ = 0.5 (inventory), invalidating Bernoulli semantics.
- Poisson mode with high inventory diverges catastrophically for γ = 0.5.
- Inventory strategy's variance reduction is robust to arrival method for small γ.

---

## References

Avellaneda, M. & Stoikov, S. (2008). *High-frequency trading in a limit order book*. Quantitative Finance, 8(3), 217–224.

---

Generated by [QuantCode Automata](https://qca.limex.pro).
