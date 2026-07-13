# AGENTS.md — Project Context for AI Assistants

## Project Overview
Avellaneda-Stoikov (2008) market-making model simulation: Monte Carlo engine,
spread-regime experiments, and visualization utilities.

## Directory Layout
```
project/
├── src/
│   ├── __init__.py         # package marker
│   ├── simulation.py       # core MC engine + spread formulas + experiment runner
│   ├── plotting.py         # matplotlib-based visualization (Agg backend)
│   ├── analytical.py       # sympy derivations of A-S value function & spread formulas
│   └── diagnostics.py      # arrival-process diagnostic: Bernoulli vs Poisson comparison
├── exp/
│   ├── exp_2_table_spread.py        # experiment: constant table-matching spread
│   ├── exp_3_eq318_spread.py        # experiment: Eq. 3.18 time-dependent spread
│   └── exp_4_arrival_diagnostic.py  # experiment: Bernoulli vs Poisson arrival comparison
├── results/                # generated CSV, JSON, and PNG outputs (git-ignored)
├── data/                   # raw data (unused so far)
└── tests/
    ├── __init__.py
    ├── test_analytical.py  # 17 tests: sympy formulas, spreads, indifference checks
    ├── test_simulation.py  # 11 tests: spread values, simulate_paths, run_experiment
    └── test_diagnostics.py # 7 tests: arrival modes, fill counts, variance reduction
```

### Key implementation notes
- `src/analytical.py` symbols use **plain** `sp.symbols(...)` with no `positive=True`
  assumptions — critical for `sp.simplify(expr) == 0` equality checks to work in tests.
- `src/diagnostics.py` `simulate_arrival_comparison` is a scalar per-path loop (not
  vectorized), importing `SimParams` and `compute_spread_table` from `simulation.py`.
- Poisson mode guard: when `lambda*dt` overflows to `inf` (extreme inventory/gamma
  regime), a normal approximation `N ~ N(lam, sqrt(lam))` is used for `lam > 100`,
  and `np.errstate(over='ignore')` suppresses the overflow warning at exp computation.
- `simulation.py` diagnostic dict uses keys: `invalid_prob_count`, `simultaneous_count`
  (not `count_invalid_prob`, `count_simultaneous` — those were renamed).

## Running Experiments
Always run from the project root so relative paths resolve to `results/`:
```bash
cd /workspace/project
python exp/exp_1_analytical.py          # symbolic A-S derivations: value function, FOC, spreads
python exp/exp_2_table_spread.py        # table-matching spread (matches paper Table 1)
python exp/exp_3_eq318_spread.py        # Eq. 3.18 spread (intentional discrepancy from paper)
python exp/exp_4_arrival_diagnostic.py  # Bernoulli vs Poisson arrival mode comparison
python -m pytest tests/ -v              # run all 35 tests
```
Each script uses `sys.path.insert` to expose `src/` without installing the package.

### Experiment 1 (analytical) outputs
| file                          | content                                         |
|-------------------------------|-------------------------------------------------|
| `results/exp1_results.json`   | symbolic formulas, spread values, checks        |
| `results/exp1_formulas.txt`   | human-readable formula summary                  |

### analytical.py full API (as of exp_1)
Key new functions beyond the pre-existing ones:
- `verify_inactive_trader_value_function()` — MGF-based symbolic confirmation
- `theta_pde_representation()` — derives theta ansatz and verifies PDE residual = 0
- `first_order_optimality_conditions()` — generic lambda FOC expressions
- `verify_indifference_equalities()` — symbolic (always succeeds) + numerical fallback
- `exponential_intensity_quote_distances()` — keys: `delta_ask`, `delta_bid`, `log_penalty`, `u_star`
- `inventory_expansion_approximation()` — keys: `theta1`, `theta2`, `reservation_price`, `eq_3_18`, `eq_3_18_spread`

### Spread inconsistency (documented in analytical.py)
`eq_3_18` = `gamma*sigma^2*(T-t) + 2/gamma*ln(1+gamma/k)` (time-dependent, from derivation).
Tables 1-3 in the paper use only `2/gamma*ln(1+gamma/k)` (constant). The `inconsistency_flag=True`
sentinel in `spread_inconsistency_note()` is machine-readable for downstream checks.

## Model Details

### SimParams defaults
| param   | value  | meaning                                 |
|---------|--------|-----------------------------------------|
| S0      | 100.0  | initial mid-price                       |
| T       | 1.0    | horizon (years)                         |
| sigma   | 2.0    | mid-price diffusion volatility          |
| dt      | 0.005  | step size → 200 steps total             |
| q0      | 0      | initial inventory                       |
| X0      | 0.0    | initial cash                            |
| A       | 140.0  | arrival intensity scale                 |
| k       | 1.5    | arrival intensity decay                 |
| n_paths | 1000   | Monte Carlo paths                       |

### Spread formulas
- **Table (constant)**: `2/γ · ln(1 + γ/k)`
- **Eq. 3.18 (time-dependent)**: `γσ²τ + 2/γ · ln(1 + γ/k)` where `τ = T − t`

### Strategy types
- `'inventory'`: `r_t = S_t − q·γ·σ²·τ` (skews quotes against held inventory)
- `'symmetric'`: `r_t = S_t` (no inventory control; symmetric around mid)

### Arrival and fill model
At each step, per-side intensities:
```
λ_a = A · exp(−k · δ_a),   δ_a = p_a − S
λ_b = A · exp(−k · δ_b),   δ_b = S − p_b
```
Bernoulli fills: `I_a ~ Bernoulli(λ_a · dt)`, `I_b ~ Bernoulli(λ_b · dt)`.
Mid-price update: `S += σ·√dt · (±1)` with equal probability.

### Key diagnostic: lambda*dt > 1
For `gamma=0.5`, inventory strategy regularly produces `λ·dt > 1`, especially
when large inventory accumulates and quotes cross the mid-price. This is a known
limitation of the Bernoulli approximation — the Poisson/continuous-time limit
assumption breaks down. Diagnostics count and report these events.

## Vectorization Design
`simulate_paths` vectorizes across `n_paths` using NumPy arrays of shape
`(n_paths,)`, iterating over `n_steps=200` time steps in a Python loop.
`simulate_single_path_with_data` uses a scalar Python loop for a single path
and records full time-series for plotting.

## Output Files (generated)
| file                                 | content                               |
|--------------------------------------|---------------------------------------|
| `results/exp2_results.csv`           | DataFrame: γ, strategy, spread, stats |
| `results/exp2_diagnostics.json`      | per-(γ,strategy) diagnostic counters  |
| `results/exp2_*.png`                 | path plots, histograms, spread chart  |
| `results/exp3_results.csv`           | same for Eq.3.18 spread               |
| `results/exp3_diagnostics.json`      | includes `_spread_stats` key          |
| `results/exp3_*.png`                 | same plot types for Eq.3.18 run       |
| `results/exp4_results.csv`           | per-(γ,strategy,arrival_mode) stats   |
| `results/exp4_diagnostics.json`      | full diagnostic counters per config   |
| `results/exp4_arrival_comparison_gamma*.png` | Bernoulli vs Poisson P&L histograms |

## Paper Benchmark Values (Table 1)
For replication comparison in `exp_2_table_spread.py`:
```
gamma=0.1:  inventory P&L=62.94±5.89  q=0.10±2.80
            symmetric P&L=67.21±13.43 q=-0.018±8.66
gamma=0.01: inventory P&L=66.78±8.76  q=-0.02±4.70
            symmetric P&L=67.36±13.40 q=-0.31±8.65
gamma=0.5:  inventory P&L=33.92±4.72  q=-0.02±1.88
            symmetric P&L=66.20±14.53 q=0.25±9.06
```
Simulated values (seed=42, n_paths=1000) are close but not identical due to
different RNG seeds; gamma=0.5 inventory shows larger deviation because
`λ·dt > 1` events are numerous.

## Important Notes
- `matplotlib.use('Agg')` must be set before importing `pyplot` — enforced in
  `src/plotting.py` at module level.
- `simulate_paths` uses `np.random.default_rng(seed)` (NumPy Generator API,
  not legacy `np.random.seed`).
- The `results/` directory is created by the experiment scripts; it should not
  be committed to version control (add to `.gitignore` if needed).
