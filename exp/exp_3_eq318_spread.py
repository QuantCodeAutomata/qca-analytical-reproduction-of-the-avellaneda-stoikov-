"""Experiment 3 — Monte Carlo replication with Equation-3.18 time-dependent spread.

Uses spread_mode='equation_3_18', where the spread at remaining horizon tau is:

    spread(tau) = gamma * sigma^2 * tau + 2/gamma * ln(1 + gamma/k)

NOTE ON DISCREPANCY WITH PAPER
--------------------------------
The paper's Table 1 / Table 2 results are produced with the *constant*
table-matching spread (see exp_2_table_spread.py).  Equation (3.18) is the
exact optimal spread for the continuous-time problem; when used directly in the
discrete simulation, it produces *different* P&L statistics because:

  1. The spread widens early in the horizon (large tau) → fewer fills → lower
     realized P&L from market-making.
  2. The spread narrows near T (small tau) → more fills but smaller per-fill
     profit margin.

Consequently, results from this experiment are NOT directly comparable to the
paper's Table 1–3 benchmarks.  They are instead useful for studying how the
time-varying optimal spread affects inventory dynamics and P&L distribution.

Run from project root:
    python exp/exp_3_eq318_spread.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import numpy as np
import pandas as pd

from src.simulation import (
    SimParams,
    run_experiment,
    simulate_paths,
    simulate_single_path_with_data,
    compute_spread_table,
    compute_spread_eq318,
)
from src.plotting import (
    plot_single_path,
    plot_profit_histograms,
    plot_spread_over_time,
    plot_mean_profit_by_gamma,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

GAMMA_VALUES = [0.1, 0.01, 0.5]
STRATEGY_TYPES = ['inventory', 'symmetric']
SPREAD_MODE = 'equation_3_18'
SEED = 42

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')

# Paper benchmark values included for reference only — expected discrepancy
PAPER_BENCHMARKS = {
    0.1: {
        'inventory': {
            'mean_profit': 62.94, 'std_profit': 5.89,
            'mean_final_q': 0.10,  'std_final_q': 2.80,
        },
        'symmetric': {
            'mean_profit': 67.21, 'std_profit': 13.43,
            'mean_final_q': -0.018, 'std_final_q': 8.66,
        },
    },
    0.01: {
        'inventory': {
            'mean_profit': 66.78, 'std_profit': 8.76,
            'mean_final_q': -0.02,  'std_final_q': 4.70,
        },
        'symmetric': {
            'mean_profit': 67.36, 'std_profit': 13.40,
            'mean_final_q': -0.31,  'std_final_q': 8.65,
        },
    },
    0.5: {
        'inventory': {
            'mean_profit': 33.92, 'std_profit': 4.72,
            'mean_final_q': -0.02,  'std_final_q': 1.88,
        },
        'symmetric': {
            'mean_profit': 66.20, 'std_profit': 14.53,
            'mean_final_q': 0.25,   'std_final_q': 9.06,
        },
    },
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def print_section(title: str) -> None:
    bar = '=' * 80
    print(f'\n{bar}\n  {title}\n{bar}')


def print_summary_table(df: pd.DataFrame) -> None:
    header = (
        f"{'gamma':>8}  {'strategy':>12}  {'spread@t0':>10}  "
        f"{'mean_P&L':>10}  {'std_P&L':>8}  {'mean_q':>8}  {'std_q':>8}"
    )
    print(header)
    print('-' * len(header))
    for _, row in df.iterrows():
        print(
            f"{row['gamma']:>8.3f}  {row['strategy']:>12}  {row['spread']:>10.4f}  "
            f"{row['mean_profit']:>10.2f}  {row['std_profit']:>8.2f}  "
            f"{row['mean_final_q']:>8.3f}  {row['std_final_q']:>8.2f}"
        )


def compute_spread_stats(gamma: float, sigma: float, T: float, k: float) -> dict:
    """Analytical min, max, and time-average of the Eq. 3.18 spread.

    spread(tau) = gamma*sigma^2*tau + 2/gamma*ln(1+gamma/k)

    The function is linear in tau, so:
        min  = spread(0) = 2/gamma*ln(1+gamma/k)   [same as table spread]
        max  = spread(T) = gamma*sigma^2*T + min
        mean = spread(T/2) = (min + max) / 2
    """
    min_spread = compute_spread_table(gamma, k)
    max_spread = compute_spread_eq318(gamma, sigma, T, k)
    avg_spread = (min_spread + max_spread) / 2.0
    return {'min': min_spread, 'max': max_spread, 'avg': avg_spread}


def print_spread_statistics(params: SimParams) -> dict:
    """Print and return spread statistics per gamma."""
    print_section('Spread statistics: Eq. 3.18 over time horizon')
    spread_stats = {}
    for gamma in GAMMA_VALUES:
        stats = compute_spread_stats(gamma, params.sigma, params.T, params.k)
        spread_stats[str(gamma)] = stats
        table_val = compute_spread_table(gamma, params.k)
        print(f'\n  gamma = {gamma}')
        print(f'    Table (constant) spread : {table_val:.4f}')
        print(f'    Eq.3.18  min spread (tau→0): {stats["min"]:.4f}')
        print(f'    Eq.3.18  avg spread        : {stats["avg"]:.4f}')
        print(f'    Eq.3.18  max spread (tau=T): {stats["max"]:.4f}')
    return spread_stats


def print_benchmark_comparison(df: pd.DataFrame) -> None:
    print_section(
        'Comparison with paper benchmarks (FOR REFERENCE ONLY — expected discrepancy)\n'
        '  Paper uses constant table-matching spread; Eq.3.18 gives wider spread early\n'
        '  in the horizon, reducing fill rates and altering P&L distribution.'
    )
    for gamma in GAMMA_VALUES:
        print(f'\n  gamma = {gamma}')
        for strategy in STRATEGY_TYPES:
            row = df[(df['gamma'] == gamma) & (df['strategy'] == strategy)].iloc[0]
            bench = PAPER_BENCHMARKS[gamma][strategy]
            diff_profit = row['mean_profit'] - bench['mean_profit']
            print(f'    [{strategy:>9}]  simulated (eq3.18):  P&L = {row["mean_profit"]:7.2f} '
                  f'(±{row["std_profit"]:6.2f})   q = {row["mean_final_q"]:7.3f} '
                  f'(±{row["std_final_q"]:6.2f})')
            print(f'    [{strategy:>9}]  paper (table)    :  P&L = {bench["mean_profit"]:7.2f} '
                  f'(±{bench["std_profit"]:6.2f})   q = {bench["mean_final_q"]:7.3f} '
                  f'(±{bench["std_final_q"]:6.2f})')
            print(f'    [{strategy:>9}]  difference       :  dP&L = {diff_profit:+.2f}')


def collect_diagnostics(params: SimParams) -> dict:
    """Re-run simulate_paths for each combo and collect diagnostic info."""
    all_diag = {}
    print_section('Diagnostics: lambda*dt stats, invalid probs, simultaneous fills')
    for gamma in GAMMA_VALUES:
        all_diag[str(gamma)] = {}
        for strategy in STRATEGY_TYPES:
            result = simulate_paths(params, gamma, strategy, SPREAD_MODE, seed=SEED)
            diag = result['diagnostics']
            all_diag[str(gamma)][strategy] = {k: float(v) for k, v in diag.items()}

            print(f'\n  gamma={gamma}  strategy={strategy}')
            print(f'    max lambda*dt (ask):    {diag["max_lambda_dt_ask"]:.4f}')
            print(f'    max lambda*dt (bid):    {diag["max_lambda_dt_bid"]:.4f}')
            print(f'    invalid prob count:     {diag["invalid_prob_count"]}')
            print(f'    simultaneous fills:     {diag["simultaneous_count"]}')
            print(f'    neg delta_a count:      {diag["neg_delta_a_count"]}')
            print(f'    neg delta_b count:      {diag["neg_delta_b_count"]}')
            print(f'    total ask fills:        {diag["total_ask_fills"]}')
            print(f'    total bid fills:        {diag["total_bid_fills"]}')
    return all_diag


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    params = SimParams()

    print_section("Experiment 3 — Equation-3.18 time-dependent spread  (spread_mode='equation_3_18')")
    print(f'  Parameters: S0={params.S0}, T={params.T}, sigma={params.sigma}, '
          f'dt={params.dt}, A={params.A}, k={params.k}, n_paths={params.n_paths}')
    print(f'  Gamma values: {GAMMA_VALUES}')
    print(f'  Strategies:   {STRATEGY_TYPES}')
    print(f'  Seed:         {SEED}')
    print()
    print('  *** NOTE: Results intentionally differ from paper Table 1–3. ***')
    print('  *** Eq. 3.18 spread varies with tau; paper uses constant     ***')
    print('  *** table-matching spread. See exp_2_table_spread.py for     ***')
    print('  *** the replication that matches paper benchmarks.           ***')

    # ------------------------------------------------------------------
    # 1. Spread statistics
    # ------------------------------------------------------------------
    spread_stats = print_spread_statistics(params)

    # ------------------------------------------------------------------
    # 2. Run main experiment
    # ------------------------------------------------------------------
    print_section('Running Monte Carlo experiment…')
    df = run_experiment(params, GAMMA_VALUES, STRATEGY_TYPES, SPREAD_MODE, seed=SEED)

    print_section('Summary results  (spread column = initial spread at tau=T)')
    print_summary_table(df)

    csv_path = os.path.join(RESULTS_DIR, 'exp3_results.csv')
    df.to_csv(csv_path, index=False)
    print(f'\n  Results saved to {csv_path}')

    # ------------------------------------------------------------------
    # 3. Benchmark comparison (reference only)
    # ------------------------------------------------------------------
    print_benchmark_comparison(df)

    # ------------------------------------------------------------------
    # 4. Diagnostics
    # ------------------------------------------------------------------
    all_diag = collect_diagnostics(params)
    all_diag['_spread_stats'] = spread_stats

    diag_path = os.path.join(RESULTS_DIR, 'exp3_diagnostics.json')
    with open(diag_path, 'w') as fh:
        json.dump(all_diag, fh, indent=2)
    print(f'\n  Diagnostics saved to {diag_path}')

    # ------------------------------------------------------------------
    # 5. Plots
    # ------------------------------------------------------------------
    print_section('Generating plots…')

    # Spread over time: shows the difference between constant and eq-3.18
    spread_plot = os.path.join(RESULTS_DIR, 'exp3_spread_over_time.png')
    plot_spread_over_time(GAMMA_VALUES, params.sigma, params.T, params.k, spread_plot)
    print(f'  Saved: {spread_plot}')

    # Mean P&L bar chart
    bar_plot = os.path.join(RESULTS_DIR, 'exp3_mean_profit_by_gamma.png')
    plot_mean_profit_by_gamma(df, SPREAD_MODE, bar_plot)
    print(f'  Saved: {bar_plot}')

    for gamma in GAMMA_VALUES:
        for strategy in STRATEGY_TYPES:
            path_data = simulate_single_path_with_data(
                params, gamma, strategy, SPREAD_MODE, seed=0
            )
            path_plot = os.path.join(
                RESULTS_DIR, f'exp3_path_gamma{gamma}_{strategy}.png'
            )
            plot_single_path(path_data, gamma, strategy, path_plot)
            print(f'  Saved: {path_plot}')

        inv_result = simulate_paths(params, gamma, 'inventory', SPREAD_MODE, seed=SEED)
        sym_result = simulate_paths(params, gamma, 'symmetric', SPREAD_MODE, seed=SEED)
        hist_plot = os.path.join(RESULTS_DIR, f'exp3_hist_gamma{gamma}.png')
        plot_profit_histograms(
            inv_result['terminal_profits'],
            sym_result['terminal_profits'],
            gamma,
            hist_plot,
        )
        print(f'  Saved: {hist_plot}')

    print_section('Experiment 3 complete')
    print(f'  All outputs in: {RESULTS_DIR}')


if __name__ == '__main__':
    main()
