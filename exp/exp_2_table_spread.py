"""Experiment 2 — Monte Carlo replication with table-matching (constant) spread.

Replicates the results from Table 1 of Avellaneda & Stoikov (2008) using
spread_mode='table', where the half-spread for each gamma is set to the
closed-form constant:

    delta* = 1/gamma * ln(1 + gamma/k)

i.e. the full spread is  2/gamma * ln(1 + gamma/k).

Run from project root:
    python exp/exp_2_table_spread.py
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
SPREAD_MODE = 'table'
SEED = 42

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')

# Paper benchmark values (Table 1, Avellaneda & Stoikov 2008)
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
        f"{'gamma':>8}  {'strategy':>12}  {'spread':>8}  "
        f"{'mean_P&L':>10}  {'std_P&L':>8}  {'mean_q':>8}  {'std_q':>8}"
    )
    print(header)
    print('-' * len(header))
    for _, row in df.iterrows():
        print(
            f"{row['gamma']:>8.3f}  {row['strategy']:>12}  {row['spread']:>8.4f}  "
            f"{row['mean_profit']:>10.2f}  {row['std_profit']:>8.2f}  "
            f"{row['mean_final_q']:>8.3f}  {row['std_final_q']:>8.2f}"
        )


def print_benchmark_comparison(df: pd.DataFrame) -> None:
    print_section('Comparison with paper benchmarks (Table 1, Avellaneda & Stoikov 2008)')
    for gamma in GAMMA_VALUES:
        spread_val = compute_spread_table(gamma)
        print(f'\n  gamma = {gamma}  |  table spread = {spread_val:.4f}')
        for strategy in STRATEGY_TYPES:
            row = df[(df['gamma'] == gamma) & (df['strategy'] == strategy)].iloc[0]
            bench = PAPER_BENCHMARKS[gamma][strategy]
            print(f'    [{strategy:>9}]  simulated:  P&L = {row["mean_profit"]:7.2f} '
                  f'(±{row["std_profit"]:6.2f})   q = {row["mean_final_q"]:7.3f} '
                  f'(±{row["std_final_q"]:6.2f})')
            print(f'    [{strategy:>9}]  paper    :  P&L = {bench["mean_profit"]:7.2f} '
                  f'(±{bench["std_profit"]:6.2f})   q = {bench["mean_final_q"]:7.3f} '
                  f'(±{bench["std_final_q"]:6.2f})')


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

    print_section('Experiment 2 — Table-matching spread  (spread_mode=\'table\')')
    print(f'  Parameters: S0={params.S0}, T={params.T}, sigma={params.sigma}, '
          f'dt={params.dt}, A={params.A}, k={params.k}, n_paths={params.n_paths}')
    print(f'  Gamma values: {GAMMA_VALUES}')
    print(f'  Strategies:   {STRATEGY_TYPES}')
    print(f'  Seed:         {SEED}')

    # ------------------------------------------------------------------
    # 1. Run main experiment
    # ------------------------------------------------------------------
    print_section('Running Monte Carlo experiment…')
    df = run_experiment(params, GAMMA_VALUES, STRATEGY_TYPES, SPREAD_MODE, seed=SEED)

    print_section('Summary results')
    print_summary_table(df)

    csv_path = os.path.join(RESULTS_DIR, 'exp2_results.csv')
    df.to_csv(csv_path, index=False)
    print(f'\n  Results saved to {csv_path}')

    # ------------------------------------------------------------------
    # 2. Benchmark comparison
    # ------------------------------------------------------------------
    print_benchmark_comparison(df)

    # ------------------------------------------------------------------
    # 3. Diagnostics
    # ------------------------------------------------------------------
    all_diag = collect_diagnostics(params)

    diag_path = os.path.join(RESULTS_DIR, 'exp2_diagnostics.json')
    with open(diag_path, 'w') as fh:
        json.dump(all_diag, fh, indent=2)
    print(f'\n  Diagnostics saved to {diag_path}')

    # ------------------------------------------------------------------
    # 4. Plots
    # ------------------------------------------------------------------
    print_section('Generating plots…')

    # Spread comparison (constant vs eq-3.18 reference)
    spread_plot = os.path.join(RESULTS_DIR, 'exp2_spread_over_time.png')
    plot_spread_over_time(GAMMA_VALUES, params.sigma, params.T, params.k, spread_plot)
    print(f'  Saved: {spread_plot}')

    # Mean P&L bar chart
    bar_plot = os.path.join(RESULTS_DIR, 'exp2_mean_profit_by_gamma.png')
    plot_mean_profit_by_gamma(df, SPREAD_MODE, bar_plot)
    print(f'  Saved: {bar_plot}')

    for gamma in GAMMA_VALUES:
        # Single representative path for each (gamma, strategy)
        for strategy in STRATEGY_TYPES:
            path_data = simulate_single_path_with_data(
                params, gamma, strategy, SPREAD_MODE, seed=0
            )
            path_plot = os.path.join(
                RESULTS_DIR, f'exp2_path_gamma{gamma}_{strategy}.png'
            )
            plot_single_path(path_data, gamma, strategy, path_plot)
            print(f'  Saved: {path_plot}')

        # Profit histogram (inventory vs symmetric, same gamma)
        inv_result = simulate_paths(params, gamma, 'inventory', SPREAD_MODE, seed=SEED)
        sym_result = simulate_paths(params, gamma, 'symmetric', SPREAD_MODE, seed=SEED)
        hist_plot = os.path.join(RESULTS_DIR, f'exp2_hist_gamma{gamma}.png')
        plot_profit_histograms(
            inv_result['terminal_profits'],
            sym_result['terminal_profits'],
            gamma,
            hist_plot,
        )
        print(f'  Saved: {hist_plot}')

    print_section('Experiment 2 complete')
    print(f'  All outputs in: {RESULTS_DIR}')


if __name__ == '__main__':
    main()
