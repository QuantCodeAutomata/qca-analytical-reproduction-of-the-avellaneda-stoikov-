import pytest
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.simulation import SimParams, compute_spread_table, compute_spread_eq318, simulate_paths, run_experiment


def test_spread_table_positive():
    for gamma in [0.01, 0.1, 0.5]:
        s = compute_spread_table(gamma)
        assert s > 0


def test_spread_table_values():
    assert abs(compute_spread_table(0.1) - 1.2908) < 0.001
    assert abs(compute_spread_table(0.01) - 1.3289) < 0.001
    assert abs(compute_spread_table(0.5) - 1.1507) < 0.001


def test_spread_eq318_larger_than_table():
    """eq318 spread includes extra gamma*sigma^2*tau term."""
    gamma, sigma, tau, k = 0.1, 2.0, 0.5, 1.5
    s_eq = compute_spread_eq318(gamma, sigma, tau, k)
    s_tab = compute_spread_table(gamma, k)
    assert s_eq > s_tab, 'eq318 spread must exceed table spread when tau>0'


def test_spread_eq318_equals_table_at_T():
    """At tau=0 (maturity), eq318 spread equals table spread."""
    gamma, sigma, tau, k = 0.1, 2.0, 0.0, 1.5
    s_eq = compute_spread_eq318(gamma, sigma, tau, k)
    s_tab = compute_spread_table(gamma, k)
    assert abs(s_eq - s_tab) < 1e-10


def test_simulate_paths_returns_correct_count():
    params = SimParams(n_paths=10, T=0.1, dt=0.005)
    result = simulate_paths(params, gamma=0.1, strategy='inventory', spread_mode='table', seed=0)
    assert len(result['terminal_profits']) == 10
    assert len(result['final_inventories']) == 10


def test_simulate_paths_inventory_strategy():
    """Inventory strategy should reduce inventory variance vs symmetric."""
    params = SimParams(n_paths=500, T=1.0, dt=0.005, A=140.0, k=1.5)
    gamma = 0.5
    inv_result = simulate_paths(params, gamma=gamma, strategy='inventory', spread_mode='table', seed=42)
    sym_result = simulate_paths(params, gamma=gamma, strategy='symmetric', spread_mode='table', seed=42)
    inv_std_q = np.std(inv_result['final_inventories'], ddof=1)
    sym_std_q = np.std(sym_result['final_inventories'], ddof=1)
    assert inv_std_q < sym_std_q, f'Inventory std_q={inv_std_q:.2f} should be < symmetric {sym_std_q:.2f}'


def test_simulate_paths_symmetric_centered():
    """Symmetric strategy mean final q should be near 0."""
    params = SimParams(n_paths=500, T=1.0, dt=0.005)
    result = simulate_paths(params, gamma=0.1, strategy='symmetric', spread_mode='table', seed=42)
    mean_q = np.mean(result['final_inventories'])
    assert abs(mean_q) < 2.0, f'Symmetric strategy mean_q={mean_q:.2f} should be near 0'


def test_run_experiment_shape():
    import pandas as pd
    params = SimParams(n_paths=50, T=0.5, dt=0.01)
    df = run_experiment(params, [0.1, 0.5], ['inventory', 'symmetric'], 'table', seed=0)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 4  # 2 gammas x 2 strategies
    assert 'mean_profit' in df.columns
    assert 'std_profit' in df.columns


def test_diagnostics_keys():
    params = SimParams(n_paths=10, T=0.1, dt=0.005)
    result = simulate_paths(params, gamma=0.1, strategy='inventory', spread_mode='table', seed=0)
    for key in ['terminal_profits', 'final_inventories', 'diagnostics']:
        assert key in result, f'Key {key} missing from result'
    diag = result['diagnostics']
    for key in ['max_lambda_dt_ask', 'max_lambda_dt_bid', 'invalid_prob_count', 'simultaneous_count']:
        assert key in diag, f'Diagnostic key {key} missing'


def test_profit_finite():
    params = SimParams(n_paths=100, T=1.0, dt=0.005)
    result = simulate_paths(params, gamma=0.1, strategy='inventory', spread_mode='table', seed=1)
    assert np.all(np.isfinite(result['terminal_profits'])), 'All profits should be finite'


def test_eq318_mode_runs():
    params = SimParams(n_paths=50, T=1.0, dt=0.005)
    result = simulate_paths(params, gamma=0.1, strategy='inventory', spread_mode='equation_3_18', seed=2)
    assert len(result['terminal_profits']) == 50
    assert np.all(np.isfinite(result['terminal_profits']))
