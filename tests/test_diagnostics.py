import pytest
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.simulation import SimParams
from src.diagnostics import simulate_arrival_comparison


def test_bernoulli_returns_expected_keys():
    params = SimParams(n_paths=20, T=0.2, dt=0.005)
    result = simulate_arrival_comparison(params, gamma=0.1, strategy='inventory', arrival_mode='bernoulli_literal', seed=0)
    for k in ['profits', 'inventories', 'mean_profit', 'std_profit', 'max_lambda_dt_ask', 'invalid_prob_count', 'simultaneous_count']:
        assert k in result, f'Key {k} missing'


def test_poisson_returns_expected_keys():
    params = SimParams(n_paths=20, T=0.2, dt=0.005)
    result = simulate_arrival_comparison(params, gamma=0.1, strategy='inventory', arrival_mode='poisson_diagnostic', seed=0)
    for k in ['profits', 'inventories', 'mean_profit', 'std_profit', 'total_ask_fills', 'total_bid_fills']:
        assert k in result, f'Key {k} missing'


def test_profits_finite_bernoulli():
    params = SimParams(n_paths=50, T=0.5, dt=0.005)
    result = simulate_arrival_comparison(params, gamma=0.1, strategy='inventory', arrival_mode='bernoulli_literal', seed=1)
    assert np.all(np.isfinite(result['profits']))


def test_profits_finite_poisson():
    params = SimParams(n_paths=50, T=0.5, dt=0.005)
    result = simulate_arrival_comparison(params, gamma=0.1, strategy='inventory', arrival_mode='poisson_diagnostic', seed=1)
    assert np.all(np.isfinite(result['profits']))


def test_simultaneous_count_nonnegative():
    params = SimParams(n_paths=100, T=1.0, dt=0.005)
    result = simulate_arrival_comparison(params, gamma=0.1, strategy='inventory', arrival_mode='bernoulli_literal', seed=42)
    assert result['simultaneous_count'] >= 0


def test_inventory_bernoulli_reduces_variance_vs_symmetric():
    """Inventory strategy should have lower inventory std than symmetric under Bernoulli."""
    params = SimParams(n_paths=300, T=1.0, dt=0.005, A=140.0, k=1.5)
    inv = simulate_arrival_comparison(params, gamma=0.5, strategy='inventory', arrival_mode='bernoulli_literal', seed=42)
    sym = simulate_arrival_comparison(params, gamma=0.5, strategy='symmetric', arrival_mode='bernoulli_literal', seed=99)
    assert inv['std_final_q'] < sym['std_final_q'], \
        f'Inventory std_q={inv["std_final_q"]:.2f} should be < symmetric {sym["std_final_q"]:.2f}'


def test_fill_counts_nonnegative():
    params = SimParams(n_paths=50, T=0.5, dt=0.005)
    for mode in ['bernoulli_literal', 'poisson_diagnostic']:
        result = simulate_arrival_comparison(params, gamma=0.1, strategy='inventory', arrival_mode=mode, seed=5)
        assert result['total_ask_fills'] >= 0
        assert result['total_bid_fills'] >= 0
