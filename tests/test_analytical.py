import pytest
import numpy as np
import sympy as sp
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.analytical import (
    inactive_trader_value_function,
    reservation_ask_price,
    reservation_bid_price,
    reservation_price_center,
    verify_indifference_equalities,
    table_spread_formula,
    compute_table_spreads,
    exponential_intensity_quote_distances,
    inventory_expansion_approximation,
    spread_inconsistency_note,
)

DEFAULT_PARAMS = {'sigma_val': 2.0, 'T_val': 1.0, 'k_val': 1.5}


def test_value_function_not_none():
    v = inactive_trader_value_function()
    assert v is not None


def test_value_function_contains_exponential():
    v = inactive_trader_value_function()
    assert 'exp' in str(v).lower() or 'E' in str(v)


def test_reservation_ask_price_formula():
    """r^a = s + (1-2q)*gamma*sigma^2*(T-t)/2"""
    ra = reservation_ask_price()
    s, q, t, T, sigma, gamma = sp.symbols('s q t T sigma gamma')
    expected = s + (1 - 2*q) * gamma * sigma**2 * (T - t) / 2
    diff = sp.simplify(ra - expected)
    assert diff == 0, f'r^a mismatch: diff={diff}'


def test_reservation_bid_price_formula():
    """r^b = s + (-1-2q)*gamma*sigma^2*(T-t)/2"""
    rb = reservation_bid_price()
    s, q, t, T, sigma, gamma = sp.symbols('s q t T sigma gamma')
    expected = s + (-1 - 2*q) * gamma * sigma**2 * (T - t) / 2
    diff = sp.simplify(rb - expected)
    assert diff == 0, f'r^b mismatch: diff={diff}'


def test_reservation_center_is_average_of_ask_bid():
    """r = (r^a + r^b)/2"""
    ra = reservation_ask_price()
    rb = reservation_bid_price()
    r = reservation_price_center()
    diff = sp.simplify(r - (ra + rb) / 2)
    assert diff == 0, f'r center mismatch: diff={diff}'


def test_reservation_center_formula():
    """r = s - q*gamma*sigma^2*(T-t)"""
    r = reservation_price_center()
    s, q, t, T, sigma, gamma = sp.symbols('s q t T sigma gamma')
    expected = s - q * gamma * sigma**2 * (T - t)
    diff = sp.simplify(r - expected)
    assert diff == 0, f'r formula mismatch: diff={diff}'


def test_spread_ask_minus_bid():
    """r^a - r^b = gamma*sigma^2*(T-t)"""
    ra = reservation_ask_price()
    rb = reservation_bid_price()
    sigma, gamma, T, t = sp.symbols('sigma gamma T t')
    spread = sp.simplify(ra - rb)
    expected_spread = gamma * sigma**2 * (T - t)
    diff = sp.simplify(spread - expected_spread)
    assert diff == 0, f'Spread formula mismatch: diff={diff}'


def test_table_spread_gamma_0_1():
    """2/0.1 * ln(1+0.1/1.5) ≈ 1.291"""
    spread = table_spread_formula(0.1, 1.5)
    assert abs(spread - 1.2908) < 0.001, f'Expected ~1.291, got {spread}'


def test_table_spread_gamma_0_01():
    """2/0.01 * ln(1+0.01/1.5) ≈ 1.329"""
    spread = table_spread_formula(0.01, 1.5)
    assert abs(spread - 1.3289) < 0.001, f'Expected ~1.329, got {spread}'


def test_table_spread_gamma_0_5():
    """2/0.5 * ln(1+0.5/1.5) ≈ 1.151"""
    spread = table_spread_formula(0.5, 1.5)
    assert abs(spread - 1.1507) < 0.001, f'Expected ~1.151, got {spread}'


def test_table_spread_decreases_with_gamma():
    """Spread should decrease as gamma increases from 0.01 to 0.5."""
    s_001 = table_spread_formula(0.01)
    s_01 = table_spread_formula(0.1)
    s_05 = table_spread_formula(0.5)
    assert s_001 > s_01 > s_05, 'Table spread should decrease with gamma'


def test_table_spread_positive():
    for gamma in [0.001, 0.01, 0.1, 0.5, 1.0]:
        s = table_spread_formula(gamma)
        assert s > 0, f'Spread must be positive, got {s} for gamma={gamma}'


def test_compute_table_spreads_dict():
    result = compute_table_spreads([0.1, 0.01, 0.5])
    assert set(result.keys()) == {0.1, 0.01, 0.5}
    for gv, sv in result.items():
        assert abs(sv - table_spread_formula(gv)) < 1e-10


def test_indifference_equalities():
    checks = verify_indifference_equalities()
    assert 'ask_equality' in checks
    assert 'bid_equality' in checks
    assert checks['ask_equality'], 'Ask indifference equality failed'
    assert checks['bid_equality'], 'Bid indifference equality failed'


def test_inventory_expansion_keys():
    result = inventory_expansion_approximation()
    assert 'theta1' in result
    assert 'theta2' in result
    assert 'eq_3_18_spread' in result
    assert 'reservation_price' in result


def test_inconsistency_note_contains_flag():
    note = spread_inconsistency_note()
    assert 'inconsistency' in note.lower() or 'INCONSISTENCY' in note
    assert 'gamma*sigma^2*(T-t)' in note or 'time-dependent' in note.lower()


def test_quote_distances_contain_log_term():
    q_dists = exponential_intensity_quote_distances()
    assert 'delta_b' in q_dists or 'bid' in str(q_dists).lower()
    assert 'delta_a' in q_dists or 'ask' in str(q_dists).lower()
