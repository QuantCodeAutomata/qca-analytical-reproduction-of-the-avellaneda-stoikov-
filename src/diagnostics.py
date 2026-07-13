# Custom — Context7 found no library equivalent (paper arrival-process diagnostic)
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from src.simulation import SimParams, compute_spread_table


def simulate_arrival_comparison(
    params: SimParams,
    gamma: float,
    strategy: str,  # 'inventory' or 'symmetric'
    arrival_mode: str,  # 'bernoulli_literal', 'poisson_diagnostic'
    seed: int = 42,
) -> Dict:
    """Simulate one configuration and return comprehensive diagnostics.

    Uses table-matching spread = 2/gamma * ln(1+gamma/k) to isolate arrival effect.
    Returns profits, inventories, and detailed diagnostics.
    """
    rng = np.random.default_rng(seed)
    n_steps = int(params.T / params.dt)
    sigma = params.sigma
    k = params.k
    A = params.A
    spread = compute_spread_table(gamma, k)

    profits = np.zeros(params.n_paths)
    inventories = np.zeros(params.n_paths)

    # Diagnostics trackers
    max_lambda_dt_ask = 0.0
    max_lambda_dt_bid = 0.0
    invalid_prob_count = 0
    simultaneous_count = 0
    total_ask_fills = 0
    total_bid_fills = 0
    neg_delta_a_count = 0
    neg_delta_b_count = 0

    for path_idx in range(params.n_paths):
        S = params.S0
        q = float(params.q0)
        X = params.X0

        for step in range(n_steps):
            t = step * params.dt
            tau = params.T - t

            if strategy == 'inventory':
                r_t = S - q * gamma * sigma**2 * tau
            else:
                r_t = S

            p_a = r_t + spread / 2
            p_b = r_t - spread / 2
            delta_a = p_a - S
            delta_b = S - p_b

            if delta_a < 0:
                neg_delta_a_count += 1
            if delta_b < 0:
                neg_delta_b_count += 1

            with np.errstate(over='ignore'):
                lambda_a = A * np.exp(-k * delta_a)
                lambda_b = A * np.exp(-k * delta_b)

            ldt_a = lambda_a * params.dt
            ldt_b = lambda_b * params.dt
            max_lambda_dt_ask = max(max_lambda_dt_ask, ldt_a)
            max_lambda_dt_bid = max(max_lambda_dt_bid, ldt_b)

            if arrival_mode == 'bernoulli_literal':
                if ldt_a > 1 or ldt_b > 1:
                    invalid_prob_count += 1
                # Literal: use raw probability even if > 1 (will just always fill if > 1)
                u_a = rng.random()
                u_b = rng.random()
                I_a = u_a < min(ldt_a, 1.0)  # cap for sampling but log invalidity
                I_b = u_b < min(ldt_b, 1.0)
                if I_a:
                    X += p_a
                    q -= 1
                    total_ask_fills += 1
                if I_b:
                    X -= p_b
                    q += 1
                    total_bid_fills += 1
                if I_a and I_b:
                    simultaneous_count += 1
            elif arrival_mode == 'poisson_diagnostic':
                # Cap rates at a large finite value to guard against overflow
                # (occurs when inventory is large and quotes cross mid-price)
                ldt_a_safe = min(float(ldt_a), 1e6) if np.isfinite(ldt_a) else 1e6
                ldt_b_safe = min(float(ldt_b), 1e6) if np.isfinite(ldt_b) else 1e6
                N_a = int(round(rng.normal(ldt_a_safe, np.sqrt(ldt_a_safe)))) if ldt_a_safe > 100 else rng.poisson(ldt_a_safe)
                N_b = int(round(rng.normal(ldt_b_safe, np.sqrt(ldt_b_safe)))) if ldt_b_safe > 100 else rng.poisson(ldt_b_safe)
                N_a = max(N_a, 0)
                N_b = max(N_b, 0)
                X += N_a * p_a - N_b * p_b
                q += N_b - N_a
                total_ask_fills += N_a
                total_bid_fills += N_b

            # Mid-price update: +/- sigma*sqrt(dt) with equal prob
            S += sigma * np.sqrt(params.dt) * (1 if rng.random() < 0.5 else -1)

        profits[path_idx] = X + q * S
        inventories[path_idx] = q

    n_total_states = params.n_paths * n_steps
    return {
        'profits': profits,
        'inventories': inventories,
        'mean_profit': float(np.mean(profits)),
        'std_profit': float(np.std(profits, ddof=1)),
        'mean_final_q': float(np.mean(inventories)),
        'std_final_q': float(np.std(inventories, ddof=1)),
        'max_lambda_dt_ask': max_lambda_dt_ask,
        'max_lambda_dt_bid': max_lambda_dt_bid,
        'invalid_prob_count': invalid_prob_count,
        'invalid_prob_freq': invalid_prob_count / n_total_states,
        'simultaneous_count': simultaneous_count,
        'simultaneous_freq': simultaneous_count / (params.n_paths * n_steps),
        'total_ask_fills': total_ask_fills,
        'total_bid_fills': total_bid_fills,
        'avg_ask_fills_per_path': total_ask_fills / params.n_paths,
        'avg_bid_fills_per_path': total_bid_fills / params.n_paths,
        'neg_delta_a_count': neg_delta_a_count,
        'neg_delta_b_count': neg_delta_b_count,
        'neg_delta_a_freq': neg_delta_a_count / n_total_states,
        'neg_delta_b_freq': neg_delta_b_count / n_total_states,
        'gamma': gamma,
        'strategy': strategy,
        'arrival_mode': arrival_mode,
        'spread': compute_spread_table(gamma, params.k),
    }
