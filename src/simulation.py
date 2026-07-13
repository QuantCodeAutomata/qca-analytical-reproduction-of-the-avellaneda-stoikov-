# Custom simulation — Context7 found no library equivalent (Avellaneda-Stoikov model)
import numpy as np
import pandas as pd
from typing import Dict, List
from dataclasses import dataclass


@dataclass
class SimParams:
    """Parameters for Avellaneda-Stoikov market-making simulation.

    Attributes
    ----------
    S0 : float
        Initial mid-price.
    T : float
        Time horizon (years).
    sigma : float
        Mid-price diffusion volatility.
    dt : float
        Time-step size; T/dt = 200 steps by default.
    q0 : int
        Initial inventory.
    X0 : float
        Initial cash.
    A : float
        Arrival intensity scale (lambda = A * exp(-k * delta)).
    k : float
        Arrival intensity decay parameter.
    n_paths : int
        Number of Monte Carlo paths.
    """

    S0: float = 100.0
    T: float = 1.0
    sigma: float = 2.0
    dt: float = 0.005
    q0: int = 0
    X0: float = 0.0
    A: float = 140.0
    k: float = 1.5
    n_paths: int = 1000


# ---------------------------------------------------------------------------
# Spread formulas
# ---------------------------------------------------------------------------

def compute_spread_table(gamma: float, k: float = 1.5) -> float:
    """Table-matching constant spread: 2/gamma * ln(1 + gamma/k).

    This is the closed-form optimal spread from the paper's Table 1,
    independent of time remaining.

    Parameters
    ----------
    gamma : float
        Risk-aversion coefficient.
    k : float
        Arrival intensity decay parameter.

    Returns
    -------
    float
        Constant optimal bid-ask spread.
    """
    return (2.0 / gamma) * np.log(1.0 + gamma / k)


def compute_spread_eq318(gamma: float, sigma: float, tau: float, k: float = 1.5) -> float:
    """Equation-3.18 time-dependent spread: gamma*sigma^2*tau + 2/gamma*ln(1+gamma/k).

    Parameters
    ----------
    gamma : float
        Risk-aversion coefficient.
    sigma : float
        Mid-price diffusion volatility.
    tau : float
        Remaining time horizon (T - t).
    k : float
        Arrival intensity decay parameter.

    Returns
    -------
    float
        Time-dependent optimal bid-ask spread at remaining horizon tau.
    """
    return gamma * sigma**2 * tau + (2.0 / gamma) * np.log(1.0 + gamma / k)


# ---------------------------------------------------------------------------
# Core Monte Carlo engine
# ---------------------------------------------------------------------------

def simulate_paths(
    params: SimParams,
    gamma: float,
    strategy: str,
    spread_mode: str,
    seed: int = 42,
    arrival_mode: str = 'bernoulli_literal',
) -> Dict:
    """Simulate n_paths Monte Carlo paths for Avellaneda-Stoikov market-making.

    Uses the paper's discrete mid-price update::

        S_{t+dt} = S_t ± sigma * sqrt(dt)  with probability 0.5 each.

    Execution uses Bernoulli(lambda*dt) fills independently per side.

    Parameters
    ----------
    params : SimParams
        Simulation parameters.
    gamma : float
        Risk-aversion coefficient controlling reservation-price skew.
    strategy : str
        ``'inventory'`` — reservation price adjusted for inventory risk;
        ``'symmetric'`` — mid-price used as reservation price (no inventory control).
    spread_mode : str
        ``'table'`` — constant spread from paper Table 1;
        ``'equation_3_18'`` — time-dependent spread from Eq. (3.18).
    seed : int
        RNG seed for reproducibility.
    arrival_mode : str
        ``'bernoulli_literal'`` — Bernoulli fill indicator per side (default);
        ``'poisson_diagnostic'`` — Poisson fill counts per side.

    Returns
    -------
    dict
        ``terminal_profits`` : ndarray of shape (n_paths,)
            P&L = X_T + q_T * S_T for each path.
        ``final_inventories`` : ndarray of shape (n_paths,)
            Terminal inventory q_T for each path.
        ``diagnostics`` : dict
            Simulation health metrics (see below).

    Diagnostics keys
    ----------------
    max_lambda_dt_ask, max_lambda_dt_bid : float
        Maximum observed lambda*dt values (should stay well below 1).
    invalid_prob_count : int
        Count of (path, step) pairs where lambda*dt > 1.
    simultaneous_count : int
        Count of (path, step) pairs where both sides fill simultaneously.
    neg_delta_a_count, neg_delta_b_count : int
        Count of (path, step) pairs with negative half-spread distance.
    total_ask_fills, total_bid_fills : int
        Aggregate fill counts across all paths and steps.
    """
    rng = np.random.default_rng(seed)
    t_grid = np.arange(0, params.T, params.dt)

    # State vectors — shape (n_paths,)
    S = np.full(params.n_paths, params.S0, dtype=float)
    q = np.full(params.n_paths, float(params.q0), dtype=float)
    X = np.full(params.n_paths, params.X0, dtype=float)

    # Diagnostic accumulators
    max_lambda_dt_ask = 0.0
    max_lambda_dt_bid = 0.0
    invalid_prob_count = 0
    simultaneous_count = 0
    neg_delta_a_count = 0
    neg_delta_b_count = 0
    total_ask_fills = 0
    total_bid_fills = 0

    for t in t_grid:
        tau = params.T - t

        # Reservation price
        if strategy == 'inventory':
            r = S - q * gamma * params.sigma**2 * tau
        else:  # 'symmetric'
            r = S.copy()

        # Spread (scalar for 'table'; also scalar for 'equation_3_18' since tau is scalar)
        if spread_mode == 'table':
            spread = compute_spread_table(gamma, params.k)
        else:  # 'equation_3_18'
            spread = compute_spread_eq318(gamma, params.sigma, tau, params.k)

        p_a = r + spread / 2.0
        p_b = r - spread / 2.0

        delta_a = p_a - S   # half-spread distance on ask side
        delta_b = S - p_b   # half-spread distance on bid side

        # Track negative deltas (quotes crossed mid-price)
        neg_delta_a_count += int(np.sum(delta_a < 0))
        neg_delta_b_count += int(np.sum(delta_b < 0))

        # Arrival intensities and event probabilities
        lambda_a = params.A * np.exp(-params.k * delta_a)
        lambda_b = params.A * np.exp(-params.k * delta_b)

        prob_a = lambda_a * params.dt
        prob_b = lambda_b * params.dt

        max_lambda_dt_ask = max(max_lambda_dt_ask, float(np.max(prob_a)))
        max_lambda_dt_bid = max(max_lambda_dt_bid, float(np.max(prob_b)))
        invalid_prob_count += int(np.sum(prob_a > 1.0)) + int(np.sum(prob_b > 1.0))

        if arrival_mode == 'bernoulli_literal':
            I_a = rng.random(params.n_paths) < prob_a
            I_b = rng.random(params.n_paths) < prob_b

            simultaneous_count += int(np.sum(I_a & I_b))

            # Ask fill: sell one unit — receive p_a, lose one share
            X += I_a.astype(float) * p_a
            q -= I_a.astype(float)

            # Bid fill: buy one unit — pay p_b, gain one share
            X -= I_b.astype(float) * p_b
            q += I_b.astype(float)

            total_ask_fills += int(np.sum(I_a))
            total_bid_fills += int(np.sum(I_b))

        else:  # 'poisson_diagnostic'
            N_a = rng.poisson(prob_a)
            N_b = rng.poisson(prob_b)

            X += N_a.astype(float) * p_a - N_b.astype(float) * p_b
            q += N_b.astype(float) - N_a.astype(float)

            total_ask_fills += int(np.sum(N_a))
            total_bid_fills += int(np.sum(N_b))

        # Mid-price random walk: ±sigma*sqrt(dt) with equal probability
        coin = rng.random(params.n_paths) < 0.5
        S += params.sigma * np.sqrt(params.dt) * np.where(coin, 1.0, -1.0)

    terminal_profits = X + q * S

    diagnostics = {
        'max_lambda_dt_ask': max_lambda_dt_ask,
        'max_lambda_dt_bid': max_lambda_dt_bid,
        'invalid_prob_count': invalid_prob_count,
        'simultaneous_count': simultaneous_count,
        'neg_delta_a_count': neg_delta_a_count,
        'neg_delta_b_count': neg_delta_b_count,
        'total_ask_fills': total_ask_fills,
        'total_bid_fills': total_bid_fills,
    }

    return {
        'terminal_profits': terminal_profits,
        'final_inventories': q,
        'diagnostics': diagnostics,
    }


def simulate_single_path_with_data(
    params: SimParams,
    gamma: float,
    strategy: str,
    spread_mode: str,
    seed: int = 0,
) -> Dict:
    """Simulate one path and return the full time-series data for plotting.

    Records the market state at the start of each time step (before fills and
    before the mid-price update), capturing the quotes actually posted.

    Parameters
    ----------
    params : SimParams
        Simulation parameters.
    gamma : float
        Risk-aversion coefficient.
    strategy : str
        ``'inventory'`` or ``'symmetric'``.
    spread_mode : str
        ``'table'`` or ``'equation_3_18'``.
    seed : int
        RNG seed.

    Returns
    -------
    dict
        Arrays of length T/dt for each of: ``time``, ``S``, ``r``, ``p_a``,
        ``p_b``, ``q``, ``X``, ``spreads``.
    """
    rng = np.random.default_rng(seed)
    t_grid = np.arange(0, params.T, params.dt)
    n_steps = len(t_grid)

    S = params.S0
    q = float(params.q0)
    X = params.X0

    time_hist = np.empty(n_steps)
    S_hist = np.empty(n_steps)
    r_hist = np.empty(n_steps)
    p_a_hist = np.empty(n_steps)
    p_b_hist = np.empty(n_steps)
    q_hist = np.empty(n_steps)
    X_hist = np.empty(n_steps)
    spread_hist = np.empty(n_steps)

    for i, t in enumerate(t_grid):
        tau = params.T - t

        if strategy == 'inventory':
            r = S - q * gamma * params.sigma**2 * tau
        else:
            r = S

        if spread_mode == 'table':
            spread = compute_spread_table(gamma, params.k)
        else:
            spread = compute_spread_eq318(gamma, params.sigma, tau, params.k)

        p_a = r + spread / 2.0
        p_b = r - spread / 2.0
        delta_a = p_a - S
        delta_b = S - p_b

        lambda_a = params.A * np.exp(-params.k * delta_a)
        lambda_b = params.A * np.exp(-params.k * delta_b)
        prob_a = lambda_a * params.dt
        prob_b = lambda_b * params.dt

        # Record pre-fill state (quotes currently posted to the market)
        time_hist[i] = t
        S_hist[i] = S
        r_hist[i] = r
        p_a_hist[i] = p_a
        p_b_hist[i] = p_b
        q_hist[i] = q
        X_hist[i] = X
        spread_hist[i] = spread

        # Bernoulli fills
        if rng.random() < prob_a:
            X += p_a
            q -= 1.0
        if rng.random() < prob_b:
            X -= p_b
            q += 1.0

        # Mid-price update
        S += params.sigma * np.sqrt(params.dt) * (1.0 if rng.random() < 0.5 else -1.0)

    return {
        'time': time_hist,
        'S': S_hist,
        'r': r_hist,
        'p_a': p_a_hist,
        'p_b': p_b_hist,
        'q': q_hist,
        'X': X_hist,
        'spreads': spread_hist,
    }


# ---------------------------------------------------------------------------
# Aggregation and experiment runner
# ---------------------------------------------------------------------------

def aggregate_results(profits: np.ndarray, inventories: np.ndarray) -> Dict:
    """Compute mean and std of terminal profits and inventories.

    Parameters
    ----------
    profits : ndarray
        Terminal P&L for each path.
    inventories : ndarray
        Terminal inventory for each path.

    Returns
    -------
    dict
        Keys: ``mean_profit``, ``std_profit``, ``mean_final_q``, ``std_final_q``.
    """
    return {
        'mean_profit': float(np.mean(profits)),
        'std_profit': float(np.std(profits, ddof=1)),
        'mean_final_q': float(np.mean(inventories)),
        'std_final_q': float(np.std(inventories, ddof=1)),
    }


def run_experiment(
    params: SimParams,
    gamma_values: List[float],
    strategy_types: List[str],
    spread_mode: str,
    seed: int = 42,
) -> pd.DataFrame:
    """Run the full Monte Carlo experiment across all gamma values and strategies.

    Each (gamma, strategy) combination is simulated independently with the
    same ``seed`` so that underlying mid-price noise is shared across strategies
    for a fair comparison.

    Parameters
    ----------
    params : SimParams
        Simulation parameters (n_paths, T, sigma, dt, …).
    gamma_values : list of float
        Risk-aversion coefficients to sweep.
    strategy_types : list of str
        Strategies to compare, e.g. ``['inventory', 'symmetric']``.
    spread_mode : str
        ``'table'`` or ``'equation_3_18'``.
    seed : int
        RNG seed passed to every call of :func:`simulate_paths`.

    Returns
    -------
    pd.DataFrame
        Columns: ``gamma``, ``strategy``, ``spread``, ``mean_profit``,
        ``std_profit``, ``mean_final_q``, ``std_final_q``.
        The ``spread`` column holds the constant table spread or the initial
        (tau = T) spread for equation-3.18 mode.
    """
    rows = []
    for gamma in gamma_values:
        for strategy in strategy_types:
            result = simulate_paths(params, gamma, strategy, spread_mode, seed=seed)
            agg = aggregate_results(result['terminal_profits'], result['final_inventories'])

            if spread_mode == 'table':
                spread_repr = compute_spread_table(gamma, params.k)
            else:
                # Representative spread at t=0 (tau = T, widest point)
                spread_repr = compute_spread_eq318(gamma, params.sigma, params.T, params.k)

            rows.append({
                'gamma': gamma,
                'strategy': strategy,
                'spread': spread_repr,
                **agg,
            })

    return pd.DataFrame(rows)
