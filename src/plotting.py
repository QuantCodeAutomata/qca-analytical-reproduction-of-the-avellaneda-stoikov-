import matplotlib
matplotlib.use('Agg')  # non-interactive backend — must be set before pyplot import
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from typing import Dict, List, Optional


def plot_single_path(
    path_data: Dict,
    gamma: float,
    strategy: str,
    save_path: str,
) -> None:
    """Plot price quotes and inventory for a single simulated path.

    Top panel: mid-price S_t, reservation price r_t, ask p_t^a, and bid p_t^b.
    Bottom panel: inventory q_t over time.

    Parameters
    ----------
    path_data : dict
        Output of :func:`simulate_single_path_with_data`, containing arrays
        ``time``, ``S``, ``r``, ``p_a``, ``p_b``, ``q``.
    gamma : float
        Risk-aversion coefficient (used in plot title).
    strategy : str
        Strategy name (used in plot title).
    save_path : str
        File path for the saved PNG.
    """
    t = path_data['time']

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    ax1.plot(t, path_data['S'], color='black', linewidth=1.2, label=r'Mid-price $S_t$')
    ax1.plot(t, path_data['r'], color='royalblue', linewidth=1.0,
             linestyle='--', label=r'Reservation price $r_t$')
    ax1.plot(t, path_data['p_a'], color='firebrick', linewidth=0.8,
             linestyle=':', label=r'Ask $p_t^a$')
    ax1.plot(t, path_data['p_b'], color='seagreen', linewidth=0.8,
             linestyle=':', label=r'Bid $p_t^b$')
    ax1.set_ylabel('Price', fontsize=12)
    ax1.set_title(
        f'Avellaneda-Stoikov: single path  |  $\\gamma={gamma}$  |  strategy={strategy}',
        fontsize=13,
    )
    ax1.legend(loc='upper left', fontsize=10)
    ax1.grid(alpha=0.3)

    ax2.plot(t, path_data['q'], color='darkorchid', linewidth=1.0, label=r'Inventory $q_t$')
    ax2.axhline(0, color='black', linewidth=0.8, linestyle='--', alpha=0.4)
    ax2.set_xlabel('Time $t$', fontsize=12)
    ax2.set_ylabel('Inventory', fontsize=12)
    ax2.set_title('Inventory over time', fontsize=12)
    ax2.legend(loc='upper left', fontsize=10)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_profit_histograms(
    inv_profits: np.ndarray,
    sym_profits: np.ndarray,
    gamma: float,
    save_path: str,
) -> None:
    """Overlaid histograms of terminal P&L for inventory vs symmetric strategies.

    Parameters
    ----------
    inv_profits : ndarray
        Terminal profits from the inventory strategy.
    sym_profits : ndarray
        Terminal profits from the symmetric strategy.
    gamma : float
        Risk-aversion coefficient (used in plot title).
    save_path : str
        File path for the saved PNG.
    """
    fig, ax = plt.subplots(figsize=(9, 5))

    bins = np.linspace(
        min(inv_profits.min(), sym_profits.min()),
        max(inv_profits.max(), sym_profits.max()),
        60,
    )

    ax.hist(inv_profits, bins=bins, alpha=0.55, color='royalblue', label='Inventory strategy')
    ax.hist(sym_profits, bins=bins, alpha=0.55, color='firebrick', label='Symmetric strategy')

    ax.axvline(np.mean(inv_profits), color='royalblue', linewidth=1.5,
               linestyle='--', label=f'Inv. mean = {np.mean(inv_profits):.2f}')
    ax.axvline(np.mean(sym_profits), color='firebrick', linewidth=1.5,
               linestyle='--', label=f'Sym. mean = {np.mean(sym_profits):.2f}')

    ax.set_xlabel('Terminal P&L  ($X_T + q_T S_T$)', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title(f'Terminal P&L distribution  |  $\\gamma = {gamma}$', fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_spread_over_time(
    gamma_values: List[float],
    sigma: float,
    T: float,
    k: float,
    save_path: str,
) -> None:
    """Plot time-dependent spread (Eq. 3.18) vs constant table spread over horizon.

    For each gamma value the function draws:
    - A horizontal dashed line for the table-matching (constant) spread.
    - A curve showing the Eq. (3.18) spread as a function of time t.

    At t=0 (tau=T) the Eq. (3.18) spread is at its maximum; it shrinks linearly
    toward the table spread as t → T (tau → 0).

    Parameters
    ----------
    gamma_values : list of float
        Risk-aversion coefficients to show.
    sigma : float
        Mid-price volatility.
    T : float
        Time horizon.
    k : float
        Arrival intensity decay parameter.
    save_path : str
        File path for the saved PNG.
    """
    t_grid = np.linspace(0.0, T, 300)
    tau_grid = T - t_grid  # remaining horizon

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.tab10(np.linspace(0, 0.7, len(gamma_values)))

    for gamma, color in zip(gamma_values, colors):
        table_spread = (2.0 / gamma) * np.log(1.0 + gamma / k)
        eq318_spreads = gamma * sigma**2 * tau_grid + (2.0 / gamma) * np.log(1.0 + gamma / k)

        ax.axhline(
            table_spread,
            color=color,
            linewidth=1.4,
            linestyle='--',
            label=f'Table spread ($\\gamma={gamma}$) = {table_spread:.3f}',
        )
        ax.plot(
            t_grid,
            eq318_spreads,
            color=color,
            linewidth=1.6,
            label=f'Eq.3.18 spread ($\\gamma={gamma}$)',
        )

    ax.set_xlabel('Time $t$', fontsize=12)
    ax.set_ylabel('Bid-ask spread', fontsize=12)
    ax.set_title('Optimal spread over time: Table (constant) vs Equation 3.18 (time-dependent)',
                 fontsize=12)
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_mean_profit_by_gamma(
    df: pd.DataFrame,
    spread_mode: str,
    save_path: str,
) -> None:
    """Bar chart of mean terminal P&L by gamma and strategy.

    Parameters
    ----------
    df : pd.DataFrame
        Output of :func:`run_experiment` with columns ``gamma``, ``strategy``,
        ``mean_profit``, ``std_profit``.
    spread_mode : str
        Label for the plot title.
    save_path : str
        File path for the saved PNG.
    """
    gammas = sorted(df['gamma'].unique())
    strategies = df['strategy'].unique()
    x = np.arange(len(gammas))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = {'inventory': 'royalblue', 'symmetric': 'firebrick'}

    for i, strategy in enumerate(strategies):
        sub = df[df['strategy'] == strategy].set_index('gamma')
        means = [sub.loc[g, 'mean_profit'] for g in gammas]
        stds = [sub.loc[g, 'std_profit'] for g in gammas]
        offset = (i - 0.5) * width
        ax.bar(x + offset, means, width, yerr=stds, capsize=5,
               color=colors.get(strategy, None), alpha=0.75, label=strategy)

    ax.set_xticks(x)
    ax.set_xticklabels([str(g) for g in gammas])
    ax.set_xlabel('$\\gamma$', fontsize=12)
    ax.set_ylabel('Mean terminal P&L', fontsize=12)
    ax.set_title(f'Mean P&L by $\\gamma$ and strategy  |  spread_mode={spread_mode}', fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
