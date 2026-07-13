import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json

from src.simulation import SimParams
from src.diagnostics import simulate_arrival_comparison


def run_exp4():
    params = SimParams(S0=100, T=1.0, sigma=2.0, dt=0.005, q0=0, X0=0.0,
                       A=140.0, k=1.5, n_paths=1000)
    gamma_values = [0.1, 0.01, 0.5]
    strategies = ['inventory', 'symmetric']
    arrival_modes = ['bernoulli_literal', 'poisson_diagnostic']

    rows = []
    all_diagnostics = {}

    for gamma in gamma_values:
        for strategy in strategies:
            for arr_mode in arrival_modes:
                seed = 42 + int(gamma * 100) + (1 if strategy == 'symmetric' else 0) + (10 if arr_mode == 'poisson_diagnostic' else 0)
                result = simulate_arrival_comparison(params, gamma, strategy, arr_mode, seed=seed)
                row = {
                    'gamma': gamma,
                    'strategy': strategy,
                    'arrival_mode': arr_mode,
                    'spread': result['spread'],
                    'mean_profit': result['mean_profit'],
                    'std_profit': result['std_profit'],
                    'mean_final_q': result['mean_final_q'],
                    'std_final_q': result['std_final_q'],
                    'max_lambda_dt_ask': result['max_lambda_dt_ask'],
                    'max_lambda_dt_bid': result['max_lambda_dt_bid'],
                    'invalid_prob_count': result['invalid_prob_count'],
                    'invalid_prob_freq': result['invalid_prob_freq'],
                    'simultaneous_count': result['simultaneous_count'],
                    'simultaneous_freq': result['simultaneous_freq'],
                    'avg_ask_fills': result['avg_ask_fills_per_path'],
                    'avg_bid_fills': result['avg_bid_fills_per_path'],
                    'neg_delta_a_freq': result['neg_delta_a_freq'],
                    'neg_delta_b_freq': result['neg_delta_b_freq'],
                }
                rows.append(row)
                all_diagnostics[f'g{gamma}_{strategy}_{arr_mode}'] = {
                    k: v for k, v in result.items() if k not in ('profits', 'inventories')
                }
                print(f'gamma={gamma} strategy={strategy} arrival={arr_mode}: '
                      f'mean_profit={result["mean_profit"]:.2f}, std={result["std_profit"]:.2f}, '
                      f'mean_q={result["mean_final_q"]:.3f}, std_q={result["std_final_q"]:.3f}, '
                      f'invalid_prob_count={result["invalid_prob_count"]}, '
                      f'max_lambda_dt={max(result["max_lambda_dt_ask"], result["max_lambda_dt_bid"]):.4f}')

    df = pd.DataFrame(rows)
    os.makedirs('results', exist_ok=True)
    df.to_csv('results/exp4_results.csv', index=False)
    print('Saved results/exp4_results.csv')

    with open('results/exp4_diagnostics.json', 'w') as f:
        json.dump(all_diagnostics, f, indent=2)
    print('Saved results/exp4_diagnostics.json')

    # Plot comparative histograms for each gamma
    for gamma in gamma_values:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        for i, strategy in enumerate(['inventory', 'symmetric']):
            ax = axes[i]
            for j, (arr_mode, color) in enumerate([('bernoulli_literal', 'blue'), ('poisson_diagnostic', 'orange')]):
                seed = 42 + int(gamma * 100) + (1 if strategy == 'symmetric' else 0) + (10 if arr_mode == 'poisson_diagnostic' else 0)
                result = simulate_arrival_comparison(params, gamma, strategy, arr_mode, seed=seed)
                ax.hist(result['profits'], bins=50, alpha=0.5, color=color, label=arr_mode, density=True)
            ax.set_title(f'P&L Distribution: gamma={gamma}, {strategy}')
            ax.set_xlabel('Terminal P&L')
            ax.set_ylabel('Density')
            ax.legend()
        plt.suptitle(f'Arrival Mode Comparison - gamma={gamma}')
        plt.tight_layout()
        plt.savefig(f'results/exp4_arrival_comparison_gamma{gamma}.png', dpi=100, bbox_inches='tight')
        plt.close()
        print(f'Saved results/exp4_arrival_comparison_gamma{gamma}.png')

    # Print interpretation
    print('\n--- ARRIVAL PROCESS AMBIGUITY DIAGNOSTIC INTERPRETATION ---')
    print('Bernoulli literal: simulates each side independently with prob=lambda*dt')
    print('Poisson diagnostic: simulates fill counts N~Poisson(lambda*dt) per side')
    print('Differences between modes indicate sensitivity to arrival-process choice.')
    print('Invalid Bernoulli states (lambda*dt > 1) reveal parameterization regime.')


if __name__ == '__main__':
    run_exp4()
