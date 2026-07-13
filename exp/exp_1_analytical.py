"""Experiment 1: Avellaneda-Stoikov analytical/symbolic verification.

Run from the project root with:
    python exp/exp_1_analytical.py
"""
import json
import os
import sys

# Ensure project root is on the path when run as a script
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.analytical import (
    inactive_trader_value_function,
    verify_inactive_trader_value_function,
    reservation_ask_price,
    reservation_bid_price,
    reservation_price_center,
    verify_indifference_equalities,
    theta_pde_representation,
    first_order_optimality_conditions,
    exponential_intensity_quote_distances,
    inventory_expansion_approximation,
    table_spread_formula,
    compute_table_spreads,
    spread_inconsistency_note,
)


def main() -> None:
    results: dict = {}

    # ------------------------------------------------------------------
    # 1. Value function
    # ------------------------------------------------------------------
    print('=' * 70)
    print('1. Inactive-trader value function')
    print('=' * 70)
    v = inactive_trader_value_function()
    print('v(x, s, q, t) =', v)

    vv = verify_inactive_trader_value_function()
    print('MGF exponent   :', vv['mgf_exponent'])
    print('Matches v      :', vv['matches_value_function'])
    results['value_function'] = str(v)
    results['verify_value_function'] = {
        'mgf_exponent': str(vv['mgf_exponent']),
        'matches_value_function': vv['matches_value_function'],
    }

    # ------------------------------------------------------------------
    # 2. Indifference equality verification
    # ------------------------------------------------------------------
    print()
    print('=' * 70)
    print('2. Indifference equalities')
    print('=' * 70)
    checks = verify_indifference_equalities()
    print('ask_equality :', checks['ask_equality'])
    print('bid_equality :', checks['bid_equality'])
    print('method       :', checks['method'])
    assert checks['ask_equality'], 'Ask indifference equality FAILED'
    assert checks['bid_equality'], 'Bid indifference equality FAILED'
    results['indifference_checks'] = checks

    # ------------------------------------------------------------------
    # 3. Reservation prices
    # ------------------------------------------------------------------
    print()
    print('=' * 70)
    print('3. Reservation prices')
    print('=' * 70)
    ra = reservation_ask_price()
    rb = reservation_bid_price()
    r = reservation_price_center()
    print('r^a =', ra)
    print('r^b =', rb)
    print('r   =', r)
    results['reservation_prices'] = {
        'ask': str(ra),
        'bid': str(rb),
        'center': str(r),
    }

    # ------------------------------------------------------------------
    # 4. Theta PDE representation
    # ------------------------------------------------------------------
    print()
    print('=' * 70)
    print('4. Theta PDE representation')
    print('=' * 70)
    theta_rep = theta_pde_representation()
    print('theta                 :', theta_rep['theta'])
    print('theta_pde (should = 0):', theta_rep['theta_pde'])
    print('r^b via theta         :', theta_rep['reservation_bid_theta'])
    print('r^a via theta         :', theta_rep['reservation_ask_theta'])
    assert theta_rep['theta_pde'] == 0, 'Theta PDE residual is not zero'
    results['theta_pde'] = {k: str(v) for k, v in theta_rep.items()}

    # ------------------------------------------------------------------
    # 5. First-order optimality conditions (generic lambda)
    # ------------------------------------------------------------------
    print()
    print('=' * 70)
    print('5. First-order optimality conditions (generic intensity)')
    print('=' * 70)
    foc = first_order_optimality_conditions()
    print('u_ask   :', foc['u_ask'])
    print('u_bid   :', foc['u_bid'])
    print('foc_ask :', foc['foc_ask'])
    print('foc_bid :', foc['foc_bid'])
    results['foc'] = {k: str(v) for k, v in foc.items()}

    # ------------------------------------------------------------------
    # 6. Quote distances (exponential intensity)
    # ------------------------------------------------------------------
    print()
    print('=' * 70)
    print('6. Optimal quote distances (exponential intensity)')
    print('=' * 70)
    q_dists = exponential_intensity_quote_distances()
    print('delta^a    :', q_dists['delta_ask'])
    print('delta^b    :', q_dists['delta_bid'])
    print('log_penalty:', q_dists['log_penalty'])
    print('u*         :', q_dists['u_star'])
    results['quote_distances'] = {k: str(v) for k, v in q_dists.items()}

    # ------------------------------------------------------------------
    # 7. Inventory expansion approximation
    # ------------------------------------------------------------------
    print()
    print('=' * 70)
    print('7. Inventory expansion approximation')
    print('=' * 70)
    inv_exp = inventory_expansion_approximation()
    print('theta^1            :', inv_exp['theta1'])
    print('theta^2            :', inv_exp['theta2'])
    print('reservation price  :', inv_exp['reservation_price'])
    print('eq.(3.18) spread   :', inv_exp['eq_3_18'])
    results['inventory_expansion'] = {k: str(v) for k, v in inv_exp.items()}

    # ------------------------------------------------------------------
    # 8. Table spreads with numerical validation
    # ------------------------------------------------------------------
    print()
    print('=' * 70)
    print('8. Table spreads (2/gamma)*ln(1 + gamma/k), k=1.5')
    print('=' * 70)
    gamma_values = [0.1, 0.01, 0.5]
    spreads = compute_table_spreads(gamma_values, k_val=1.5)

    for gv, sp_val in spreads.items():
        print(f'  gamma={gv:5.3f}: spread = {sp_val:.6f}')

    # Assert each computed spread is within 1e-10 of table_spread_formula (self-consistency)
    for gv in gamma_values:
        direct = table_spread_formula(gv, k_val=1.5)
        diff = abs(spreads[gv] - direct)
        assert diff < 1e-10, (
            f'Spread inconsistency for gamma={gv}: '
            f'compute_table_spreads={spreads[gv]}, table_spread_formula={direct}, diff={diff}'
        )
    print('All spread assertions passed (tolerance 1e-10).')
    results['table_spreads'] = {str(gv): sp_val for gv, sp_val in spreads.items()}

    # ------------------------------------------------------------------
    # 9. Inconsistency note
    # ------------------------------------------------------------------
    print()
    print('=' * 70)
    print('9. Spread inconsistency note')
    print('=' * 70)
    note = spread_inconsistency_note()
    print(note)
    assert 'inconsistency_flag=True' in note, 'Inconsistency flag not found in note'
    results['inconsistency_note'] = note

    # ------------------------------------------------------------------
    # Save outputs
    # ------------------------------------------------------------------
    os.makedirs('results', exist_ok=True)

    json_path = 'results/exp1_results.json'
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    print()
    print(f'Results saved to {json_path}')

    formulas_path = 'results/exp1_formulas.txt'
    with open(formulas_path, 'w') as f:
        f.write('Avellaneda-Stoikov Analytical Verification — Formula Summary\n')
        f.write('=' * 70 + '\n\n')
        f.write(f'Value function v:\n  {v}\n\n')
        f.write(f'Reservation ask price r^a:\n  {ra}\n\n')
        f.write(f'Reservation bid price r^b:\n  {rb}\n\n')
        f.write(f'Mid-reservation price r:\n  {r}\n\n')
        f.write(f'Theta ansatz:\n  {theta_rep["theta"]}\n\n')
        f.write(f'Theta PDE residual (= 0):\n  {theta_rep["theta_pde"]}\n\n')
        f.write(f'Optimal delta^a:\n  {q_dists["delta_ask"]}\n\n')
        f.write(f'Optimal delta^b:\n  {q_dists["delta_bid"]}\n\n')
        f.write(f'Eq.(3.18) total spread:\n  {inv_exp["eq_3_18"]}\n\n')
        f.write('Table spreads (2/gamma)*ln(1+gamma/k), k=1.5:\n')
        for gv, sp_val in spreads.items():
            f.write(f'  gamma={gv}: {sp_val:.6f}\n')
        f.write(f'\n{note}\n')
    print(f'Formulas saved to {formulas_path}')


if __name__ == '__main__':
    main()
