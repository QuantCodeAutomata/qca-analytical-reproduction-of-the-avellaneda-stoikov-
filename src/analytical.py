# Using sympy for symbolic derivations — Context7 confirmed
import numpy as np
import sympy as sp
from typing import Any, Dict, List

# --- Symbol definitions (plain, no assumptions — compatible with test comparisons) ---
x, s, q, t, T = sp.symbols('x s q t T')
sigma, gamma = sp.symbols('sigma gamma')
A, k = sp.symbols('A k')
delta_a, delta_b = sp.symbols('delta_a delta_b')


def inactive_trader_value_function() -> sp.Expr:
    """Return the closed-form inactive-trader value function.

    Computed as E_t[-exp(-gamma*(x + q*S_T))] with S_T | S_t ~ N(s, sigma^2*(T-t))
    via the Gaussian moment generating function:

        v(x, s, q, t) = -exp(-gamma*x) * exp(-gamma*q*s)
                        * exp(0.5 * gamma^2 * q^2 * sigma^2 * (T-t))

    Reference: Avellaneda & Stoikov (2008), inactive-trader HJB solution.
    """
    return (
        -sp.exp(-gamma * x)
        * sp.exp(-gamma * q * s)
        * sp.exp(sp.Rational(1, 2) * gamma**2 * q**2 * sigma**2 * (T - t))
    )


def verify_inactive_trader_value_function() -> Dict[str, Any]:
    """Verify v by computing E_t[-exp(-gamma*(x + q*S_T))] symbolically.

    Uses the MGF of a Gaussian: for Z ~ N(mu, var), E[exp(c*Z)] = exp(c*mu + 0.5*c^2*var).

    With S_T | S_t ~ N(s, sigma^2*(T-t)) and c = -gamma*q:

        E_t[exp(-gamma*q*S_T)] = exp(-gamma*q*s + 0.5*gamma^2*q^2*sigma^2*(T-t))

    The full expected utility then matches inactive_trader_value_function() exactly.

    Returns
    -------
    dict
        ``expected_utility`` : sympy Expr — the symbolic MGF-based expectation.
        ``matches_value_function`` : bool — True if it equals inactive_trader_value_function().
        ``mgf_exponent`` : sympy Expr — exponent of the MGF for c = -gamma*q.
    """
    c = -gamma * q
    mu_st = s
    var_st = sigma**2 * (T - t)
    mgf_exponent = c * mu_st + sp.Rational(1, 2) * c**2 * var_st
    expected_utility = -sp.exp(-gamma * x) * sp.exp(mgf_exponent)

    # Compare total exponents: both equal -gamma*x - gamma*q*s + 0.5*gamma^2*q^2*sigma^2*(T-t)
    exp_eu = -gamma * x + mgf_exponent
    exp_vr = (
        -gamma * x
        - gamma * q * s
        + sp.Rational(1, 2) * gamma**2 * q**2 * sigma**2 * (T - t)
    )
    matches = sp.expand(exp_eu - exp_vr) == 0

    return {
        'expected_utility': expected_utility,
        'matches_value_function': bool(matches),
        'mgf_exponent': mgf_exponent,
    }


def reservation_ask_price() -> sp.Expr:
    """Return the reservation (indifference) ask price.

    Derived from v(x + r^a, s, q-1, t) = v(x, s, q, t) by equating exponents:

        r^a(s, q, t) = s + (1 - 2q) * gamma * sigma^2 * (T - t) / 2

    Reference: Avellaneda & Stoikov (2008), indifference pricing.
    """
    return s + (1 - 2 * q) * gamma * sigma**2 * (T - t) / 2


def reservation_bid_price() -> sp.Expr:
    """Return the reservation (indifference) bid price.

    Derived from v(x - r^b, s, q+1, t) = v(x, s, q, t) by equating exponents:

        r^b(s, q, t) = s + (-1 - 2q) * gamma * sigma^2 * (T - t) / 2

    Reference: Avellaneda & Stoikov (2008), indifference pricing.
    """
    return s + (-1 - 2 * q) * gamma * sigma**2 * (T - t) / 2


def reservation_price_center() -> sp.Expr:
    """Return the mid-reservation price (arithmetic mean of ask and bid).

        r(s, q, t) = (r^a + r^b) / 2 = s - q * gamma * sigma^2 * (T - t)

    The inventory penalty q*gamma*sigma^2*(T-t) skews the center below (above)
    the mid-price for positive (negative) inventory.
    """
    ra = reservation_ask_price()
    rb = reservation_bid_price()
    return sp.simplify((ra + rb) / 2)


def verify_indifference_equalities() -> Dict[str, Any]:
    """Verify v(x - r^b, s, q+1, t) = v(x, s, q, t) and v(x + r^a, s, q-1, t) = v(x, s, q, t).

    Strategy: equate the total exponents of v on both sides (since -exp is injective).
    The exponent of v(x, s, q, t) is:

        E(x, q) = -gamma*x - gamma*q*s + 0.5*gamma^2*q^2*sigma^2*(T-t)

    Ask condition holds iff E(x + r^a, q-1) - E(x, q) == 0.
    Bid condition holds iff E(x - r^b, q+1) - E(x, q) == 0.

    Falls back to numerical verification (sigma=2, T=1, t=0, x=1000, s=100,
    q=2, gamma=0.1) if sympy cannot confirm symbolically.

    Returns
    -------
    dict
        ``ask_equality`` : bool.
        ``bid_equality`` : bool.
        ``method`` : str — ``'symbolic'`` or ``'numerical'``.
    """
    ra = reservation_ask_price()
    rb = reservation_bid_price()

    def _exponent(x_val: sp.Expr, q_val: sp.Expr) -> sp.Expr:
        return (
            -gamma * x_val
            - gamma * q_val * s
            + sp.Rational(1, 2) * gamma**2 * q_val**2 * sigma**2 * (T - t)
        )

    ask_diff = sp.expand(_exponent(x + ra, q - 1) - _exponent(x, q))
    bid_diff = sp.expand(_exponent(x - rb, q + 1) - _exponent(x, q))

    ask_sym_ok = ask_diff == 0
    bid_sym_ok = bid_diff == 0

    if ask_sym_ok and bid_sym_ok:
        return {'ask_equality': True, 'bid_equality': True, 'method': 'symbolic'}

    # Numerical fallback
    num_subs = {sigma: 2, T: 1, t: 0, s: 100, gamma: sp.Rational(1, 10)}
    x_val, q_val = 1000.0, 2.0
    ra_num = float(ra.subs({**num_subs, q: q_val}))
    rb_num = float(rb.subs({**num_subs, q: q_val}))

    def _exp_num(xv: float, qv: float) -> float:
        return float(_exponent(xv, qv).subs({**num_subs, x: xv, q: qv}))

    tol = 1e-10
    ask_ok = abs(_exp_num(x_val + ra_num, q_val - 1) - _exp_num(x_val, q_val)) < tol
    bid_ok = abs(_exp_num(x_val - rb_num, q_val + 1) - _exp_num(x_val, q_val)) < tol

    return {'ask_equality': bool(ask_ok), 'bid_equality': bool(bid_ok), 'method': 'numerical'}


def theta_pde_representation() -> Dict[str, sp.Expr]:
    """Derive the theta-PDE from the ansatz u = -exp(-gamma*x)*exp(-gamma*theta(s,q,t)).

    From the value function, theta is identified as:

        theta(s, q, t) = q*s - (1/2)*gamma*q^2*sigma^2*(T-t)

    Substituting u = -exp(-gamma*x)*exp(-gamma*theta) into the inactive-trader HJB
    (u_t + 0.5*sigma^2*u_ss = 0) and dividing by u yields:

        -gamma*d(theta)/dt + 0.5*sigma^2*gamma^2*(d(theta)/ds)^2
        - 0.5*sigma^2*gamma*d^2(theta)/ds^2 = 0

    which evaluates to 0 for the above theta (verified symbolically).

    Reservation prices expressed via theta differences:
        r^b = theta(s, q+1, t) - theta(s, q, t)
        r^a = theta(s, q, t)   - theta(s, q-1, t)

    Returns
    -------
    dict
        ``theta`` : closed-form theta expression.
        ``theta_pde`` : PDE residual (simplifies to 0, confirming the ansatz).
        ``reservation_bid_theta`` : r^b as theta(q+1) - theta(q).
        ``reservation_ask_theta`` : r^a as theta(q) - theta(q-1).
    """
    theta = q * s - sp.Rational(1, 2) * gamma * q**2 * sigma**2 * (T - t)

    theta_t = sp.diff(theta, t)
    theta_s = sp.diff(theta, s)
    theta_ss = sp.diff(theta, s, 2)

    pde = (
        -gamma * theta_t
        + sp.Rational(1, 2) * sigma**2 * gamma**2 * theta_s**2
        - sp.Rational(1, 2) * sigma**2 * gamma * theta_ss
    )

    return {
        'theta': theta,
        'theta_pde': sp.simplify(pde),
        'reservation_bid_theta': sp.expand(theta.subs(q, q + 1) - theta),
        'reservation_ask_theta': sp.expand(theta - theta.subs(q, q - 1)),
    }


def first_order_optimality_conditions() -> Dict[str, sp.Expr]:
    """Derive FOC expressions for bid/ask quote distances under generic intensity lambda(delta).

    With v = -exp(-gamma*x)*exp(-gamma*theta), the HJB contribution from ask fills is:

        max_{delta^a} { lambda(delta^a) * [v(x + s + delta^a, s, q-1, t) - v(x, s, q, t)] }

    Differentiating with respect to delta^a and dividing by v(x, s, q, t), the FOC is:

        lambda_prime_a * (u_a - 1) - gamma * lambda_a * u_a = 0

    where u_a = exp(-gamma*(delta^a - (r^a - s))) is the ratio of the shifted to base value.
    Identically for the bid side with u_b = exp(-gamma*(delta^b - (s - r^b))).

    Symbols lambda_a, lambda_prime_a etc. stand for lambda(delta^a) and its derivative.

    Returns
    -------
    dict
        ``foc_ask`` : FOC residual for ask depth (= 0 at optimum).
        ``foc_bid`` : FOC residual for bid depth (= 0 at optimum).
        ``u_ask`` : value-ratio expression for ask side.
        ``u_bid`` : value-ratio expression for bid side.
    """
    lam_a, lam_b = sp.symbols('lambda_a lambda_b', positive=True)
    dlam_a, dlam_b = sp.symbols('lambda_prime_a lambda_prime_b', real=True)

    ra = reservation_ask_price()
    rb = reservation_bid_price()

    u_a = sp.exp(-gamma * (delta_a - (ra - s)))
    u_b = sp.exp(-gamma * (delta_b - (s - rb)))

    foc_ask = dlam_a * (u_a - 1) - gamma * lam_a * u_a
    foc_bid = dlam_b * (u_b - 1) - gamma * lam_b * u_b

    return {'foc_ask': foc_ask, 'foc_bid': foc_bid, 'u_ask': u_a, 'u_bid': u_b}


def exponential_intensity_quote_distances() -> Dict[str, sp.Expr]:
    """Closed-form optimal quote distances under lambda(delta) = A*exp(-k*delta).

    With exponential intensity, lambda_prime/lambda = -k. Substituting into the
    generic FOC and solving for delta yields u* = k/(k+gamma), from which:

        delta^a = (r^a - s) + (1/gamma)*ln(1 + gamma/k)
                = (1 - 2q)*gamma*sigma^2*(T-t)/2 + (1/gamma)*ln(1 + gamma/k)

        delta^b = (s - r^b) + (1/gamma)*ln(1 + gamma/k)
                = (1 + 2q)*gamma*sigma^2*(T-t)/2 + (1/gamma)*ln(1 + gamma/k)

    The total spread delta^a + delta^b is given in :func:`inventory_expansion_approximation`.

    Returns
    -------
    dict
        ``delta_ask`` : optimal ask-side quote distance (from mid-price).
        ``delta_bid`` : optimal bid-side quote distance (from mid-price).
        ``log_penalty`` : inventory-independent term (1/gamma)*ln(1+gamma/k).
        ``u_star`` : value-ratio at optimum, k/(k+gamma).
    """
    ra = reservation_ask_price()
    rb = reservation_bid_price()

    log_penalty = (1 / gamma) * sp.log(1 + gamma / k)
    delta_ask_expr = sp.expand(ra - s) + log_penalty
    delta_bid_expr = sp.expand(s - rb) + log_penalty
    u_star = k / (k + gamma)

    return {
        'delta_ask': delta_ask_expr,
        'delta_bid': delta_bid_expr,
        'log_penalty': log_penalty,
        'u_star': u_star,
    }


def inventory_expansion_approximation() -> Dict[str, sp.Expr]:
    """Derive theta coefficients and the linearized total spread (eq. 3.18).

    Theta is decomposed as theta(s, q, t) = theta1(s,t)*q - theta2(s,t)*q^2,
    giving by coefficient matching:

        theta1(s, t) = s
        theta2(s, t) = 0.5 * sigma^2 * gamma * (T - t)

    The mid-reservation price is:

        r(s, q, t) = s - q * gamma * sigma^2 * (T - t)

    The total optimal spread from eq. (3.18) of Avellaneda & Stoikov (2008):

        delta^a + delta^b = gamma*sigma^2*(T-t) + (2/gamma)*ln(1 + gamma/k)

    Note: Tables 1–3 report only the constant component (2/gamma)*ln(1+gamma/k).
    See :func:`spread_inconsistency_note`.

    Returns
    -------
    dict
        ``theta1`` : first-order inventory coefficient (= s).
        ``theta2`` : second-order inventory coefficient (= 0.5*sigma^2*gamma*(T-t)).
        ``reservation_price`` : mid-reservation price r(s, q, t).
        ``eq_3_18`` : total spread expression from equation (3.18).
    """
    theta1 = s
    theta2 = sp.Rational(1, 2) * sigma**2 * gamma * (T - t)

    dists = exponential_intensity_quote_distances()
    total_spread = sp.expand(dists['delta_ask'] + dists['delta_bid'])

    return {
        'theta1': theta1,
        'theta2': theta2,
        'reservation_price': reservation_price_center(),
        'eq_3_18': total_spread,
        'eq_3_18_spread': total_spread,   # alias expected by existing tests
    }


def table_spread_formula(gamma_val: float, k_val: float = 1.5) -> float:
    """Compute the constant table spread: (2/gamma)*ln(1 + gamma/k).

    This is the inventory-independent, time-independent component of the optimal
    spread, reported in Tables 1–3 of Avellaneda & Stoikov (2008).

    Parameters
    ----------
    gamma_val : float
        Risk-aversion coefficient.
    k_val : float
        Arrival-intensity decay parameter.

    Returns
    -------
    float
        Constant optimal bid-ask spread component.
    """
    return (2.0 / gamma_val) * np.log(1.0 + gamma_val / k_val)


def compute_table_spreads(gamma_values: List[float], k_val: float = 1.5) -> Dict[float, float]:
    """Compute table spreads for a list of gamma values.

    Parameters
    ----------
    gamma_values : list of float
        Risk-aversion coefficients.
    k_val : float
        Arrival-intensity decay parameter.

    Returns
    -------
    dict
        Mapping from each gamma value to its corresponding table spread.
    """
    return {gv: table_spread_formula(gv, k_val) for gv in gamma_values}


def spread_inconsistency_note() -> str:
    """Return a formal machine-readable inconsistency note.

    Documents the discrepancy between the analytical derivation (equation 3.18)
    and the printed table values in Avellaneda & Stoikov (2008).

    Returns
    -------
    str
        Inconsistency description with ``inconsistency_flag=True`` sentinel.
    """
    return (
        'INCONSISTENCY NOTE: The analytical derivation (equation 3.18) implies a total spread of '
        'gamma*sigma^2*(T-t) + 2/gamma*ln(1+gamma/k), which is time-dependent. However, Tables 1-3 '
        'in Avellaneda & Stoikov (2008) report only the constant component 2/gamma*ln(1+gamma/k). '
        'This is a genuine reproducibility issue: the time-dependent term gamma*sigma^2*(T-t) is '
        'present in the derivation but absent from the printed table values. '
        'This inconsistency_flag=True is machine-readable.'
    )
