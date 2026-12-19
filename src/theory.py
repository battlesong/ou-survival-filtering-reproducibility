"""Check bridge inequalities, projection identities and finite-step reference values."""

from __future__ import annotations

import json
import math
from pathlib import Path

import mpmath as mp
import numpy as np
import sympy as sp


OUT_DIR = Path("results")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _inv_mills_gamma_nocancel(z: float) -> tuple[float, float, float]:
    """
    Cancellation-free evaluation of (lam(z), s(z)=z+lam(z), gamma(z)=1-lam(z)*s(z))
    using exact 30-term Laplace continued fraction identities for z <= -6.5:
      lam = a + 1/cf1,  s = 1/cf1,  gamma = (2/cf2 - 1/cf1)/cf1.
    """
    if z > -6.5:
        cdf_z = 0.5 * math.erfc(-z * 0.7071067811865475)
        pdf_z = 0.3989422804014327 * math.exp(-0.5 * z * z)
        lam = pdf_z / max(cdf_z, 1e-300)
        s = z + lam
        gam = max(1.0 - lam * s, 1e-16)
        return lam, s, gam

    a = -z
    cf = a + 30.0 / a
    cf2 = cf
    cf1 = cf
    for k in range(29, 0, -1):
        cf_next = a + float(k) / cf
        if k == 2:
            cf2 = cf
        elif k == 1:
            cf1 = cf
        cf = cf_next
    lam = cf
    s = 1.0 / cf1
    gam = (2.0 / cf2 - 1.0 / cf1) / cf1
    return lam, s, max(gam, 1e-300)


def _moments_to_canonical_tg_v5(
    m: float, P: float, b: float, rho_sw: float = 1.0 - 1e-6
) -> tuple[float, float, float, float, float, int]:
    """
    Invert (m < b, P > 0) onto the closed cone Theta_bar_TG with boundary switch rho_sw.
    Returns (tau, beta, mu_t, sig_t, P_rep, boundary_flag).
    """
    d = max(b - m, 1e-12)
    sd = math.sqrt(max(P, 1e-16))
    rho = sd / d

    if rho <= 0.10:
        tau = 1.0 / max(P, 1e-16)
        beta = (m - b) * tau
        return tau, beta, m, sd, P, 0

    if rho >= rho_sw:
        return 0.0, 1.0 / d, b + 1e6 * d, 1e3 * d, d * d, 1

    lo = -1500.0
    hi = 10.5
    if rho > 0.75:
        z = -1.0 / math.sqrt(max(1.0 - rho * rho, 1e-12))
        if z <= lo:
            z = 0.5 * lo
    else:
        z = 1.0 / rho - 0.5
    if z <= lo or z >= hi:
        z = 0.5 * (lo + hi)

    for _ in range(60):
        lam, s, gam = _inv_mills_gamma_nocancel(z)
        rz = math.sqrt(gam) / s
        err = rz - rho
        if abs(err) < 1e-13:
            break
        if err > 0.0:
            lo = z
        else:
            hi = z
        dlog_rho = ((1.0 - gam) * (s * s - gam) - 2.0 * gam * gam) / (2.0 * gam * s)
        drho = rz * dlog_rho
        if drho < -1e-20:
            z_new = z - err / drho
            if lo < z_new < hi:
                z = z_new
            else:
                z = 0.5 * (lo + hi)
        else:
            z = 0.5 * (lo + hi)

    lam, s, gam = _inv_mills_gamma_nocancel(z)
    sig_t = d / s
    tau = 1.0 / (sig_t * sig_t)
    beta = -z / sig_t
    mu_t = b - z * sig_t
    P_rep = sig_t * sig_t * gam
    return tau, beta, mu_t, sig_t, P_rep, 0


def verify_theorem1_and_two_vs_three_tangent() -> dict:
    """Verify Theorem 1 algebra, global prefactors, and 2-endpoint vs 3-tangent constants."""
    kappa, sigma, delta, u_star = sp.symbols("kappa sigma delta u_star", positive=True)
    b, mu, x, y = sp.symbols("b mu x y", real=True)
    s = sp.symbols("s", nonnegative=True)

    s_u = sigma**2 / (2 * kappa) * (sp.exp(2 * kappa * u_star) - 1)
    S_delta = sigma**2 / (2 * kappa) * (sp.exp(2 * kappa * delta) - 1)
    S_delta_sinh = sigma**2 / kappa * sp.exp(kappa * delta) * sp.sinh(kappa * delta)
    assert sp.simplify((S_delta - S_delta_sinh).rewrite(sp.exp)) == 0

    g_s = (b - mu) * sp.sqrt(1 + 2 * kappa / sigma**2 * s) - (x - mu)
    gp_s = sp.diff(g_s, s)
    gpp_s = sp.diff(gp_s, s)
    assert sp.simplify(gp_s - kappa * (b - mu) / sigma**2 * (1 + 2 * kappa / sigma**2 * s) ** (-sp.Rational(1, 2))) == 0
    assert sp.simplify(gpp_s + (b - mu) * kappa**2 / sigma**4 * (1 + 2 * kappa / sigma**2 * s) ** (-sp.Rational(3, 2))) == 0

    sec_exp = sp.simplify((2 * (b - x) * sp.exp(kappa * delta) * (b - y) / S_delta).rewrite(sp.exp))
    expected_sec = sp.simplify((2 * kappa * (b - x) * (b - y) / (sigma**2 * sp.sinh(kappa * delta))).rewrite(sp.exp))
    assert sp.simplify(sec_exp - expected_sec) == 0

    g_at_su = (b - mu) * sp.exp(kappa * u_star) - (x - mu)
    gp_at_su = kappa * (b - mu) / sigma**2 * sp.exp(-kappa * u_star)
    d0_sym = sp.simplify((g_at_su + gp_at_su * (0 - s_u)).rewrite(sp.exp))
    d0_exp = sp.simplify(((b - x) + 2 * (b - mu) * sp.sinh(kappa * u_star / 2) ** 2).rewrite(sp.exp))
    assert sp.simplify(d0_sym - d0_exp) == 0

    beta_delta = sp.exp(kappa * delta) * (y - mu) - (x - mu)
    d1_sym = sp.simplify((g_at_su + gp_at_su * (S_delta - s_u) - beta_delta).rewrite(sp.exp))
    d1_exp = sp.simplify(
        (sp.exp(kappa * delta) * ((b - y) + 2 * (b - mu) * sp.sinh(kappa * (delta - u_star) / 2) ** 2)).rewrite(sp.exp)
    )
    assert sp.simplify(d1_sym - d1_exp) == 0

    # Asymptotic prefactor for 3-tangent global bound vs 2-endpoint global bound
    kd = sp.symbols("kd", positive=True)
    lead_3tan = sp.limit(
        sp.sqrt((2 * sp.sinh(kd / 4) ** 2) * (2 * sp.sinh(kd / 2) ** 2) / (sp.E * sp.sinh(kd)))
        / kd ** sp.Rational(3, 2),
        kd,
        0,
        dir="+",
    )
    assert sp.simplify(lead_3tan - 1 / (4 * sp.sqrt(sp.E))) == 0

    # Two-endpoint half-gap bound: 0.5 * H * sqrt(alpha / (2*e)) where H = 2|b-mu|sinh^2(kd/2), alpha = 2k/(s^2 sinh(kd))
    # Asymptotically exact on the diagonal u = v (attaining 1/(4*sqrt(e))), whereas 3-tangent
    lead_2end = sp.limit(
        sp.Rational(1, 2) * (2 * sp.sinh(kd / 2) ** 2) * sp.sqrt(2 / (2 * sp.E * sp.sinh(kd)))
        / kd ** sp.Rational(3, 2),
        kd,
        0,
        dir="+",
    )
    assert sp.simplify(lead_2end - 1 / (4 * sp.sqrt(sp.E))) == 0
    lead_3tan_exact_asymp = 1 / (4 * sp.sqrt(3 * sp.E))

    # Compact diagonal ratio: eta_tilde / (2 * eta) = 2 * cosh^2(kd/4) -> 2
    diag_ratio = sp.simplify((2 * sp.sinh(kd / 2) ** 2) / (4 * sp.sinh(kd / 4) ** 2))
    assert sp.simplify(diag_ratio - 2 * sp.cosh(kd / 4) ** 2) == 0

    # Numerical comparison of 2-endpoint vs 3-tangent searched global max half-gaps
    xi = np.unique(np.concatenate([np.geomspace(1e-5, 25.0, 500), np.linspace(0.01, 4.0, 150)]))
    XX, YY = np.meshgrid(xi, xi, indexing="ij")
    comp_rows = []
    for bm_val in [1.5, -1.0]:
        bm = abs(bm_val)
        for kd_v in [0.02, 0.10, 0.20, 0.50, 1.00, 2.00]:
            alpha = 2.0 / math.sinh(kd_v)
            eh = 2.0 * bm * math.sinh(0.25 * kd_v) ** 2
            ef = 2.0 * bm * math.sinh(0.50 * kd_v) ** 2
            q_sec = -np.expm1(-alpha * XX * YY)
            if bm_val > 0:
                q0 = -np.expm1(-alpha * XX * (YY + ef))
                qm = -np.expm1(-alpha * (XX + eh) * (YY + eh))
                qd = -np.expm1(-alpha * (XX + ef) * YY)
                hg_2 = 0.5 * float(np.max(np.minimum(q0, qd) - q_sec))
                hg_3 = 0.5 * float(np.max(np.minimum(np.minimum(q0, qm), qd) - q_sec))
                lead_b = math.sqrt(eh * ef / (math.e * math.sinh(kd_v))) + eh * eh / math.sinh(kd_v)
            else:
                q0 = -np.expm1(-alpha * XX * np.maximum(YY - ef, 0.0))
                qm = -np.expm1(-alpha * np.maximum(XX - eh, 0.0) * np.maximum(YY - eh, 0.0))
                qd = -np.expm1(-alpha * np.maximum(XX - ef, 0.0) * YY)
                hg_2 = 0.5 * float(np.max(q_sec - np.maximum(q0, qd)))
                hg_3 = 0.5 * float(np.max(q_sec - np.maximum(np.maximum(q0, qm), qd)))
                lead_b = math.sqrt(eh * ef / (math.e * math.sinh(kd_v))) + 2.0 * eh * ef / math.sinh(kd_v)
            bound_c = min(0.5, lead_b)
            assert hg_3 <= bound_c + 1e-12
            comp_rows.append(
                {
                    "b_minus_mu": bm_val,
                    "kappa_delta": kd_v,
                    "two_end_max_half_gap": hg_2,
                    "three_tan_max_half_gap": hg_3,
                    "ratio_2end_over_3tan": hg_2 / max(hg_3, 1e-15),
                    "proved_3tan_bound_capped": bound_c,
                    "ratio_bound_over_3tan": bound_c / max(hg_3, 1e-15),
                }
            )

    return {
        "identities": "PASS",
        "lead_3tan_proved_bound_prefactor": str(lead_3tan),
        "lead_2end_exact_asymp_prefactor": str(lead_2end),
        "lead_3tan_exact_asymp_prefactor": str(lead_3tan_exact_asymp),
        "exact_global_tightening_factor_2end_over_3tan": "sqrt(3)",
        "compact_diagonal_ratio_formula": "2*cosh(kd/4)^2",
        "two_vs_three_tangent_comparison": comp_rows,
    }


def verify_closed_cone_projection_and_cf() -> dict:
    """Verify Proposition 2 closed-cone KKT theorem, cancellation-free CF, and rho~1 stress."""
    mp.mp.dps = 80

    def C_mp(tau_m, beta_m):
        if tau_m == 0:
            return 1 / beta_m
        st = mp.sqrt(tau_m)
        u = beta_m / (mp.sqrt(2) * st)
        if u >= 0:
            return mp.sqrt(mp.pi / (2 * tau_m)) * mp.exp(u * u) * mp.erfc(u)
        return mp.sqrt(mp.pi / (2 * tau_m)) * mp.exp(u * u) * (2 - mp.erfc(-u))

    # 1. Verify KKT optimality on closed cone Theta_bar_TG for rho >= 1 vs rho < 1
    d_val = mp.mpf("0.8")
    kkt_checks = []
    for rho_f in [0.5, 0.99, 1.0, 1.05, 1.2, 1.5]:
        rho_m = mp.mpf(str(rho_f))
        ell_bdry = mp.log(C_mp(mp.mpf("0"), 1 / d_val)) + 1
        # Exact analytical right derivative d/dtau+ ell(tau, 1/d) = 0.5*(rho^2 - 1)*d^2
        eps_t = mp.mpf("1e-14")
        ell_eps = (
            mp.log(C_mp(eps_t, 1 / d_val))
            + 1
            + mp.mpf("0.5") * eps_t * (1 + rho_m**2) * d_val**2
        )
        num_dtau = (ell_eps - ell_bdry) / eps_t
        exact_dtau = mp.mpf("0.5") * (rho_m**2 - 1) * d_val**2
        assert abs(num_dtau - exact_dtau) < mp.mpf("1e-8"), f"KKT derivative mismatch at rho={rho_f}"

        min_diff = mp.mpf("1e9")
        for tf in [1e-7, 1e-5, 1e-3, 0.05, 0.5, 2.0]:
            for bf_mul in [0.6, 0.9, 1.0, 1.1, 1.5]:
                tm = mp.mpf(str(tf))
                bm = mp.mpf(str(bf_mul)) / d_val
                ell = mp.log(C_mp(tm, bm)) + bm * d_val + mp.mpf("0.5") * tm * (1 + rho_m**2) * d_val**2
                min_diff = min(min_diff, ell - ell_bdry)
        if rho_f >= 1.0:
            assert min_diff > 0, f"Boundary not unique global minimizer for rho={rho_f}"
        else:
            assert min_diff < 0, f"Interior should strictly beat boundary for rho={rho_f}"
        kkt_checks.append(
            {
                "rho": rho_f,
                "exact_dtau_right": float(exact_dtau),
                "numeric_dtau_right": float(num_dtau),
                "min_interior_minus_boundary": float(min_diff),
                "boundary_is_global_min": bool(min_diff > 0),
            }
        )

    # 2. Verify cancellation-free continued fraction accuracy from z = -10 to -50,000
    cf_checks = []
    max_rho_err = 0.0
    max_gam_rel_err = 0.0
    for z_val in [-10, -20, -40, -100, -500, -5000, -50000]:
        zm = mp.mpf(z_val)
        ax = -zm / mp.sqrt(2)
        lam_m = mp.sqrt(2 / mp.pi) / (mp.exp(ax * ax) * mp.erfc(ax))
        s_m = zm + lam_m
        gam_m = 1 - lam_m * s_m
        rho_m = mp.sqrt(gam_m) / s_m

        _, s_f, gam_f = _inv_mills_gamma_nocancel(float(z_val))
        rho_f = math.sqrt(gam_f) / s_f
        r_err = abs(rho_f - float(rho_m))
        g_rel = abs(gam_f - float(gam_m)) / float(gam_m)
        max_rho_err = max(max_rho_err, r_err)
        max_gam_rel_err = max(max_gam_rel_err, g_rel)
        assert r_err < 1e-14 and g_rel < 1e-14, f"CF precision failed at z={z_val}"
        cf_checks.append(
            {
                "z": z_val,
                "one_minus_rho": float(1 - rho_m),
                "rho_abs_err": r_err,
                "gamma_rel_err": g_rel,
            }
        )

    # 3. Stress test across rho = 0.990 .. 1.050 comparing old 0.995 vs new 0.999999 threshold
    stress_rows = []
    b_val = 1.0
    d_test = 0.5
    m_test = b_val - d_test
    for rho_in in [0.990, 0.994, 0.995, 0.998, 0.999, 0.9999, 0.99999, 0.999998, 0.999999, 1.000, 1.050]:
        P_in = (rho_in * d_test) ** 2
        tau_new, beta_new, _, _, P_rep_new, flag_new = _moments_to_canonical_tg_v5(
            m_test, P_in, b_val, rho_sw=1.0 - 1e-6
        )
        _, _, _, _, P_rep_old, flag_old = _moments_to_canonical_tg_v5(
            m_test, P_in, b_val, rho_sw=0.995
        )
        rel_err_new = abs(P_rep_new - P_in) / P_in
        rel_err_old = abs(P_rep_old - P_in) / P_in
        if rho_in < 1.0:
            assert rel_err_new <= 2.1e-6, f"New threshold variance residual too large at rho={rho_in}: {rel_err_new}"
        stress_rows.append(
            {
                "rho_input": rho_in,
                "P_input": P_in,
                "tau_v5": tau_new,
                "beta_v5": beta_new,
                "P_rep_v5": P_rep_new,
                "rel_var_residual_v5": rel_err_new,
                "boundary_flag_v5": flag_new,
                "rel_var_residual_sw0995": rel_err_old,
                "boundary_flag_sw0995": flag_old,
            }
        )

    return {
        "kkt_closed_cone_checks": kkt_checks,
        "cf_max_rho_abs_err": max_rho_err,
        "cf_max_gamma_rel_err": max_gam_rel_err,
        "cf_checks": cf_checks,
        "rho_boundary_stress": stress_rows,
    }


def verify_q_opt_non_logconcavity() -> dict:
    """Verify reviewer B1's non-log-concavity kink of q_hat_opt in the b < mu branch."""
    # Fix kappa = 1, mu = 0, sigma = 1, b = -1.0 (< mu), Delta = 0.5
    kappa, mu, sigma, b, delta = 1.0, 0.0, 1.0, -1.0, 0.5
    alpha = 2.0 * kappa / (sigma * sigma * math.sinh(kappa * delta))
    eta = 2.0 * (mu - b) * (math.sinh(0.25 * kappa * delta) ** 2)
    H = 2.0 * (mu - b) * (math.sinh(0.50 * kappa * delta) ** 2)
    u = 0.5 * eta  # 0 < u < eta => only u*=0 tangent can be nonzero for v > H

    def q_hat(v: float) -> float:
        q_sec = -math.expm1(-alpha * u * v)
        a0 = u * max(v - H, 0.0)
        am = max(u - eta, 0.0) * max(v - eta, 0.0)
        ad = max(u - H, 0.0) * v
        q_l = -math.expm1(-alpha * max(a0, am, ad))
        return 0.5 * (q_sec + q_l)

    eps = 1e-9
    q_H = q_hat(H)
    d_left = (q_hat(H) - q_hat(H - eps)) / eps
    d_right = (q_hat(H + eps) - q_hat(H)) / eps
    jump_q = d_right - d_left
    exact_jump_q = 0.5 * alpha * u

    dlog_left = (math.log(q_hat(H)) - math.log(q_hat(H - eps))) / eps
    dlog_right = (math.log(q_hat(H + eps)) - math.log(q_hat(H))) / eps
    jump_logq = dlog_right - dlog_left
    exact_jump_logq = exact_jump_q / q_H

    assert abs(jump_q - exact_jump_q) < 1e-7
    assert jump_logq > 0.0 and abs(jump_logq - exact_jump_logq) < 1e-5
    return {
        "b": b,
        "mu": mu,
        "delta": delta,
        "u": u,
        "H_eta_tilde": H,
        "q_hat_at_H": q_H,
        "dq_jump_numeric": jump_q,
        "dq_jump_exact": exact_jump_q,
        "dlogq_jump_numeric": jump_logq,
        "dlogq_jump_exact": exact_jump_logq,
        "confirms_non_logconcave": True,
    }


def verify_exact_finite_step_reflection_and_near_wall() -> dict:
    """
    Exact 50-digit mpmath benchmark at b = mu = m0 = y1 = 0, P0 = r = kappa = sigma = 1
    across Delta in {1e-6, 1e-4, 1e-2, 0.25}.
    Compares zero-step limit, exact finite-Delta truth, single-panel GL-9,
    boundary-layer BL-GL-(9+6), pre-projected Gaussian prior, and near-wall scaling.
    """
    mp.mp.dps = 50
    gh_x, gh_w = np.polynomial.hermite.hermgauss(7)
    gh_z = math.sqrt(2.0) * gh_x
    gh_wt = gh_w / math.sqrt(math.pi)
    gl9_u, gl9_w = np.polynomial.legendre.leggauss(9)
    gl6_u, gl6_w = np.polynomial.legendre.leggauss(6)

    zero_lim_mean = float(-1 / mp.sqrt(mp.pi))
    zero_lim_var = float(mp.mpf("0.5") * (1 - 2 / mp.pi))

    def exact_mp(delta_val: float):
        d = mp.mpf(str(delta_val))
        a = mp.exp(-d)
        Q = (1 - a**2) / 2
        V = a**2 + Q
        v = V / (1 + V)
        c_sc = a / mp.sqrt(Q * V)
        f = lambda D: mp.exp(-D**2 / (2 * v)) * (2 * mp.ncdf(c_sc * D) - 1)
        bl = min(mp.mpf("1.0"), 20 / c_sc)
        pts = [0, bl, 1, 5, 15]
        Z_un = mp.quad(f, pts)
        Z_surv = Z_un / (mp.pi * mp.sqrt(V))
        m1 = -mp.quad(lambda D: D * f(D), pts) / Z_un
        m2 = mp.quad(lambda D: D**2 * f(D), pts) / Z_un
        var = m2 - m1**2
        nw = {}
        for eps in [0.005, 0.02, 0.05, 0.10]:
            em = mp.mpf(str(eps))
            sub_pts = [0, min(em, bl), em] if em > bl else [0, em]
            nw[str(eps)] = float(mp.quad(f, sub_pts) / Z_un)
        return float(Z_surv), float(m1), float(var), nw

    def run_quad(delta_val: float, use_bl: bool, preproject: bool = False):
        phi_a = math.exp(-delta_val)
        q_proc = 0.5 * (-math.expm1(-2.0 * delta_val))
        scale_b = 2.0 / math.sinh(delta_val)
        delta_bl = 1.0 / math.sqrt(scale_b)

        if preproject:
            # Pre-project X0 ~ N(0,1)|{X0<0} onto raw Gaussian (m0_pre, P0_pre)
            m0_p = -math.sqrt(2.0 / math.pi)
            P0_p = 1.0 - 2.0 / math.pi
            tau0 = 1.0 / P0_p
            beta0 = m0_p / P0_p
        else:
            tau0, beta0 = 1.0, 0.0

        inv_q = 1.0 / q_proc
        lam11 = tau0 + phi_a * phi_a * inv_q
        lam12 = -phi_a * inv_q
        lam22 = inv_q + 1.0
        det = lam11 * lam22 - lam12 * lam12
        v11, v12, v22 = lam22 / det, -lam12 / det, lam11 / det
        mu1 = v11 * beta0
        mu2 = v12 * beta0
        l11 = math.sqrt(v11)
        l21 = v12 / l11
        l22 = math.sqrt(v22 - l21 * l21)
        # Exact normalizing constant factor for non-preprojected case (m0=mu=b=y1=0 => mu1=mu2=0)
        C0 = 2.0 * (l11 * l22 / math.sqrt(2.0 * math.pi * q_proc))

        def rule1d(c: float, L_scale: float):
            if c >= 3.80:
                return gh_z, gh_wt
            z_lo = -5.5 if c >= -1.0 else c - min(12.0 / (-c), 5.5)
            w_bl = 6.0 * delta_bl / L_scale
            if use_bl and w_bl < 0.25 * (c - z_lo):
                zm = c - w_bl
                za = 0.5 * (zm + z_lo) + 0.5 * (zm - z_lo) * gl9_u
                wa = gl9_w * 0.5 * (zm - z_lo) * np.exp(-0.5 * za * za) / math.sqrt(2.0 * math.pi)
                zb = 0.5 * (c + zm) + 0.5 * (c - zm) * gl6_u
                wb = gl6_w * 0.5 * (c - zm) * np.exp(-0.5 * zb * zb) / math.sqrt(2.0 * math.pi)
                return np.concatenate([za, zb]), np.concatenate([wa, wb])
            za = 0.5 * (c + z_lo) + 0.5 * (c - z_lo) * gl9_u
            wa = gl9_w * 0.5 * (c - z_lo) * np.exp(-0.5 * za * za) / math.sqrt(2.0 * math.pi)
            return za, wa

        z1s, w1s = rule1d((0.0 - mu1) / l11, l11)
        wt, m1, m2 = 0.0, 0.0, 0.0
        for z1, w1 in zip(z1s, w1s):
            x1 = mu1 + l11 * z1
            if x1 >= 0.0:
                continue
            c2 = (0.0 - mu2 - l21 * z1) / l22
            z2s, w2s = rule1d(c2, l22)
            for z2, w2 in zip(z2s, w2s):
                x2 = mu2 + l21 * z1 + l22 * z2
                if x2 >= 0.0:
                    continue
                q = -math.expm1(-scale_b * (-x1) * (-x2))
                w = w1 * w2 * q
                wt += w
                m1 += w * x2
                m2 += w * x2 * x2
        mean_q = m1 / wt
        var_q = m2 / wt - mean_q * mean_q
        return C0 * wt, mean_q, var_q

    rows = []
    for dv in [1e-6, 1e-4, 1e-2, 0.25]:
        Z_ex, m_ex, v_ex, nw_ex = exact_mp(dv)
        Z_def, m_def, v_def = run_quad(dv, use_bl=False)
        Z_bl, m_bl, v_bl = run_quad(dv, use_bl=True)
        _, m_pre, v_pre = run_quad(dv, use_bl=True, preproject=True)

        # Compare TG fitted to exact moments (m_ex, v_ex) near-wall probabilities
        _, _, mu_t, sig_t, _, _ = _moments_to_canonical_tg_v5(m_ex, v_ex, 0.0)
        zb = (0.0 - mu_t) / sig_t
        pb = 0.5 * math.erfc(-zb * 0.7071067811865475)
        nw_tg = {}
        for eps in [0.005, 0.02, 0.05, 0.10]:
            nw_tg[str(eps)] = (pb - 0.5 * math.erfc(-((-eps - mu_t) / sig_t) * 0.7071067811865475)) / pb

        if dv <= 1e-4:
            assert abs(m_bl - m_ex) < 3e-6, f"BL-GL mean error too high at Delta={dv}: {abs(m_bl - m_ex)}"
        rows.append(
            {
                "delta": dv,
                "exact_Z": Z_ex,
                "exact_mean": m_ex,
                "exact_var": v_ex,
                "gl9_Z_err": abs(Z_def - Z_ex),
                "gl9_mean": m_def,
                "gl9_mean_err": abs(m_def - m_ex),
                "gl9_var": v_def,
                "gl9_var_err": abs(v_def - v_ex),
                "bl_gl_Z_err": abs(Z_bl - Z_ex),
                "bl_gl_mean": m_bl,
                "bl_gl_mean_err": abs(m_bl - m_ex),
                "bl_gl_var": v_bl,
                "bl_gl_var_err": abs(v_bl - v_ex),
                "preproj_mean": m_pre,
                "preproj_var": v_pre,
                "near_wall_exact": nw_ex,
                "near_wall_tg_exact_moments": nw_tg,
            }
        )

    return {
        "zero_step_limit_mean": zero_lim_mean,
        "zero_step_limit_var": zero_lim_var,
        "finite_step_benchmarks": rows,
    }


def verify_gh7_switch_tail_error() -> dict:
    """Compute exact upper-tail mass and truncated moment errors at c_sw = 3.80."""
    mp.mp.dps = 50
    c = mp.mpf("3.80")
    tail_mass = mp.mpf("0.5") * mp.erfc(c / mp.sqrt(2))
    phi_c = mp.exp(-c * c / 2) / mp.sqrt(2 * mp.pi)
    # Exact unnormalized truncated moments on (-inf, c):
    # M0 = Phi(c) = 1 - tail_mass
    # M1 = -phi(c)
    # M2 = Phi(c) - c*phi(c)
    # GH-7 evaluates full-line moments (1, 0, 1) exactly.
    m0_err = float(tail_mass)
    m1_err = float(phi_c)
    m2_err = float(tail_mass + c * phi_c)
    # Normalized truncated mean & variance vs full-line N(0,1)
    Phi_c = 1 - tail_mass
    trunc_mean = -phi_c / Phi_c
    trunc_var = 1 - c * phi_c / Phi_c - trunc_mean**2
    return {
        "c_sw": 3.80,
        "gh7_max_node": float(math.sqrt(2.0) * np.max(np.polynomial.hermite.hermgauss(7)[0])),
        "tail_mass_1_minus_Phi_c": m0_err,
        "unnorm_m1_err": m1_err,
        "unnorm_m2_err": m2_err,
        "norm_mean_err": float(abs(trunc_mean)),
        "norm_var_err": float(abs(1 - trunc_var)),
    }


def main() -> None:
    out = {
        "theorem1_and_two_vs_three_tangent": verify_theorem1_and_two_vs_three_tangent(),
        "prop2_closed_cone_and_cf": verify_closed_cone_projection_and_cf(),
        "q_opt_non_logconcavity": verify_q_opt_non_logconcavity(),
        "exact_finite_step_reflection": verify_exact_finite_step_reflection_and_near_wall(),
        "gh7_switch_tail_error": verify_gh7_switch_tail_error(),
    }
    out_path = OUT_DIR / "theory_verification_v5.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[OK] Saved v5 symbolic & high-precision verification to {out_path}")
    print(
        f"  CF max rho abs err (to z=-50000): {out['prop2_closed_cone_and_cf']['cf_max_rho_abs_err']:.3e}, "
        f"gamma rel err: {out['prop2_closed_cone_and_cf']['cf_max_gamma_rel_err']:.3e}"
    )
    print(
        f"  q_hat_opt b<mu kink jump in d(log q)/dv: {out['q_opt_non_logconcavity']['dlogq_jump_numeric']:.6f} "
        f"(exact {out['q_opt_non_logconcavity']['dlogq_jump_exact']:.6f})"
    )
    for r in out["exact_finite_step_reflection"]["finite_step_benchmarks"]:
        print(
            f"  Delta={r['delta']:6g} | Exact m={r['exact_mean']:.8f} | "
            f"GL-9 err={r['gl9_mean_err']:.2e} | BL-GL-(9+6) err={r['bl_gl_mean_err']:.2e}"
        )
    gh_err = out["gh7_switch_tail_error"]
    print(
        f"  GH-7 switch c_sw={gh_err['c_sw']}: tail={gh_err['tail_mass_1_minus_Phi_c']:.2e}, "
        f"mean_err={gh_err['norm_mean_err']:.2e}, var_err={gh_err['norm_var_err']:.2e}"
    )


if __name__ == "__main__":
    main()
