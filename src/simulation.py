"""Simulate killed OU trajectories and evaluate filters, bridge bounds and computational costs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Tuple

import mpmath as mp
import numba as nb
import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.optimize import minimize


OUT_DIR = Path("results")
RHO_BOUNDARY_SW = 1.0 - 1e-6


# ==============================================================================
# 1. Unified Theorem 1 Bridge Kernel (All b in R) + BNR-Volterra + RB-MC
# ==============================================================================


@nb.njit(cache=True, fastmath=False)
def bridge_crossing_bounds_scalar(
    x: float,
    y: float,
    b: float,
    kappa: float,
    mu: float,
    sigma: float,
    delta: float,
) -> Tuple[float, float, float, float, float, float]:
    """
    Unified Theorem 1 two-sided bounds for ALL b in R (b > mu, b = mu, b < mu).
    Returns (q_low, q_high, q_mid_opt, p_low_opt, p_high, p_mid_opt).
    """
    if x >= b or y >= b:
        return 0.0, 0.0, 0.0, 1.0, 1.0, 1.0
    dx = b - x
    dy = b - y
    kd = kappa * delta
    if kd <= 1e-8:
        scale = 2.0 / (sigma * sigma * delta)
        arg_sec = scale * dx * dy
        p_sec = math.exp(-arg_sec)
        q_sec = -math.expm1(-arg_sec)
        return q_sec, q_sec, q_sec, p_sec, p_sec, p_sec

    scale = 2.0 * kappa / (sigma * sigma * math.sinh(kd))
    arg_sec = scale * dx * dy
    p_sec = math.exp(-arg_sec)
    q_sec = -math.expm1(-arg_sec)

    bm = b - mu
    if abs(bm) < 1e-14:
        return q_sec, q_sec, q_sec, p_sec, p_sec, p_sec

    sh_half = math.sinh(0.25 * kd)
    sh_full = math.sinh(0.50 * kd)
    eta_half = 2.0 * abs(bm) * sh_half * sh_half
    eta_full = 2.0 * abs(bm) * sh_full * sh_full

    if bm > 0.0:
        a0 = dx * (dy + eta_full)
        am = (dx + eta_half) * (dy + eta_half)
        ad = (dx + eta_full) * dy
        a_min = a0
        if am < a_min:
            a_min = am
        if ad < a_min:
            a_min = ad
        arg_tan = scale * a_min
        p_low = math.exp(-arg_tan)
        q_high = -math.expm1(-arg_tan)
        q_low = q_sec
        p_high = p_sec
    else:
        dy_f = dy - eta_full if dy > eta_full else 0.0
        dx_f = dx - eta_full if dx > eta_full else 0.0
        dx_h = dx - eta_half if dx > eta_half else 0.0
        dy_h = dy - eta_half if dy > eta_half else 0.0
        a0 = dx * dy_f
        am = dx_h * dy_h
        ad = dx_f * dy
        a_max = a0
        if am > a_max:
            a_max = am
        if ad > a_max:
            a_max = ad
        arg_tan = scale * a_max
        p_high = math.exp(-arg_tan)
        q_low = -math.expm1(-arg_tan)
        q_high = q_sec
        p_low = p_sec

    return q_low, q_high, 0.5 * (q_low + q_high), p_low, p_high, 0.5 * (p_low + p_high)


@nb.njit(cache=True, fastmath=False)
def _eval_bridge_kernel_mode(
    x: float,
    y: float,
    b: float,
    scale: float,
    eta_half: float,
    eta_full: float,
    sign_bm: int,
    kmode: int,
) -> float:
    """
    Bridge survival kernel selector for paired kernel ablation:
      0: NoBridge (q === 1)
      1: Secant chord (q_sec)
      2: Three-tangent midpoint (q_hat_opt)
      3: Lower envelope (q_L)
      4: Upper envelope (q_U)
      5: Single-midpoint-tangent midpoint (0.5 * (q_sec + q_tan_{Delta/2}))
    """
    if x >= b or y >= b:
        return 0.0
    if kmode == 0:
        return 1.0
    dx = b - x
    dy = b - y
    q_sec = -math.expm1(-scale * dx * dy)
    if kmode == 1 or sign_bm == 0:
        return q_sec
    if sign_bm > 0:
        a0 = dx * (dy + eta_full)
        am = (dx + eta_half) * (dy + eta_half)
        ad = (dx + eta_full) * dy
        if kmode == 5:
            return 0.5 * (q_sec + (-math.expm1(-scale * am)))
        a_min = a0
        if am < a_min:
            a_min = am
        if ad < a_min:
            a_min = ad
        q_u = -math.expm1(-scale * a_min)
        if kmode == 3:
            return q_sec
        if kmode == 4:
            return q_u
        return 0.5 * (q_sec + q_u)
    else:
        dy_f = dy - eta_full if dy > eta_full else 0.0
        dx_f = dx - eta_full if dx > eta_full else 0.0
        dx_h = dx - eta_half if dx > eta_half else 0.0
        dy_h = dy - eta_half if dy > eta_half else 0.0
        a0 = dx * dy_f
        am = dx_h * dy_h
        ad = dx_f * dy
        if kmode == 5:
            return 0.5 * (q_sec + (-math.expm1(-scale * am)))
        a_max = a0
        if am > a_max:
            a_max = am
        if ad > a_max:
            a_max = ad
        q_l = -math.expm1(-scale * a_max)
        if kmode == 3:
            return q_l
        if kmode == 4:
            return q_sec
        return 0.5 * (q_l + q_sec)


@nb.njit(cache=True, fastmath=False)
def bnr_volterra_bridge_crossing_nb(
    x: float,
    y: float,
    b: float,
    kappa: float,
    mu: float,
    sigma: float,
    delta: float,
    M: int = 1600,
) -> float:
    """Non-singular BNR second-kind Volterra solver in the martingale clock s(u)."""
    if x >= b or y >= b:
        return 1.0
    kd = kappa * delta
    if kd <= 1e-8:
        return math.exp(-2.0 * (b - x) * (b - y) / (sigma * sigma * delta))

    s = np.empty(M + 1, dtype=np.float64)
    g = np.empty(M + 1, dtype=np.float64)
    gp = np.empty(M + 1, dtype=np.float64)
    for i in range(M + 1):
        theta = i / M
        u = delta * (math.sin(0.5 * math.pi * theta) ** 2)
        ek = math.exp(kappa * u)
        s[i] = (sigma * sigma / (2.0 * kappa)) * math.expm1(2.0 * kappa * u)
        g[i] = (b - mu) * ek - (x - mu)
        gp[i] = (kappa * (b - mu) / (sigma * sigma)) / ek

    S = s[M]
    beta = math.exp(kd) * (y - mu) - (x - mu)
    w = np.empty(M + 1, dtype=np.float64)
    w[0] = 0.5 * (s[1] - s[0])
    for i in range(1, M):
        w[i] = 0.5 * (s[i + 1] - s[i - 1])
    w[M] = 0.5 * (s[M] - s[M - 1])

    inv_sqrt_2pi = 0.3989422804014327
    psi = np.zeros(M + 1, dtype=np.float64)
    for i in range(1, M + 1):
        si = s[i]
        gi = g[i]
        gpi = gp[i]
        arg0 = -0.5 * gi * gi / si
        rhs = (gi / si - gpi) * (inv_sqrt_2pi / math.sqrt(si)) * math.exp(arg0) if arg0 > -740.0 else 0.0
        acc = 0.0
        for j in range(1, i):
            dt = si - s[j]
            dg = gi - g[j]
            arg = -0.5 * dg * dg / dt
            if arg > -740.0:
                k_val = (dg / dt - gpi) * (inv_sqrt_2pi / math.sqrt(dt)) * math.exp(arg)
                acc += k_val * w[j] * psi[j]
        psi[i] = rhs - acc

    p_cross = 0.0
    for i in range(1, M):
        if psi[i] == 0.0:
            continue
        rem = S - s[i]
        dg_end = beta - g[i]
        log_ratio = 0.5 * math.log(S / rem) - 0.5 * (dg_end * dg_end) / rem + 0.5 * (beta * beta) / S
        if log_ratio > -740.0:
            p_cross += w[i] * psi[i] * math.exp(log_ratio)
    return p_cross


@nb.njit(cache=True, fastmath=False)
def rao_blackwell_bridge_mc_nb(
    x: float,
    y: float,
    b: float,
    kappa: float,
    mu: float,
    sigma: float,
    delta: float,
    n_paths: int = 400_000,
    n_sub: int = 200,
    seed: int = 2026,
) -> Tuple[float, float, int]:
    """Rao-Blackwellized pinned Brownian-bridge MC on a uniform physical-time grid."""
    if x >= b or y >= b:
        return 1.0, 0.0, n_paths
    np.random.seed(seed)
    kd = kappa * delta
    if kd <= 1e-8:
        return math.exp(-2.0 * (b - x) * (b - y) / (sigma * sigma * delta)), 0.0, 0

    s_grid = np.empty(n_sub + 1, dtype=np.float64)
    g_grid = np.empty(n_sub + 1, dtype=np.float64)
    for m in range(n_sub + 1):
        um = (m * delta) / n_sub
        ek_u = math.exp(kappa * um)
        s_grid[m] = (sigma * sigma / (2.0 * kappa)) * math.expm1(2.0 * kappa * um)
        g_grid[m] = (b - mu) * ek_u - (x - mu)
    S_tot = s_grid[n_sub]
    B_end = math.exp(kd) * (y - mu) - (x - mu)

    ds_arr = np.empty(n_sub, dtype=np.float64)
    frac_arr = np.empty(n_sub, dtype=np.float64)
    std_arr = np.empty(n_sub, dtype=np.float64)
    for m in range(n_sub):
        ds_m = s_grid[m + 1] - s_grid[m]
        rem_s = S_tot - s_grid[m]
        rem_next = S_tot - s_grid[m + 1]
        ds_arr[m] = ds_m
        frac_arr[m] = ds_m / rem_s
        std_arr[m] = math.sqrt(max(ds_m * rem_next / rem_s, 0.0))

    acc_sum = 0.0
    acc_sq = 0.0
    knot_hits = 0
    for _ in range(n_paths):
        b_curr = 0.0
        log_surv = 0.0
        hit = False
        for m in range(n_sub):
            if m == n_sub - 1:
                b_next = B_end
            else:
                mean_next = b_curr + (B_end - b_curr) * frac_arr[m]
                b_next = mean_next + std_arr[m] * np.random.randn()
            d0 = g_grid[m] - b_curr
            d1 = g_grid[m + 1] - b_next
            if d0 <= 0.0 or d1 <= 0.0:
                hit = True
                break
            e_hit = math.exp(-2.0 * d0 * d1 / ds_arr[m])
            if e_hit >= 1.0:
                hit = True
                break
            log_surv += math.log1p(-e_hit)
            b_curr = b_next
        if hit:
            p_path = 1.0
            knot_hits += 1
        else:
            p_path = -math.expm1(log_surv)
        acc_sum += p_path
        acc_sq += p_path * p_path

    mean_p = acc_sum / n_paths
    var_p = max(acc_sq / n_paths - mean_p * mean_p, 0.0)
    return mean_p, math.sqrt(var_p / n_paths), knot_hits


# ==============================================================================
# 2. Normal Utilities, Cancellation-Free Closed-Cone F_TG_bar Inversion, CRPS
# ==============================================================================


@nb.njit(cache=True, fastmath=False)
def _norm_pdf(x: float) -> float:
    return 0.3989422804014327 * math.exp(-0.5 * x * x)


@nb.njit(cache=True, fastmath=False)
def _norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x * 0.7071067811865475)


@nb.njit(cache=True, fastmath=False)
def _norm_ppf(p: float) -> float:
    if p <= 1e-300:
        return -37.0
    if p >= 1.0 - 1e-16:
        return 8.2
    a1 = -3.969683028665376e01
    a2 = 2.209460984245205e02
    a3 = -2.759285104469687e02
    a4 = 1.383577518672690e02
    a5 = -3.066479806614716e01
    a6 = 2.506628277459239e00

    b1 = -5.447609879822406e01
    b2 = 1.615858368580409e02
    b3 = -1.556989798598866e02
    b4 = 6.680131188771972e01
    b5 = -1.328068155288572e01

    c1 = -7.784894002430293e-03
    c2 = -3.223964580411365e-01
    c3 = -2.400758277161838e00
    c4 = -2.549732539343734e00
    c5 = 4.374664141464968e00
    c6 = 2.938163982698783e00

    d1 = 7.784695709041462e-03
    d2 = 3.224671290700398e-01
    d3 = 2.445134137142996e00
    d4 = 3.754408661907416e00

    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / (
            (((d1 * q + d2) * q + d3) * q + d4) * q + 1.0
        )
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        return (
            (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6)
            * q
            / (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0)
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / (
            (((d1 * q + d2) * q + d3) * q + d4) * q + 1.0
        )


@nb.njit(cache=True, fastmath=False)
def _inv_mills_s_gamma(z: float) -> Tuple[float, float, float]:
    """
    Cancellation-free evaluation of (lam(z), s(z) = z + lam(z), gamma(z) = 1 - lam(z)*s(z))
    via exact 30-term Laplace continued-fraction identities for z <= -6.5:
      lam = a + 1/cf1,  s = 1/cf1,  gamma = (2/cf2 - 1/cf1)/cf1.
    Accurate to ~1e-16 down to z = -50,000.
    """
    if z > -6.5:
        cdf_z = _norm_cdf(z)
        if cdf_z < 1e-300:
            cdf_z = 1e-300
        lam = _norm_pdf(z) / cdf_z
        s = z + lam
        gam = 1.0 - lam * s
        if gam < 1e-16:
            gam = 1e-16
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
    if gam < 1e-300:
        gam = 1e-300
    return lam, s, gam


@nb.njit(cache=True, fastmath=False)
def truncated_normal_moments(mu: float, var: float, b: float) -> Tuple[float, float]:
    sd = math.sqrt(max(var, 1e-16))
    z = (b - mu) / sd
    lam, _, gam = _inv_mills_s_gamma(z)
    m = mu - sd * lam
    if m >= b - 1e-12:
        m = b - 1e-12
    v = max(var * gam, 1e-14)
    return m, v


@nb.njit(cache=True, fastmath=False)
def moments_to_canonical_tg(
    m: float, P: float, b: float
) -> Tuple[float, float, float, float, float, int, float]:
    """
    Exact closed-cone cross-entropy projection onto Theta_bar_TG (Proposition 2):
      - 0 < rho < 1 - 1e-6: interior exact two-moment match (tau > 0)
      - rho >= 1 - 1e-6: exponential boundary ray (tau = 0, beta = 1/(b - m));
        for rho >= 1 this is the unique exact KKT global cross-entropy minimizer;
        for 1 - 1e-6 <= rho < 1 the relative represented-variance difference is < 2e-6.
    Returns (tau, beta, mu_t, sig_t, P_rep, boundary_flag, rho).
    """
    d = b - m
    if d < 1e-12:
        d = 1e-12
    sd = math.sqrt(max(P, 1e-16))
    rho = sd / d

    if rho <= 0.10:
        tau = 1.0 / max(P, 1e-16)
        beta = (m - b) * tau
        return tau, beta, m, sd, P, 0, rho

    if rho >= RHO_BOUNDARY_SW:
        return 0.0, 1.0 / d, b + 1e6 * d, 1e3 * d, d * d, 1, rho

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

    for _ in range(56):
        _, s, gam = _inv_mills_s_gamma(z)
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

    _, s, gam = _inv_mills_s_gamma(z)
    sig_t = d / max(s, 1e-30)
    tau = 1.0 / max(sig_t * sig_t, 1e-30)
    beta = -z / max(sig_t, 1e-15)
    mu_t = b - z * sig_t
    P_rep = sig_t * sig_t * gam
    return tau, beta, mu_t, sig_t, P_rep, 0, rho


@nb.njit(cache=True, fastmath=False)
def tg_cdf_scalar(x: float, mu_t: float, sig_t: float, b: float, beta_exp: float, exp_flag: int) -> float:
    if x >= b:
        return 1.0
    if exp_flag == 1:
        return math.exp(beta_exp * (x - b))
    s = max(sig_t, 1e-9)
    zb = (b - mu_t) / s
    zx = (x - mu_t) / s
    if zb > 7.5:
        return _norm_cdf(zx)
    if zb < -10.0:
        rate = -zb / s
        return math.exp(rate * (x - b))
    pb = _norm_cdf(zb)
    if pb < 1e-300:
        return 0.0
    return _norm_cdf(zx) / pb


@nb.njit(cache=True, fastmath=False)
def tg_quantile_scalar(u: float, mu_t: float, sig_t: float, b: float, beta_exp: float, exp_flag: int) -> float:
    if exp_flag == 1:
        return b + math.log(max(u, 1e-15)) / max(beta_exp, 1e-12)
    s = max(sig_t, 1e-9)
    zb = (b - mu_t) / s
    if zb > 7.5:
        q = mu_t + s * _norm_ppf(u)
        return q if q < b else b - 1e-12
    if zb < -10.0:
        rate = -zb / s
        return b + math.log(max(u, 1e-15)) / max(rate, 1e-12)
    pb = _norm_cdf(zb)
    q = mu_t + s * _norm_ppf(max(u * pb, 1e-15))
    return q if q < b else b - 1e-12


@nb.njit(cache=True, fastmath=False)
def gaussian_crps_scalar(m: float, sd: float, x_true: float) -> float:
    s = max(sd, 1e-9)
    z = (x_true - m) / s
    return s * (z * (2.0 * _norm_cdf(z) - 1.0) + 2.0 * _norm_pdf(z) - 0.5641895835477563)


@nb.njit(cache=True, fastmath=False)
def exp_upper_crps_scalar(b: float, rate: float, x_true: float) -> float:
    lam = max(rate, 1e-12)
    if x_true <= b:
        d = b - x_true
        return d + (2.0 * math.exp(-lam * d) - 1.5) / lam
    return (x_true - b) + 0.5 / lam


@nb.njit(cache=True, fastmath=False)
def upper_trunc_normal_crps_scalar(mu: float, sig: float, b: float, x_true: float) -> float:
    """
    Exact closed-form CRPS for X ~ N(mu, sig^2) truncated above at b.
    Uses direct Phi/phi evaluation for beta > -6.5 and the exact underflow-free
    Mills-ratio identity for -25.0 <= beta <= -6.5 (Gaussian limit for beta > 7.5,
    exponential limit only for beta < -25.0).
    """
    s = max(sig, 1e-9)
    beta = (b - mu) / s
    if beta > 7.5:
        return gaussian_crps_scalar(mu, s, x_true)
    if beta < -25.0:
        return exp_upper_crps_scalar(b, -beta / s, x_true)

    z = (x_true - mu) / s
    inv_sqrt_pi = 0.5641895835477563
    sqrt2 = 1.4142135623730951

    if beta > -6.5:
        pb = _norm_cdf(beta)
        if pb < 1e-300:
            return exp_upper_crps_scalar(b, -beta / s, x_true)
        phb = _norm_pdf(beta)
        i1_b = beta * pb + phb
        i2_b = beta * pb * pb + 2.0 * phb * pb - inv_sqrt_pi * _norm_cdf(sqrt2 * beta)
        term_spread = i2_b / (pb * pb)
        if z < beta:
            i1_z = z * _norm_cdf(z) + _norm_pdf(z)
            crps_std = term_spread + (beta - z) - 2.0 * (i1_b - i1_z) / pb
        else:
            crps_std = term_spread + (z - beta)
        return s * crps_std

    # Exact underflow-free Mills-ratio branch for -25.0 <= beta <= -6.5
    lam_b, s_b, _ = _inv_mills_s_gamma(beta)
    lam_b2, _, _ = _inv_mills_s_gamma(sqrt2 * beta)
    term_spread = beta + 2.0 * lam_b - sqrt2 * (lam_b * lam_b) / lam_b2
    if z < beta:
        lam_z, s_z, _ = _inv_mills_s_gamma(z)
        ratio_cdf = (lam_b / lam_z) * math.exp(-0.5 * (z * z - beta * beta))
        crps_std = term_spread + (beta - z) - 2.0 * (s_b - ratio_cdf * s_z)
    else:
        crps_std = term_spread + (z - beta)
    return s * crps_std


@nb.njit(cache=True, fastmath=False)
def discrete_weighted_crps_nb(xs: np.ndarray, ws: np.ndarray, n: int, x_true: float) -> float:
    if n <= 0:
        return 0.0
    if n == 1:
        return abs(xs[0] - x_true)
    idx = np.arange(n)
    for i in range(1, n):
        key = idx[i]
        xk = xs[key]
        j = i - 1
        while j >= 0 and xs[idx[j]] > xk:
            idx[j + 1] = idx[j]
            j -= 1
        idx[j + 1] = key
    cdf = 0.0
    crps = 0.0
    x0 = xs[idx[0]]
    if x_true < x0:
        crps += x0 - x_true
    for i in range(n - 1):
        xi = xs[idx[i]]
        xnext = xs[idx[i + 1]]
        cdf += ws[idx[i]]
        if xnext <= x_true:
            crps += (xnext - xi) * cdf * cdf
        elif xi >= x_true:
            d1 = cdf - 1.0
            crps += (xnext - xi) * d1 * d1
        else:
            d1 = cdf - 1.0
            crps += (x_true - xi) * cdf * cdf + (xnext - x_true) * d1 * d1
    xlast = xs[idx[n - 1]]
    if x_true > xlast:
        crps += x_true - xlast
    return crps


@nb.njit(cache=True, fastmath=False)
def discrete_weighted_quantile_nb(xs: np.ndarray, ws: np.ndarray, n: int, u_q: float) -> float:
    if n <= 0:
        return 0.0
    if n == 1:
        return xs[0]
    idx = np.arange(n)
    for i in range(1, n):
        key = idx[i]
        xk = xs[key]
        j = i - 1
        while j >= 0 and xs[idx[j]] > xk:
            idx[j + 1] = idx[j]
            j -= 1
        idx[j + 1] = key
    acc = 0.0
    for i in range(n):
        acc += ws[idx[i]]
        if acc >= u_q:
            return xs[idx[i]]
    return xs[idx[n - 1]]


@nb.njit(cache=True, fastmath=False)
def grid_cdf_crps_nb(x_grid: np.ndarray, weights: np.ndarray, x_true: float) -> float:
    M = x_grid.shape[0]
    acc = 0.0
    if x_true < x_grid[0]:
        acc += x_grid[0] - x_true
    cdf = 0.0
    for i in range(M - 1):
        cdf += weights[i]
        x0 = x_grid[i]
        x1 = x_grid[i + 1]
        if x_true <= x0:
            d1 = cdf - 1.0
            acc += (x1 - x0) * d1 * d1
        elif x_true >= x1:
            acc += (x1 - x0) * cdf * cdf
        else:
            d1 = cdf - 1.0
            acc += (x_true - x0) * cdf * cdf + (x1 - x_true) * d1 * d1
    if x_true > x_grid[M - 1]:
        acc += x_true - x_grid[M - 1]
    return acc


@nb.njit(cache=True, fastmath=False)
def grid_quantile_nb(x_grid: np.ndarray, weights: np.ndarray, u_q: float) -> float:
    M = x_grid.shape[0]
    acc = 0.0
    for i in range(M):
        prev = acc
        acc += weights[i]
        if acc >= u_q:
            if i == 0 or acc <= prev + 1e-15:
                return x_grid[i]
            frac = (u_q - prev) / (acc - prev)
            return x_grid[i - 1] + frac * (x_grid[i] - x_grid[i - 1])
    return x_grid[M - 1]


# ==============================================================================
# 3. PDE Solvers: Exact expm Grid-Reference & O(M) Tridiagonal Crank-Nicolson
# ==============================================================================


def build_fp_pde_operator(
    x_min: float,
    b: float,
    M: int,
    kappa: float,
    mu: float,
    sigma: float,
) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, bool]:
    """
    Build second-order conservative finite-volume Fokker-Planck generator L on [x_min, b]
    with homogeneous Dirichlet BCs p(t, b) = 0, p(t, x_min) = 0.
    Returns (x_grid, h, L_sub, L_diag, L_sup, used_upwind).
    """
    h = (b - x_min) / (M + 1)
    x_grid = x_min + h * np.arange(1, M + 1, dtype=np.float64)
    D = 0.5 * sigma * sigma
    L_diag = np.zeros(M, dtype=np.float64)
    L_sub = np.zeros(M - 1, dtype=np.float64)
    L_sup = np.zeros(M - 1, dtype=np.float64)
    for j in range(M):
        xp = x_grid[j] + 0.5 * h
        xm = x_grid[j] - 0.5 * h
        vp = kappa * (xp - mu)
        vm = kappa * (xm - mu)
        L_diag[j] = (-2.0 * D / (h * h)) + (vp - vm) / (2.0 * h)
        if j + 1 < M:
            L_sup[j] = (D / (h * h)) + vp / (2.0 * h)
        if j - 1 >= 0:
            L_sub[j - 1] = (D / (h * h)) - vm / (2.0 * h)
    used_upwind = False
    if (M > 1) and (min(float(np.min(L_sub)), float(np.min(L_sup))) < 0.0):
        used_upwind = True
        for j in range(M):
            xp = x_grid[j] + 0.5 * h
            xm = x_grid[j] - 0.5 * h
            vp = kappa * (xp - mu)
            vm = kappa * (xm - mu)
            vp_pos, vp_neg = max(vp, 0.0), min(vp, 0.0)
            vm_pos, vm_neg = max(vm, 0.0), min(vm, 0.0)
            L_diag[j] = (-2.0 * D / (h * h)) + (vp_neg - vm_pos) / h
            if j + 1 < M:
                L_sup[j] = (D / (h * h)) + vp_pos / h
            if j - 1 >= 0:
                L_sub[j - 1] = (D / (h * h)) - vm_neg / h
    return x_grid, float(h), L_sub, L_diag, L_sup, used_upwind


def build_fp_pde_expm(
    x_min: float,
    b: float,
    M: int,
    kappa: float,
    mu: float,
    sigma: float,
    delta: float,
    return_diagnostics: bool = False,
):
    x_grid, h, L_sub, L_diag, L_sup, used_upwind = build_fp_pde_operator(x_min, b, M, kappa, mu, sigma)
    L = np.diag(L_diag) + np.diag(L_sup, 1) + np.diag(L_sub, -1)
    K_raw = expm(delta * L)
    min_raw_entry = float(np.min(K_raw))
    K_pde = np.maximum(K_raw, 0.0)
    if return_diagnostics:
        # Column sums of K_raw give surviving mass; boundary exit rates from L:
        # Left exit rate = L_left_loss on j=0; right exit rate = L_right_loss on j=M-1
        col_loss = -np.sum(L, axis=0)
        # Each outer column loses mass at exactly one boundary. This
        # identity holds for both central and upwind drift discretizations.
        if M < 3:
            raise ValueError("Boundary diagnostics need at least three grid points.")
        left_rate, right_rate = col_loss[0], col_loss[-1]
        # Since L is invertible (Dirichlet BCs), int_0^delta e^{tL} dt = L^{-1}(e^{delta*L} - I).
        int_K = np.linalg.solve(L, K_raw - np.eye(M))
        left_loss_col = left_rate * int_K[0, :]
        right_loss_col = right_rate * int_K[-1, :]
        diag = {
            "min_raw_expm_entry": min_raw_entry,
            "used_upwind": used_upwind,
            "left_loss_col": np.ascontiguousarray(left_loss_col, dtype=np.float64),
            "right_loss_col": np.ascontiguousarray(right_loss_col, dtype=np.float64),
            "col_sum_max_err": float(np.max(np.abs(np.sum(K_raw, axis=0) + left_loss_col + right_loss_col - 1.0))),
            "max_col_loss_interior": float(np.max(np.abs(col_loss[1:-1]))),
        }
        return np.ascontiguousarray(x_grid), h, np.ascontiguousarray(K_pde), diag
    return np.ascontiguousarray(x_grid), h, np.ascontiguousarray(K_pde)


def build_cn_pde_factors(
    x_min: float,
    b: float,
    M: int,
    kappa: float,
    mu: float,
    sigma: float,
    delta: float,
    n_sub: int = 4,
):
    x_grid, h, L_sub, L_diag, L_sup, _ = build_fp_pde_operator(x_min, b, M, kappa, mu, sigma)
    ht = delta / float(n_sub)
    rhs_sub = 0.5 * ht * L_sub
    rhs_diag = 1.0 + 0.5 * ht * L_diag
    rhs_sup = 0.5 * ht * L_sup
    a_sub = -0.5 * ht * L_sub
    a_diag = 1.0 - 0.5 * ht * L_diag
    a_sup = -0.5 * ht * L_sup

    c_prime = np.zeros(M - 1, dtype=np.float64)
    inv_denom = np.zeros(M, dtype=np.float64)
    inv_denom[0] = 1.0 / a_diag[0]
    if M > 1:
        c_prime[0] = a_sup[0] * inv_denom[0]
    for i in range(1, M):
        denom = a_diag[i] - a_sub[i - 1] * c_prime[i - 1]
        inv_denom[i] = 1.0 / denom
        if i < M - 1:
            c_prime[i] = a_sup[i] * inv_denom[i]

    return (
        np.ascontiguousarray(x_grid),
        h,
        np.ascontiguousarray(rhs_sub),
        np.ascontiguousarray(rhs_diag),
        np.ascontiguousarray(rhs_sup),
        np.ascontiguousarray(c_prime),
        np.ascontiguousarray(inv_denom),
        np.ascontiguousarray(a_sub),
    )


@nb.njit(cache=True, fastmath=False)
def _cn_step_nb(
    p_in: np.ndarray,
    p_out: np.ndarray,
    rhs_buf: np.ndarray,
    rhs_sub: np.ndarray,
    rhs_diag: np.ndarray,
    rhs_sup: np.ndarray,
    c_prime: np.ndarray,
    inv_denom: np.ndarray,
    a_sub: np.ndarray,
    n_sub: int,
) -> None:
    M = p_in.shape[0]
    for i in range(M):
        p_out[i] = p_in[i]
    for _ in range(n_sub):
        rhs_buf[0] = rhs_diag[0] * p_out[0] + rhs_sup[0] * p_out[1]
        for i in range(1, M - 1):
            rhs_buf[i] = rhs_sub[i - 1] * p_out[i - 1] + rhs_diag[i] * p_out[i] + rhs_sup[i] * p_out[i + 1]
        rhs_buf[M - 1] = rhs_sub[M - 2] * p_out[M - 2] + rhs_diag[M - 1] * p_out[M - 1]
        rhs_buf[0] = rhs_buf[0] * inv_denom[0]
        for i in range(1, M):
            rhs_buf[i] = (rhs_buf[i] - a_sub[i - 1] * rhs_buf[i - 1]) * inv_denom[i]
        p_out[M - 1] = rhs_buf[M - 1] if rhs_buf[M - 1] > 0.0 else 0.0
        for i in range(M - 2, -1, -1):
            val = rhs_buf[i] - c_prime[i] * p_out[i + 1]
            p_out[i] = val if val > 0.0 else 0.0


@nb.njit(cache=True, fastmath=False)
def _cn_refactor_and_step_nb(
    p_in: np.ndarray,
    p_out: np.ndarray,
    rhs_buf: np.ndarray,
    L_sub: np.ndarray,
    L_diag: np.ndarray,
    L_sup: np.ndarray,
    c_prime: np.ndarray,
    inv_denom: np.ndarray,
    delta_k: float,
    n_sub: int,
) -> None:
    """Per-step tridiagonal assembly + Thomas factorization for irregular Delta_k."""
    M = p_in.shape[0]
    half_ht = 0.5 * delta_k / float(n_sub)
    # Thomas forward factorization of A = I - half_ht * L
    inv_denom[0] = 1.0 / (1.0 - half_ht * L_diag[0])
    if M > 1:
        c_prime[0] = (-half_ht * L_sup[0]) * inv_denom[0]
    for i in range(1, M):
        a_sub_i = -half_ht * L_sub[i - 1]
        denom = (1.0 - half_ht * L_diag[i]) - a_sub_i * c_prime[i - 1]
        inv_denom[i] = 1.0 / denom
        if i < M - 1:
            c_prime[i] = (-half_ht * L_sup[i]) * inv_denom[i]

    for i in range(M):
        p_out[i] = p_in[i]
    for _ in range(n_sub):
        rhs_buf[0] = (1.0 + half_ht * L_diag[0]) * p_out[0] + (half_ht * L_sup[0]) * p_out[1]
        for i in range(1, M - 1):
            rhs_buf[i] = (
                (half_ht * L_sub[i - 1]) * p_out[i - 1]
                + (1.0 + half_ht * L_diag[i]) * p_out[i]
                + (half_ht * L_sup[i]) * p_out[i + 1]
            )
        rhs_buf[M - 1] = (half_ht * L_sub[M - 2]) * p_out[M - 2] + (1.0 + half_ht * L_diag[M - 1]) * p_out[M - 1]
        rhs_buf[0] = rhs_buf[0] * inv_denom[0]
        for i in range(1, M):
            rhs_buf[i] = (rhs_buf[i] - (-half_ht * L_sub[i - 1]) * rhs_buf[i - 1]) * inv_denom[i]
        p_out[M - 1] = rhs_buf[M - 1] if rhs_buf[M - 1] > 0.0 else 0.0
        for i in range(M - 2, -1, -1):
            val = rhs_buf[i] - c_prime[i] * p_out[i + 1]
            p_out[i] = val if val > 0.0 else 0.0


# ==============================================================================
# 4. Adaptive Boundary-Layer Hybrid Quadrature (BL-GL) & Canonical Biv Params
# ==============================================================================


@nb.njit(cache=True, fastmath=False)
def _fill_hybrid_1d_rule_bl(
    c: float,
    L_scale: float,
    delta_bl: float,
    gh_z: np.ndarray,
    gh_lw: np.ndarray,
    gl_u: np.ndarray,
    gl_lw_base: np.ndarray,
    gl_in_u: np.ndarray,
    gl_in_lw_base: np.ndarray,
    c_sw: float,
    use_bl: bool,
    z_out: np.ndarray,
    lw_out: np.ndarray,
) -> int:
    """
    Hybrid 1D standard-normal quadrature on (-inf, c) with adaptive absorbing
    boundary-layer panel:
      - c >= c_sw (3.80): 7-pt Gauss-Hermite (full-line rule, tail < 7.23e-5).
      - c < c_sw and use_bl and w_bl = 6*delta_bl/L_scale < 0.25*(c - z_lo):
        split [z_lo, c] at z_mid = c - w_bl into bulk M_q-pt GL + inner 6-pt GL.
      - Otherwise: single-panel M_q-pt GL on [z_lo(c), c].
    """
    if c >= c_sw:
        n = gh_z.shape[0]
        for i in range(n):
            z_out[i] = gh_z[i]
            lw_out[i] = gh_lw[i]
        return n

    if c >= -1.0:
        z_lo = -5.5
    else:
        span = 12.0 / (-c)
        if span > 5.5:
            span = 5.5
        z_lo = c - span

    total_len = c - z_lo
    w_bl = 6.0 * delta_bl / max(L_scale, 1e-15)
    if use_bl and w_bl > 1e-12 and w_bl < 0.25 * total_len:
        z_mid = c - w_bl
        # Outer panel [z_lo, z_mid]
        h_out = 0.5 * (z_mid - z_lo)
        m_out = 0.5 * (z_mid + z_lo)
        lh_out = math.log(max(h_out, 1e-300))
        n_out = gl_u.shape[0]
        for i in range(n_out):
            zi = m_out + h_out * gl_u[i]
            z_out[i] = zi
            lw_out[i] = gl_lw_base[i] + lh_out - 0.5 * zi * zi
        # Inner boundary-layer panel [z_mid, c]
        h_in = 0.5 * w_bl
        m_in = 0.5 * (c + z_mid)
        lh_in = math.log(max(h_in, 1e-300))
        n_in = gl_in_u.shape[0]
        for j in range(n_in):
            zj = m_in + h_in * gl_in_u[j]
            z_out[n_out + j] = zj
            lw_out[n_out + j] = gl_in_lw_base[j] + lh_in - 0.5 * zj * zj
        return n_out + n_in

    half_len = 0.5 * total_len
    mid = 0.5 * (c + z_lo)
    log_half = math.log(max(half_len, 1e-300))
    n = gl_u.shape[0]
    for i in range(n):
        zi = mid + half_len * gl_u[i]
        z_out[i] = zi
        lw_out[i] = gl_lw_base[i] + log_half - 0.5 * zi * zi
    return n


def build_1d_quad_rules(n_gh: int = 7, n_gl: int = 9, n_gl_in: int = 6):
    gh_x, gh_w = np.polynomial.hermite.hermgauss(n_gh)
    gh_z = np.ascontiguousarray(math.sqrt(2.0) * gh_x, dtype=np.float64)
    gh_lw = np.ascontiguousarray(np.log(gh_w / math.sqrt(math.pi)), dtype=np.float64)
    gl_u, gl_w = np.polynomial.legendre.leggauss(n_gl)
    gl_u = np.ascontiguousarray(gl_u, dtype=np.float64)
    gl_lw_base = np.ascontiguousarray(np.log(gl_w) - 0.5 * math.log(2.0 * math.pi), dtype=np.float64)
    gl_in_u, gl_in_w = np.polynomial.legendre.leggauss(n_gl_in)
    gl_in_u = np.ascontiguousarray(gl_in_u, dtype=np.float64)
    gl_in_lw_base = np.ascontiguousarray(np.log(gl_in_w) - 0.5 * math.log(2.0 * math.pi), dtype=np.float64)
    return gh_z, gh_lw, gl_u, gl_lw_base, gl_in_u, gl_in_lw_base


def build_2d_gh_rule(n_gh: int = 7):
    gh_x, gh_w = np.polynomial.hermite.hermgauss(n_gh)
    z = math.sqrt(2.0) * gh_x
    w = gh_w / math.sqrt(math.pi)
    pts = np.empty((n_gh * n_gh, 2), dtype=np.float64)
    ws = np.empty(n_gh * n_gh, dtype=np.float64)
    idx = 0
    for i in range(n_gh):
        for j in range(n_gh):
            pts[idx, 0] = z[i]
            pts[idx, 1] = z[j]
            ws[idx] = w[i] * w[j]
            idx += 1
    return np.ascontiguousarray(pts), np.ascontiguousarray(ws)


@nb.njit(cache=True, fastmath=False)
def _canonical_biv_params(
    tau_prev: float,
    beta_prev: float,
    yk: float,
    phi_a: float,
    q_proc: float,
    r_obs: float,
    b: float,
    mu: float,
) -> Tuple[float, float, float, float, float]:
    inv_q = 1.0 / q_proc
    inv_r = 1.0 / r_obs
    delta_b = (1.0 - phi_a) * (mu - b)
    lam11 = tau_prev + phi_a * phi_a * inv_q
    lam12 = -phi_a * inv_q
    lam22 = inv_q + inv_r
    det = lam11 * lam22 - lam12 * lam12
    if det < 1e-24:
        det = 1e-24
    inv_det = 1.0 / det
    v11 = lam22 * inv_det
    v12 = -lam12 * inv_det
    v22 = lam11 * inv_det

    h1 = beta_prev - phi_a * delta_b * inv_q
    h2 = delta_b * inv_q + (yk - b) * inv_r
    mu1 = b + v11 * h1 + v12 * h2
    mu2 = b + v12 * h1 + v22 * h2

    l11 = math.sqrt(max(v11, 1e-16))
    l21 = v12 / l11
    l22 = math.sqrt(max(v22 - l21 * l21, 1e-16))
    return mu1, mu2, l11, l21, l22


# ==============================================================================
# 5. Deterministic Causal Absorbed Cohort Simulator (Strassen L/U Audit)
# ==============================================================================


@nb.njit(cache=True, fastmath=False)
def simulate_causal_cohort_nb(
    n_init: int,
    K_steps: int,
    kappa: float,
    mu: float,
    sigma: float,
    r_obs: float,
    delta: float,
    m0: float,
    P0: float,
    b: float,
    n_fine: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Deterministic causal absorbed cohort simulator with Strassen L/U coupling audit."""
    np.random.seed(seed)
    X_true = np.zeros((n_init, K_steps), dtype=np.float64)
    Y_obs = np.zeros((n_init, K_steps), dtype=np.float64)
    alive_mask = np.zeros((n_init, K_steps), dtype=np.uint8)

    sd0 = math.sqrt(P0)
    sd_r = math.sqrt(r_obs)
    dt_f = delta / float(n_fine)
    kd_f = kappa * dt_f
    if kd_f > 1e-8:
        phi_f = math.exp(-kd_f)
        q_f = (sigma * sigma / (2.0 * kappa)) * (-math.expm1(-2.0 * kd_f))
    else:
        phi_f = 1.0 - kd_f + 0.5 * kd_f * kd_f
        q_f = sigma * sigma * dt_f
    sd_f = math.sqrt(max(q_f, 1e-18))
    p_b0 = _norm_cdf((b - m0) / sd0)

    total_alive = 0
    ambig_steps = 0

    for p in range(n_init):
        u0 = np.random.random()
        if p_b0 > 1e-12:
            x_cur = m0 + sd0 * _norm_ppf(max(u0 * p_b0, 1e-15))
            if x_cur >= b:
                x_cur = b - 1e-9
        else:
            x_cur = b - 1e-3
            for _ in range(1000):
                cand = m0 + sd0 * np.random.randn()
                if cand < b:
                    x_cur = cand
                    break

        alive = True
        for k in range(K_steps):
            step_ambig = False
            for _ in range(n_fine):
                x_next = mu + phi_f * (x_cur - mu) + sd_f * np.random.randn()
                if x_next >= b:
                    alive = False
                    break
                ql, qh, qm, _, _, _ = bridge_crossing_bounds_scalar(
                    x_cur, x_next, b, kappa, mu, sigma, dt_f
                )
                u_kill = np.random.random()
                if u_kill >= ql and u_kill < qh:
                    step_ambig = True
                if u_kill >= qm:
                    alive = False
                    break
                x_cur = x_next
            if step_ambig:
                ambig_steps += 1
            if not alive:
                break
            X_true[p, k] = x_cur
            Y_obs[p, k] = x_cur + sd_r * np.random.randn()
            alive_mask[p, k] = 1
            total_alive += 1

    return X_true, Y_obs, alive_mask, total_alive, ambig_steps


@nb.njit(cache=True, fastmath=False)
def simulate_var_dt_cohort_nb(
    n_init: int,
    K_steps: int,
    kappa: float,
    mu: float,
    sigma: float,
    r_obs: float,
    deltas: np.ndarray,
    m0: float,
    P0: float,
    b: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Deterministic causal simulator with irregular/alternating step sizes deltas[k] and two-sided L/U ambiguity audit."""
    np.random.seed(seed)
    X_true = np.zeros((n_init, K_steps), dtype=np.float64)
    Y_obs = np.zeros((n_init, K_steps), dtype=np.float64)
    alive_mask = np.zeros((n_init, K_steps), dtype=np.uint8)
    sd0 = math.sqrt(P0)
    sd_r = math.sqrt(r_obs)
    p_b0 = _norm_cdf((b - m0) / sd0)
    total_alive = 0
    ambig_steps = 0

    for p in range(n_init):
        u0 = np.random.random()
        x_cur = m0 + sd0 * _norm_ppf(max(u0 * p_b0, 1e-15))
        if x_cur >= b:
            x_cur = b - 1e-9
        alive = True
        for k in range(K_steps):
            dt_k = deltas[k]
            n_f = max(100, int(math.ceil(400.0 * dt_k)))
            dt_f = dt_k / float(n_f)
            kd_f = kappa * dt_f
            phi_f = math.exp(-kd_f)
            q_f = (sigma * sigma / (2.0 * kappa)) * (-math.expm1(-2.0 * kd_f))
            sd_f = math.sqrt(max(q_f, 1e-18))
            step_ambig = False
            for _ in range(n_f):
                x_next = mu + phi_f * (x_cur - mu) + sd_f * np.random.randn()
                if x_next >= b:
                    alive = False
                    break
                ql, qh, qm, _, _, _ = bridge_crossing_bounds_scalar(
                    x_cur, x_next, b, kappa, mu, sigma, dt_f
                )
                u_kill = np.random.random()
                if u_kill >= ql and u_kill < qh:
                    step_ambig = True
                if u_kill >= qm:
                    alive = False
                    break
                x_cur = x_next
            if step_ambig:
                ambig_steps += 1
            if not alive:
                break
            X_true[p, k] = x_cur
            Y_obs[p, k] = x_cur + sd_r * np.random.randn()
            alive_mask[p, k] = 1
            total_alive += 1
    return X_true, Y_obs, alive_mask, total_alive, ambig_steps


# ==============================================================================
# 6. Parallel Filter Runners (Accuracy) & Single-Thread Timing Kernels (Latency)
# ==============================================================================


@nb.njit(cache=True, fastmath=False, parallel=True)
def run_main_filters_v5_nb(
    X_true: np.ndarray,
    Y_obs: np.ndarray,
    alive_mask: np.ndarray,
    kappa: float,
    mu: float,
    sigma: float,
    r_obs: float,
    delta: float,
    m0: float,
    P0: float,
    b: float,
    x_grid: np.ndarray,
    K_pde: np.ndarray,
    gh1_z: np.ndarray,
    gh1_lw: np.ndarray,
    gl_u: np.ndarray,
    gl_lw_base: np.ndarray,
    gl_in_u: np.ndarray,
    gl_in_lw_base: np.ndarray,
    c_sw: float,
    gh2_pts: np.ndarray,
    gh2_w: np.ndarray,
    use_gh_mode: bool,
    use_bl: bool,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """
    Parallel trajectory runner across 8 methods (index 0..7):
      0: Grid-Reference (expm FP-PDE)
      1: BC-SKF (closed-cone F_TG_bar + 3-tangent kernel + BL-GL)
      2: BC-SKF-GaussProp (raw Gaussian moment propagation ablation)
      3: BA-NoBridge (F_TG_bar + BL-GL, q === 1)
      4: UKF-Surv (5-pt UT + F_TG_bar + 3-tangent)
      5: PT-KF (Simon & Simon 2010 recursive density truncation)
      6: Standard-KF (unconstrained continuous-discrete KF)
      7: BC-SKF-Secant (F_TG_bar + BL-GL + secant kernel q_sec)

    Also records per-trajectory diagnostics for BC-SKF (channel 1) and Grid-Reference (0):
      - nw_probs: shape (3, 3, n_paths, K_steps) -> [dist_idx: 0=Grid,1=BC_TG,2=BC_Disc], [eps: 0.02,0.05,0.10]
      - quantiles: shape (3, 2, n_paths, K_steps) -> [0=Grid,1=BC_TG,2=BC_Disc], [q05, q95]
      - max_rho_path: shape (n_methods, n_paths)
      - max_var_rep_err_path: shape (n_methods, n_paths)
    """
    n_paths, K_steps = X_true.shape
    n_methods = 8
    means = np.zeros((n_methods, n_paths, K_steps), dtype=np.float64)
    vars_arr = np.zeros((n_methods, n_paths, K_steps), dtype=np.float64)
    crps_out = np.zeros((n_methods, n_paths, K_steps), dtype=np.float64)
    crps_disc = np.zeros((n_methods, n_paths, K_steps), dtype=np.float64)
    forb_out = np.zeros((n_methods, n_paths, K_steps), dtype=np.float64)
    fb_per_path = np.zeros((n_methods, n_paths), dtype=np.int64)
    exp_per_path = np.zeros((n_methods, n_paths), dtype=np.int64)
    max_rho_path = np.zeros((n_methods, n_paths), dtype=np.float64)
    max_vrep_path = np.zeros((n_methods, n_paths), dtype=np.float64)
    thm3_margins = np.full((n_paths, K_steps), np.nan, dtype=np.float64)
    nw_probs = np.zeros((3, 3, n_paths, K_steps), dtype=np.float64)
    quantiles = np.zeros((3, 2, n_paths, K_steps), dtype=np.float64)

    kd = kappa * delta
    if kd > 1e-8:
        phi_a = math.exp(-kd)
        q_proc = (sigma * sigma / (2.0 * kappa)) * (-math.expm1(-2.0 * kd))
        scale_b = 2.0 * kappa / (sigma * sigma * math.sinh(kd))
    else:
        phi_a = 1.0 - kd + 0.5 * kd * kd
        q_proc = sigma * sigma * delta
        scale_b = 2.0 / (sigma * sigma * delta)
    delta_bl = 1.0 / math.sqrt(max(scale_b, 1e-30))

    bm = b - mu
    if abs(bm) < 1e-14 or kd <= 1e-8:
        sign_bm = 0
        eta_half = 0.0
        eta_full = 0.0
    else:
        sign_bm = 1 if bm > 0.0 else -1
        sh_h = math.sinh(0.25 * kd)
        sh_f = math.sinh(0.50 * kd)
        eta_half = 2.0 * abs(bm) * sh_h * sh_h
        eta_full = 2.0 * abs(bm) * sh_f * sh_f

    M_grid = x_grid.shape[0]
    p_init_grid = np.empty(M_grid, dtype=np.float64)
    max_lp0 = -1e300
    for i in range(M_grid):
        lp = -0.5 * ((x_grid[i] - m0) ** 2) / P0
        p_init_grid[i] = lp
        if lp > max_lp0:
            max_lp0 = lp
    s0 = 0.0
    for i in range(M_grid):
        val = math.exp(p_init_grid[i] - max_lp0)
        p_init_grid[i] = val
        s0 += val
    for i in range(M_grid):
        p_init_grid[i] /= s0

    u_scale = math.sqrt(3.0)
    u_pts = np.array(
        [[0.0, 0.0], [u_scale, 0.0], [-u_scale, 0.0], [0.0, u_scale], [0.0, -u_scale]],
        dtype=np.float64,
    )
    u_w = np.array([1.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0], dtype=np.float64)
    eps_arr = np.array([0.02, 0.05, 0.10], dtype=np.float64)
    inv_r = 1.0 / r_obs
    tau0 = 1.0 / P0
    beta0 = (m0 - b) / P0

    for p in nb.prange(n_paths):
        p_grid = np.empty(M_grid, dtype=np.float64)
        p_pred = np.empty(M_grid, dtype=np.float64)
        for i in range(M_grid):
            p_grid[i] = p_init_grid[i]

        z1_buf = np.empty(16, dtype=np.float64)
        lw1_buf = np.empty(16, dtype=np.float64)
        z2_buf = np.empty(16, dtype=np.float64)
        lw2_buf = np.empty(16, dtype=np.float64)
        xs_buf = np.empty(256, dtype=np.float64)
        lw_buf = np.empty(256, dtype=np.float64)
        ws_buf = np.empty(256, dtype=np.float64)
        xs_u = np.empty(5, dtype=np.float64)
        ws_u = np.empty(5, dtype=np.float64)

        tau_bc, beta_bc = tau0, beta0
        m_gp, P_gp = m0, P0
        tau_nb, beta_nb = tau0, beta0
        tau_uk, beta_uk = tau0, beta0
        m_pt, P_pt = truncated_normal_moments(m0, P0, b)
        m_kf, P_kf = m0, P0
        tau_sec, beta_sec = tau0, beta0

        for k in range(K_steps):
            if alive_mask[p, k] == 0:
                break
            yk = Y_obs[p, k]
            xt = X_true[p, k]

            # --- (6) Standard-KF ---
            mp_kf = mu + phi_a * (m_kf - mu)
            Pp_kf = phi_a * phi_a * P_kf + q_proc
            Kg = Pp_kf / (Pp_kf + r_obs)
            m_kf = mp_kf + Kg * (yk - mp_kf)
            P_kf = (1.0 - Kg) * Pp_kf
            sd_kf = math.sqrt(max(P_kf, 1e-16))
            means[6, p, k] = m_kf
            vars_arr[6, p, k] = P_kf
            c_kf = gaussian_crps_scalar(m_kf, sd_kf, xt)
            crps_out[6, p, k] = c_kf
            crps_disc[6, p, k] = c_kf
            forb_out[6, p, k] = 1.0 - _norm_cdf((b - m_kf) / sd_kf)

            # --- (0) Grid-Reference ---
            for j in range(M_grid):
                acc = 0.0
                for i in range(M_grid):
                    acc += K_pde[j, i] * p_grid[i]
                p_pred[j] = acc
            max_ll = -1e300
            for j in range(M_grid):
                if p_pred[j] > 0.0:
                    ll = math.log(p_pred[j]) - 0.5 * (yk - x_grid[j]) * (yk - x_grid[j]) * inv_r
                    if ll > max_ll:
                        max_ll = ll
            w_sum = 0.0
            for j in range(M_grid):
                if p_pred[j] > 0.0:
                    ll = math.log(p_pred[j]) - 0.5 * (yk - x_grid[j]) * (yk - x_grid[j]) * inv_r
                    val = math.exp(ll - max_ll)
                else:
                    val = 0.0
                p_grid[j] = val
                w_sum += val
            inv_w = 1.0 / max(w_sum, 1e-300)
            m_ref = 0.0
            for j in range(M_grid):
                p_grid[j] *= inv_w
                m_ref += p_grid[j] * x_grid[j]
            v_ref = 0.0
            for j in range(M_grid):
                d = x_grid[j] - m_ref
                v_ref += p_grid[j] * d * d
            means[0, p, k] = m_ref
            vars_arr[0, p, k] = v_ref
            c_ref = grid_cdf_crps_nb(x_grid, p_grid, xt)
            crps_out[0, p, k] = c_ref
            crps_disc[0, p, k] = c_ref
            # Grid near-wall probs & quantiles
            for ie in range(3):
                thr = b - eps_arr[ie]
                ps = 0.0
                for j in range(M_grid - 1, -1, -1):
                    if x_grid[j] > thr:
                        ps += p_grid[j]
                    else:
                        break
                nw_probs[0, ie, p, k] = ps
            quantiles[0, 0, p, k] = grid_quantile_nb(x_grid, p_grid, 0.05)
            quantiles[0, 1, p, k] = grid_quantile_nb(x_grid, p_grid, 0.95)

            # Theorem 3(ii) check on Grid-Reference
            z_kf = (b - m_kf) / sd_kf
            lam_kf, _, _ = _inv_mills_s_gamma(z_kf)
            thm3_margins[p, k] = (m_kf - m_ref) - sd_kf * lam_kf

            # --- (5) PT-KF ---
            mp_pt = mu + phi_a * (m_pt - mu)
            Pp_pt = phi_a * phi_a * P_pt + q_proc
            K_pt = Pp_pt / (Pp_pt + r_obs)
            mu_up_pt = mp_pt + K_pt * (yk - mp_pt)
            P_up_pt = (1.0 - K_pt) * Pp_pt
            m_pt, P_pt = truncated_normal_moments(mu_up_pt, P_up_pt, b)
            means[5, p, k] = m_pt
            vars_arr[5, p, k] = P_pt
            c_pt = upper_trunc_normal_crps_scalar(mu_up_pt, math.sqrt(max(P_up_pt, 1e-16)), b, xt)
            crps_out[5, p, k] = c_pt
            crps_disc[5, p, k] = c_pt

            # --- (1) BC-SKF (F_TG_bar + 3-tangent + BL-GL) ---
            mu1, mu2, l11, l21, l22 = _canonical_biv_params(
                tau_bc, beta_bc, yk, phi_a, q_proc, r_obs, b, mu
            )
            if use_gh_mode:
                w_sum = 0.0
                m_acc = 0.0
                m2_acc = 0.0
                n_act = 0
                for j in range(gh2_pts.shape[0]):
                    x1n = mu1 + l11 * gh2_pts[j, 0]
                    x2n = mu2 + l21 * gh2_pts[j, 0] + l22 * gh2_pts[j, 1]
                    qn = _eval_bridge_kernel_mode(x1n, x2n, b, scale_b, eta_half, eta_full, sign_bm, 2)
                    we = gh2_w[j] * qn
                    if we > 0.0:
                        xs_buf[n_act] = x2n
                        ws_buf[n_act] = we
                        n_act += 1
                        w_sum += we
                        m_acc += we * x2n
                        m2_acc += we * x2n * x2n
                if w_sum > 1e-14:
                    inv_w = 1.0 / w_sum
                    m_bc = m_acc * inv_w
                    P_bc = max(m2_acc * inv_w - m_bc * m_bc, 1e-12)
                    for j in range(n_act):
                        ws_buf[j] *= inv_w
                    c_disc_bc = discrete_weighted_crps_nb(xs_buf, ws_buf, n_act, xt)
                else:
                    fb_per_path[1, p] += 1
                    v22_fb = l21 * l21 + l22 * l22
                    m_bc, P_bc = truncated_normal_moments(mu2, v22_fb, b)
                    c_disc_bc = upper_trunc_normal_crps_scalar(mu2, math.sqrt(v22_fb), b, xt)
                    n_act = 0
            else:
                c1 = (b - mu1) / l11
                n1 = _fill_hybrid_1d_rule_bl(
                    c1, l11, delta_bl, gh1_z, gh1_lw, gl_u, gl_lw_base, gl_in_u, gl_in_lw_base,
                    c_sw, use_bl, z1_buf, lw1_buf
                )
                n_act = 0
                max_lw = -1e300
                for ii in range(n1):
                    z1 = z1_buf[ii]
                    x1n = mu1 + l11 * z1
                    if x1n >= b:
                        continue
                    lw1 = lw1_buf[ii]
                    c2 = (b - mu2 - l21 * z1) / l22
                    n2 = _fill_hybrid_1d_rule_bl(
                        c2, l22, delta_bl, gh1_z, gh1_lw, gl_u, gl_lw_base, gl_in_u, gl_in_lw_base,
                        c_sw, use_bl, z2_buf, lw2_buf
                    )
                    for jj in range(n2):
                        x2n = mu2 + l21 * z1 + l22 * z2_buf[jj]
                        if x2n >= b:
                            continue
                        qn = _eval_bridge_kernel_mode(x1n, x2n, b, scale_b, eta_half, eta_full, sign_bm, 2)
                        if qn > 0.0:
                            lw = lw1 + lw2_buf[jj] + math.log(qn)
                            xs_buf[n_act] = x2n
                            lw_buf[n_act] = lw
                            if lw > max_lw:
                                max_lw = lw
                            n_act += 1
                if n_act > 0 and max_lw > -1e200:
                    w_sum = 0.0
                    m_acc = 0.0
                    m2_acc = 0.0
                    for j in range(n_act):
                        we = math.exp(lw_buf[j] - max_lw)
                        ws_buf[j] = we
                        w_sum += we
                        m_acc += we * xs_buf[j]
                        m2_acc += we * xs_buf[j] * xs_buf[j]
                    inv_w = 1.0 / w_sum
                    m_bc = m_acc * inv_w
                    P_bc = max(m2_acc * inv_w - m_bc * m_bc, 1e-12)
                    for j in range(n_act):
                        ws_buf[j] *= inv_w
                    c_disc_bc = discrete_weighted_crps_nb(xs_buf, ws_buf, n_act, xt)
                else:
                    fb_per_path[1, p] += 1
                    v22_fb = l21 * l21 + l22 * l22
                    m_bc, P_bc = truncated_normal_moments(mu2, v22_fb, b)
                    c_disc_bc = upper_trunc_normal_crps_scalar(mu2, math.sqrt(v22_fb), b, xt)
                    n_act = 0

            tau_bc, beta_bc, mu_t_bc, sig_t_bc, P_rep_bc, exp_flag_bc, rho_bc = moments_to_canonical_tg(
                m_bc, P_bc, b
            )
            exp_per_path[1, p] += exp_flag_bc
            if rho_bc > max_rho_path[1, p]:
                max_rho_path[1, p] = rho_bc
            vrep_err = abs(P_rep_bc - P_bc) / max(P_bc, 1e-16)
            if vrep_err > max_vrep_path[1, p]:
                max_vrep_path[1, p] = vrep_err
            means[1, p, k] = m_bc
            vars_arr[1, p, k] = P_bc
            crps_out[1, p, k] = (
                exp_upper_crps_scalar(b, beta_bc, xt)
                if exp_flag_bc == 1
                else upper_trunc_normal_crps_scalar(mu_t_bc, sig_t_bc, b, xt)
            )
            crps_disc[1, p, k] = c_disc_bc
            # Continuous F_TG_bar near-wall probs & quantiles
            for ie in range(3):
                nw_probs[1, ie, p, k] = 1.0 - tg_cdf_scalar(
                    b - eps_arr[ie], mu_t_bc, sig_t_bc, b, beta_bc, exp_flag_bc
                )
            quantiles[1, 0, p, k] = tg_quantile_scalar(0.05, mu_t_bc, sig_t_bc, b, beta_bc, exp_flag_bc)
            quantiles[1, 1, p, k] = tg_quantile_scalar(0.95, mu_t_bc, sig_t_bc, b, beta_bc, exp_flag_bc)
            # Pre-projection discrete quadrature-atom near-wall probs & quantiles
            if n_act > 0:
                for ie in range(3):
                    thr = b - eps_arr[ie]
                    ps = 0.0
                    for j in range(n_act):
                        if xs_buf[j] > thr:
                            ps += ws_buf[j]
                    nw_probs[2, ie, p, k] = ps
                quantiles[2, 0, p, k] = discrete_weighted_quantile_nb(xs_buf, ws_buf, n_act, 0.05)
                quantiles[2, 1, p, k] = discrete_weighted_quantile_nb(xs_buf, ws_buf, n_act, 0.95)
            else:
                for ie in range(3):
                    nw_probs[2, ie, p, k] = nw_probs[1, ie, p, k]
                quantiles[2, 0, p, k] = quantiles[1, 0, p, k]
                quantiles[2, 1, p, k] = quantiles[1, 1, p, k]

            # --- (2) BC-SKF-GaussProp ---
            mu1, mu2, l11, l21, l22 = _canonical_biv_params(
                1.0 / max(P_gp, 1e-16), (m_gp - b) / max(P_gp, 1e-16), yk, phi_a, q_proc, r_obs, b, mu
            )
            c1 = (b - mu1) / l11
            n1 = _fill_hybrid_1d_rule_bl(
                c1, l11, delta_bl, gh1_z, gh1_lw, gl_u, gl_lw_base, gl_in_u, gl_in_lw_base,
                c_sw, use_bl, z1_buf, lw1_buf
            )
            n_act = 0
            max_lw = -1e300
            for ii in range(n1):
                z1 = z1_buf[ii]
                x1n = mu1 + l11 * z1
                if x1n >= b:
                    continue
                lw1 = lw1_buf[ii]
                c2 = (b - mu2 - l21 * z1) / l22
                n2 = _fill_hybrid_1d_rule_bl(
                    c2, l22, delta_bl, gh1_z, gh1_lw, gl_u, gl_lw_base, gl_in_u, gl_in_lw_base,
                    c_sw, use_bl, z2_buf, lw2_buf
                )
                for jj in range(n2):
                    x2n = mu2 + l21 * z1 + l22 * z2_buf[jj]
                    if x2n >= b:
                        continue
                    qn = _eval_bridge_kernel_mode(x1n, x2n, b, scale_b, eta_half, eta_full, sign_bm, 2)
                    if qn > 0.0:
                        lw = lw1 + lw2_buf[jj] + math.log(qn)
                        xs_buf[n_act] = x2n
                        lw_buf[n_act] = lw
                        if lw > max_lw:
                            max_lw = lw
                        n_act += 1
            if n_act > 0 and max_lw > -1e200:
                w_sum = 0.0
                m_acc = 0.0
                m2_acc = 0.0
                for j in range(n_act):
                    we = math.exp(lw_buf[j] - max_lw)
                    ws_buf[j] = we
                    w_sum += we
                    m_acc += we * xs_buf[j]
                    m2_acc += we * xs_buf[j] * xs_buf[j]
                inv_w = 1.0 / w_sum
                m_gp = m_acc * inv_w
                P_gp = max(m2_acc * inv_w - m_gp * m_gp, 1e-12)
                for j in range(n_act):
                    ws_buf[j] *= inv_w
                c_disc_gp = discrete_weighted_crps_nb(xs_buf, ws_buf, n_act, xt)
            else:
                fb_per_path[2, p] += 1
                v22_fb = l21 * l21 + l22 * l22
                m_gp, P_gp = truncated_normal_moments(mu2, v22_fb, b)
                c_disc_gp = upper_trunc_normal_crps_scalar(mu2, math.sqrt(v22_fb), b, xt)
            _, beta_gp_r, mu_t_gp, sig_t_gp, _, exp_flag_gp, rho_gp = moments_to_canonical_tg(m_gp, P_gp, b)
            exp_per_path[2, p] += exp_flag_gp
            if rho_gp > max_rho_path[2, p]:
                max_rho_path[2, p] = rho_gp
            means[2, p, k] = m_gp
            vars_arr[2, p, k] = P_gp
            crps_out[2, p, k] = (
                exp_upper_crps_scalar(b, beta_gp_r, xt)
                if exp_flag_gp == 1
                else upper_trunc_normal_crps_scalar(mu_t_gp, sig_t_gp, b, xt)
            )
            crps_disc[2, p, k] = c_disc_gp

            # --- (3) BA-NoBridge (q === 1) ---
            mu1, mu2, l11, l21, l22 = _canonical_biv_params(
                tau_nb, beta_nb, yk, phi_a, q_proc, r_obs, b, mu
            )
            c1 = (b - mu1) / l11
            n1 = _fill_hybrid_1d_rule_bl(
                c1, l11, delta_bl, gh1_z, gh1_lw, gl_u, gl_lw_base, gl_in_u, gl_in_lw_base,
                c_sw, use_bl, z1_buf, lw1_buf
            )
            n_act = 0
            max_lw = -1e300
            for ii in range(n1):
                z1 = z1_buf[ii]
                x1n = mu1 + l11 * z1
                if x1n >= b:
                    continue
                lw1 = lw1_buf[ii]
                c2 = (b - mu2 - l21 * z1) / l22
                n2 = _fill_hybrid_1d_rule_bl(
                    c2, l22, delta_bl, gh1_z, gh1_lw, gl_u, gl_lw_base, gl_in_u, gl_in_lw_base,
                    c_sw, use_bl, z2_buf, lw2_buf
                )
                for jj in range(n2):
                    x2n = mu2 + l21 * z1 + l22 * z2_buf[jj]
                    if x2n >= b:
                        continue
                    lw = lw1 + lw2_buf[jj]
                    xs_buf[n_act] = x2n
                    lw_buf[n_act] = lw
                    if lw > max_lw:
                        max_lw = lw
                    n_act += 1
            if n_act > 0 and max_lw > -1e200:
                w_sum = 0.0
                m_acc = 0.0
                m2_acc = 0.0
                for j in range(n_act):
                    we = math.exp(lw_buf[j] - max_lw)
                    ws_buf[j] = we
                    w_sum += we
                    m_acc += we * xs_buf[j]
                    m2_acc += we * xs_buf[j] * xs_buf[j]
                inv_w = 1.0 / w_sum
                m_nb = m_acc * inv_w
                P_nb = max(m2_acc * inv_w - m_nb * m_nb, 1e-12)
                for j in range(n_act):
                    ws_buf[j] *= inv_w
                c_disc_nb = discrete_weighted_crps_nb(xs_buf, ws_buf, n_act, xt)
            else:
                fb_per_path[3, p] += 1
                v22_fb = l21 * l21 + l22 * l22
                m_nb, P_nb = truncated_normal_moments(mu2, v22_fb, b)
                c_disc_nb = upper_trunc_normal_crps_scalar(mu2, math.sqrt(v22_fb), b, xt)
            tau_nb, beta_nb, mu_t_nb, sig_t_nb, _, exp_flag_nb, rho_nb = moments_to_canonical_tg(m_nb, P_nb, b)
            exp_per_path[3, p] += exp_flag_nb
            if rho_nb > max_rho_path[3, p]:
                max_rho_path[3, p] = rho_nb
            means[3, p, k] = m_nb
            vars_arr[3, p, k] = P_nb
            crps_out[3, p, k] = (
                exp_upper_crps_scalar(b, beta_nb, xt)
                if exp_flag_nb == 1
                else upper_trunc_normal_crps_scalar(mu_t_nb, sig_t_nb, b, xt)
            )
            crps_disc[3, p, k] = c_disc_nb

            # --- (4) UKF-Surv ---
            mu1, mu2, l11, l21, l22 = _canonical_biv_params(
                tau_uk, beta_uk, yk, phi_a, q_proc, r_obs, b, mu
            )
            w_sum = 0.0
            m_acc = 0.0
            m2_acc = 0.0
            n_act = 0
            for j in range(5):
                x1n = mu1 + l11 * u_pts[j, 0]
                x2n = mu2 + l21 * u_pts[j, 0] + l22 * u_pts[j, 1]
                qn = _eval_bridge_kernel_mode(x1n, x2n, b, scale_b, eta_half, eta_full, sign_bm, 2)
                we = u_w[j] * qn
                if we > 0.0:
                    xs_u[n_act] = x2n
                    ws_u[n_act] = we
                    n_act += 1
                    w_sum += we
                    m_acc += we * x2n
                    m2_acc += we * x2n * x2n
            if w_sum > 1e-14:
                inv_w = 1.0 / w_sum
                m_uk = m_acc * inv_w
                P_uk = max(m2_acc * inv_w - m_uk * m_uk, 1e-12)
                for j in range(n_act):
                    ws_u[j] *= inv_w
                c_disc_uk = discrete_weighted_crps_nb(xs_u, ws_u, n_act, xt)
            else:
                fb_per_path[4, p] += 1
                v22_fb = l21 * l21 + l22 * l22
                m_uk, P_uk = truncated_normal_moments(mu2, v22_fb, b)
                c_disc_uk = upper_trunc_normal_crps_scalar(mu2, math.sqrt(v22_fb), b, xt)
            tau_uk, beta_uk, mu_t_uk, sig_t_uk, _, exp_flag_uk, rho_uk = moments_to_canonical_tg(m_uk, P_uk, b)
            exp_per_path[4, p] += exp_flag_uk
            if rho_uk > max_rho_path[4, p]:
                max_rho_path[4, p] = rho_uk
            means[4, p, k] = m_uk
            vars_arr[4, p, k] = P_uk
            crps_out[4, p, k] = (
                exp_upper_crps_scalar(b, beta_uk, xt)
                if exp_flag_uk == 1
                else upper_trunc_normal_crps_scalar(mu_t_uk, sig_t_uk, b, xt)
            )
            crps_disc[4, p, k] = c_disc_uk

            # --- (7) BC-SKF-Secant (q_sec) ---
            mu1, mu2, l11, l21, l22 = _canonical_biv_params(
                tau_sec, beta_sec, yk, phi_a, q_proc, r_obs, b, mu
            )
            c1 = (b - mu1) / l11
            n1 = _fill_hybrid_1d_rule_bl(
                c1, l11, delta_bl, gh1_z, gh1_lw, gl_u, gl_lw_base, gl_in_u, gl_in_lw_base,
                c_sw, use_bl, z1_buf, lw1_buf
            )
            n_act = 0
            max_lw = -1e300
            for ii in range(n1):
                z1 = z1_buf[ii]
                x1n = mu1 + l11 * z1
                if x1n >= b:
                    continue
                lw1 = lw1_buf[ii]
                c2 = (b - mu2 - l21 * z1) / l22
                n2 = _fill_hybrid_1d_rule_bl(
                    c2, l22, delta_bl, gh1_z, gh1_lw, gl_u, gl_lw_base, gl_in_u, gl_in_lw_base,
                    c_sw, use_bl, z2_buf, lw2_buf
                )
                for jj in range(n2):
                    x2n = mu2 + l21 * z1 + l22 * z2_buf[jj]
                    if x2n >= b:
                        continue
                    qn = _eval_bridge_kernel_mode(x1n, x2n, b, scale_b, eta_half, eta_full, sign_bm, 1)
                    if qn > 0.0:
                        lw = lw1 + lw2_buf[jj] + math.log(qn)
                        xs_buf[n_act] = x2n
                        lw_buf[n_act] = lw
                        if lw > max_lw:
                            max_lw = lw
                        n_act += 1
            if n_act > 0 and max_lw > -1e200:
                w_sum = 0.0
                m_acc = 0.0
                m2_acc = 0.0
                for j in range(n_act):
                    we = math.exp(lw_buf[j] - max_lw)
                    ws_buf[j] = we
                    w_sum += we
                    m_acc += we * xs_buf[j]
                    m2_acc += we * xs_buf[j] * xs_buf[j]
                inv_w = 1.0 / w_sum
                m_sec = m_acc * inv_w
                P_sec = max(m2_acc * inv_w - m_sec * m_sec, 1e-12)
                for j in range(n_act):
                    ws_buf[j] *= inv_w
                c_disc_sec = discrete_weighted_crps_nb(xs_buf, ws_buf, n_act, xt)
            else:
                fb_per_path[7, p] += 1
                v22_fb = l21 * l21 + l22 * l22
                m_sec, P_sec = truncated_normal_moments(mu2, v22_fb, b)
                c_disc_sec = upper_trunc_normal_crps_scalar(mu2, math.sqrt(v22_fb), b, xt)
            tau_sec, beta_sec, mu_t_sec, sig_t_sec, P_rep_sec, exp_flag_sec, rho_sec = moments_to_canonical_tg(
                m_sec, P_sec, b
            )
            exp_per_path[7, p] += exp_flag_sec
            if rho_sec > max_rho_path[7, p]:
                max_rho_path[7, p] = rho_sec
            vrep_s = abs(P_rep_sec - P_sec) / max(P_sec, 1e-16)
            if vrep_s > max_vrep_path[7, p]:
                max_vrep_path[7, p] = vrep_s
            means[7, p, k] = m_sec
            vars_arr[7, p, k] = P_sec
            crps_out[7, p, k] = (
                exp_upper_crps_scalar(b, beta_sec, xt)
                if exp_flag_sec == 1
                else upper_trunc_normal_crps_scalar(mu_t_sec, sig_t_sec, b, xt)
            )
            crps_disc[7, p, k] = c_disc_sec

    fb_counts = np.zeros(n_methods, dtype=np.int64)
    exp_counts = np.zeros(n_methods, dtype=np.int64)
    max_rhos = np.zeros(n_methods, dtype=np.float64)
    max_vreps = np.zeros(n_methods, dtype=np.float64)
    for m_idx in range(n_methods):
        s_fb = 0
        s_ex = 0
        mr = 0.0
        mv = 0.0
        for p in range(n_paths):
            s_fb += fb_per_path[m_idx, p]
            s_ex += exp_per_path[m_idx, p]
            if max_rho_path[m_idx, p] > mr:
                mr = max_rho_path[m_idx, p]
            if max_vrep_path[m_idx, p] > mv:
                mv = max_vrep_path[m_idx, p]
        fb_counts[m_idx] = s_fb
        exp_counts[m_idx] = s_ex
        max_rhos[m_idx] = mr
        max_vreps[m_idx] = mv
    return (
        means,
        vars_arr,
        crps_out,
        crps_disc,
        forb_out,
        fb_counts,
        exp_counts,
        max_rhos,
        max_vreps,
        thm3_margins,
        nw_probs,
        quantiles,
    )


@nb.njit(cache=True, fastmath=False, parallel=True)
def run_single_kernel_mode_nb(
    X_true: np.ndarray,
    Y_obs: np.ndarray,
    alive_mask: np.ndarray,
    kappa: float,
    mu: float,
    sigma: float,
    r_obs: float,
    delta: float,
    m0: float,
    P0: float,
    b: float,
    gh1_z: np.ndarray,
    gh1_lw: np.ndarray,
    gl_u: np.ndarray,
    gl_lw_base: np.ndarray,
    gl_in_u: np.ndarray,
    gl_in_lw_base: np.ndarray,
    c_sw: float,
    use_bl: bool,
    kmode: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int, float]:
    """Run closed-cone F_TG_bar filter for a single bridge kernel mode (0..5)."""
    n_paths, K_steps = Y_obs.shape
    means = np.zeros((n_paths, K_steps), dtype=np.float64)
    vars_arr = np.zeros((n_paths, K_steps), dtype=np.float64)
    crps_arr = np.zeros((n_paths, K_steps), dtype=np.float64)
    nw05_arr = np.zeros((n_paths, K_steps), dtype=np.float64)
    max_rho_p = np.zeros(n_paths, dtype=np.float64)
    exp_p = np.zeros(n_paths, dtype=np.int64)
    max_vrep_p = np.zeros(n_paths, dtype=np.float64)

    kd = kappa * delta
    phi_a = math.exp(-kd)
    q_proc = (sigma * sigma / (2.0 * kappa)) * (-math.expm1(-2.0 * kd))
    scale_b = 2.0 * kappa / (sigma * sigma * math.sinh(kd))
    delta_bl = 1.0 / math.sqrt(max(scale_b, 1e-30))
    bm = b - mu
    sign_bm = 0 if abs(bm) < 1e-14 else (1 if bm > 0.0 else -1)
    eta_half = 2.0 * abs(bm) * (math.sinh(0.25 * kd) ** 2)
    eta_full = 2.0 * abs(bm) * (math.sinh(0.50 * kd) ** 2)
    tau0 = 1.0 / P0
    beta0 = (m0 - b) / P0
    n_cap = max(gl_u.shape[0] + gl_in_u.shape[0], gh1_z.shape[0]) + 2

    for p in nb.prange(n_paths):
        z1_buf = np.empty(n_cap, dtype=np.float64)
        lw1_buf = np.empty(n_cap, dtype=np.float64)
        z2_buf = np.empty(n_cap, dtype=np.float64)
        lw2_buf = np.empty(n_cap, dtype=np.float64)
        xs_buf = np.empty(n_cap * n_cap, dtype=np.float64)
        lw_buf = np.empty(n_cap * n_cap, dtype=np.float64)
        tau_c, beta_c = tau0, beta0
        for k in range(K_steps):
            if alive_mask[p, k] == 0:
                break
            yk = Y_obs[p, k]
            xt = X_true[p, k]
            mu1, mu2, l11, l21, l22 = _canonical_biv_params(
                tau_c, beta_c, yk, phi_a, q_proc, r_obs, b, mu
            )
            c1 = (b - mu1) / l11
            n1 = _fill_hybrid_1d_rule_bl(
                c1, l11, delta_bl, gh1_z, gh1_lw, gl_u, gl_lw_base, gl_in_u, gl_in_lw_base,
                c_sw, use_bl, z1_buf, lw1_buf
            )
            n_act = 0
            max_lw = -1e300
            for ii in range(n1):
                z1 = z1_buf[ii]
                x1n = mu1 + l11 * z1
                if x1n >= b:
                    continue
                lw1 = lw1_buf[ii]
                c2 = (b - mu2 - l21 * z1) / l22
                n2 = _fill_hybrid_1d_rule_bl(
                    c2, l22, delta_bl, gh1_z, gh1_lw, gl_u, gl_lw_base, gl_in_u, gl_in_lw_base,
                    c_sw, use_bl, z2_buf, lw2_buf
                )
                for jj in range(n2):
                    x2n = mu2 + l21 * z1 + l22 * z2_buf[jj]
                    if x2n >= b:
                        continue
                    qn = _eval_bridge_kernel_mode(x1n, x2n, b, scale_b, eta_half, eta_full, sign_bm, kmode)
                    if qn > 0.0:
                        lw = lw1 + lw2_buf[jj] + math.log(qn)
                        xs_buf[n_act] = x2n
                        lw_buf[n_act] = lw
                        if lw > max_lw:
                            max_lw = lw
                        n_act += 1
            if n_act > 0 and max_lw > -1e200:
                w_sum = 0.0
                m_acc = 0.0
                m2_acc = 0.0
                for j in range(n_act):
                    we = math.exp(lw_buf[j] - max_lw)
                    w_sum += we
                    m_acc += we * xs_buf[j]
                    m2_acc += we * xs_buf[j] * xs_buf[j]
                inv_w = 1.0 / w_sum
                m_c = m_acc * inv_w
                P_c = max(m2_acc * inv_w - m_c * m_c, 1e-12)
            else:
                m_c, P_c = truncated_normal_moments(mu2, l21 * l21 + l22 * l22, b)
            tau_c, beta_c, mu_t, sig_t, P_rep, exp_f, rho_c = moments_to_canonical_tg(m_c, P_c, b)
            exp_p[p] += exp_f
            if rho_c > max_rho_p[p]:
                max_rho_p[p] = rho_c
            vr = abs(P_rep - P_c) / max(P_c, 1e-16)
            if vr > max_vrep_p[p]:
                max_vrep_p[p] = vr
            means[p, k] = m_c
            vars_arr[p, k] = P_c
            crps_arr[p, k] = (
                exp_upper_crps_scalar(b, beta_c, xt)
                if exp_f == 1
                else upper_trunc_normal_crps_scalar(mu_t, sig_t, b, xt)
            )
            nw05_arr[p, k] = 1.0 - tg_cdf_scalar(b - 0.05, mu_t, sig_t, b, beta_c, exp_f)

    return means, vars_arr, crps_arr, nw05_arr, float(np.max(max_rho_p)), int(np.sum(exp_p)), float(np.max(max_vrep_p))


@nb.njit(cache=True, fastmath=False, parallel=True)
def run_pde_only_nb(
    X_true: np.ndarray,
    Y_obs: np.ndarray,
    alive_mask: np.ndarray,
    r_obs: float,
    m0: float,
    P0: float,
    b: float,
    x_grid: np.ndarray,
    K_pde: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parallel standalone expm FP-PDE filter (returns means, vars, crps, nw05)."""
    n_paths, K_steps = X_true.shape
    M_grid = x_grid.shape[0]
    means = np.zeros((n_paths, K_steps), dtype=np.float64)
    vars_arr = np.zeros((n_paths, K_steps), dtype=np.float64)
    crps_arr = np.zeros((n_paths, K_steps), dtype=np.float64)
    nw05_arr = np.zeros((n_paths, K_steps), dtype=np.float64)

    p_init = np.empty(M_grid, dtype=np.float64)
    max_lp = -1e300
    for i in range(M_grid):
        lp = -0.5 * ((x_grid[i] - m0) ** 2) / P0
        p_init[i] = lp
        if lp > max_lp:
            max_lp = lp
    s0 = 0.0
    for i in range(M_grid):
        p_init[i] = math.exp(p_init[i] - max_lp)
        s0 += p_init[i]
    for i in range(M_grid):
        p_init[i] /= s0
    inv_r = 1.0 / r_obs

    for p in nb.prange(n_paths):
        p_cur = np.empty(M_grid, dtype=np.float64)
        p_pred = np.empty(M_grid, dtype=np.float64)
        for i in range(M_grid):
            p_cur[i] = p_init[i]
        for k in range(K_steps):
            if alive_mask[p, k] == 0:
                break
            yk = Y_obs[p, k]
            xt = X_true[p, k]
            for j in range(M_grid):
                acc = 0.0
                for i in range(M_grid):
                    acc += K_pde[j, i] * p_cur[i]
                p_pred[j] = acc
            max_ll = -1e300
            for j in range(M_grid):
                if p_pred[j] > 0.0:
                    ll = math.log(p_pred[j]) - 0.5 * (yk - x_grid[j]) * (yk - x_grid[j]) * inv_r
                    if ll > max_ll:
                        max_ll = ll
            w_sum = 0.0
            for j in range(M_grid):
                if p_pred[j] > 0.0:
                    ll = math.log(p_pred[j]) - 0.5 * (yk - x_grid[j]) * (yk - x_grid[j]) * inv_r
                    val = math.exp(ll - max_ll)
                else:
                    val = 0.0
                p_cur[j] = val
                w_sum += val
            inv_w = 1.0 / max(w_sum, 1e-300)
            m_v = 0.0
            for j in range(M_grid):
                p_cur[j] *= inv_w
                m_v += p_cur[j] * x_grid[j]
            v_v = 0.0
            for j in range(M_grid):
                d = x_grid[j] - m_v
                v_v += p_cur[j] * d * d
            ps = 0.0
            for j in range(M_grid - 1, -1, -1):
                if x_grid[j] > b - 0.05:
                    ps += p_cur[j]
                else:
                    break
            means[p, k] = m_v
            vars_arr[p, k] = v_v
            crps_arr[p, k] = grid_cdf_crps_nb(x_grid, p_cur, xt)
            nw05_arr[p, k] = ps
    return means, vars_arr, crps_arr, nw05_arr


@nb.njit(cache=True, fastmath=False)
def run_cn_pde_filter_nb(
    X_true: np.ndarray,
    Y_obs: np.ndarray,
    alive_mask: np.ndarray,
    r_obs: float,
    m0: float,
    P0: float,
    x_grid: np.ndarray,
    rhs_sub: np.ndarray,
    rhs_diag: np.ndarray,
    rhs_sup: np.ndarray,
    c_prime: np.ndarray,
    inv_denom: np.ndarray,
    a_sub: np.ndarray,
    n_sub: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_paths, K_steps = X_true.shape
    M_grid = x_grid.shape[0]
    means = np.zeros((n_paths, K_steps), dtype=np.float64)
    vars_arr = np.zeros((n_paths, K_steps), dtype=np.float64)
    crps_arr = np.zeros((n_paths, K_steps), dtype=np.float64)

    p_init = np.empty(M_grid, dtype=np.float64)
    max_lp = -1e300
    for i in range(M_grid):
        lp = -0.5 * ((x_grid[i] - m0) ** 2) / P0
        p_init[i] = lp
        if lp > max_lp:
            max_lp = lp
    s0 = 0.0
    for i in range(M_grid):
        p_init[i] = math.exp(p_init[i] - max_lp)
        s0 += p_init[i]
    for i in range(M_grid):
        p_init[i] /= s0

    p_cur = np.empty(M_grid, dtype=np.float64)
    p_pred = np.empty(M_grid, dtype=np.float64)
    rhs_buf = np.empty(M_grid, dtype=np.float64)
    inv_r = 1.0 / r_obs

    for p in range(n_paths):
        for i in range(M_grid):
            p_cur[i] = p_init[i]
        for k in range(K_steps):
            if alive_mask[p, k] == 0:
                break
            yk = Y_obs[p, k]
            xt = X_true[p, k]
            _cn_step_nb(
                p_cur, p_pred, rhs_buf, rhs_sub, rhs_diag, rhs_sup, c_prime, inv_denom, a_sub, n_sub
            )
            max_ll = -1e300
            for j in range(M_grid):
                if p_pred[j] > 0.0:
                    ll = math.log(p_pred[j]) - 0.5 * (yk - x_grid[j]) * (yk - x_grid[j]) * inv_r
                    if ll > max_ll:
                        max_ll = ll
            w_sum = 0.0
            for j in range(M_grid):
                if p_pred[j] > 0.0:
                    ll = math.log(p_pred[j]) - 0.5 * (yk - x_grid[j]) * (yk - x_grid[j]) * inv_r
                    val = math.exp(ll - max_ll)
                else:
                    val = 0.0
                p_cur[j] = val
                w_sum += val
            inv_w = 1.0 / max(w_sum, 1e-300)
            m_v = 0.0
            for j in range(M_grid):
                p_cur[j] *= inv_w
                m_v += p_cur[j] * x_grid[j]
            v_v = 0.0
            for j in range(M_grid):
                d = x_grid[j] - m_v
                v_v += p_cur[j] * d * d
            means[p, k] = m_v
            vars_arr[p, k] = v_v
            crps_arr[p, k] = grid_cdf_crps_nb(x_grid, p_cur, xt)
    return means, vars_arr, crps_arr


@nb.njit(cache=True, fastmath=False)
def run_pf_bridge_nb(
    X_true: np.ndarray,
    Y_obs: np.ndarray,
    alive_mask: np.ndarray,
    kappa: float,
    mu: float,
    sigma: float,
    r_obs: float,
    delta: float,
    m0: float,
    P0: float,
    b: float,
    n_particles: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Endpoint-truncated locally-optimal proposal Particle Filter with three-tangent
    bridge survival weights and systematic resampling (ESS < 0.5 * Np).
    """
    np.random.seed(seed)
    n_paths, K_steps = X_true.shape
    means = np.zeros((n_paths, K_steps), dtype=np.float64)
    vars_arr = np.zeros((n_paths, K_steps), dtype=np.float64)
    crps_arr = np.zeros((n_paths, K_steps), dtype=np.float64)

    kd = kappa * delta
    phi_a = math.exp(-kd)
    q_proc = (sigma * sigma / (2.0 * kappa)) * (-math.expm1(-2.0 * kd))
    scale_b = 2.0 * kappa / (sigma * sigma * math.sinh(kd))
    bm = b - mu
    sign_bm = 0 if abs(bm) < 1e-14 else (1 if bm > 0.0 else -1)
    eta_half = 2.0 * abs(bm) * (math.sinh(0.25 * kd) ** 2)
    eta_full = 2.0 * abs(bm) * (math.sinh(0.50 * kd) ** 2)

    S_loc = q_proc + r_obs
    inv_S_loc = 1.0 / S_loc
    k_opt = q_proc * inv_S_loc
    sd_opt = math.sqrt(q_proc * r_obs * inv_S_loc)
    sd0 = math.sqrt(P0)
    p_b0 = _norm_cdf((b - m0) / sd0)

    parts = np.empty(n_particles, dtype=np.float64)
    parts_new = np.empty(n_particles, dtype=np.float64)
    log_w = np.empty(n_particles, dtype=np.float64)
    w = np.empty(n_particles, dtype=np.float64)
    cdf_buf = np.empty(n_particles, dtype=np.float64)
    inv_N = 1.0 / float(n_particles)

    for p in range(n_paths):
        for i in range(n_particles):
            u = (i + np.random.random()) * inv_N
            xi = m0 + sd0 * _norm_ppf(max(u * p_b0, 1e-15))
            if xi >= b:
                xi = b - 1e-9
            parts[i] = xi
            log_w[i] = 0.0
        for k in range(K_steps):
            if alive_mask[p, k] == 0:
                break
            yk = Y_obs[p, k]
            xt = X_true[p, k]
            max_lw = -1e300
            for i in range(n_particles):
                x_prev = parts[i]
                m_tr = mu + phi_a * (x_prev - mu)
                m_opt = m_tr + k_opt * (yk - m_tr)
                z_b = (b - m_opt) / sd_opt
                p_trunc = _norm_cdf(z_b)
                if p_trunc > 1e-15:
                    u = np.random.random()
                    x_new = m_opt + sd_opt * _norm_ppf(max(u * p_trunc, 1e-15))
                    if x_new >= b:
                        x_new = b - 1e-9
                    log_p_trunc = math.log(p_trunc)
                else:
                    rate = -z_b / sd_opt
                    x_new = b + math.log(max(np.random.random(), 1e-15)) / max(rate, 1e-6)
                    log_p_trunc = -0.5 * z_b * z_b - math.log(max(-z_b, 1.0)) - 0.9189385332046727
                parts_new[i] = x_new
                qn = _eval_bridge_kernel_mode(x_prev, x_new, b, scale_b, eta_half, eta_full, sign_bm, 2)
                ll_obs = -0.5 * (yk - m_tr) * (yk - m_tr) * inv_S_loc
                lw = log_w[i] + ll_obs + log_p_trunc + math.log(qn) if qn > 1e-300 else -1e300
                log_w[i] = lw
                if lw > max_lw:
                    max_lw = lw
            if max_lw > -1e200:
                w_sum = 0.0
                for i in range(n_particles):
                    wi = math.exp(log_w[i] - max_lw)
                    w[i] = wi
                    w_sum += wi
                inv_w = 1.0 / w_sum
                m_v = 0.0
                ess_denom = 0.0
                for i in range(n_particles):
                    wi = w[i] * inv_w
                    w[i] = wi
                    m_v += wi * parts_new[i]
                    ess_denom += wi * wi
                v_v = 0.0
                for i in range(n_particles):
                    d = parts_new[i] - m_v
                    v_v += w[i] * d * d
                ess = 1.0 / max(ess_denom, 1e-15)
            else:
                m_v = 0.0
                for i in range(n_particles):
                    w[i] = inv_N
                    m_v += inv_N * parts_new[i]
                v_v = 0.0
                for i in range(n_particles):
                    d = parts_new[i] - m_v
                    v_v += inv_N * d * d
                ess = 0.0
            means[p, k] = m_v
            vars_arr[p, k] = v_v
            crps_arr[p, k] = discrete_weighted_crps_nb(parts_new, w, n_particles, xt)
            if ess < 0.5 * n_particles:
                acc = 0.0
                for i in range(n_particles):
                    acc += w[i]
                    cdf_buf[i] = acc
                cdf_buf[n_particles - 1] = 1.0
                u0 = np.random.random() * inv_N
                j = 0
                for i in range(n_particles):
                    ui = u0 + i * inv_N
                    while j < n_particles - 1 and cdf_buf[j] < ui:
                        j += 1
                    parts[i] = parts_new[j]
                    log_w[i] = 0.0
            else:
                for i in range(n_particles):
                    parts[i] = parts_new[i]
                    log_w[i] = math.log(max(w[i], 1e-300))
    return means, vars_arr, crps_arr


# ---- Strictly Single-Thread Timing Kernels (parallel=False) ----


@nb.njit(cache=True, fastmath=False)
def time_single_filter_bc_nb(
    Y_obs: np.ndarray,
    alive_mask: np.ndarray,
    kappa: float,
    mu: float,
    sigma: float,
    r_obs: float,
    delta: float,
    m0: float,
    P0: float,
    b: float,
    gh1_z: np.ndarray,
    gh1_lw: np.ndarray,
    gl_u: np.ndarray,
    gl_lw_base: np.ndarray,
    gl_in_u: np.ndarray,
    gl_in_lw_base: np.ndarray,
    c_sw: float,
    gh2_pts: np.ndarray,
    gh2_w: np.ndarray,
    use_gh_mode: bool,
    use_bl: bool,
) -> float:
    n_paths, K_steps = Y_obs.shape
    kd = kappa * delta
    phi_a = math.exp(-kd)
    q_proc = (sigma * sigma / (2.0 * kappa)) * (-math.expm1(-2.0 * kd))
    scale_b = 2.0 * kappa / (sigma * sigma * math.sinh(kd))
    delta_bl = 1.0 / math.sqrt(max(scale_b, 1e-30))
    bm = b - mu
    sign_bm = 0 if abs(bm) < 1e-14 else (1 if bm > 0.0 else -1)
    eta_half = 2.0 * abs(bm) * (math.sinh(0.25 * kd) ** 2)
    eta_full = 2.0 * abs(bm) * (math.sinh(0.50 * kd) ** 2)
    z1_buf = np.empty(16, dtype=np.float64)
    lw1_buf = np.empty(16, dtype=np.float64)
    z2_buf = np.empty(16, dtype=np.float64)
    lw2_buf = np.empty(16, dtype=np.float64)
    xs_buf = np.empty(256, dtype=np.float64)
    lw_buf = np.empty(256, dtype=np.float64)
    tau0 = 1.0 / P0
    beta0 = (m0 - b) / P0
    checksum = 0.0

    for p in range(n_paths):
        tau_bc = tau0
        beta_bc = beta0
        for k in range(K_steps):
            if alive_mask[p, k] == 0:
                break
            yk = Y_obs[p, k]
            mu1, mu2, l11, l21, l22 = _canonical_biv_params(
                tau_bc, beta_bc, yk, phi_a, q_proc, r_obs, b, mu
            )
            if use_gh_mode:
                w_sum = 0.0
                m_acc = 0.0
                m2_acc = 0.0
                for j in range(gh2_pts.shape[0]):
                    x1n = mu1 + l11 * gh2_pts[j, 0]
                    x2n = mu2 + l21 * gh2_pts[j, 0] + l22 * gh2_pts[j, 1]
                    qn = _eval_bridge_kernel_mode(x1n, x2n, b, scale_b, eta_half, eta_full, sign_bm, 2)
                    we = gh2_w[j] * qn
                    if we > 0.0:
                        w_sum += we
                        m_acc += we * x2n
                        m2_acc += we * x2n * x2n
                if w_sum > 1e-14:
                    inv_w = 1.0 / w_sum
                    m_bc = m_acc * inv_w
                    P_bc = max(m2_acc * inv_w - m_bc * m_bc, 1e-12)
                else:
                    m_bc, P_bc = truncated_normal_moments(mu2, l21 * l21 + l22 * l22, b)
            else:
                c1 = (b - mu1) / l11
                n1 = _fill_hybrid_1d_rule_bl(
                    c1, l11, delta_bl, gh1_z, gh1_lw, gl_u, gl_lw_base, gl_in_u, gl_in_lw_base,
                    c_sw, use_bl, z1_buf, lw1_buf
                )
                n_act = 0
                max_lw = -1e300
                for ii in range(n1):
                    z1 = z1_buf[ii]
                    x1n = mu1 + l11 * z1
                    if x1n >= b:
                        continue
                    lw1 = lw1_buf[ii]
                    c2 = (b - mu2 - l21 * z1) / l22
                    n2 = _fill_hybrid_1d_rule_bl(
                        c2, l22, delta_bl, gh1_z, gh1_lw, gl_u, gl_lw_base, gl_in_u, gl_in_lw_base,
                        c_sw, use_bl, z2_buf, lw2_buf
                    )
                    for jj in range(n2):
                        x2n = mu2 + l21 * z1 + l22 * z2_buf[jj]
                        if x2n >= b:
                            continue
                        qn = _eval_bridge_kernel_mode(x1n, x2n, b, scale_b, eta_half, eta_full, sign_bm, 2)
                        if qn > 0.0:
                            lw = lw1 + lw2_buf[jj] + math.log(qn)
                            xs_buf[n_act] = x2n
                            lw_buf[n_act] = lw
                            if lw > max_lw:
                                max_lw = lw
                            n_act += 1
                if n_act > 0 and max_lw > -1e200:
                    w_sum = 0.0
                    m_acc = 0.0
                    m2_acc = 0.0
                    for j in range(n_act):
                        we = math.exp(lw_buf[j] - max_lw)
                        w_sum += we
                        m_acc += we * xs_buf[j]
                        m2_acc += we * xs_buf[j] * xs_buf[j]
                    inv_w = 1.0 / w_sum
                    m_bc = m_acc * inv_w
                    P_bc = max(m2_acc * inv_w - m_bc * m_bc, 1e-12)
                else:
                    m_bc, P_bc = truncated_normal_moments(mu2, l21 * l21 + l22 * l22, b)
            tau_bc, beta_bc, _, _, _, _, _ = moments_to_canonical_tg(m_bc, P_bc, b)
            checksum += m_bc
    return checksum


@nb.njit(cache=True, fastmath=False)
def time_single_filter_simple_nb(
    Y_obs: np.ndarray,
    alive_mask: np.ndarray,
    kappa: float,
    mu: float,
    sigma: float,
    r_obs: float,
    delta: float,
    m0: float,
    P0: float,
    b: float,
    mode: int,
) -> float:
    n_paths, K_steps = Y_obs.shape
    kd = kappa * delta
    phi_a = math.exp(-kd)
    q_proc = (sigma * sigma / (2.0 * kappa)) * (-math.expm1(-2.0 * kd))
    scale_b = 2.0 * kappa / (sigma * sigma * math.sinh(kd))
    bm = b - mu
    sign_bm = 0 if abs(bm) < 1e-14 else (1 if bm > 0.0 else -1)
    eta_half = 2.0 * abs(bm) * (math.sinh(0.25 * kd) ** 2)
    eta_full = 2.0 * abs(bm) * (math.sinh(0.50 * kd) ** 2)
    u_scale = math.sqrt(3.0)
    u_pts = np.array(
        [[0.0, 0.0], [u_scale, 0.0], [-u_scale, 0.0], [0.0, u_scale], [0.0, -u_scale]],
        dtype=np.float64,
    )
    u_w = np.array([1.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0], dtype=np.float64)
    tau0 = 1.0 / P0
    beta0 = (m0 - b) / P0
    checksum = 0.0
    for p in range(n_paths):
        if mode == 0:
            m_c, P_c = m0, P0
        elif mode == 1:
            m_c, P_c = truncated_normal_moments(m0, P0, b)
        else:
            tau_c, beta_c = tau0, beta0
        for k in range(K_steps):
            if alive_mask[p, k] == 0:
                break
            yk = Y_obs[p, k]
            if mode == 0:
                mp = mu + phi_a * (m_c - mu)
                Pp = phi_a * phi_a * P_c + q_proc
                Kg = Pp / (Pp + r_obs)
                m_c = mp + Kg * (yk - mp)
                P_c = (1.0 - Kg) * Pp
                checksum += m_c
            elif mode == 1:
                mp = mu + phi_a * (m_c - mu)
                Pp = phi_a * phi_a * P_c + q_proc
                Kg = Pp / (Pp + r_obs)
                m_c, P_c = truncated_normal_moments(mp + Kg * (yk - mp), (1.0 - Kg) * Pp, b)
                checksum += m_c
            else:
                mu1, mu2, l11, l21, l22 = _canonical_biv_params(
                    tau_c, beta_c, yk, phi_a, q_proc, r_obs, b, mu
                )
                w_sum = 0.0
                m_acc = 0.0
                m2_acc = 0.0
                for j in range(5):
                    x1n = mu1 + l11 * u_pts[j, 0]
                    x2n = mu2 + l21 * u_pts[j, 0] + l22 * u_pts[j, 1]
                    qn = _eval_bridge_kernel_mode(x1n, x2n, b, scale_b, eta_half, eta_full, sign_bm, 2)
                    we = u_w[j] * qn
                    if we > 0.0:
                        w_sum += we
                        m_acc += we * x2n
                        m2_acc += we * x2n * x2n
                if w_sum > 1e-14:
                    inv_w = 1.0 / w_sum
                    m_u = m_acc * inv_w
                    P_u = max(m2_acc * inv_w - m_u * m_u, 1e-12)
                else:
                    m_u, P_u = truncated_normal_moments(mu2, l21 * l21 + l22 * l22, b)
                tau_c, beta_c, _, _, _, _, _ = moments_to_canonical_tg(m_u, P_u, b)
                checksum += m_u
    return checksum


@nb.njit(cache=True, fastmath=False)
def time_single_filter_expm_nb(
    Y_obs: np.ndarray,
    alive_mask: np.ndarray,
    r_obs: float,
    m0: float,
    P0: float,
    x_grid: np.ndarray,
    K_pde: np.ndarray,
) -> float:
    n_paths, K_steps = Y_obs.shape
    M_grid = x_grid.shape[0]
    p_init = np.empty(M_grid, dtype=np.float64)
    max_lp = -1e300
    for i in range(M_grid):
        lp = -0.5 * ((x_grid[i] - m0) ** 2) / P0
        p_init[i] = lp
        if lp > max_lp:
            max_lp = lp
    s0 = 0.0
    for i in range(M_grid):
        p_init[i] = math.exp(p_init[i] - max_lp)
        s0 += p_init[i]
    for i in range(M_grid):
        p_init[i] /= s0
    p_cur = np.empty(M_grid, dtype=np.float64)
    p_pred = np.empty(M_grid, dtype=np.float64)
    inv_r = 1.0 / r_obs
    checksum = 0.0
    for p in range(n_paths):
        for i in range(M_grid):
            p_cur[i] = p_init[i]
        for k in range(K_steps):
            if alive_mask[p, k] == 0:
                break
            yk = Y_obs[p, k]
            for j in range(M_grid):
                acc = 0.0
                for i in range(M_grid):
                    acc += K_pde[j, i] * p_cur[i]
                p_pred[j] = acc
            max_ll = -1e300
            for j in range(M_grid):
                if p_pred[j] > 0.0:
                    ll = math.log(p_pred[j]) - 0.5 * (yk - x_grid[j]) * (yk - x_grid[j]) * inv_r
                    if ll > max_ll:
                        max_ll = ll
            w_sum = 0.0
            for j in range(M_grid):
                if p_pred[j] > 0.0:
                    ll = math.log(p_pred[j]) - 0.5 * (yk - x_grid[j]) * (yk - x_grid[j]) * inv_r
                    val = math.exp(ll - max_ll)
                else:
                    val = 0.0
                p_cur[j] = val
                w_sum += val
            inv_w = 1.0 / max(w_sum, 1e-300)
            m_v = 0.0
            for j in range(M_grid):
                p_cur[j] *= inv_w
                m_v += p_cur[j] * x_grid[j]
            checksum += m_v
    return checksum


@nb.njit(cache=True, fastmath=False)
def time_single_filter_cn_nb(
    Y_obs: np.ndarray,
    alive_mask: np.ndarray,
    r_obs: float,
    m0: float,
    P0: float,
    x_grid: np.ndarray,
    rhs_sub: np.ndarray,
    rhs_diag: np.ndarray,
    rhs_sup: np.ndarray,
    c_prime: np.ndarray,
    inv_denom: np.ndarray,
    a_sub: np.ndarray,
    n_sub: int,
) -> float:
    n_paths, K_steps = Y_obs.shape
    M_grid = x_grid.shape[0]
    p_init = np.empty(M_grid, dtype=np.float64)
    max_lp = -1e300
    for i in range(M_grid):
        lp = -0.5 * ((x_grid[i] - m0) ** 2) / P0
        p_init[i] = lp
        if lp > max_lp:
            max_lp = lp
    s0 = 0.0
    for i in range(M_grid):
        p_init[i] = math.exp(p_init[i] - max_lp)
        s0 += p_init[i]
    for i in range(M_grid):
        p_init[i] /= s0
    p_cur = np.empty(M_grid, dtype=np.float64)
    p_pred = np.empty(M_grid, dtype=np.float64)
    rhs_buf = np.empty(M_grid, dtype=np.float64)
    inv_r = 1.0 / r_obs
    checksum = 0.0
    for p in range(n_paths):
        for i in range(M_grid):
            p_cur[i] = p_init[i]
        for k in range(K_steps):
            if alive_mask[p, k] == 0:
                break
            yk = Y_obs[p, k]
            _cn_step_nb(
                p_cur, p_pred, rhs_buf, rhs_sub, rhs_diag, rhs_sup, c_prime, inv_denom, a_sub, n_sub
            )
            max_ll = -1e300
            for j in range(M_grid):
                if p_pred[j] > 0.0:
                    ll = math.log(p_pred[j]) - 0.5 * (yk - x_grid[j]) * (yk - x_grid[j]) * inv_r
                    if ll > max_ll:
                        max_ll = ll
            w_sum = 0.0
            for j in range(M_grid):
                if p_pred[j] > 0.0:
                    ll = math.log(p_pred[j]) - 0.5 * (yk - x_grid[j]) * (yk - x_grid[j]) * inv_r
                    val = math.exp(ll - max_ll)
                else:
                    val = 0.0
                p_cur[j] = val
                w_sum += val
            inv_w = 1.0 / max(w_sum, 1e-300)
            m_v = 0.0
            for j in range(M_grid):
                p_cur[j] *= inv_w
                m_v += p_cur[j] * x_grid[j]
            checksum += m_v
    return checksum


@nb.njit(cache=True, fastmath=False)
def time_var_dt_cn_nb(
    Y_obs: np.ndarray,
    alive_mask: np.ndarray,
    deltas: np.ndarray,
    r_obs: float,
    m0: float,
    P0: float,
    x_grid: np.ndarray,
    L_sub: np.ndarray,
    L_diag: np.ndarray,
    L_sup: np.ndarray,
    n_sub: int,
) -> Tuple[np.ndarray, float]:
    """Single-thread CN-PDE with per-step tridiagonal refactorization under varying Delta_k."""
    n_paths, K_steps = Y_obs.shape
    M_grid = x_grid.shape[0]
    means = np.zeros((n_paths, K_steps), dtype=np.float64)
    p_init = np.empty(M_grid, dtype=np.float64)
    max_lp = -1e300
    for i in range(M_grid):
        lp = -0.5 * ((x_grid[i] - m0) ** 2) / P0
        p_init[i] = lp
        if lp > max_lp:
            max_lp = lp
    s0 = 0.0
    for i in range(M_grid):
        p_init[i] = math.exp(p_init[i] - max_lp)
        s0 += p_init[i]
    for i in range(M_grid):
        p_init[i] /= s0
    p_cur = np.empty(M_grid, dtype=np.float64)
    p_pred = np.empty(M_grid, dtype=np.float64)
    rhs_buf = np.empty(M_grid, dtype=np.float64)
    c_prime = np.empty(M_grid - 1, dtype=np.float64)
    inv_denom = np.empty(M_grid, dtype=np.float64)
    inv_r = 1.0 / r_obs
    checksum = 0.0
    for p in range(n_paths):
        for i in range(M_grid):
            p_cur[i] = p_init[i]
        for k in range(K_steps):
            if alive_mask[p, k] == 0:
                break
            yk = Y_obs[p, k]
            _cn_refactor_and_step_nb(
                p_cur, p_pred, rhs_buf, L_sub, L_diag, L_sup, c_prime, inv_denom, deltas[k], n_sub
            )
            max_ll = -1e300
            for j in range(M_grid):
                if p_pred[j] > 0.0:
                    ll = math.log(p_pred[j]) - 0.5 * (yk - x_grid[j]) * (yk - x_grid[j]) * inv_r
                    if ll > max_ll:
                        max_ll = ll
            w_sum = 0.0
            for j in range(M_grid):
                if p_pred[j] > 0.0:
                    ll = math.log(p_pred[j]) - 0.5 * (yk - x_grid[j]) * (yk - x_grid[j]) * inv_r
                    val = math.exp(ll - max_ll)
                else:
                    val = 0.0
                p_cur[j] = val
                w_sum += val
            inv_w = 1.0 / max(w_sum, 1e-300)
            m_v = 0.0
            for j in range(M_grid):
                p_cur[j] *= inv_w
                m_v += p_cur[j] * x_grid[j]
            means[p, k] = m_v
            checksum += m_v
    return means, checksum


@nb.njit(cache=True, fastmath=False)
def time_var_dt_bc_nb(
    Y_obs: np.ndarray,
    alive_mask: np.ndarray,
    deltas: np.ndarray,
    kappa: float,
    mu: float,
    sigma: float,
    r_obs: float,
    m0: float,
    P0: float,
    b: float,
    gh1_z: np.ndarray,
    gh1_lw: np.ndarray,
    gl_u: np.ndarray,
    gl_lw_base: np.ndarray,
    gl_in_u: np.ndarray,
    gl_in_lw_base: np.ndarray,
    c_sw: float,
) -> Tuple[np.ndarray, float]:
    """Single-thread BC-SKF recomputing step scalars per irregular Delta_k."""
    n_paths, K_steps = Y_obs.shape
    means = np.zeros((n_paths, K_steps), dtype=np.float64)
    bm = b - mu
    sign_bm = 0 if abs(bm) < 1e-14 else (1 if bm > 0.0 else -1)
    z1_buf = np.empty(16, dtype=np.float64)
    lw1_buf = np.empty(16, dtype=np.float64)
    z2_buf = np.empty(16, dtype=np.float64)
    lw2_buf = np.empty(16, dtype=np.float64)
    xs_buf = np.empty(256, dtype=np.float64)
    lw_buf = np.empty(256, dtype=np.float64)
    tau0 = 1.0 / P0
    beta0 = (m0 - b) / P0
    checksum = 0.0
    for p in range(n_paths):
        tau_bc, beta_bc = tau0, beta0
        for k in range(K_steps):
            if alive_mask[p, k] == 0:
                break
            yk = Y_obs[p, k]
            kd = kappa * deltas[k]
            phi_a = math.exp(-kd)
            q_proc = (sigma * sigma / (2.0 * kappa)) * (-math.expm1(-2.0 * kd))
            scale_b = 2.0 * kappa / (sigma * sigma * math.sinh(kd))
            delta_bl = 1.0 / math.sqrt(max(scale_b, 1e-30))
            eta_half = 2.0 * abs(bm) * (math.sinh(0.25 * kd) ** 2)
            eta_full = 2.0 * abs(bm) * (math.sinh(0.50 * kd) ** 2)
            mu1, mu2, l11, l21, l22 = _canonical_biv_params(
                tau_bc, beta_bc, yk, phi_a, q_proc, r_obs, b, mu
            )
            c1 = (b - mu1) / l11
            n1 = _fill_hybrid_1d_rule_bl(
                c1, l11, delta_bl, gh1_z, gh1_lw, gl_u, gl_lw_base, gl_in_u, gl_in_lw_base,
                c_sw, True, z1_buf, lw1_buf
            )
            n_act = 0
            max_lw = -1e300
            for ii in range(n1):
                z1 = z1_buf[ii]
                x1n = mu1 + l11 * z1
                if x1n >= b:
                    continue
                lw1 = lw1_buf[ii]
                c2 = (b - mu2 - l21 * z1) / l22
                n2 = _fill_hybrid_1d_rule_bl(
                    c2, l22, delta_bl, gh1_z, gh1_lw, gl_u, gl_lw_base, gl_in_u, gl_in_lw_base,
                    c_sw, True, z2_buf, lw2_buf
                )
                for jj in range(n2):
                    x2n = mu2 + l21 * z1 + l22 * z2_buf[jj]
                    if x2n >= b:
                        continue
                    qn = _eval_bridge_kernel_mode(x1n, x2n, b, scale_b, eta_half, eta_full, sign_bm, 2)
                    if qn > 0.0:
                        lw = lw1 + lw2_buf[jj] + math.log(qn)
                        xs_buf[n_act] = x2n
                        lw_buf[n_act] = lw
                        if lw > max_lw:
                            max_lw = lw
                        n_act += 1
            if n_act > 0 and max_lw > -1e200:
                w_sum = 0.0
                m_acc = 0.0
                m2_acc = 0.0
                for j in range(n_act):
                    we = math.exp(lw_buf[j] - max_lw)
                    w_sum += we
                    m_acc += we * xs_buf[j]
                    m2_acc += we * xs_buf[j] * xs_buf[j]
                inv_w = 1.0 / w_sum
                m_bc = m_acc * inv_w
                P_bc = max(m2_acc * inv_w - m_bc * m_bc, 1e-12)
            else:
                m_bc, P_bc = truncated_normal_moments(mu2, l21 * l21 + l22 * l22, b)
            tau_bc, beta_bc, _, _, _, _, _ = moments_to_canonical_tg(m_bc, P_bc, b)
            means[p, k] = m_bc
            checksum += m_bc
    return means, checksum


# ==============================================================================
# 7. Experiment Suites (Exp 1, 2A, 2B, 2C, 3, 4)
# ==============================================================================


def run_exp1_bridge_verification(quick: bool = False):
    print("[Exp 1] Running unified Theorem 1 verification (40 configs, 2-end vs 3-tan, searched max half-gap)...")
    n_mc = 40_000 if quick else 400_000
    M_hi = 800 if quick else 1600
    M_lo = 400 if quick else 800

    p_vol_bmu = bnr_volterra_bridge_crossing_nb(-0.35, -0.25, 0.0, 1.0, 0.0, 1.0, 0.5, M_hi)
    p_exact_bmu = math.exp(-2.0 * 1.0 * 0.35 * 0.25 / (1.0 * math.sinh(0.5)))
    vol_bmu_err = abs(p_vol_bmu - p_exact_bmu)

    kd_list = [0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.00, 1.40, 2.00]
    regimes = [
        ("Super-Near", 1.5, 1.15, 1.25),
        ("Super-Mod", 1.5, 0.50, 0.80),
        ("Sub-Near", -1.0, -1.35, -1.25),
        ("Sub-Mod", -1.0, -2.00, -1.70),
    ]
    ss = np.random.SeedSequence(20260401)
    seeds = [int(s.generate_state(1)[0]) for s in ss.spawn(len(regimes) * len(kd_list))]

    rows = []
    idx_s = 0
    for reg_name, b_val, x_val, y_val in regimes:
        for kd in kd_list:
            q_low, q_high, q_mid, p_low, p_high, p_mid = bridge_crossing_bounds_scalar(
                x_val, y_val, b_val, 1.0, 0.0, 1.0, kd
            )
            p_vol_hi = bnr_volterra_bridge_crossing_nb(x_val, y_val, b_val, 1.0, 0.0, 1.0, kd, M_hi)
            p_vol_lo = bnr_volterra_bridge_crossing_nb(x_val, y_val, b_val, 1.0, 0.0, 1.0, kd, M_lo)
            mesh_diff = abs(p_vol_hi - p_vol_lo)
            p_mc, mc_se, knot_hits = rao_blackwell_bridge_mc_nb(
                x_val, y_val, b_val, 1.0, 0.0, 1.0, kd, n_paths=n_mc, n_sub=200, seed=seeds[idx_s]
            )
            idx_s += 1
            exp_hits = n_mc * p_vol_hi
            mc_inf = exp_hits >= 20.0
            mc_z = abs(p_mc - p_vol_hi) / mc_se if (mc_inf and mc_se > 0.0) else np.nan
            strict_ok = (p_low < p_vol_hi) and (p_vol_hi < p_high)
            rows.append(
                {
                    "regime": reg_name,
                    "b": b_val,
                    "x": x_val,
                    "y": y_val,
                    "kappa_delta": kd,
                    "p_low": p_low,
                    "p_vol": p_vol_hi,
                    "mesh_diff": mesh_diff,
                    "p_high": p_high,
                    "p_mid": p_mid,
                    "p_mc": p_mc,
                    "mc_se": mc_se,
                    "mc_knot_hits": knot_hits,
                    "mc_informative": mc_inf,
                    "mc_z": mc_z,
                    "gap": p_high - p_low,
                    "mid_err": abs(p_mid - p_vol_hi),
                    "strict_bracket_valid": strict_ok,
                }
            )
    df_tab1 = pd.DataFrame(rows)
    assert int(df_tab1["strict_bracket_valid"].sum()) == len(df_tab1), "Strict unrounded bracket check failed!"

    # Exp 1B: 2D grid-searched max half-gap (650x650 on [1e-5, 25]^2 + local Nelder-Mead refinement)
    xi_grid = np.unique(np.concatenate([np.geomspace(1e-5, 25.0, 500), np.linspace(0.01, 4.0, 150)]))
    XX, YY = np.meshgrid(xi_grid, xi_grid, indexing="ij")
    rate_rows = []
    for sign_label, b_val, reg_pair in [
        ("b_gt_mu (+1.5)", 1.5, ("Super-Near", "Super-Mod")),
        ("b_lt_mu (-1.0)", -1.0, ("Sub-Near", "Sub-Mod")),
    ]:
        bm = abs(b_val)
        for kd in kd_list:
            alpha = 2.0 / math.sinh(kd)
            eta = 2.0 * bm * (math.sinh(0.25 * kd) ** 2)
            eta_t = 2.0 * bm * (math.sinh(0.50 * kd) ** 2)
            lead = math.sqrt(eta * eta_t / (math.e * math.sinh(kd)))
            sec_term = (eta * eta / math.sinh(kd)) if b_val > 0 else (2.0 * eta * eta_t / math.sinh(kd))
            bound_uncapped = lead + sec_term
            bound_capped = min(0.5, bound_uncapped)
            q_sec = -np.expm1(-alpha * XX * YY)
            if b_val > 0:
                q0 = -np.expm1(-alpha * XX * (YY + eta_t))
                qm = -np.expm1(-alpha * (XX + eta) * (YY + eta))
                qd = -np.expm1(-alpha * (XX + eta_t) * YY)
                hg3 = 0.5 * (np.minimum(np.minimum(q0, qm), qd) - q_sec)
                hg2 = 0.5 * (np.minimum(q0, qd) - q_sec)
            else:
                q0 = -np.expm1(-alpha * XX * np.maximum(YY - eta_t, 0.0))
                qm = -np.expm1(-alpha * np.maximum(XX - eta, 0.0) * np.maximum(YY - eta, 0.0))
                qd = -np.expm1(-alpha * np.maximum(XX - eta_t, 0.0) * YY)
                hg3 = 0.5 * (q_sec - np.maximum(np.maximum(q0, qm), qd))
                hg2 = 0.5 * (q_sec - np.maximum(q0, qd))

            idx_max = np.unravel_index(int(np.argmax(hg3)), hg3.shape)
            x0_opt = [float(XX[idx_max]), float(YY[idx_max])]
            # Local Nelder-Mead refinement on positive quadrant
            def neg_hg3(uv):
                u, v = uv[0], uv[1]
                if u <= 0.0 or v <= 0.0:
                    return 0.0
                qs = -math.expm1(-alpha * u * v)
                if b_val > 0:
                    qt = -math.expm1(-alpha * min(u * (v + eta_t), (u + eta) * (v + eta), (u + eta_t) * v))
                    return -0.5 * (qt - qs)
                else:
                    qt = -math.expm1(
                        -alpha
                        * max(
                            u * max(v - eta_t, 0.0),
                            max(u - eta, 0.0) * max(v - eta, 0.0),
                            max(u - eta_t, 0.0) * v,
                        )
                    )
                    return -0.5 * (qs - qt)

            res_opt = minimize(neg_hg3, x0_opt, method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-11})
            searched_3tan = max(float(hg3[idx_max]), float(-res_opt.fun))
            searched_2end = float(np.max(hg2))
            max_vol_err = float(
                df_tab1[(df_tab1["regime"].isin(reg_pair)) & (df_tab1["kappa_delta"] == kd)]["mid_err"].max()
            )
            rate_rows.append(
                {
                    "case": sign_label,
                    "b_minus_mu": b_val,
                    "kappa_delta": kd,
                    "grid_searched_max_half_gap": searched_3tan,
                    "two_end_max_half_gap": searched_2end,
                    "ratio_2end_over_3tan": searched_2end / max(searched_3tan, 1e-15),
                    "proved_bound_uncapped": bound_uncapped,
                    "proved_bound_capped": bound_capped,
                    "ratio_bound_over_searched": bound_capped / max(searched_3tan, 1e-15),
                    "max_vol_point_err": max_vol_err,
                }
            )
    df_rates = pd.DataFrame(rate_rows)

    # Compact-domain kappa -> 0+ rate at fixed Delta = 0.5, R = 1.0
    kappa_rows = []
    for k_val in [0.02, 0.05, 0.10, 0.20, 0.40, 0.80, 1.50]:
        d_fix, R_fix, bm = 0.5, 1.0, 1.5
        kd = k_val * d_fix
        eta = 2.0 * bm * (math.sinh(0.25 * kd) ** 2)
        compact_bound = k_val * (2.0 * R_fix + eta) * eta / math.sinh(kd)
        xi_c = np.linspace(1e-4, R_fix, 200)
        Xc, Yc = np.meshgrid(xi_c, xi_c, indexing="ij")
        alpha = 2.0 * k_val / math.sinh(kd)
        sup_c = float(0.5 * np.max((-np.expm1(-alpha * (Xc + eta) * (Yc + eta))) - (-np.expm1(-alpha * Xc * Yc))))
        kappa_rows.append(
            {
                "kappa": k_val,
                "delta": d_fix,
                "R": R_fix,
                "compact_searched_half_gap": sup_c,
                "compact_proved_bound": compact_bound,
            }
        )
    df_kappa_rate = pd.DataFrame(kappa_rows)

    # Asymmetric counterexamples (single midpoint tangent failure)
    n_ce, kd_ce = 1000.0, 0.5
    dx_ce, dy_ce = n_ce ** (-2), n_ce
    sc_ce = 2.0 / math.sinh(kd_ce)
    eh_ce = 2.0 * 1.5 * (math.sinh(0.25 * kd_ce) ** 2)
    q_sec_ce = -math.expm1(-sc_ce * dx_ce * dy_ce)
    q_mid_only_ce = 0.5 * (q_sec_ce + (-math.expm1(-sc_ce * (dx_ce + eh_ce) * (dy_ce + eh_ce))))
    _, _, q_opt3_ce, _, _, _ = bridge_crossing_bounds_scalar(1.5 - dx_ce, 1.5 - dy_ce, 1.5, 1.0, 0.0, 1.0, kd_ce)

    eh_sub = 2.0 * 1.0 * (math.sinh(0.25 * kd_ce) ** 2)
    dx_sub, dy_sub = 0.01, 1000.0
    q_sec_sub = -math.expm1(-sc_ce * dx_sub * dy_sub)
    q_mid_only_sub = 0.5 * (q_sec_sub + (-math.expm1(-sc_ce * max(dx_sub - eh_sub, 0.0) * max(dy_sub - eh_sub, 0.0))))
    ql_sub, qh_sub, q_opt3_sub, _, _, _ = bridge_crossing_bounds_scalar(
        -1.0 - dx_sub, -1.0 - dy_sub, -1.0, 1.0, 0.0, 1.0, kd_ce
    )

    ce_summary = {
        "vol_bmu_err": vol_bmu_err,
        "super_ce_single_mid": q_mid_only_ce,
        "super_ce_opt3": q_opt3_ce,
        "sub_ce_single_mid": q_mid_only_sub,
        "sub_ce_opt3": q_opt3_sub,
        "sub_ce_q_low_opt3": ql_sub,
        "sub_ce_q_sec": qh_sub,
    }
    return df_tab1, df_rates, df_kappa_rate, ce_summary


def summarize_cohort_metrics_v5(
    X_true: np.ndarray,
    Y_obs: np.ndarray,
    alive_mask: np.ndarray,
    means: np.ndarray,
    vars_arr: np.ndarray,
    crps_out: np.ndarray,
    crps_disc: np.ndarray,
    forb_out: np.ndarray,
    fb_counts: np.ndarray,
    exp_counts: np.ndarray,
    max_rhos: np.ndarray,
    max_vreps: np.ndarray,
    b: float,
    alert_margin: float = 0.25,
) -> pd.DataFrame:
    method_names = [
        "Grid-Reference",
        "BC-SKF",
        "BC-SKF-GaussProp",
        "BA-NoBridge",
        "UKF-Surv",
        "PT-KF",
        "Standard-KF",
        "BC-SKF-Secant",
    ]
    alive = alive_mask.astype(bool)
    alert = alive & (Y_obs >= b - alert_margin)
    kf_vars = vars_arr[6]
    ref_means = means[0]
    ref_alert_mse = float(np.mean((ref_means[alert] - X_true[alert]) ** 2))
    c_al_p = np.sum(alert, axis=1).astype(np.float64)
    tot_al = float(np.sum(c_al_p))
    n_alert_trajs = int(np.sum(c_al_p > 0))
    n_alive_trajs = int(np.sum(np.sum(alive, axis=1) > 0))

    rows = []
    for m_idx, name in enumerate(method_names):
        err_all = means[m_idx][alive] - X_true[alive]
        err_al = means[m_idx][alert] - X_true[alert]
        all_rmse = float(np.sqrt(np.mean(err_all ** 2)))
        al_mse = float(np.mean(err_al ** 2))
        al_rmse = float(np.sqrt(al_mse))
        al_bias = float(np.mean(err_al))

        diff_mat = np.where(alert, means[m_idx] - X_true, 0.0)
        S_p = np.sum(diff_mat ** 2, axis=1)
        B_p = np.sum(diff_mat, axis=1)
        res_mse = S_p - al_mse * c_al_p
        var_mse = float(np.sum(res_mse ** 2)) / max(tot_al * tot_al, 1.0)
        al_rmse_mcse = math.sqrt(var_mse) / max(2.0 * al_rmse, 1e-12)
        res_bias = B_p - al_bias * c_al_p
        al_bias_mcse = math.sqrt(float(np.sum(res_bias ** 2)) / max(tot_al * tot_al, 1.0))

        # UNCLIPPED signed empirical excess MSE + non-negative mean squared discrepancy to reference
        signed_excess_mse = float(al_mse - ref_alert_mse)
        mse_to_ref_al = float(np.mean((means[m_idx][alert] - ref_means[alert]) ** 2))
        rmse_to_ref_al = math.sqrt(mse_to_ref_al)
        mean_diff_all = float(np.mean(np.abs(means[m_idx][alive] - ref_means[alive])))
        mean_diff_al = float(np.mean(np.abs(means[m_idx][alert] - ref_means[alert])))
        all_crps = float(np.mean(crps_out[m_idx][alive]))
        al_crps = float(np.mean(crps_out[m_idx][alert]))
        al_crps_d = float(np.mean(crps_disc[m_idx][alert]))
        al_forb = float(100.0 * np.mean(forb_out[m_idx][alert]))
        vr_all = vars_arr[m_idx][alive] / np.maximum(kf_vars[alive], 1e-16)
        vr_al = vars_arr[m_idx][alert] / np.maximum(kf_vars[alert], 1e-16)
        rows.append(
            {
                "method": name,
                "overall_rmse": all_rmse,
                "overall_bias": float(np.mean(err_all)),
                "alert_rmse": al_rmse,
                "alert_rmse_mcse": al_rmse_mcse,
                "alert_bias": al_bias,
                "alert_bias_mcse": al_bias_mcse,
                "alert_signed_excess_mse": signed_excess_mse,
                "alert_mse_to_ref": mse_to_ref_al,
                "alert_rmse_to_ref": rmse_to_ref_al,
                "overall_crps": all_crps,
                "alert_crps": al_crps,
                "alert_crps_disc": al_crps_d,
                "mean_diff_to_ref": mean_diff_all,
                "alert_diff_to_ref": mean_diff_al,
                "alert_forb_pct": al_forb,
                "alert_var_ratio": float(np.mean(vr_al)),
                "max_var_ratio": float(np.max(vr_all)),
                "fallback_count": int(fb_counts[m_idx]),
                "exp_boundary_count": int(exp_counts[m_idx]),
                "max_rho": float(max_rhos[m_idx]),
                "max_var_rep_rel_err": float(max_vreps[m_idx]),
                "n_alive_trajs": n_alive_trajs,
                "n_alert_trajs": n_alert_trajs,
                "n_alive_steps": int(np.sum(alive)),
                "n_alert_steps": int(np.sum(alert)),
                "availability_rate": 1.0,
            }
        )
    return pd.DataFrame(rows)


def paired_trajectory_bootstrap_v5(
    X_true: np.ndarray,
    Y_obs: np.ndarray,
    alive_mask: np.ndarray,
    means: np.ndarray,
    b: float,
    alert_margin: float = 0.25,
    n_boot: int = 1000,
    seed: int = 20260402,
) -> pd.DataFrame:
    """Trajectory-level paired bootstrap 95% CIs for alert RMSE diff AND signed excess MSE diff."""
    rng = np.random.default_rng(seed)
    alert = alive_mask.astype(bool) & (Y_obs >= b - alert_margin)
    n_paths = X_true.shape[0]
    counts_p = np.sum(alert, axis=1)
    se_p = np.zeros((means.shape[0], n_paths), dtype=np.float64)
    for m in range(means.shape[0]):
        se_p[m] = np.sum(np.where(alert, (means[m] - X_true) ** 2, 0.0), axis=1)

    pairs = [
        ("BC-SKF vs Grid-Ref", 1, 0),
        ("BC-SKF vs BC-GaussProp", 1, 2),
        ("BC-SKF vs BC-SKF-Secant", 1, 7),
        ("BC-SKF vs BA-NoBridge", 1, 3),
        ("BC-SKF vs UKF-Surv", 1, 4),
        ("BC-SKF vs PT-KF", 1, 5),
        ("BC-SKF vs Standard-KF", 1, 6),
        ("BC-GaussProp vs Grid-Ref", 2, 0),
        ("BC-SKF-Secant vs Grid-Ref", 7, 0),
    ]
    idx_boot = rng.integers(0, n_paths, size=(n_boot, n_paths))
    tot_c = np.sum(counts_p[idx_boot], axis=1)
    tot_c_pt = float(np.sum(counts_p))
    rows = []
    for label, i_a, i_b in pairs:
        mse_a = np.sum(se_p[i_a][idx_boot], axis=1) / tot_c
        mse_b = np.sum(se_p[i_b][idx_boot], axis=1) / tot_c
        diff_rmse = np.sqrt(mse_a) - np.sqrt(mse_b)
        diff_mse = mse_a - mse_b
        pt_mse_a = float(np.sum(se_p[i_a]) / tot_c_pt)
        pt_mse_b = float(np.sum(se_p[i_b]) / tot_c_pt)
        rows.append(
            {
                "comparison": label,
                "diff_rmse_point": math.sqrt(pt_mse_a) - math.sqrt(pt_mse_b),
                "diff_rmse_mcse": float(np.std(diff_rmse, ddof=1)),
                "ci95_rmse_lo": float(np.quantile(diff_rmse, 0.025)),
                "ci95_rmse_hi": float(np.quantile(diff_rmse, 0.975)),
                "diff_mse_point": pt_mse_a - pt_mse_b,
                "diff_mse_mcse": float(np.std(diff_mse, ddof=1)),
                "ci95_mse_lo": float(np.quantile(diff_mse, 0.025)),
                "ci95_mse_hi": float(np.quantile(diff_mse, 0.975)),
            }
        )
    return pd.DataFrame(rows)


def summarize_near_wall_and_tail_diag(
    cohort_name: str,
    X_true: np.ndarray,
    Y_obs: np.ndarray,
    alive_mask: np.ndarray,
    nw_probs: np.ndarray,
    quantiles: np.ndarray,
    b: float,
    alert_margin: float = 0.25,
) -> pd.DataFrame:
    """Near-wall probability scaling (eps=0.02,0.05,0.10), q95 error, and 90% CI coverage/width."""
    alert = alive_mask.astype(bool) & (Y_obs >= b - alert_margin)
    xt_al = X_true[alert]
    eps_list = [0.02, 0.05, 0.10]
    dist_names = ["Grid-Reference", "BC-SKF (F_TG_bar)", "BC-SKF (Quad-Atoms)"]
    rows = []
    q95_ref = quantiles[0, 1][alert]
    for d_idx, dname in enumerate(dist_names):
        q05 = quantiles[d_idx, 0][alert]
        q95 = quantiles[d_idx, 1][alert]
        cov90 = float(np.mean((xt_al >= q05) & (xt_al <= q95)))
        width90 = float(np.mean(q95 - q05))
        q95_mae = float(np.mean(np.abs(q95 - q95_ref)))
        q95_bias = float(np.mean(q95 - q95_ref))
        row = {
            "cohort": cohort_name,
            "distribution": dname,
            "n_alert_steps": int(xt_al.size),
            "q95_mae_to_ref": q95_mae,
            "q95_bias_to_ref": q95_bias,
            "picp_90": cov90,
            "mpiw_90": width90,
        }
        for ie, eps in enumerate(eps_list):
            emp_p = float(np.mean(xt_al > b - eps))
            pred_p = float(np.mean(nw_probs[d_idx, ie][alert]))
            ref_p = float(np.mean(nw_probs[0, ie][alert]))
            mae_p = float(np.mean(np.abs(nw_probs[d_idx, ie][alert] - nw_probs[0, ie][alert])))
            tag = f"eps{int(round(eps * 100)):02d}"
            row[f"emp_{tag}"] = emp_p
            row[f"mean_pred_{tag}"] = pred_p
            row[f"ref_{tag}"] = ref_p
            row[f"mae_{tag}"] = mae_p
        rows.append(row)
    return pd.DataFrame(rows)


def run_quadrature_ref_audit(
    Xm: np.ndarray,
    Ym: np.ndarray,
    Am: np.ndarray,
    quick: bool = False,
) -> Tuple[pd.DataFrame, dict]:
    """Compare default BL-GL-(9+6) vs high-order 40x40 split GL quadrature on 500 trajectories."""
    print("[Exp 2A-QuadAudit] Auditing default BL-GL-(9+6) vs 40x40 high-order reference quadrature...")
    n_sub = 150 if quick else 500
    gh1_z, gh1_lw, gl9_u, gl9_lw, gl6_u, gl6_lw = build_1d_quad_rules(7, 9, 6)
    _, _, gl40_u, gl40_lw, gl12_u, gl12_lw = build_1d_quad_rules(7, 40, 12)
    rows = []

    # Cohort 1: Main super-equilibrium subset
    m_def, v_def, _, _, max_rho_d, exp_d, max_vr_d = run_single_kernel_mode_nb(
        Xm[:n_sub], Ym[:n_sub], Am[:n_sub], 0.8, 0.0, 1.0, 0.36, 0.25, 0.20, 0.35, 1.15,
        gh1_z, gh1_lw, gl9_u, gl9_lw, gl6_u, gl6_lw, 3.80, True, 2
    )
    # Use c_sw = 7.0 for high-order reference so 40-pt GL is used everywhere up to tail < 1e-12
    m_hi, v_hi, _, _, max_rho_h, exp_h, max_vr_h = run_single_kernel_mode_nb(
        Xm[:n_sub], Ym[:n_sub], Am[:n_sub], 0.8, 0.0, 1.0, 0.36, 0.25, 0.20, 0.35, 1.15,
        gh1_z, gh1_lw, gl40_u, gl40_lw, gl12_u, gl12_lw, 7.0, True, 2
    )
    al = Am[:n_sub].astype(bool)
    rows.append(
        {
            "cohort": "Main (b=1.15, kd=0.20)",
            "n_trajs": n_sub,
            "n_steps": int(np.sum(al)),
            "mean_abs_mean_quad_diff": float(np.mean(np.abs(m_def[al] - m_hi[al]))),
            "max_abs_mean_quad_diff": float(np.max(np.abs(m_def[al] - m_hi[al]))),
            "mean_abs_var_quad_diff": float(np.mean(np.abs(v_def[al] - v_hi[al]))),
            "max_abs_var_quad_diff": float(np.max(np.abs(v_def[al] - v_hi[al]))),
            "max_rho_default": max_rho_d,
            "max_rho_40x40": max_rho_h,
            "boundary_switches_default": exp_d,
            "max_var_rep_rel_residual": max_vr_d,
        }
    )

    # Cohort 2: Sub-equilibrium high-curvature subset (b = -0.50, kd = 1.00)
    Xs, Ys, As, sub_alive, sub_ambig = simulate_causal_cohort_nb(
        n_sub * 4, 20, 0.8, 0.0, 1.0, 0.36, 1.25, -1.2, 0.35, -0.50, 500, 20260777
    )
    m_def2, v_def2, _, _, max_rho_d2, exp_d2, max_vr_d2 = run_single_kernel_mode_nb(
        Xs, Ys, As, 0.8, 0.0, 1.0, 0.36, 1.25, -1.2, 0.35, -0.50,
        gh1_z, gh1_lw, gl9_u, gl9_lw, gl6_u, gl6_lw, 3.80, True, 2
    )
    m_hi2, v_hi2, _, _, max_rho_h2, exp_h2, max_vr_h2 = run_single_kernel_mode_nb(
        Xs, Ys, As, 0.8, 0.0, 1.0, 0.36, 1.25, -1.2, 0.35, -0.50,
        gh1_z, gh1_lw, gl40_u, gl40_lw, gl12_u, gl12_lw, 7.0, True, 2
    )
    al2 = As.astype(bool)
    rows.append(
        {
            "cohort": "Sub-eq (b=-0.50, kd=1.00)",
            "n_trajs": n_sub * 4,
            "n_steps": int(np.sum(al2)),
            "mean_abs_mean_quad_diff": float(np.mean(np.abs(m_def2[al2] - m_hi2[al2]))),
            "max_abs_mean_quad_diff": float(np.max(np.abs(m_def2[al2] - m_hi2[al2]))),
            "mean_abs_var_quad_diff": float(np.mean(np.abs(v_def2[al2] - v_hi2[al2]))),
            "max_abs_var_quad_diff": float(np.max(np.abs(v_def2[al2] - v_hi2[al2]))),
            "max_rho_default": max_rho_d2,
            "max_rho_40x40": max_rho_h2,
            "boundary_switches_default": exp_d2,
            "max_var_rep_rel_residual": max_vr_d2,
        }
    )
    quad_ambig_rec = {
        "cohort": "QuadAudit Sub-eq (b=-0.50, kd=1.00)",
        "alive_steps": int(sub_alive),
        "ambiguous_intervals": int(sub_ambig),
    }
    return pd.DataFrame(rows), quad_ambig_rec


def run_decoupled_pde_audit(
    Xm: np.ndarray,
    Ym: np.ndarray,
    Am: np.ndarray,
    mm_main: np.ndarray,
    vm_main: np.ndarray,
    thm3_m: np.ndarray,
    quick: bool = False,
) -> Tuple[pd.DataFrame, dict]:
    """
    Spatial and mass-balance diagnostics:
      1. Fixed x_min = -5.5 varying M in {340, 680, 1360} vs (M=2000, x_min=-6.5)
      2. Fixed spacing h ~ 0.00903 varying x_min in {-4.0, -5.0, -6.5}
      3. Pre-clip Metzler min entry & exact mass conservation (wall b loss vs artificial x_min loss)
      4. Recheck selected trajectories of Theorem 2 & Theorem 3 on (M=1360, x_min=-6.5)
    """
    print("[Exp 2B-PDEAudit] Running decoupled PDE spatial / domain / mass-balance / worst-step audit...")
    n_conv = min(Xm.shape[0], 200 if quick else 600)
    Xc, Yc, Ac = Xm[:n_conv], Ym[:n_conv], Am[:n_conv]
    al_c = Ac.astype(bool)

    xg_ref, _, K_ref, diag_ref = build_fp_pde_expm(-6.5, 1.15, 2000, 0.8, 0.0, 1.0, 0.25, return_diagnostics=True)
    m_ref, v_ref, c_ref, _ = run_pde_only_nb(Xc, Yc, Ac, 0.36, 0.20, 0.35, 1.15, xg_ref, K_ref)

    audit_configs = [
        ("Spatial-M340 (xmin=-5.5)", "spatial_refinement", -5.5, 340),
        ("Spatial-M680 (xmin=-5.5)", "spatial_refinement", -5.5, 680),
        ("Spatial-M1360 (xmin=-5.5)", "spatial_refinement", -5.5, 1360),
        ("Domain-xmin-4.0 (h=0.009)", "left_domain_shift", -4.0, 571),
        ("Domain-xmin-5.0 (M=680, main)", "left_domain_shift", -5.0, 680),
        ("Domain-xmin-6.5 (h=0.009)", "left_domain_shift", -6.5, 846),
    ]
    rows = []
    for label, axis_type, xmin_v, M_v in audit_configs:
        xg, h_v, Kp, diag = build_fp_pde_expm(xmin_v, 1.15, M_v, 0.8, 0.0, 1.0, 0.25, return_diagnostics=True)
        mg, vg, cg, _ = run_pde_only_nb(Xc, Yc, Ac, 0.36, 0.20, 0.35, 1.15, xg, Kp)
        dm = np.abs(mg[al_c] - m_ref[al_c])
        dv = np.abs(vg[al_c] - v_ref[al_c])
        dc = np.abs(cg[al_c] - c_ref[al_c])
        # Compute exact initial-prior step mass balance: survival + wall b loss + artificial left loss
        p0 = np.exp(-0.5 * ((xg - 0.20) ** 2) / 0.35)
        p0 /= np.sum(p0)
        surv_mass = float(np.sum(Kp @ p0))
        left_loss = float(np.dot(diag["left_loss_col"], p0))
        right_loss = float(np.dot(diag["right_loss_col"], p0))
        rows.append(
            {
                "config": label,
                "audit_axis": axis_type,
                "x_min": xmin_v,
                "M": M_v,
                "h": h_v,
                "used_upwind": diag["used_upwind"],
                "min_raw_expm_entry": diag["min_raw_expm_entry"],
                "mass_balance_err": diag["col_sum_max_err"],
                "step1_surv_mass": surv_mass,
                "step1_wall_b_loss": right_loss,
                "step1_left_xmin_loss": left_loss,
                "mean_abs_mean_diff": float(np.mean(dm)),
                "max_abs_mean_diff": float(np.max(dm)),
                "mean_abs_var_diff": float(np.mean(dv)),
                "max_abs_var_diff": float(np.max(dv)),
                "mean_abs_crps_diff": float(np.mean(dc)),
            }
        )
    df_pde = pd.DataFrame(rows)

    # Worst-step Theorem 2 & 3 refinement check on (M=1360, x_min=-6.5)
    alive_all = Am.astype(bool)
    vr_grid = np.where(alive_all, vm_main[0] / np.maximum(vm_main[6], 1e-16), -1.0)
    worst_vr_paths = np.argsort(np.max(vr_grid, axis=1))[-25:]
    min_m_path = np.full(Xm.shape[0], 1e9, dtype=np.float64)
    for p_i in range(Xm.shape[0]):
        if np.any(alive_all[p_i]):
            min_m_path[p_i] = float(np.min(thm3_m[p_i, alive_all[p_i]]))
    worst_m_paths = np.argsort(min_m_path)[:25]
    sel_paths = np.unique(np.concatenate([worst_vr_paths, worst_m_paths]))

    xg1360, _, K1360 = build_fp_pde_expm(-6.5, 1.15, 1360, 0.8, 0.0, 1.0, 0.25)
    m1360_w, v1360_w, _, _ = run_pde_only_nb(
        Xm[sel_paths], Ym[sel_paths], Am[sel_paths], 0.36, 0.20, 0.35, 1.15, xg1360, K1360
    )
    al_sel = Am[sel_paths].astype(bool)
    vr_680_sel = (vm_main[0, sel_paths] / np.maximum(vm_main[6, sel_paths], 1e-16))[al_sel]
    vr_1360_sel = (v1360_w / np.maximum(vm_main[6, sel_paths], 1e-16))[al_sel]

    # Recompute Theorem 3 inverse Mills margin on M=1360 for selected worst paths
    m_kf_sel = mm_main[6, sel_paths]
    v_kf_sel = vm_main[6, sel_paths]
    margins_680_sel = thm3_m[sel_paths][al_sel]
    margins_1360_list = []
    for idx_i in range(sel_paths.size):
        for k in range(Xm.shape[1]):
            if Am[sel_paths[idx_i], k] == 0:
                break
            mkf = m_kf_sel[idx_i, k]
            skf = math.sqrt(max(v_kf_sel[idx_i, k], 1e-16))
            lam_k, _, _ = _inv_mills_s_gamma((1.15 - mkf) / skf)
            margins_1360_list.append((mkf - m1360_w[idx_i, k]) - skf * lam_k)
    margins_1360_arr = np.array(margins_1360_list, dtype=np.float64)

    worst_refine = {
        "n_worst_paths_checked": int(sel_paths.size),
        "thm2_max_var_ratio_M680": float(np.max(vr_680_sel)),
        "thm2_max_var_ratio_M1360": float(np.max(vr_1360_sel)),
        "thm2_excess_above_1_M680": float(max(np.max(vr_680_sel) - 1.0, 0.0)),
        "thm2_excess_above_1_M1360": float(max(np.max(vr_1360_sel) - 1.0, 0.0)),
        "thm3_min_margin_M680": float(np.min(margins_680_sel)),
        "thm3_min_margin_M1360": float(np.min(margins_1360_arr)),
        "thm3_n_below_minus1e4_M680": int(np.sum(margins_680_sel < -1e-4)),
        "thm3_n_below_minus1e4_M1360": int(np.sum(margins_1360_arr < -1e-4)),
    }
    return df_pde, worst_refine


def run_paired_kernel_ablation(
    Xm_main: np.ndarray,
    Ym_main: np.ndarray,
    Am_main: np.ndarray,
    quick: bool = False,
) -> Tuple[pd.DataFrame, List[dict]]:
    """
    Exp 2C (B3): Fixed F_TG_bar propagation & BL-GL-(9+6) quadrature, swapping ONLY the
    bridge kernel among {NoBridge q=1, Secant q_sec, 1-Tan midpoint, 3-Tan midpoint q_hat_opt,
    Lower q_L, Upper q_U} across 5 regimes against refined M=1360 PDE reference.
    """
    print("[Exp 2C] Running paired 4-kernel ablation (NoBridge vs Secant vs 1-Tan vs 3-Tan Opt)...")
    gh1_z, gh1_lw, gl9_u, gl9_lw, gl6_u, gl6_lw = build_1d_quad_rules(7, 9, 6)

    cohort_specs = [
        ("Main (b=1.15, kd=0.20)", 0.8, 0.0, 1.0, 0.36, 0.25, 45, 0.20, 0.35, 1.15, -6.5, None, 0),
        ("Coarse (b=1.15, kd=1.00)", 0.8, 0.0, 1.0, 0.36, 1.25, 20, 0.20, 0.35, 1.15, -6.5, 6000, 20260601),
        ("Coarse (b=1.15, kd=2.00)", 0.8, 0.0, 1.0, 0.36, 2.50, 14, 0.20, 0.35, 1.15, -6.5, 10000, 20260603),
        ("Sub-eq (b=-0.50, kd=0.50)", 0.8, 0.0, 1.0, 0.36, 0.625, 25, -1.2, 0.35, -0.50, -7.0, 8000, 20260607),
        ("Sub-eq (b=-0.50, kd=1.00)", 0.8, 0.0, 1.0, 0.36, 1.25, 20, -1.2, 0.35, -0.50, -7.0, 16000, 20260608),
    ]
    kernel_specs = [
        ("BA-NoBridge (q=1)", 0),
        ("BC-SKF-Secant", 1),
        ("BC-SKF-1Tan", 5),
        ("BC-SKF (3-Tan Opt)", 2),
        ("BC-SKF-Lower (q_L)", 3),
        ("BC-SKF-Upper (q_U)", 4),
    ]
    n_boot = 300 if quick else 1000
    rng = np.random.default_rng(20260801)
    rows = []
    ambig_records: List[dict] = []

    for cname, kap, mu_v, sig, r_v, dt_v, K_v, m0_v, P0_v, b_v, xmin_v, n_full, seed_c in cohort_specs:
        if n_full is None:
            Xt, Yo, Am = Xm_main, Ym_main, Am_main
        else:
            n_use = max(800, n_full // 5) if quick else n_full
            nf = max(100, int(math.ceil(400.0 * dt_v)))
            Xt, Yo, Am, tot_k, ambig_k = simulate_causal_cohort_nb(
                n_use, K_v, kap, mu_v, sig, r_v, dt_v, m0_v, P0_v, b_v, nf, seed_c
            )
            ambig_records.append(
                {
                    "cohort": f"KernelAblation: {cname}",
                    "alive_steps": int(tot_k),
                    "ambiguous_intervals": int(ambig_k),
                }
            )
        M_ref = 680 if quick else 1360
        xg_r, _, Kp_r = build_fp_pde_expm(xmin_v, b_v, M_ref, kap, mu_v, sig, dt_v)
        m_ref, _, c_ref, nw05_ref = run_pde_only_nb(Xt, Yo, Am, r_v, m0_v, P0_v, b_v, xg_r, Kp_r)

        al = Am.astype(bool) & (Yo >= b_v - 0.25)
        counts_p = np.sum(al, axis=1)
        tot_c = float(np.sum(counts_p))
        n_paths = Xt.shape[0]
        ref_mse_al = float(np.mean((m_ref[al] - Xt[al]) ** 2))
        idx_b = rng.integers(0, n_paths, size=(n_boot, n_paths))
        tot_c_b = np.sum(counts_p[idx_b], axis=1)

        # Run all 6 kernel modes and store per-trajectory sums for paired bootstrap vs Secant
        k_outputs = {}
        for kname, km in kernel_specs:
            mk, vk, ck, nwk, mrho, expc, mvrep = run_single_kernel_mode_nb(
                Xt, Yo, Am, kap, mu_v, sig, r_v, dt_v, m0_v, P0_v, b_v,
                gh1_z, gh1_lw, gl9_u, gl9_lw, gl6_u, gl6_lw, 3.80, True, km
            )
            k_outputs[kname] = (mk, vk, ck, nwk, mrho, expc, mvrep)

        # Reference Secant per-trajectory errors for paired comparison
        m_sec = k_outputs["BC-SKF-Secant"][0]
        se_ref_sec_p = np.sum(np.where(al, (m_sec - m_ref) ** 2, 0.0), axis=1)
        se_emp_sec_p = np.sum(np.where(al, (m_sec - Xt) ** 2, 0.0), axis=1)
        rmse_ref_sec_b = np.sqrt(np.sum(se_ref_sec_p[idx_b], axis=1) / tot_c_b)
        rmse_emp_sec_b = np.sqrt(np.sum(se_emp_sec_p[idx_b], axis=1) / tot_c_b)
        mse_emp_sec_b = np.sum(se_emp_sec_p[idx_b], axis=1) / tot_c_b

        for kname, _ in kernel_specs:
            mk, _, ck, nwk, mrho, expc, mvrep = k_outputs[kname]
            err_ref = mk[al] - m_ref[al]
            mse_ref = float(np.mean(err_ref ** 2))
            rmse_ref = math.sqrt(mse_ref)
            mae_ref = float(np.mean(np.abs(err_ref)))
            bias_ref = float(np.mean(err_ref))
            emp_mse = float(np.mean((mk[al] - Xt[al]) ** 2))
            emp_rmse = math.sqrt(emp_mse)
            signed_dmse = emp_mse - ref_mse_al
            crps_al = float(np.mean(ck[al]))
            nw05_mae = float(np.mean(np.abs(nwk[al] - nw05_ref[al])))

            se_ref_k_p = np.sum(np.where(al, (mk - m_ref) ** 2, 0.0), axis=1)
            se_emp_k_p = np.sum(np.where(al, (mk - Xt) ** 2, 0.0), axis=1)
            d_rmse_ref_b = np.sqrt(np.sum(se_ref_k_p[idx_b], axis=1) / tot_c_b) - rmse_ref_sec_b
            d_rmse_emp_b = np.sqrt(np.sum(se_emp_k_p[idx_b], axis=1) / tot_c_b) - rmse_emp_sec_b
            d_mse_emp_b = np.sum(se_emp_k_p[idx_b], axis=1) / tot_c_b - mse_emp_sec_b

            rows.append(
                {
                    "cohort": cname,
                    "kernel": kname,
                    "n_alert_steps": int(tot_c),
                    "n_alert_trajs": int(np.sum(counts_p > 0)),
                    "alert_mae_ref": mae_ref,
                    "alert_rmse_ref": rmse_ref,
                    "alert_mse_ref": mse_ref,
                    "alert_bias_ref": bias_ref,
                    "alert_rmse": emp_rmse,
                    "alert_signed_dmse": signed_dmse,
                    "alert_crps": crps_al,
                    "nw05_mae_to_ref": nw05_mae,
                    "d_rmse_ref_vs_sec_lo": float(np.quantile(d_rmse_ref_b, 0.025)),
                    "d_rmse_ref_vs_sec_hi": float(np.quantile(d_rmse_ref_b, 0.975)),
                    "d_emp_rmse_vs_sec_lo": float(np.quantile(d_rmse_emp_b, 0.025)),
                    "d_emp_rmse_vs_sec_hi": float(np.quantile(d_rmse_emp_b, 0.975)),
                    "d_emp_mse_vs_sec_lo": float(np.quantile(d_mse_emp_b, 0.025)),
                    "d_emp_mse_vs_sec_hi": float(np.quantile(d_mse_emp_b, 0.975)),
                    "max_rho": mrho,
                    "exp_switches": expc,
                }
            )
    return pd.DataFrame(rows), ambig_records


def run_pareto_and_timing_v5(
    X_true: np.ndarray,
    Y_obs: np.ndarray,
    alive_mask: np.ndarray,
    ref_means: np.ndarray,
    ref_crps: np.ndarray,
    kappa: float,
    mu: float,
    sigma: float,
    r_obs: float,
    delta: float,
    m0: float,
    P0: float,
    b: float,
    x_min: float,
    quick: bool = False,
) -> Tuple[pd.DataFrame, dict]:
    print("[Exp 3] Running Work-Precision Pareto (with scaled CN n_sub & irregular Delta_k timing)...")
    n_eval = min(X_true.shape[0], 600 if quick else 2000)
    n_time_paths = min(X_true.shape[0], 300 if quick else 800)
    n_reps = 5 if quick else 15

    Xe, Ye, Ae, Re = X_true[:n_eval], Y_obs[:n_eval], alive_mask[:n_eval], ref_means[:n_eval]
    Yt, At = Y_obs[:n_time_paths], alive_mask[:n_time_paths]
    n_steps_t = int(np.sum(At))
    alive_e = Ae.astype(bool)
    alert_e = alive_e & (Ye >= b - 0.25)

    def bench_time(fn, steps_cnt: int = n_steps_t) -> Tuple[float, float]:
        # Two warm-ups to guarantee JIT compilation and stable CPU cache/frequency
        _ = fn()
        _ = fn()
        samples = np.empty(n_reps, dtype=np.float64)
        for rep in range(n_reps):
            t0 = time.perf_counter()
            _ = fn()
            t1 = time.perf_counter()
            samples[rep] = (t1 - t0) * 1e6 / float(steps_cnt)
        return float(np.median(samples)), float(np.quantile(samples, 0.75) - np.quantile(samples, 0.25))

    # Pre-compute ALL parallel accuracy evaluations BEFORE single-thread timing so
    xg680, _, K680 = build_fp_pde_expm(x_min, b, 680, kappa, mu, sigma, delta)
    gh2_pts, gh2_w = build_2d_gh_rule(7)
    bc_quad_specs = [
        ("BC-SKF (Hybrid GL-5)", 5, False),
        ("BC-SKF (Hybrid GL-7)", 7, False),
        ("BC-SKF (Hybrid GL-9)", 9, False),
        ("BC-SKF (Untrunc GH-7)", 9, True),
    ]
    bc_acc_cache = {}
    bc_rules_cache = {}
    for label, n_gl, use_gh in bc_quad_specs:
        rules = build_1d_quad_rules(7, n_gl, 6)
        bc_rules_cache[label] = (rules, use_gh)
        m_all_q, _, c_all_q, _, _, _, _, _, _, _, _, _ = run_main_filters_v5_nb(
            Xe, Ye, Ae, kappa, mu, sigma, r_obs, delta, m0, P0, b,
            xg680[:4], K680[:4, :4], rules[0], rules[1], rules[2], rules[3], rules[4], rules[5],
            3.80, gh2_pts, gh2_w, use_gh, True
        )
        bc_acc_cache[label] = (m_all_q[1], c_all_q[1])
    gh1_z, gh1_lw, gl_u, gl_lw, gl_in_u, gl_in_lw = bc_rules_cache["BC-SKF (Hybrid GL-9)"][0]
    m_all_simple, _, c_all_simple, _, _, _, _, _, _, _, _, _ = run_main_filters_v5_nb(
        Xe, Ye, Ae, kappa, mu, sigma, r_obs, delta, m0, P0, b,
        xg680[:4], K680[:4, :4], gh1_z, gh1_lw, gl_u, gl_lw, gl_in_u, gl_in_lw,
        3.80, gh2_pts, gh2_w, False, True
    )
    # Pause briefly so parallel worker threads sleep before single-thread micro-benchmarks
    time.sleep(0.4)

    rows = []
    # 1. Grid-Reference (expm M=680)
    med_t, iqr_t = bench_time(lambda: time_single_filter_expm_nb(Yt, At, r_obs, m0, P0, xg680, K680))
    rows.append(
        {
            "method": "Grid-Ref (expm M=680)",
            "family": "PDE-expm",
            "all_mean_err": 0.0,
            "alert_mean_err": 0.0,
            "alert_rmse": float(np.sqrt(np.mean((Re[alert_e] - Xe[alert_e]) ** 2))),
            "alert_crps": float(np.mean(ref_crps[:n_eval][alert_e])),
            "time_median_us": med_t,
            "time_iqr_us": iqr_t,
        }
    )

    cn_configs = [
        (50, 4, "CN-PDE (M=50, s=4)", "PDE-CN"),
        (100, 4, "CN-PDE (M=100, s=4)", "PDE-CN"),
        (200, 4, "CN-PDE (M=200, s=4)", "PDE-CN-FixedSub"),
        (200, 8, "CN-PDE (M=200, s=8)", "PDE-CN"),
        (400, 4, "CN-PDE (M=400, s=4)", "PDE-CN-FixedSub"),
        (400, 16, "CN-PDE (M=400, s=16)", "PDE-CN"),
    ]
    for M_cn, nsub, lbl, fam in cn_configs:
        xg, _, rs, rd, rsup, cp, invd, asub = build_cn_pde_factors(
            x_min, b, M_cn, kappa, mu, sigma, delta, n_sub=nsub
        )
        m_cn, _, c_cn = run_cn_pde_filter_nb(Xe, Ye, Ae, r_obs, m0, P0, xg, rs, rd, rsup, cp, invd, asub, nsub)
        med_t, iqr_t = bench_time(
            lambda xg=xg, rs=rs, rd=rd, rsup=rsup, cp=cp, invd=invd, asub=asub, nsub=nsub: time_single_filter_cn_nb(
                Yt, At, r_obs, m0, P0, xg, rs, rd, rsup, cp, invd, asub, nsub
            )
        )
        rows.append(
            {
                "method": lbl,
                "family": fam,
                "all_mean_err": float(np.mean(np.abs(m_cn[alive_e] - Re[alive_e]))),
                "alert_mean_err": float(np.mean(np.abs(m_cn[alert_e] - Re[alert_e]))),
                "alert_rmse": float(np.sqrt(np.mean((m_cn[alert_e] - Xe[alert_e]) ** 2))),
                "alert_crps": float(np.mean(c_cn[alert_e])),
                "time_median_us": med_t,
                "time_iqr_us": iqr_t,
            }
        )

    # 3. BC-SKF quadrature variants (pure single-thread timing from pre-computed rules)
    for label, _, _ in bc_quad_specs:
        rules, use_gh = bc_rules_cache[label]
        m_bc, c_bc = bc_acc_cache[label]
        med_t, iqr_t = bench_time(
            lambda r=rules, ug=use_gh: time_single_filter_bc_nb(
                Yt, At, kappa, mu, sigma, r_obs, delta, m0, P0, b,
                r[0], r[1], r[2], r[3], r[4], r[5], 3.80, gh2_pts, gh2_w, ug, True
            )
        )
        rows.append(
            {
                "method": label,
                "family": "BC-SKF",
                "all_mean_err": float(np.mean(np.abs(m_bc[alive_e] - Re[alive_e]))),
                "alert_mean_err": float(np.mean(np.abs(m_bc[alert_e] - Re[alert_e]))),
                "alert_rmse": float(np.sqrt(np.mean((m_bc[alert_e] - Xe[alert_e]) ** 2))),
                "alert_crps": float(np.mean(c_bc[alert_e])),
                "time_median_us": med_t,
                "time_iqr_us": iqr_t,
            }
        )

    # 4. PF-Bridge (Np = 50, 200, 1000)
    for n_p, seed_pf in [(50, 4101), (200, 4102), (1000, 4103)]:
        m_pf, _, c_pf = run_pf_bridge_nb(
            Xe, Ye, Ae, kappa, mu, sigma, r_obs, delta, m0, P0, b, n_p, seed_pf
        )
        n_tp = min(n_time_paths, 200 if n_p >= 1000 else n_time_paths)
        steps_pf = int(np.sum(At[:n_tp]))
        _ = run_pf_bridge_nb(
            Xe[:n_tp], Yt[:n_tp], At[:n_tp], kappa, mu, sigma, r_obs, delta, m0, P0, b, n_p, seed_pf + 10
        )
        t_samps = np.empty(n_reps, dtype=np.float64)
        for rep in range(n_reps):
            t0 = time.perf_counter()
            _ = run_pf_bridge_nb(
                Xe[:n_tp], Yt[:n_tp], At[:n_tp], kappa, mu, sigma, r_obs, delta, m0, P0, b, n_p, seed_pf + 20 + rep
            )
            t1 = time.perf_counter()
            t_samps[rep] = (t1 - t0) * 1e6 / float(steps_pf)
        rows.append(
            {
                "method": f"PF-Bridge (N={n_p})",
                "family": "PF-Bridge",
                "all_mean_err": float(np.mean(np.abs(m_pf[alive_e] - Re[alive_e]))),
                "alert_mean_err": float(np.mean(np.abs(m_pf[alert_e] - Re[alert_e]))),
                "alert_rmse": float(np.sqrt(np.mean((m_pf[alert_e] - Xe[alert_e]) ** 2))),
                "alert_crps": float(np.mean(c_pf[alert_e])),
                "time_median_us": float(np.median(t_samps)),
                "time_iqr_us": float(np.quantile(t_samps, 0.75) - np.quantile(t_samps, 0.25)),
            }
        )

    # 5. Simple baselines: UKF-Surv, PT-KF, Standard-KF
    for label, idx_m, mode_t in [("UKF-Surv", 4, 2), ("PT-KF", 5, 1), ("Standard-KF", 6, 0)]:
        med_t, iqr_t = bench_time(
            lambda mode_t=mode_t: time_single_filter_simple_nb(
                Yt, At, kappa, mu, sigma, r_obs, delta, m0, P0, b, mode_t
            )
        )
        rows.append(
            {
                "method": label,
                "family": "Gaussian-Approx",
                "all_mean_err": float(np.mean(np.abs(m_all_simple[idx_m][alive_e] - Re[alive_e]))),
                "alert_mean_err": float(np.mean(np.abs(m_all_simple[idx_m][alert_e] - Re[alert_e]))),
                "alert_rmse": float(np.sqrt(np.mean((m_all_simple[idx_m][alert_e] - Xe[alert_e]) ** 2))),
                "alert_crps": float(np.mean(c_all_simple[idx_m][alert_e])),
                "time_median_us": med_t,
                "time_iqr_us": iqr_t,
            }
        )

    # 6. Alternating variable-step Delta_k in {0.15, 0.35} timing & accuracy comparison
    deltas_alt = np.array([0.15 if (k % 2 == 0) else 0.35 for k in range(45)], dtype=np.float64)
    Xv, Yv, Av, tot_v, var_ambig = simulate_var_dt_cohort_nb(
        n_time_paths, 45, kappa, mu, sigma, r_obs, deltas_alt, m0, P0, b, 20260901
    )
    # High-res reference for alternating steps via CN-PDE M=400, n_sub=16 (per-step exact enough to <1e-4)
    xg_vref, _, Ls_vr, Ld_vr, Lu_vr, _ = build_fp_pde_operator(x_min, b, 400, kappa, mu, sigma)
    m_vref, _ = time_var_dt_cn_nb(Yv, Av, deltas_alt, r_obs, m0, P0, xg_vref, Ls_vr, Ld_vr, Lu_vr, 16)
    al_v = Av.astype(bool)
    alert_v = al_v & (Yv >= b - 0.25)

    xg_v100, _, Ls_100, Ld_100, Lu_100, _ = build_fp_pde_operator(x_min, b, 100, kappa, mu, sigma)
    m_cn_var, _ = time_var_dt_cn_nb(Yv, Av, deltas_alt, r_obs, m0, P0, xg_v100, Ls_100, Ld_100, Lu_100, 4)
    med_cn_v, iqr_cn_v = bench_time(
        lambda: time_var_dt_cn_nb(Yv, Av, deltas_alt, r_obs, m0, P0, xg_v100, Ls_100, Ld_100, Lu_100, 4),
        steps_cnt=tot_v,
    )
    m_bc_var, _ = time_var_dt_bc_nb(
        Yv, Av, deltas_alt, kappa, mu, sigma, r_obs, m0, P0, b,
        gh1_z, gh1_lw, gl_u, gl_lw, gl_in_u, gl_in_lw, 3.80
    )
    med_bc_v, iqr_bc_v = bench_time(
        lambda: time_var_dt_bc_nb(
            Yv, Av, deltas_alt, kappa, mu, sigma, r_obs, m0, P0, b,
            gh1_z, gh1_lw, gl_u, gl_lw, gl_in_u, gl_in_lw, 3.80
        ),
        steps_cnt=tot_v,
    )
    rows.append(
        {
            "method": "CN-PDE (M=100, var-dt refactor)",
            "family": "VarStep",
            "all_mean_err": float(np.mean(np.abs(m_cn_var[al_v] - m_vref[al_v]))),
            "alert_mean_err": float(np.mean(np.abs(m_cn_var[alert_v] - m_vref[alert_v]))),
            "alert_rmse": float(np.sqrt(np.mean((m_cn_var[alert_v] - Xv[alert_v]) ** 2))),
            "alert_crps": np.nan,
            "time_median_us": med_cn_v,
            "time_iqr_us": iqr_cn_v,
        }
    )
    rows.append(
        {
            "method": "BC-SKF (GL-9, var-dt)",
            "family": "VarStep",
            "all_mean_err": float(np.mean(np.abs(m_bc_var[al_v] - m_vref[al_v]))),
            "alert_mean_err": float(np.mean(np.abs(m_bc_var[alert_v] - m_vref[alert_v]))),
            "alert_rmse": float(np.sqrt(np.mean((m_bc_var[alert_v] - Xv[alert_v]) ** 2))),
            "alert_crps": np.nan,
            "time_median_us": med_bc_v,
            "time_iqr_us": iqr_bc_v,
        }
    )
    var_ambig_rec = {
        "cohort": "VarStep (Delta in {0.15, 0.35})",
        "alive_steps": int(tot_v),
        "ambiguous_intervals": int(var_ambig),
    }
    return pd.DataFrame(rows), var_ambig_rec


def run_extreme_spike_quadrature_stress(kappa=0.8, mu=0.0, sigma=1.0, r_obs=0.36, delta=0.25, b=1.15) -> pd.DataFrame:
    xg, _, K_pde = build_fp_pde_expm(-5.5, b, 1000, kappa, mu, sigma, delta)
    gh1_z, gh1_lw, gl_u, gl_lw, gl_in_u, gl_in_lw = build_1d_quad_rules(7, 9, 6)
    gh2_pts, gh2_w = build_2d_gh_rule(7)
    m0, P0 = 0.2, 0.35
    rows = []
    for z_spike in [0.0, 1.5, 3.0, 5.0, 7.0]:
        y1 = b + z_spike * math.sqrt(r_obs)
        Xt = np.array([[b - 0.1]], dtype=np.float64)
        Yo = np.array([[y1]], dtype=np.float64)
        Am = np.array([[1]], dtype=np.uint8)
        m_hyb, _, _, _, _, _, _, _, _, _, _, _ = run_main_filters_v5_nb(
            Xt, Yo, Am, kappa, mu, sigma, r_obs, delta, m0, P0, b,
            xg, K_pde, gh1_z, gh1_lw, gl_u, gl_lw, gl_in_u, gl_in_lw, 3.80, gh2_pts, gh2_w, False, True
        )
        m_gh, _, _, _, _, fb_g, _, _, _, _, _, _ = run_main_filters_v5_nb(
            Xt, Yo, Am, kappa, mu, sigma, r_obs, delta, m0, P0, b,
            xg, K_pde, gh1_z, gh1_lw, gl_u, gl_lw, gl_in_u, gl_in_lw, 3.80, gh2_pts, gh2_w, True, True
        )
        rows.append(
            {
                "spike_sigma_above_b": z_spike,
                "y1": y1,
                "ref_mean": float(m_hyb[0, 0, 0]),
                "hybrid_gl9_mean": float(m_hyb[1, 0, 0]),
                "untrunc_gh7_mean": float(m_gh[1, 0, 0]),
                "hybrid_abs_err": float(abs(m_hyb[1, 0, 0] - m_hyb[0, 0, 0])),
                "gh7_abs_err": float(abs(m_gh[1, 0, 0] - m_hyb[0, 0, 0])),
                "gh7_fallback": int(fb_g[1]),
            }
        )
    return pd.DataFrame(rows)


def run_regime_sweep_v5(quick: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame, List[dict]]:
    print("[Exp 4] Running exact-horizon ablation and 13-regime sweep with paired 95% bootstrap CIs...")
    gh1_z, gh1_lw, gl_u, gl_lw, gl_in_u, gl_in_lw = build_1d_quad_rules(7, 9, 6)
    gh2_pts, gh2_w = build_2d_gh_rule(7)
    n_boot = 300 if quick else 1000
    rng_boot = np.random.default_rng(20260699)

    n_abl = 1000 if quick else 4000
    abl_rows = []
    for idx_d, (delta, K_steps) in enumerate([(0.10, 100), (0.25, 40), (0.50, 20)]):
        n_fine = max(100, int(math.ceil(400.0 * delta)))
        X_t, Y_o, A_m, tot_s, ambig = simulate_causal_cohort_nb(
            n_abl, K_steps, 0.8, 0.0, 1.0, 0.36, delta, 0.2, 0.35, 1.15, n_fine, 20260500 + idx_d
        )
        xg, _, Kp = build_fp_pde_expm(-5.0, 1.15, 680, 0.8, 0.0, 1.0, delta)
        m_a, v_a, co, cd, fo, fb, ex, mr, mv, _, _, _ = run_main_filters_v5_nb(
            X_t, Y_o, A_m, 0.8, 0.0, 1.0, 0.36, delta, 0.2, 0.35, 1.15,
            xg, Kp, gh1_z, gh1_lw, gl_u, gl_lw, gl_in_u, gl_in_lw, 3.80, gh2_pts, gh2_w, False, True
        )
        df_s = summarize_cohort_metrics_v5(X_t, Y_o, A_m, m_a, v_a, co, cd, fo, fb, ex, mr, mv, 1.15)
        dmap = {r["method"]: r for _, r in df_s.iterrows()}
        abl_rows.append(
            {
                "delta": delta,
                "K": K_steps,
                "kappa_delta": 0.8 * delta,
                "alive_steps": tot_s,
                "ambig_steps": ambig,
                "grid_rmse": dmap["Grid-Reference"]["alert_rmse"],
                "grid_bias": dmap["Grid-Reference"]["alert_bias"],
                "bc_rmse": dmap["BC-SKF"]["alert_rmse"],
                "bc_bias": dmap["BC-SKF"]["alert_bias"],
                "sec_rmse": dmap["BC-SKF-Secant"]["alert_rmse"],
                "sec_bias": dmap["BC-SKF-Secant"]["alert_bias"],
                "gp_rmse": dmap["BC-SKF-GaussProp"]["alert_rmse"],
                "gp_bias": dmap["BC-SKF-GaussProp"]["alert_bias"],
                "nb_rmse": dmap["BA-NoBridge"]["alert_rmse"],
                "nb_bias": dmap["BA-NoBridge"]["alert_bias"],
                "pt_rmse": dmap["PT-KF"]["alert_rmse"],
                "pt_bias": dmap["PT-KF"]["alert_bias"],
                "kf_rmse": dmap["Standard-KF"]["alert_rmse"],
                "gain_vs_nb_pct": 100.0 * (dmap["BA-NoBridge"]["alert_rmse"] - dmap["BC-SKF"]["alert_rmse"]) / dmap["BA-NoBridge"]["alert_rmse"],
                "gain_vs_pt_pct": 100.0 * (dmap["PT-KF"]["alert_rmse"] - dmap["BC-SKF"]["alert_rmse"]) / dmap["PT-KF"]["alert_rmse"],
            }
        )
    df_abl = pd.DataFrame(abl_rows)

    # 4B: 13-regime sweep with paired bootstrap 95% CIs (BC-SKF vs PT-KF and vs Secant)
    configs = [
        ("Coarse kd=0.50", 0.8, 0.0, 1.0, 0.36, 0.625, 25, 0.2, 0.35, 1.15, -5.0, 4000),
        ("Coarse kd=1.00", 0.8, 0.0, 1.0, 0.36, 1.250, 20, 0.2, 0.35, 1.15, -5.0, 6000),
        ("Coarse kd=1.50", 0.8, 0.0, 1.0, 0.36, 1.875, 16, 0.2, 0.35, 1.15, -5.0, 8000),
        ("Coarse kd=2.00", 0.8, 0.0, 1.0, 0.36, 2.500, 14, 0.2, 0.35, 1.15, -5.0, 10000),
        ("Slow kappa=0.20 (D=0.5)", 0.2, 0.0, 1.0, 0.36, 0.50, 25, 0.2, 0.35, 1.15, -7.5, 4000),
        ("Fast kappa=2.00 (D=0.5)", 2.0, 0.0, 1.0, 0.36, 0.50, 25, 0.2, 0.35, 1.15, -4.5, 4000),
        ("Sub-eq b=-0.50 (kd=0.20)", 0.8, 0.0, 1.0, 0.36, 0.25, 40, -1.2, 0.35, -0.50, -6.5, 4000),
        ("Sub-eq b=-0.50 (kd=0.50)", 0.8, 0.0, 1.0, 0.36, 0.625, 25, -1.2, 0.35, -0.50, -6.5, 8000),
        ("Sub-eq b=-0.50 (kd=1.00)", 0.8, 0.0, 1.0, 0.36, 1.250, 20, -1.2, 0.35, -0.50, -6.5, 16000),
        ("Sub-eq b=-0.80 (kd=0.50)", 0.8, 0.0, 1.0, 0.36, 0.625, 25, -1.5, 0.35, -0.80, -7.0, 8000),
        ("High SNR r=0.12 (D=0.25)", 0.8, 0.0, 1.0, 0.12, 0.25, 40, 0.2, 0.35, 1.15, -5.0, 4000),
        ("Low SNR r=0.80 (D=0.25)", 0.8, 0.0, 1.0, 0.80, 0.25, 40, 0.2, 0.35, 1.15, -5.0, 4000),
        ("High SNR r=0.12 (D=0.625)", 0.8, 0.0, 1.0, 0.12, 0.625, 25, 0.2, 0.35, 1.15, -5.0, 5000),
    ]
    sw_rows = []
    config_records = []
    for idx_c, (label, kap, mu_v, sig, r_v, dt_v, K_v, m0_v, P0_v, b_v, xmin_v, n_full) in enumerate(configs):
        n_sw = max(600, n_full // 5) if quick else n_full
        n_fine = max(100, int(math.ceil(400.0 * dt_v)))
        seed_c = 20260600 + idx_c
        config_records.append(
            {
                "setting": label,
                "kappa": kap,
                "mu": mu_v,
                "sigma": sig,
                "r": r_v,
                "delta": dt_v,
                "K": K_v,
                "m0": m0_v,
                "P0": P0_v,
                "b": b_v,
                "x_min": xmin_v,
                "n_init": n_sw,
                "n_fine": n_fine,
                "seed": seed_c,
            }
        )
        X_t, Y_o, A_m, tot_s, ambig = simulate_causal_cohort_nb(
            n_sw, K_v, kap, mu_v, sig, r_v, dt_v, m0_v, P0_v, b_v, n_fine, seed_c
        )
        xg, _, Kp = build_fp_pde_expm(xmin_v, b_v, 680, kap, mu_v, sig, dt_v)
        m_a, v_a, co, cd, fo, fb, ex, mr, mv, _, _, _ = run_main_filters_v5_nb(
            X_t, Y_o, A_m, kap, mu_v, sig, r_v, dt_v, m0_v, P0_v, b_v,
            xg, Kp, gh1_z, gh1_lw, gl_u, gl_lw, gl_in_u, gl_in_lw, 3.80, gh2_pts, gh2_w, False, True
        )
        df_s = summarize_cohort_metrics_v5(X_t, Y_o, A_m, m_a, v_a, co, cd, fo, fb, ex, mr, mv, b_v)
        dmap = {r["method"]: r for _, r in df_s.iterrows()}

        # Paired trajectory bootstrap for relative RMSE gain vs PT-KF (and vs Secant)
        al = A_m.astype(bool) & (Y_o >= b_v - 0.25)
        cnt_p = np.sum(al, axis=1)
        se_bc_p = np.sum(np.where(al, (m_a[1] - X_t) ** 2, 0.0), axis=1)
        se_pt_p = np.sum(np.where(al, (m_a[5] - X_t) ** 2, 0.0), axis=1)
        se_sec_p = np.sum(np.where(al, (m_a[7] - X_t) ** 2, 0.0), axis=1)
        idx_b = rng_boot.integers(0, n_sw, size=(n_boot, n_sw))
        tc_b = np.sum(cnt_p[idx_b], axis=1)
        r_bc_b = np.sqrt(np.sum(se_bc_p[idx_b], axis=1) / tc_b)
        r_pt_b = np.sqrt(np.sum(se_pt_p[idx_b], axis=1) / tc_b)
        r_sec_b = np.sqrt(np.sum(se_sec_p[idx_b], axis=1) / tc_b)
        gain_pt_b = 100.0 * (r_pt_b - r_bc_b) / r_pt_b
        diff_sec_b = r_bc_b - r_sec_b

        sw_rows.append(
            {
                "setting": label,
                "n_init": n_sw,
                "kappa": kap,
                "delta": dt_v,
                "kappa_delta": kap * dt_v,
                "b": b_v,
                "r": r_v,
                "alive_steps": tot_s,
                "alert_steps": int(dmap["BC-SKF"]["n_alert_steps"]),
                "alert_trajs": int(dmap["BC-SKF"]["n_alert_trajs"]),
                "ambig_steps": ambig,
                "grid_alert_rmse": dmap["Grid-Reference"]["alert_rmse"],
                "grid_alert_bias": dmap["Grid-Reference"]["alert_bias"],
                "bc_alert_rmse": dmap["BC-SKF"]["alert_rmse"],
                "bc_alert_rmse_mcse": dmap["BC-SKF"]["alert_rmse_mcse"],
                "bc_alert_bias": dmap["BC-SKF"]["alert_bias"],
                "bc_alert_bias_mcse": dmap["BC-SKF"]["alert_bias_mcse"],
                "sec_alert_rmse": dmap["BC-SKF-Secant"]["alert_rmse"],
                "sec_alert_diff_ref": dmap["BC-SKF-Secant"]["alert_diff_to_ref"],
                "gp_alert_rmse": dmap["BC-SKF-GaussProp"]["alert_rmse"],
                "gp_alert_bias": dmap["BC-SKF-GaussProp"]["alert_bias"],
                "nb_alert_rmse": dmap["BA-NoBridge"]["alert_rmse"],
                "nb_alert_bias": dmap["BA-NoBridge"]["alert_bias"],
                "pt_alert_rmse": dmap["PT-KF"]["alert_rmse"],
                "pt_alert_bias": dmap["PT-KF"]["alert_bias"],
                "kf_alert_rmse": dmap["Standard-KF"]["alert_rmse"],
                "bc_mean_diff_ref": dmap["BC-SKF"]["mean_diff_to_ref"],
                "bc_alert_diff_ref": dmap["BC-SKF"]["alert_diff_to_ref"],
                "bc_gain_vs_nb_pct": 100.0 * (dmap["BA-NoBridge"]["alert_rmse"] - dmap["BC-SKF"]["alert_rmse"]) / dmap["BA-NoBridge"]["alert_rmse"],
                "bc_gain_vs_pt_pct": 100.0 * (dmap["PT-KF"]["alert_rmse"] - dmap["BC-SKF"]["alert_rmse"]) / dmap["PT-KF"]["alert_rmse"],
                "gain_vs_pt_ci95_lo": float(np.quantile(gain_pt_b, 0.025)),
                "gain_vs_pt_ci95_hi": float(np.quantile(gain_pt_b, 0.975)),
                "diff_vs_sec_ci95_lo": float(np.quantile(diff_sec_b, 0.025)),
                "diff_vs_sec_ci95_hi": float(np.quantile(diff_sec_b, 0.975)),
                "bc_max_rho": dmap["BC-SKF"]["max_rho"],
                "bc_fallbacks": int(dmap["BC-SKF"]["fallback_count"]),
                "bc_exp_switches": int(dmap["BC-SKF"]["exp_boundary_count"]),
            }
        )
    df_sweep = pd.DataFrame(sw_rows)
    return df_abl, df_sweep, config_records


def _git_commit_short() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    global OUT_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Run fast smoke-test sizes")
    parser.add_argument(
        "--out",
        type=str,
        default="results",
        help="Output directory (default: results)",
    )
    args = parser.parse_args()
    quick = args.quick
    OUT_DIR = Path(args.out)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    # 1. Exp 1: Bridge bounds, 2D searched max half-gap, 2-end vs 3-tan
    df_tab1, df_rates, df_krate, ce_info = run_exp1_bridge_verification(quick=quick)
    df_tab1.to_csv(OUT_DIR / "table1_bridge_sandwich_v5.csv", index=False)
    df_rates.to_csv(OUT_DIR / "table1b_global_rates_v5.csv", index=False)
    df_krate.to_csv(OUT_DIR / "table1c_kappa_rate_v5.csv", index=False)
    (OUT_DIR / "exp1_summary_v5.json").write_text(json.dumps(ce_info, indent=2), encoding="utf-8")

    # 2. Exp 2A: First-step analytical finite-Delta benchmark (from theory_verification_v5.json)
    tv5_path = OUT_DIR / "theory_verification_v5.json"
    if tv5_path.is_file():
        tv5 = json.loads(tv5_path.read_text(encoding="utf-8"))
        fs_rows = tv5["exact_finite_step_reflection"]["finite_step_benchmarks"]
        df_fs = pd.DataFrame(
            [
                {
                    "delta": r["delta"],
                    "exact_Z": r["exact_Z"],
                    "exact_mean": r["exact_mean"],
                    "exact_var": r["exact_var"],
                    "gl9_Z_err": r["gl9_Z_err"],
                    "gl9_mean": r["gl9_mean"],
                    "gl9_mean_err": r["gl9_mean_err"],
                    "gl9_var": r["gl9_var"],
                    "gl9_var_err": r["gl9_var_err"],
                    "bl_gl_Z_err": r["bl_gl_Z_err"],
                    "bl_gl_mean": r["bl_gl_mean"],
                    "bl_gl_mean_err": r["bl_gl_mean_err"],
                    "bl_gl_var": r["bl_gl_var"],
                    "bl_gl_var_err": r["bl_gl_var_err"],
                    "preproj_mean": r["preproj_mean"],
                    "preproj_var": r["preproj_var"],
                    "nw_exact_002": r["near_wall_exact"]["0.02"],
                    "nw_exact_005": r["near_wall_exact"]["0.05"],
                    "nw_exact_010": r["near_wall_exact"]["0.1"],
                    "nw_tg_002": r["near_wall_tg_exact_moments"]["0.02"],
                    "nw_tg_005": r["near_wall_tg_exact_moments"]["0.05"],
                    "nw_tg_010": r["near_wall_tg_exact_moments"]["0.1"],
                }
                for r in fs_rows
            ]
        )
        df_fs.to_csv(OUT_DIR / "table2_first_step_bl_v5.csv", index=False)

    # Exact-kernel equilibrium cohort (b = mu = 0)
    print("[Exp 2A] Running exact-kernel b = mu = 0 cohort with near-wall diagnostics...")
    gh1_z, gh1_lw, gl9_u, gl9_lw, gl6_u, gl6_lw = build_1d_quad_rules(7, 9, 6)
    gh2_pts, gh2_w = build_2d_gh_rule(7)
    n_bmu = 1500 if quick else 6000
    Xb, Yb, Ab, bmu_steps, bmu_ambig = simulate_causal_cohort_nb(
        n_bmu, 45, 0.8, 0.0, 1.0, 0.36, 0.25, -0.60, 0.35, 0.0, 1, 20260410
    )
    xgb, _, Kpb = build_fp_pde_expm(-6.0, 0.0, 680, 0.8, 0.0, 1.0, 0.25)
    mb, vb, cob, cdb, fob, fbb, exb, mrb, mvb, _, nwb, qtb = run_main_filters_v5_nb(
        Xb, Yb, Ab, 0.8, 0.0, 1.0, 0.36, 0.25, -0.60, 0.35, 0.0,
        xgb, Kpb, gh1_z, gh1_lw, gl9_u, gl9_lw, gl6_u, gl6_lw, 3.80, gh2_pts, gh2_w, False, True
    )
    df_bmu = summarize_cohort_metrics_v5(Xb, Yb, Ab, mb, vb, cob, cdb, fob, fbb, exb, mrb, mvb, 0.0)
    df_bmu.to_csv(OUT_DIR / "table2_b_equals_mu_v5.csv", index=False)
    df_nw_bmu = summarize_near_wall_and_tail_diag("b=mu=0 (Exact Kernel)", Xb, Yb, Ab, nwb, qtb, 0.0)

    # 3. Exp 2B: Main causal absorbed cohort (b = 1.15 > mu = 0)
    print("[Exp 2B] Running main causal absorbed cohort (b = 1.15 > mu = 0)...")
    n_main = 1500 if quick else 8000
    Xm, Ym, Am, main_steps, main_ambig = simulate_causal_cohort_nb(
        n_main, 45, 0.8, 0.0, 1.0, 0.36, 0.25, 0.20, 0.35, 1.15, 100, 20260420
    )
    xgm, _, Kpm = build_fp_pde_expm(-5.0, 1.15, 680, 0.8, 0.0, 1.0, 0.25)
    mm, vm, com, cdm, fom, fbm, exm, mrm, mvm, thm3_m, nwm, qtm = run_main_filters_v5_nb(
        Xm, Ym, Am, 0.8, 0.0, 1.0, 0.36, 0.25, 0.20, 0.35, 1.15,
        xgm, Kpm, gh1_z, gh1_lw, gl9_u, gl9_lw, gl6_u, gl6_lw, 3.80, gh2_pts, gh2_w, False, True
    )
    df_main = summarize_cohort_metrics_v5(Xm, Ym, Am, mm, vm, com, cdm, fom, fbm, exm, mrm, mvm, 1.15)
    df_main.to_csv(OUT_DIR / "table2_survival_filtering_v5.csv", index=False)

    df_nw_main = summarize_near_wall_and_tail_diag("Main (b=1.15, kd=0.20)", Xm, Ym, Am, nwm, qtm, 1.15)
    df_nw = pd.concat([df_nw_bmu, df_nw_main], ignore_index=True)
    df_nw.to_csv(OUT_DIR / "table2_near_wall_diag_v5.csv", index=False)

    df_boot = paired_trajectory_bootstrap_v5(Xm, Ym, Am, mm, 1.15, n_boot=(300 if quick else 1000))
    df_boot.to_csv(OUT_DIR / "table2_bootstrap_cis_v5.csv", index=False)

    # High-order 40x40 quadrature audit
    df_qaudit, quad_ambig_rec = run_quadrature_ref_audit(Xm, Ym, Am, quick=quick)
    df_qaudit.to_csv(OUT_DIR / "table2_quad_ref_audit_v5.csv", index=False)

    # Decoupled PDE audit + worst-step Theorem 2/3 refinement
    df_pde_audit, worst_refine = run_decoupled_pde_audit(Xm, Ym, Am, mm, vm, thm3_m, quick=quick)
    df_pde_audit.to_csv(OUT_DIR / "table2a_pde_decoupled_audit_v5.csv", index=False)

    alive_m = Am.astype(bool)
    alert_m = alive_m & (Ym >= 1.15 - 0.25)
    valid_margins = thm3_m[alive_m]
    kf_gap = (mm[6] - mm[0])[alive_m]
    alert_margins = thm3_m[alert_m]
    alert_kf_gap = (mm[6] - mm[0])[alert_m]
    alert_mills_lb = alert_kf_gap - alert_margins
    thm3_audit = {
        "n_steps_checked": int(valid_margins.size),
        "n_violations_strict_M680": int(np.sum(valid_margins < 0.0)),
        "n_violations_beyond_1e4_M680": int(np.sum(valid_margins < -1e-4)),
        "min_margin_M680": float(np.min(valid_margins)),
        "median_margin_all": float(np.median(valid_margins)),
        "median_margin_alert": float(np.median(alert_margins)),
        "mean_kf_gap_alert": float(np.mean(alert_kf_gap)),
        "mean_mills_lb_alert": float(np.mean(alert_mills_lb)),
        "mean_ratio_gap_to_lb_alert": float(np.mean(alert_kf_gap) / max(np.mean(alert_mills_lb), 1e-12)),
        **worst_refine,
    }
    (OUT_DIR / "thm3_inverse_mills_audit_v5.json").write_text(json.dumps(thm3_audit, indent=2), encoding="utf-8")

    # Representative trajectory
    best_p, best_score = -1, -1.0
    for p in range(n_main):
        al_p = Am[p].astype(bool)
        if np.sum(al_p) < 38:
            continue
        max_kf_m = float(np.max(mm[6, p, al_p]))
        if max_kf_m > 1.20:
            score = max_kf_m + 0.5 * float(np.sum(mm[6, p, al_p] > 1.15))
            if score > best_score:
                best_score, best_p = score, p
    if best_p < 0:
        best_p = 0
    K_bp = int(np.sum(Am[best_p].astype(bool)))
    df_traj = pd.DataFrame(
        {
            "t": np.arange(1, K_bp + 1) * 0.25,
            "X_true": Xm[best_p, :K_bp],
            "Y_obs": Ym[best_p, :K_bp],
            "m_grid": mm[0, best_p, :K_bp],
            "P_grid": vm[0, best_p, :K_bp],
            "m_bc": mm[1, best_p, :K_bp],
            "P_bc": vm[1, best_p, :K_bp],
            "m_nb": mm[3, best_p, :K_bp],
            "P_nb": vm[3, best_p, :K_bp],
            "m_pt": mm[5, best_p, :K_bp],
            "P_pt": vm[5, best_p, :K_bp],
            "m_kf": mm[6, best_p, :K_bp],
            "P_kf": vm[6, best_p, :K_bp],
        }
    )
    df_traj.to_csv(OUT_DIR / "representative_trajectory_v5.csv", index=False)

    # 4. Exp 2C: Four-kernel paired ablation
    df_kabl, kabl_ambig_recs = run_paired_kernel_ablation(Xm, Ym, Am, quick=quick)
    df_kabl.to_csv(OUT_DIR / "table2c_kernel_ablation_v5.csv", index=False)

    # 5. Exp 3: Pareto, scaled CN substeps, irregular Delta_k timing, and spike stress
    df_pareto, var_ambig_rec = run_pareto_and_timing_v5(
        Xm, Ym, Am, mm[0], com[0], 0.8, 0.0, 1.0, 0.36, 0.25, 0.20, 0.35, 1.15, -5.0, quick=quick
    )
    df_pareto.to_csv(OUT_DIR / "table3_pareto_timing_v5.csv", index=False)

    df_spike = run_extreme_spike_quadrature_stress()
    df_spike.to_csv(OUT_DIR / "table3b_spike_quadrature_stress_v5.csv", index=False)

    # 6. Exp 4: Exact-horizon T=10 ablation + 13-regime sweep with paired CIs
    df_abl, df_sweep, sweep_cfg = run_regime_sweep_v5(quick=quick)
    df_abl.to_csv(OUT_DIR / "table4a_delta_ablation_v5.csv", index=False)
    df_sweep.to_csv(OUT_DIR / "table4b_regime_sweep_v5.csv", index=False)

    # Consolidate two-sided L/U ambiguity audit across EVERY simulated cohort
    ambig_cohorts: List[dict] = [
        {"cohort": "b=mu=0 (Exact Kernel)", "alive_steps": int(bmu_steps), "ambiguous_intervals": int(bmu_ambig)},
        {"cohort": "Main (b=1.15, kd=0.20)", "alive_steps": int(main_steps), "ambiguous_intervals": int(main_ambig)},
        quad_ambig_rec,
        *kabl_ambig_recs,
        var_ambig_rec,
    ]
    for _, r_abl in df_abl.iterrows():
        ambig_cohorts.append(
            {
                "cohort": f"DeltaAblation (delta={r_abl['delta']:.2f}, K={int(r_abl['K'])})",
                "alive_steps": int(r_abl["alive_steps"]),
                "ambiguous_intervals": int(r_abl["ambig_steps"]),
            }
        )
    for _, r_sw in df_sweep.iterrows():
        ambig_cohorts.append(
            {
                "cohort": f"Sweep: {r_sw['setting']}",
                "alive_steps": int(r_sw["alive_steps"]),
                "ambiguous_intervals": int(r_sw["ambig_steps"]),
            }
        )
    total_ambig_all = int(sum(c["ambiguous_intervals"] for c in ambig_cohorts))
    total_alive_all = int(sum(c["alive_steps"] for c in ambig_cohorts))
    max_ambig_frac = max(
        (c["ambiguous_intervals"] / max(c["alive_steps"], 1) for c in ambig_cohorts),
        default=0.0,
    )
    ambig_summary = {
        "n_cohorts": len(ambig_cohorts),
        "total_alive_steps": total_alive_all,
        "total_ambiguous_intervals": total_ambig_all,
        "max_ambiguous_fraction": float(max_ambig_frac),
        "cohorts": ambig_cohorts,
    }
    (OUT_DIR / "ambiguity_audit.json").write_text(json.dumps(ambig_summary, indent=2), encoding="utf-8")

    elapsed = time.perf_counter() - t_start
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    manifest = {
        "script": "src/simulation.py",
        "script_sha256_16": script_sha,
        "git_commit": _git_commit_short(),
        "quick_mode": quick,
        "elapsed_sec": elapsed,
        "rho_boundary_switch": RHO_BOUNDARY_SW,
        "roots_seeds": {
            "exp1_bridge_mc": 20260401,
            "exp2a_b_equals_mu": 20260410,
            "exp2b_main_cohort": 20260420,
            "exp2b_bootstrap": 20260402,
            "exp2a_quad_audit_subeq": 20260777,
            "exp2c_kernel_ablation_boot": 20260801,
            "exp3_var_dt": 20260901,
            "exp4a_delta_ablation_base": 20260500,
            "exp4b_regime_sweep_base": 20260600,
            "exp4b_regime_sweep_boot": 20260699,
        },
        "main_n_init": n_main,
        "main_alive_steps": main_steps,
        "main_ambig_steps": main_ambig,
        "bmu_alive_steps": bmu_steps,
        "bmu_ambig_steps": bmu_ambig,
        "total_ambiguous_intervals": total_ambig_all,
        "n_audited_cohorts": len(ambig_cohorts),
        "max_ambiguous_fraction": float(max_ambig_frac),
        "rep_traj_index": best_p,
        "sweep_configs_13": sweep_cfg,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "numba": nb.__version__,
            "mpmath": mp.__version__,
        },
        "cpu": platform.processor(),
    }
    (OUT_DIR / "run_manifest_v5.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"\n[DONE] v5 benchmark completed in {elapsed:.1f}s (quick={quick})")
    print("\n--- Main Cohort (Unclipped Signed dMSE & MSE_ref) ---")
    print(
        df_main[
            ["method", "alert_rmse", "alert_bias", "alert_signed_excess_mse", "alert_mse_to_ref", "alert_diff_to_ref", "max_rho"]
        ].to_string(index=False)
    )
    print("\n--- Four-Kernel Paired Ablation (Alert Zone vs M=1360 PDE) ---")
    print(
        df_kabl[
            ["cohort", "kernel", "alert_mae_ref", "alert_rmse_ref", "alert_bias_ref", "alert_rmse", "alert_signed_dmse"]
        ].to_string(index=False)
    )
    print("\n--- Decoupled PDE Audit & Worst-Step Refinement ---")
    print(df_pde_audit[["config", "min_raw_expm_entry", "step1_left_xmin_loss", "mean_abs_mean_diff", "max_abs_mean_diff"]].to_string(index=False))
    print(json.dumps(worst_refine, indent=2))
    print("\n--- Near-Wall & Tail Calibration Diagnostics ---")
    print(df_nw[["cohort", "distribution", "emp_eps05", "mean_pred_eps05", "q95_mae_to_ref", "picp_90", "mpiw_90"]].to_string(index=False))
    print("\n--- 40x40 Quadrature Reference Audit ---")
    print(df_qaudit.to_string(index=False))
    print("\n--- Pareto & Variable-Step Timing ---")
    print(df_pareto[["method", "alert_mean_err", "time_median_us", "time_iqr_us"]].to_string(index=False))


if __name__ == "__main__":
    main()
