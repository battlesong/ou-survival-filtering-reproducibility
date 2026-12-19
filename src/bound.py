"""Evaluate the refined bound for barriers above the long-run mean."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.optimize import minimize


def symbolic_verification() -> dict:
    kd = sp.Symbol("kd", positive=True)
    r_expr = sp.simplify(sp.sinh(kd / 2) ** 2 / sp.sinh(kd / 4) ** 2)
    target_r = 4 * sp.cosh(kd / 4) ** 2
    diff_r = sp.simplify((r_expr - target_r).rewrite(sp.exp))
    assert diff_r == 0, f"r_Delta identity failed: diff={diff_r}"

    r = sp.Symbol("r", real=True)
    # Show r / (4*(r - 1)) <= 1/3 for all r >= 4:
    # 1/3 - r/(4*(r-1)) = (r - 4)/(12*(r - 1)) >= 0 for r >= 4
    margin = sp.together(sp.Rational(1, 3) - r / (4 * (r - 1)))
    assert sp.simplify(margin - (r - 4) / (12 * (r - 1))) == 0

    # Asymptotic leading constant ratio: new_lead / old_lead
    # old_lead = sqrt(kappa * h * H / (e * sigma^2 * sinh(kd))) = sqrt(alpha * h * H / (2*e))
    # new_lead = H * sqrt(alpha) / (2 * sqrt(2*e*(r - 1)))
    # ratio^2 = (H^2 / (4*(r-1))) / (h * H) = r / (4*(r - 1)) <= 1/3
    h_sym = sp.Symbol("h", positive=True)
    alpha_sym = sp.Symbol("alpha", positive=True)
    H_sym = r * h_sym
    old_lead = sp.sqrt(alpha_sym * h_sym * H_sym / (2 * sp.E))
    new_lead = H_sym * sp.sqrt(alpha_sym) / (2 * sp.sqrt(2 * sp.E * (r - 1)))
    ratio_sq = sp.simplify((new_lead / old_lead) ** 2)
    assert sp.simplify(ratio_sq - r / (4 * (r - 1))) == 0

    # Verify small-kd asymptotic constant of new_lead:
    # zeta = (b-mu)*sqrt(kappa)/sigma, H ~ 0.5*(b-mu)*kd^2, sqrt(alpha) ~ sqrt(2*kappa)/(sigma*sqrt(kd))
    # new_lead ~ 0.5*zeta*sqrt(2)*kd^(3/2) / (2*sqrt(6*e)) = zeta*kd^(3/2) / (4*sqrt(3*e))
    lead_expr = (
        (2 * sp.sinh(kd / 2) ** 2)
        * sp.sqrt(2 / sp.sinh(kd))
        / (2 * sp.sqrt(2 * sp.E * (4 * sp.cosh(kd / 4) ** 2 - 1)))
    )
    lead_coeff = sp.simplify(sp.limit(lead_expr / kd ** sp.Rational(3, 2), kd, 0))
    expected_coeff = 1 / (4 * sp.sqrt(3 * sp.E))
    assert sp.simplify(lead_coeff - expected_coeff) == 0, f"Asymptotic coeff mismatch: {lead_coeff}"

    return {
        "r_Delta_equals_4cosh2_kd_over_4": True,
        "ratio_sq_equals_r_over_4_r_minus_1": True,
        "margin_1_3_minus_ratio_sq": str(margin),
        "small_kd_leading_coeff": str(lead_coeff),
        "expected_leading_coeff": str(expected_coeff),
    }


def half_gap_bgemu(u: np.ndarray, v: np.ndarray, alpha: float, h: float, H: float) -> np.ndarray:
    t = alpha * u * v
    a0 = u * H
    ad = v * H
    am = (u + v) * h + h * h
    m_off = np.minimum(np.minimum(a0, ad), am)
    return 0.5 * np.exp(-t) * (-np.expm1(-alpha * m_off))


def main() -> None:
    sym_res = symbolic_verification()

    kappa = 1.0
    sigma = 1.0
    bm = 1.5
    kds = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]

    # Dense 450x450 log grid on [1e-7, 80]^2
    n_grid = 450
    g1 = np.geomspace(1e-7, 80.0, n_grid)
    U, V = np.meshgrid(g1, g1, indexing="ij")

    rows = []
    any_violation = False

    for kd in kds:
        alpha = 2.0 * kappa / (sigma * sigma * math.sinh(kd))
        h = 2.0 * bm * (math.sinh(0.25 * kd) ** 2)
        H = 2.0 * bm * (math.sinh(0.50 * kd) ** 2)
        r_d = H / h

        old_bound = min(
            0.5,
            math.sqrt(kappa * h * H / (math.e * sigma * sigma * math.sinh(kd)))
            + kappa * h * h / (sigma * sigma * math.sinh(kd)),
        )
        new_bound = min(
            0.5,
            H * math.sqrt(alpha) / (2.0 * math.sqrt(2.0 * math.e * (r_d - 1.0)))
            + 0.5 * alpha * h * h,
        )

        G = half_gap_bgemu(U, V, alpha, h, H)
        grid_max = float(np.max(G))

        # Refine from top 15 grid cells + analytical tie-curve seed (t = 0.5, v = (r_d - 1)*u)
        flat_idx = np.argpartition(G.ravel(), -15)[-15:]
        starts = [(float(U.ravel()[idx]), float(V.ravel()[idx])) for idx in flat_idx]
        u_tie = math.sqrt(0.5 / (alpha * (r_d - 1.0)))
        v_tie = (r_d - 1.0) * u_tie
        starts.append((u_tie, v_tie))
        starts.append((v_tie, u_tie))

        best_val = grid_max
        best_uv = (float(U.ravel()[int(np.argmax(G))]), float(V.ravel()[int(np.argmax(G))]))

        def neg_obj(log_uv):
            u_val = math.exp(log_uv[0])
            v_val = math.exp(log_uv[1])
            t_val = alpha * u_val * v_val
            m_off = min(u_val * H, v_val * H, (u_val + v_val) * h + h * h)
            return -0.5 * math.exp(-t_val) * (-math.expm1(-alpha * m_off))

        for u0, v0 in starts:
            res = minimize(
                neg_obj,
                x0=np.array([math.log(max(u0, 1e-12)), math.log(max(v0, 1e-12))]),
                method="Nelder-Mead",
                options={"xatol": 1e-12, "fatol": 1e-15, "maxiter": 2000},
            )
            val = float(-res.fun)
            if val > best_val:
                best_val = val
                best_uv = (math.exp(float(res.x[0])), math.exp(float(res.x[1])))

        if best_val > new_bound + 1e-15:
            any_violation = True

        rows.append(
            {
                "kd": kd,
                "r_Delta": r_d,
                "grid_max": grid_max,
                "searched_max": best_val,
                "argmax_u": best_uv[0],
                "argmax_v": best_uv[1],
                "new_bound": new_bound,
                "old_bound": old_bound,
                "ratio_new_to_searched": new_bound / best_val,
                "ratio_old_to_searched": old_bound / best_val,
                "ratio_old_to_new": old_bound / new_bound,
                "valid_bound": bool(best_val <= new_bound + 1e-15),
            }
        )

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {
        "b_minus_mu": bm,
        "kappa": kappa,
        "sigma": sigma,
        "grid_size": n_grid,
        "domain": [1e-7, 80.0],
        "symbolic": sym_res,
        "all_valid": not any_violation,
        "rows": rows,
    }
    (out_dir / "sharpened_bound_bgemu.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    if any_violation:
        raise SystemExit("VIOLATION: searched_max > new_bound!")


if __name__ == "__main__":
    main()
