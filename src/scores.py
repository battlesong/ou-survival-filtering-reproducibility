"""Check truncated-normal CRPS by numerical integration."""

from __future__ import annotations

import json
from pathlib import Path

import mpmath as mp
import numpy as np
import scoringrules as sr

from simulation import upper_trunc_normal_crps_scalar


def mp_upper_trunc_normal_crps(mu: float, sig: float, b: float, x: float) -> float:
    mp.mp.dps = 60
    mu_m = mp.mpf(str(mu))
    s_m = mp.mpf(str(sig))
    b_m = mp.mpf(str(b))
    x_m = mp.mpf(str(x))
    beta = (b_m - mu_m) / s_m
    z = (x_m - mu_m) / s_m
    inv_sqrt2 = 1 / mp.sqrt(2)
    inv_sqrt2pi = 1 / mp.sqrt(2 * mp.pi)
    inv_sqrtpi = 1 / mp.sqrt(mp.pi)

    def Phi(t):
        return mp.mpf("0.5") * mp.erfc(-t * inv_sqrt2)

    def phi(t):
        return inv_sqrt2pi * mp.exp(-mp.mpf("0.5") * t * t)

    pb = Phi(beta)
    phb = phi(beta)
    i1_b = beta * pb + phb
    i2_b = beta * pb * pb + 2 * phb * pb - inv_sqrtpi * Phi(mp.sqrt(2) * beta)
    spread = i2_b / (pb * pb)
    if z < beta:
        i1_z = z * Phi(z) + phi(z)
        crps_std = spread + (beta - z) - 2 * (i1_b - i1_z) / pb
    else:
        crps_std = spread + (z - beta)
    return float(s_m * crps_std)


def main() -> None:
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)

    mu = 0.0
    sigmas = [0.2, 0.4, 1.0]
    betas = [-25.0, -10.0, -5.0, -2.0, 0.0, 2.0, 5.0, 8.0]

    records = []
    max_err_ge_m10 = 0.0
    max_err_lt_m10 = 0.0
    max_sr_diff_safe = 0.0

    for sig in sigmas:
        for beta in betas:
            b = mu + beta * sig
            # Choose test observations both below b (near wall, typical, far tail) and at/above b
            scale_d = sig / max(abs(beta), 1.0)
            xs = [
                b - 5.0 * scale_d,
                b - 1.0 * scale_d,
                b - 0.1 * scale_d,
                b,
                b + 0.5 * scale_d,
                b + 2.0 * sig,
            ]
            for x in xs:
                val_nb = float(upper_trunc_normal_crps_scalar(mu, sig, b, x))
                val_mp = mp_upper_trunc_normal_crps(mu, sig, b, x)
                err_mp_norm = abs(val_nb - val_mp) / sig

                val_sr = float(sr.crps_tnormal(x, mu, sig, lower=-np.inf, upper=b))
                sr_finite = bool(np.isfinite(val_sr))
                err_sr_norm = abs(val_nb - val_sr) / sig if sr_finite else None

                if beta >= -10.0:
                    max_err_ge_m10 = max(max_err_ge_m10, err_mp_norm)
                else:
                    max_err_lt_m10 = max(max_err_lt_m10, err_mp_norm)
                if sr_finite and beta >= -8.0:
                    max_sr_diff_safe = max(max_sr_diff_safe, err_sr_norm)

                records.append(
                    {
                        "sigma": sig,
                        "beta": beta,
                        "b": b,
                        "x": x,
                        "val_numba": val_nb,
                        "val_mpmath60": val_mp,
                        "val_scoringrules": val_sr if sr_finite else None,
                        "abs_err_mp_over_sig": err_mp_norm,
                        "abs_err_sr_over_sig": err_sr_norm,
                    }
                )

    passed_ge_m10 = max_err_ge_m10 <= 1e-9
    passed_lt_m10 = max_err_lt_m10 <= 1e-6
    summary = {
        "n_cases": len(records),
        "sigmas": sigmas,
        "betas": betas,
        "max_abs_err_over_sig_beta_ge_m10": max_err_ge_m10,
        "max_abs_err_over_sig_beta_lt_m10": max_err_lt_m10,
        "max_abs_diff_scoringrules_over_sig_beta_ge_m8": max_sr_diff_safe,
        "tol_beta_ge_m10": 1e-9,
        "tol_beta_lt_m10": 1e-6,
        "passed": bool(passed_ge_m10 and passed_lt_m10),
        "worst_cases_top5": sorted(records, key=lambda r: r["abs_err_mp_over_sig"], reverse=True)[:5],
    }
    out_path = out_dir / "crps_check_v5r1.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if not summary["passed"]:
        raise SystemExit("CRPS validation FAILED tolerance!")


if __name__ == "__main__":
    main()
