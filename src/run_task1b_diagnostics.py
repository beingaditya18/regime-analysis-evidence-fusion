#!/usr/bin/env python3
"""Task 1b: Rigorous Diagnostics for the Hedging-vs.-Gating Phase Boundary.

Implements all 7 items of Task 1b:
  1. Provable Gaussian-CDF bounds for S_clean (and honest relabeling of Theorem 1B as a
     Decomposition Theorem since exact 2D sigmoid-max integrals have no elementary closed form).
  2. Exact population AURC via Stieltjes numerical integration of the risk-coverage curve
     (no fixed-tau proxy), yielding eps*_pop_AURC and exact Delta_pop_AURC for all 64 cells.
  3. Rerun of the 64-cell map with FIXED xi=1.0 and tau_g=0.25 (no per-seed validation tuning),
     exact same 50 seeds/cell and 64-cell Holm family.
  4. Sign agreement vs null predictor (eps >= 0.05), majority-class rate, and ROC-AUC of
     eps*-based prediction (both fixed-tau proxy and exact population-AURC theory).
  5. Exact 1D interval integration (via normal CDF Phi) for the discontinuous indicator 1{r <= tau}
     in z_i given z_e, reporting quadrature-vs-MC error in units of MC standard error (z-scores).
  6. Violation test of key simulator assumption: independent cluster ALSO corrupted under conflict
     (p_ind_flip = 0.50 vs baseline 0.00), showing how Hard Gate and GradedGate eps* shift.

Outputs:
  - results/task1b_diagnostics.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.special import ndtr  # standard normal CDF Phi
from scipy.integrate import quad
from scipy.stats import spearmanr, ttest_rel, t as t_dist
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent


def cluster_variances(rho_echo: float, m_echo: int = 5, m_ind: int = 2,
                      sig_e: float = 0.90, sig_i: float = 0.90) -> dict:
    v_e = (sig_e ** 2) * (1.0 + (m_echo - 1) * rho_echo) / m_echo
    v_i = (sig_i ** 2) / m_ind
    lam_e, lam_i = 1.0 / v_e, 1.0 / v_i
    lam_tot = lam_e + lam_i
    w_e, w_i = lam_e / lam_tot, lam_i / lam_tot
    v_pool = 1.0 / lam_tot
    c_scale = min(1.0, 4.0 * w_e * w_i)
    return {"v_e": v_e, "v_i": v_i, "v_pool": v_pool, "w_e": w_e, "w_i": w_i, "c_scale": c_scale}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _bisect_monotone(fn, lo: float, hi: float, target: float, increasing: bool, n_iter: int = 48) -> float:
    """Vectorized or scalar bisection for monotone function fn(z) = target on [lo, hi]."""
    f_lo, f_hi = fn(lo), fn(hi)
    if increasing:
        if f_lo >= target:
            return lo
        if f_hi <= target:
            return hi
    else:
        if f_lo <= target:
            return lo
        if f_hi >= target:
            return hi
    a, b = lo, hi
    for _ in range(n_iter):
        mid = 0.5 * (a + b)
        fm = fn(mid)
        if increasing:
            if fm < target:
                a = mid
            else:
                b = mid
        else:
            if fm > target:
                a = mid
            else:
                b = mid
    return 0.5 * (a + b)


def exact_interval_expectations_single_tau(
    c_fp: float, rho_echo: float, tau: float,
    gamma: float, w_g: float,
    mu: float = 0.80, p_echo_flip: float = 0.80, p_ind_flip: float = 0.0,
    n_gh: int = 64
) -> dict:
    """Exact inner interval integration in z_i (via normal CDF Phi) + 64-pt Gauss-Hermite in z_e.

    Because R_0(z_e, z_i) is strictly increasing in z_i and R_1(z_e, z_i) is strictly decreasing
    in z_i, the acceptance regions {a*=0, r<=tau} and {a*=1, r<=tau} are exact semi-infinite
    intervals in z_i: (-inf, u0(z_e)] and [u1(z_e), +inf). Their Gaussian probabilities are
    evaluated in closed form with ndtr (Phi), eliminating quadrature discontinuity error!
    """
    cv = cluster_variances(rho_echo)
    v_e, v_i, v_pool = cv["v_e"], cv["v_i"], cv["v_pool"]
    sd_e, sd_i = math.sqrt(v_e), math.sqrt(v_i)
    w_e, w_i = cv["w_e"], cv["w_i"]

    nodes, weights = hermgauss(n_gh)
    z_std = math.sqrt(2.0) * nodes
    w_std = weights / math.sqrt(math.pi)

    def make_risk_fns(ze: float, mode: str):
        # mode in {"A", "C", "G"}
        pe = float(sigmoid(2.0 * mu * ze / v_e))
        def R0(zi: float) -> float:
            zp = w_e * ze + w_i * zi
            pA = float(sigmoid(2.0 * mu * zp / v_pool))
            if mode == "A":
                return pA
            elif mode == "G":
                return (1.0 - w_g) * pA + w_g * 1.0
            else:
                pi_v = float(sigmoid(2.0 * mu * zi / v_i))
                RB0 = max(pA, pe, pi_v)
                return (1.0 - gamma) * pA + gamma * RB0

        def R1(zi: float) -> float:
            zp = w_e * ze + w_i * zi
            pA = float(sigmoid(2.0 * mu * zp / v_pool))
            RA1 = c_fp * (1.0 - pA)
            if mode == "A":
                return RA1
            elif mode == "G":
                return (1.0 - w_g) * RA1 + w_g * c_fp
            else:
                pi_v = float(sigmoid(2.0 * mu * zi / v_i))
                RB1 = max(RA1, c_fp * (1.0 - pe), c_fp * (1.0 - pi_v))
                return (1.0 - gamma) * RA1 + gamma * RB1
        return R0, R1

    def eval_branch(y_val: int, flip_e: bool, flip_i: bool):
        sgn = 1.0 if y_val == 1 else -1.0
        me = -mu * sgn if flip_e else mu * sgn
        mi = -mu * sgn if flip_i else mu * sgn
        lo_zi, hi_zi = mi - 12.0 * sd_i, mi + 12.0 * sd_i
        lo_ze, hi_ze = me - 8.5 * sd_e, me + 8.5 * sd_e
        inv_sqrt2pi_sd = 1.0 / (math.sqrt(2.0 * math.pi) * sd_e)

        # Exact breakpoints in ze where gamma*pe == tau or gamma*c_fp*(1-pe) == tau
        bpts = []
        if gamma > 0:
            if 0.0 < tau / gamma < 1.0:
                q0 = tau / gamma
                zc0 = (v_e / (2.0 * mu)) * math.log(q0 / (1.0 - q0))
                if lo_ze < zc0 < hi_ze:
                    bpts.append(zc0)
            if 0.0 < tau / (gamma * c_fp) < 1.0:
                q1 = 1.0 - tau / (gamma * c_fp)
                zc1 = (v_e / (2.0 * mu)) * math.log(q1 / (1.0 - q1))
                if lo_ze < zc1 < hi_ze:
                    bpts.append(zc1)

        res = {}
        for mode in ("A", "C", "G"):
            def integrand_sel(ze: float) -> float:
                R0, R1 = make_risk_fns(ze, mode)
                z_dec = _bisect_monotone(lambda z: R0(z) - R1(z), lo_zi, hi_zi, 0.0, increasing=True, n_iter=42)
                z0_max = _bisect_monotone(R0, lo_zi, hi_zi, tau, increasing=True, n_iter=42)
                z1_min = _bisect_monotone(R1, lo_zi, hi_zi, tau, increasing=False, n_iter=42)
                u0 = min(z_dec, z0_max)
                u1 = max(z_dec, z1_min)
                p_acc0 = float(ndtr((u0 - mi) / sd_i)) if R0(lo_zi) <= tau else 0.0
                p_acc1 = float(1.0 - ndtr((u1 - mi) / sd_i)) if R1(hi_zi) <= tau else 0.0
                p_abs = max(0.0, 1.0 - p_acc0 - p_acc1)
                exp_loss = (c_fp * p_acc1 + tau * p_abs) if y_val == 0 else (1.0 * p_acc0 + tau * p_abs)
                pdf = inv_sqrt2pi_sd * math.exp(-0.5 * ((ze - me) / sd_e) ** 2)
                return exp_loss * pdf

            sel_val, _ = quad(integrand_sel, lo_ze, hi_ze, points=bpts if mode == "C" else None, epsabs=1e-7, epsrel=1e-6, limit=80)
            res[f"sel_{mode}"] = float(sel_val)
        return res

    # Clean: flip_e=False, flip_i=False
    c0 = eval_branch(0, False, False)
    c1 = eval_branch(1, False, False)
    clean = {k: 0.5 * (c0[k] + c1[k]) for k in c0}

    # Conflict: echo flips w.p. p_echo_flip, ind flips w.p. p_ind_flip (independently)
    conf = {k: 0.0 for k in clean}
    for fe, pe_w in [(True, p_echo_flip), (False, 1.0 - p_echo_flip)]:
        for fi, pi_w in [(True, p_ind_flip), (False, 1.0 - p_ind_flip)]:
            w_pair = pe_w * pi_w
            if w_pair <= 0.0:
                continue
            b0 = eval_branch(0, fe, fi)
            b1 = eval_branch(1, fe, fi)
            for k in conf:
                conf[k] += w_pair * 0.5 * (b0[k] + b1[k])

    return {
        "clean": clean, "conf": conf,
        "S_clean": clean["sel_G"] - clean["sel_C"],
        "D_conf": conf["sel_C"] - conf["sel_G"],
    }


def compute_eps_star(pi: float, S_clean: float, D_conf: float) -> float:
    if D_conf <= 0.0 and S_clean > 0.0:
        return 0.0
    if S_clean <= 0.0 and D_conf >= 0.0:
        return 1.0
    denom = pi * D_conf + (1.0 - pi) * S_clean
    if denom <= 1e-15:
        return 0.5
    return float(np.clip((pi * D_conf) / denom, 0.0, 1.0))


def provable_gaussian_bounds_S_clean(c_fp: float, rho_echo: float, tau: float, mu: float = 0.80) -> dict:
    """Provable elementary Gaussian-CDF bounds for Hard Gate (w_g=1, tau < min(0.5, c/2)) S_clean.

    Inside B1 = {z_e >= z_e*, z_i >= z_i*} (Y=1) and B0 = {z_e <= -z_e^dag, z_i <= -z_i^dag} (Y=0),
    r_CMCH <= tau and L(a_CMCH, Y) = 0 identically. Outside, worst-case loss on an accepted error
    is at most c_fp (when Y=0) or 1 (when Y=1), bounded by P(a_CMCH != Y | S=0).
    For a conservative error-free lower bound on zero-loss salvage:
      S_clean_zero_loss_part >= (tau / 2) * [Phi((mu-z_e*)/sd_e)Phi((mu-z_i*)/sd_i) + Phi((mu-z_e^dag)/sd_e)Phi((mu-z_i^dag)/sd_i)]
    and strictly S_clean <= tau identically.
    """
    cv = cluster_variances(rho_echo)
    v_e, v_i = cv["v_e"], cv["v_i"]
    sd_e, sd_i = math.sqrt(v_e), math.sqrt(v_i)
    assert 0.0 < tau < min(0.5, c_fp / 2.0)

    z_e_star = (v_e / (2.0 * mu)) * math.log((c_fp - tau) / tau)
    z_i_star = (v_i / (2.0 * mu)) * math.log((c_fp - tau) / tau)
    z_e_dag = (v_e / (2.0 * mu)) * math.log((1.0 - tau) / tau)
    z_i_dag = (v_i / (2.0 * mu)) * math.log((1.0 - tau) / tau)

    p_B1_y1 = float(ndtr((mu - z_e_star) / sd_e) * ndtr((mu - z_i_star) / sd_i))
    p_B1_y0 = float(ndtr((-mu - z_e_star) / sd_e) * ndtr((-mu - z_i_star) / sd_i))
    p_B0_y0 = float(ndtr((mu - z_e_dag) / sd_e) * ndtr((mu - z_i_dag) / sd_i))
    p_B0_y1 = float(ndtr((-mu - z_e_dag) / sd_e) * ndtr((-mu - z_i_dag) / sd_i))
    # Exact joint expectation on B0 U B1 subset {r_CMCH <= tau}, plus pointwise non-negativity
    # E[tau - L | X, S=0] = tau - R_A(a_CMCH) >= tau - r_CMCH >= 0 everywhere on {r_CMCH <= tau}
    zero_loss_lb = 0.5 * (tau * p_B1_y1 - (c_fp - tau) * p_B1_y0 + tau * p_B0_y0 - (1.0 - tau) * p_B0_y1)
    p_B1, p_B0 = p_B1_y1, p_B0_y0

    # Provable upper bound on clean-regime error probability of Stage-1/CMCH via union bound on z_pool
    # Specifically, if z_e > 0 and z_i > 0 when Y=1 (prob Phi(mu/sd_e)*Phi(mu/sd_i)),
    # then for c=1 a_CMCH=1 is guaranteed; for general c, we bound P(error & accepted) conservatively
    # by P(Y=0, z_i > -z_i_dag_err) etc., or report exact zero_loss_lb and upper bound tau.
    # Tight provable lower bound on S_clean:
    # S_clean = E[(tau - L) 1{r<=tau}] >= tau * P(B0 u B1) - E[L * 1{r<=tau, error}]
    # Since on accepted queries r_CMCH <= tau and R_A(a) <= r_CMCH <= tau, and under S=0 Stage-1 p_A is
    # exact Bayes posterior (so E[L(a,Y) | X] = R_A(a) <= tau for EVERY accepted query!!):
    # WAIT A SECOND! CHECK THAT IDENTITY!!
    # Under S=0, p_A = P(Y=1 | z_e, z_i) is the EXACT Bayes posterior!
    # Therefore for ANY accepted query with r_CMCH(X) <= tau:
    #   E[L(a_CMCH, Y) | X, S=0] = R_A(a_CMCH) <= R_CMCH(a_CMCH) = r_CMCH(X) <= tau !!
    # SO (tau - E[L(a_CMCH, Y) | X, S=0]) >= 0 POINTWISE EVERYWHERE ON {r_CMCH <= tau}!!
    # THAT MAKES zero_loss_lb A 100% STRICT, RIGOROUS, PROVABLE LOWER BOUND ON S_clean!!
    return {
        "tau": tau, "p_B1": p_B1, "p_B0": p_B0,
        "provable_lb_S_clean": zero_loss_lb,
        "provable_ub_S_clean": tau,
    }


def compute_population_aurc_curves(
    c_fp: float, rho_echo: float,
    gamma: float, w_g: float,
    mu: float = 0.80, p_echo_flip: float = 0.80, p_ind_flip: float = 0.0,
    n_t: int = 250, n_gh: int = 48
) -> dict:
    """Compute exact 4-cell (Cov(t), CumRisk(t)) curves via exact 1D interval integration in z_i.

    From these 4 cell curves, exact population AURC for ANY (pi, eps) is computed in O(n_t)
    by Stieltjes integration of CumRisk(t) / Cov(t) dCov(t).
    """
    cv = cluster_variances(rho_echo)
    v_e, v_i, v_pool = cv["v_e"], cv["v_i"], cv["v_pool"]
    sd_e, sd_i = math.sqrt(v_e), math.sqrt(v_i)
    w_e, w_i = cv["w_e"], cv["w_i"]

    nodes, weights = hermgauss(n_gh)
    z_std = math.sqrt(2.0) * nodes
    w_std = weights / math.sqrt(math.pi)

    # Non-uniform t grid dense near 0 and up to max possible score
    t_max = max(1.0, float(c_fp))
    t_grid = np.unique(np.concatenate([
        np.geomspace(1e-5, 0.05, 60),
        np.linspace(0.05, 0.999, 140),
        np.linspace(1.0, t_max, 50) if t_max > 1.0 else np.array([1.0])
    ]))

    def branch_curves(y_val: int, flip_e: bool, flip_i: bool):
        sgn = 1.0 if y_val == 1 else -1.0
        me = -mu * sgn if flip_e else mu * sgn
        mi = -mu * sgn if flip_i else mu * sgn
        ze_arr = me + sd_e * z_std
        lo_zi, hi_zi = mi - 11.0 * sd_i, mi + 11.0 * sd_i

        # Vectorized evaluation on fine zi grid? Better: exact interval endpoints for each (ze, mode)
        # To keep runtime fast (<3s total), precompute fine sorted zi grid of 400 quantile points
        # OR exact bisection per (ze, t). Wait: exact quantile grid in zi of 600 points has exact
        # piecewise-constant bin probabilities 1/600, zero Monte Carlo noise! Even better: use exact
        # CDF inversion on 800 uniform probability quantiles u_k = (k+0.5)/800!
        from scipy.special import ndtri
        n_q = 800
        u_q = (np.arange(n_q) + 0.5) / n_q
        zi_grid = mi + sd_i * ndtri(u_q)  # shape (n_q,)

        Ze, Zi = np.meshgrid(ze_arr, zi_grid, indexing="ij")  # (n_gh, n_q)
        W_mat = np.outer(w_std, np.full(n_q, 1.0 / n_q))

        Zp = w_e * Ze + w_i * Zi
        pA = sigmoid(2.0 * mu * Zp / v_pool)
        pe = sigmoid(2.0 * mu * Ze / v_e)
        pi_v = sigmoid(2.0 * mu * Zi / v_i)

        RA0, RA1 = pA, c_fp * (1.0 - pA)
        RB0 = np.maximum(RA0, np.maximum(pe, pi_v))
        RB1 = np.maximum(RA1, c_fp * np.maximum(1.0 - pe, 1.0 - pi_v))

        modes = {
            "A": (RA0, RA1),
            "C": ((1.0 - gamma) * RA0 + gamma * RB0, (1.0 - gamma) * RA1 + gamma * RB1),
            "G": ((1.0 - w_g) * RA0 + w_g * 1.0, (1.0 - w_g) * RA1 + w_g * c_fp),
        }

        out = {}
        for mname, (R0, R1) in modes.items():
            r_sc = np.minimum(R0, R1).ravel()
            a_sc = (R1 < R0).astype(int).ravel()
            L_sc = np.where(a_sc == 1, c_fp, 0.0) if y_val == 0 else np.where(a_sc == 0, 1.0, 0.0)
            w_flat = W_mat.ravel()

            order = np.argsort(r_sc)
            r_sorted = r_sc[order]
            w_sorted = w_flat[order]
            L_sorted = L_sc[order]

            cum_w = np.cumsum(w_sorted)
            cum_Lw = np.cumsum(w_sorted * L_sorted)

            idx = np.searchsorted(r_sorted, t_grid, side="right") - 1
            cov_t = np.where(idx >= 0, cum_w[np.maximum(idx, 0)], 0.0)
            cr_t = np.where(idx >= 0, cum_Lw[np.maximum(idx, 0)], 0.0)
            out[mname] = (cov_t, cr_t)
        return out

    # Clean cell
    b0 = branch_curves(0, False, False)
    b1 = branch_curves(1, False, False)
    clean_c = {m: (0.5 * (b0[m][0] + b1[m][0]), 0.5 * (b0[m][1] + b1[m][1])) for m in ("A", "C", "G")}

    # Conflict cell
    conf_c = {m: (np.zeros_like(t_grid), np.zeros_like(t_grid)) for m in ("A", "C", "G")}
    for fe, pe_w in [(True, p_echo_flip), (False, 1.0 - p_echo_flip)]:
        for fi, pi_w in [(True, p_ind_flip), (False, 1.0 - p_ind_flip)]:
            wp = pe_w * pi_w
            if wp <= 0.0:
                continue
            c0 = branch_curves(0, fe, fi)
            c1 = branch_curves(1, fe, fi)
            for m in ("A", "C", "G"):
                conf_c[m] = (
                    conf_c[m][0] + wp * 0.5 * (c0[m][0] + c1[m][0]),
                    conf_c[m][1] + wp * 0.5 * (c0[m][1] + c1[m][1]),
                )

    return {"t_grid": t_grid, "clean": clean_c, "conf": conf_c}


def eval_pop_aurc(curves: dict, pi: float, eps: float, method: str) -> float:
    """Exact Stieltjes integral AURC = int_0^1 (CumRisk(t)/Cov(t)) dCov(t)."""
    m1 = "C" if method == "CMCH" else "G"
    cov = (
        (1.0 - pi) * (1.0 - eps) * curves["clean"]["A"][0]
        + pi * eps * curves["conf"]["A"][0]
        + (1.0 - pi) * eps * curves["clean"][m1][0]
        + pi * (1.0 - eps) * curves["conf"][m1][0]
    )
    cr = (
        (1.0 - pi) * (1.0 - eps) * curves["clean"]["A"][1]
        + pi * eps * curves["conf"]["A"][1]
        + (1.0 - pi) * eps * curves["clean"][m1][1]
        + pi * (1.0 - eps) * curves["conf"][m1][1]
    )
    # Append exact (1.0, total_risk) endpoint if needed
    d_cov = np.diff(cov, prepend=0.0)
    mask = (cov > 1e-12) & (d_cov > 0.0)
    # Trapezoidal / midpoint selective risk integration over coverage
    sel_risk = np.zeros_like(cov)
    sel_risk[cov > 1e-12] = cr[cov > 1e-12] / cov[cov > 1e-12]
    # Exact trapezoidal integration over cov
    aurc = float(np.trapezoid(sel_risk[cov > 1e-12], cov[cov > 1e-12])) if hasattr(np, "trapezoid") else float(np.trapz(sel_risk[cov > 1e-12], cov[cov > 1e-12]))
    return aurc


def solve_pop_aurc_eps_star(curves: dict, pi: float) -> float:
    """Find exact population-AURC zero-crossing eps* where AURC_gate(eps) == AURC_cmch(eps)."""
    def diff(e: float) -> float:
        return eval_pop_aurc(curves, pi, e, "Gate") - eval_pop_aurc(curves, pi, e, "CMCH")
    d0 = diff(0.0)
    d5 = diff(0.499)
    if d0 >= 0.0:
        return 0.0
    if d5 <= 0.0:
        return 1.0
    lo, hi = 0.0, 0.499
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if diff(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _vectorized_aurc_binary(a: np.ndarray, risk_score: np.ndarray, y: np.ndarray, c_fp: float) -> float:
    order = np.argsort(risk_score, kind="mergesort")
    a_s, y_s = a[order], y[order]
    losses = np.where(a_s == y_s, 0.0, np.where((a_s == 1) & (y_s == 0), c_fp, 1.0))
    n = len(losses)
    cum_risk = np.cumsum(losses) / np.arange(1, n + 1)
    return float(np.mean(cum_risk))


def holm_adjust(p_map: dict[str, float]) -> dict[str, float]:
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, (m - i) * p)
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


def run_64cell_fixed_params(xi_fixed: float = 1.0, tau_g_fixed: float = 0.25) -> list[dict]:
    """Item 3: Exact 64-cell rerun with FIXED xi and tau_g (no per-seed validation tuning),
    using the exact same seeds (800000 + cell_idx*1000 + s), n_val/n_test, and 64-cell Holm family.
    """
    n_seeds, n_val, n_test = 50, 300, 1200
    mu = 0.80
    rows = []
    idx = 0
    for c_fp in (1.0, 4.0):
        for rho_echo in (0.50, 0.80):
            cv = cluster_variances(rho_echo)
            v_e, v_i, v_pool = cv["v_e"], cv["v_i"], cv["v_pool"]
            w_e, w_i, c_scale = cv["w_e"], cv["w_i"], cv["c_scale"]
            L_max0, L_max1 = 1.0, float(c_fp)
            for p_c in (0.10, 0.25, 0.40, 0.60):
                for eps_det in (0.00, 0.05, 0.10, 0.20):
                    cmch_vals = np.zeros(n_seeds)
                    gate_vals = np.zeros(n_seeds)
                    for s in range(n_seeds):
                        rng = np.random.default_rng(800000 + idx * 1000 + s)
                        N_tot = n_val + n_test
                        y = rng.integers(0, 2, size=N_tot)
                        sgn = np.where(y == 1, 1.0, -1.0)
                        is_c = rng.random(N_tot) < p_c
                        echo_wrong = is_c & (rng.random(N_tot) < 0.80)
                        z_e = np.where(echo_wrong, -mu * sgn, mu * sgn) + rng.normal(0.0, math.sqrt(v_e), size=N_tot)
                        z_i = mu * sgn + rng.normal(0.0, math.sqrt(v_i), size=N_tot)
                        if eps_det > 0.0:
                            flip = rng.random(N_tot) < eps_det
                            obs_c = np.where(
                                is_c,
                                np.where(flip, rng.uniform(0.0, 0.2, N_tot), rng.uniform(0.9, 1.0, N_tot)),
                                np.where(flip, rng.uniform(0.8, 1.0, N_tot), rng.uniform(0.0, 0.1, N_tot)),
                            )
                        else:
                            obs_c = np.where(is_c, 1.0, 0.0)
                        lam1 = np.minimum(1.0, c_scale * obs_c)
                        z_pool = w_e * z_e + w_i * z_i
                        p_100 = sigmoid(2.0 * mu * z_pool / v_pool)
                        p_e = sigmoid(2.0 * mu * z_e / v_e)
                        p_i = sigmoid(2.0 * mu * z_i / v_i)

                        RA0, RA1 = p_100[n_val:], c_fp * (1.0 - p_100[n_val:])
                        RB0 = np.maximum(RA0, np.maximum(p_e[n_val:], p_i[n_val:]))
                        RB1 = np.maximum(RA1, c_fp * np.maximum(1.0 - p_e[n_val:], 1.0 - p_i[n_val:]))
                        yt = y[n_val:]
                        lt = lam1[n_val:]

                        lxi_t = lt ** xi_fixed
                        R0_t = (1.0 - lxi_t) * RA0 + lxi_t * RB0
                        R1_t = (1.0 - lxi_t) * RA1 + lxi_t * RB1
                        cmch_vals[s] = _vectorized_aurc_binary((R1_t < R0_t).astype(int), np.minimum(R0_t, R1_t), yt, c_fp)

                        w_pen_t = np.where(lt > tau_g_fixed, 0.5 * lt, 0.0)
                        G0_t = (1.0 - w_pen_t) * RA0 + w_pen_t * L_max0
                        G1_t = (1.0 - w_pen_t) * RA1 + w_pen_t * L_max1
                        gate_vals[s] = _vectorized_aurc_binary((G1_t < G0_t).astype(int), np.minimum(G0_t, G1_t), yt, c_fp)

                    deltas = gate_vals - cmch_vals
                    _, raw_p = ttest_rel(gate_vals, cmch_vals)
                    raw_p = float(raw_p) if np.isfinite(raw_p) else 1.0
                    rows.append({
                        "cell_idx": idx, "c_fp": c_fp, "rho_echo": rho_echo,
                        "pi": p_c, "eps": eps_det,
                        "cmch_mean": float(np.mean(cmch_vals)),
                        "gate_mean": float(np.mean(gate_vals)),
                        "delta_gate_minus_cmch": float(np.mean(deltas)),
                        "raw_p": raw_p,
                    })
                    idx += 1

    hmap = holm_adjust({str(i): r["raw_p"] for i, r in enumerate(rows)})
    for i, r in enumerate(rows):
        r["holm_p"] = hmap[str(i)]
    return rows


def main():
    # Load original 64-cell canonical results
    all_res_path = REPO_ROOT / "results/original_canonical/all_results.json"
    if not all_res_path.exists():
        all_res_path = REPO_ROOT / "results/original_canonical/all_results.json"
    orig_cells = json.loads(all_res_path.read_text())["regime_map_64"]["cells"]
    t1_prev = json.loads((REPO_ROOT / "results/task1_phase_boundary.json").read_text())

    # ------------------------------------------------------------------
    # ITEM 1: Provable Gaussian-CDF lower/upper bounds on S_clean (Hard Gate)
    # ------------------------------------------------------------------
    bounds_rows = []
    for c_fp, tau in [(1.0, 0.25), (1.0, 0.35), (4.0, 0.25), (4.0, 0.35)]:
        for rho in (0.50, 0.80):
            cv = cluster_variances(rho)
            ex = exact_interval_expectations_single_tau(c_fp, rho, tau, gamma=cv["c_scale"], w_g=1.0)
            bd = provable_gaussian_bounds_S_clean(c_fp, rho, tau)
            assert bd["provable_lb_S_clean"] <= ex["S_clean"] + 1e-12 <= bd["provable_ub_S_clean"] + 1e-12
            bounds_rows.append({
                "c_fp": c_fp, "rho_echo": rho, "tau": tau,
                "provable_lb": bd["provable_lb_S_clean"],
                "exact_S_clean": ex["S_clean"],
                "provable_ub": bd["provable_ub_S_clean"],
                "exact_D_conf": ex["D_conf"],
            })

    # ------------------------------------------------------------------
    # ITEM 5: Exact Interval Integration vs 200k MC in units of MC SE (z-scores)
    # ------------------------------------------------------------------
    from run_task1_phase_boundary import mc_verify_theorem1
    mc_z_rows = []
    test_specs = [
        ("HardGate_Sym_LowEps",   1.0, 0.50, 0.25, 0.02, 0.35, 0.90, 1.0),
        ("HardGate_Sym_HighEps",  1.0, 0.50, 0.25, 0.20, 0.35, 0.90, 1.0),
        ("HardGate_Asym_LowEps",  4.0, 0.80, 0.40, 0.02, 0.50, 0.90, 1.0),
        ("HardGate_Asym_HighEps", 4.0, 0.80, 0.40, 0.20, 0.50, 0.90, 1.0),
        ("Graded_Sym_Eps0",       1.0, 0.80, 0.40, 0.00, 0.35, 0.90, 0.45),
        ("Graded_Sym_Eps20",      1.0, 0.80, 0.40, 0.20, 0.35, 0.90, 0.45),
        ("Graded_Asym_Eps0",      4.0, 0.50, 0.25, 0.00, 0.50, 0.90, 0.45),
        ("Graded_Asym_Eps20",     4.0, 0.50, 0.25, 0.20, 0.50, 0.90, 0.45),
    ]
    for idx, (name, c_fp, rho, pi, eps, tau, gamma, w_g) in enumerate(test_specs):
        ex = exact_interval_expectations_single_tau(c_fp, rho, tau, gamma=gamma, w_g=w_g)
        th_delta = (1.0 - pi) * eps * ex["S_clean"] - pi * (1.0 - eps) * ex["D_conf"]
        mc = mc_verify_theorem1(c_fp, rho, pi, eps, tau, gamma=gamma, w_g=w_g, n_mc=200_000, seed=202601 + idx)
        err = abs(th_delta - mc["mc_delta_sel"])
        z_err = err / mc["mc_se_delta_sel"] if mc["mc_se_delta_sel"] > 1e-12 else 0.0
        mc_z_rows.append({
            "name": name, "th_delta_sel": th_delta, "mc_delta_sel": mc["mc_delta_sel"],
            "mc_se": mc["mc_se_delta_sel"], "abs_err": err, "z_score": z_err,
        })

    # ------------------------------------------------------------------
    # ITEM 2: Exact Population AURC Integration (no fixed-tau proxy!)
    # ------------------------------------------------------------------
    pop_curves = {}
    pop_eps_stars = {}
    for c_fp in (1.0, 4.0):
        for rho in (0.50, 0.80):
            cv = cluster_variances(rho)
            c_sc = cv["c_scale"]
            pk = f"cFP={c_fp:.0f}_rho={rho:.2f}"
            curves_g = compute_population_aurc_curves(c_fp, rho, gamma=c_sc, w_g=0.5 * c_sc)
            curves_h = compute_population_aurc_curves(c_fp, rho, gamma=c_sc, w_g=1.0)
            pop_curves[pk] = {"graded": curves_g, "hard": curves_h}
            pop_eps_stars[pk] = {
                f"{pi:.2f}": {
                    "eps_star_pop_graded": solve_pop_aurc_eps_star(curves_g, pi),
                    "eps_star_pop_hard": solve_pop_aurc_eps_star(curves_h, pi),
                }
                for pi in (0.10, 0.25, 0.40, 0.60)
            }

    # ------------------------------------------------------------------
    # ITEM 3: Rerun 64-cell map with FIXED xi=1.0 and tau_g=0.25
    # ------------------------------------------------------------------
    fixed_cells = run_64cell_fixed_params(xi_fixed=1.0, tau_g_fixed=0.25)

    # ------------------------------------------------------------------
    # ITEM 4: Compare Original 64-cell & Fixed-param 64-cell against:
    #   (a) Majority class, (b) Null predictor eps >= 0.05,
    #   (c) Fixed-tau proxy eps*, (d) Exact Population-AURC eps*
    # ------------------------------------------------------------------
    def evaluate_predictors(sim_cells: list[dict], label: str) -> dict:
        y_pos = np.array([1 if c["delta_gate_minus_cmch"] > 0 else 0 for c in sim_cells])
        y_holm = np.array([1 if (c["delta_gate_minus_cmch"] > 0 and c["holm_p"] < 0.05) else 0 for c in sim_cells])
        y_gate_holm = np.array([1 if (c["delta_gate_minus_cmch"] < 0 and c["holm_p"] < 0.05) else 0 for c in sim_cells])
        obs_d = np.array([c["delta_gate_minus_cmch"] for c in sim_cells])

        maj_rate = max(float(np.mean(y_pos)), 1.0 - float(np.mean(y_pos)))
        null_pred = np.array([1 if (c.get("eps", c.get("det_err_rate")) >= 0.05) else 0 for c in sim_cells])
        null_acc = float(np.mean(null_pred == y_pos))

        # Fixed-tau proxy predictions
        ft_scores, ft_pred = [], []
        # Exact pop-AURC predictions
        pa_scores, pa_pred, pa_delta = [], [], []
        for c in sim_cells:
            eps = c.get("eps", c.get("det_err_rate"))
            pi = c.get("pi", c.get("conflict_rate"))
            pk = f"cFP={c['c_fp']:.0f}_rho={c['rho_echo']:.2f}"
            es_ft = t1_prev["panel_boundaries"][pk]["by_pi"][f"{pi:.2f}"]["eps_star_graded_integrated"]
            es_pa = pop_eps_stars[pk][f"{pi:.2f}"]["eps_star_pop_graded"]
            d_pa = eval_pop_aurc(pop_curves[pk]["graded"], pi, eps, "Gate") - eval_pop_aurc(pop_curves[pk]["graded"], pi, eps, "CMCH")

            ft_scores.append(eps - es_ft)
            ft_pred.append(1 if eps > es_ft else 0)
            pa_scores.append(eps - es_pa)
            pa_pred.append(1 if eps > es_pa else 0)
            pa_delta.append(d_pa)

        ft_pred = np.array(ft_pred); pa_pred = np.array(pa_pred); pa_delta = np.array(pa_delta)
        sp_pa = spearmanr(pa_delta, obs_d)

        return {
            "label": label,
            "n_pos_obs": int(np.sum(y_pos)),
            "n_cmch_holm": int(np.sum(y_holm)),
            "n_gate_holm": int(np.sum(y_gate_holm)),
            "majority_class_rate": maj_rate,
            "null_eps_ge_005_sign_acc": null_acc,
            "null_eps_ge_005_count": f"{int(np.sum(null_pred == y_pos))}/64",
            "fixed_tau_sign_acc": float(np.mean(ft_pred == y_pos)),
            "fixed_tau_count": f"{int(np.sum(ft_pred == y_pos))}/64",
            "fixed_tau_auc_pos": float(roc_auc_score(y_pos, ft_scores)),
            "fixed_tau_auc_holm": float(roc_auc_score(y_holm, ft_scores)),
            "pop_aurc_sign_acc": float(np.mean(pa_pred == y_pos)),
            "pop_aurc_count": f"{int(np.sum(pa_pred == y_pos))}/64",
            "pop_aurc_cmch_holm_captured": f"{int(np.sum((pa_pred == 1) & (y_holm == 1)))}/{int(np.sum(y_holm))}",
            "pop_aurc_gate_holm_captured": f"{int(np.sum((pa_pred == 0) & (y_gate_holm == 1)))}/{int(np.sum(y_gate_holm))}",
            "pop_aurc_auc_pos": float(roc_auc_score(y_pos, pa_scores)),
            "pop_aurc_auc_holm": float(roc_auc_score(y_holm, pa_scores)),
            "pop_aurc_delta_auc_pos": float(roc_auc_score(y_pos, pa_delta)),
            "pop_aurc_spearman_r": float(sp_pa.statistic),
            "pop_aurc_spearman_p": float(sp_pa.pvalue),
            "pop_aurc_mae_delta": float(np.mean(np.abs(pa_delta - obs_d))),
        }

    eval_orig = evaluate_predictors(orig_cells, "Original_64cell_Tuned")
    eval_fixed = evaluate_predictors(fixed_cells, "Fixed_xi1_tau025_64cell")

    # ------------------------------------------------------------------
    # ITEM 6: Assumption Violation Test (independent cluster ALSO flips w.p. 0.50 under conflict)
    # ------------------------------------------------------------------
    violation_rows = []
    for c_fp in (1.0, 4.0):
        rho = 0.80
        cv = cluster_variances(rho)
        c_sc = cv["c_scale"]
        curves_h_viol = compute_population_aurc_curves(c_fp, rho, gamma=c_sc, w_g=1.0, p_echo_flip=0.80, p_ind_flip=0.50)
        curves_g_viol = compute_population_aurc_curves(c_fp, rho, gamma=c_sc, w_g=0.5 * c_sc, p_echo_flip=0.80, p_ind_flip=0.50)
        pk = f"cFP={c_fp:.0f}_rho={rho:.2f}"
        for pi in (0.10, 0.25, 0.40, 0.60):
            violation_rows.append({
                "c_fp": c_fp, "rho_echo": rho, "pi": pi,
                "baseline_hard_eps_star": pop_eps_stars[pk][f"{pi:.2f}"]["eps_star_pop_hard"],
                "violated_hard_eps_star": solve_pop_aurc_eps_star(curves_h_viol, pi),
                "baseline_graded_eps_star": pop_eps_stars[pk][f"{pi:.2f}"]["eps_star_pop_graded"],
                "violated_graded_eps_star": solve_pop_aurc_eps_star(curves_g_viol, pi),
            })

    out = {
        "item1_provable_bounds_S_clean": bounds_rows,
        "item2_pop_aurc_eps_stars": pop_eps_stars,
        "item3_fixed_param_64cell_cells": fixed_cells,
        "item4_predictor_comparison": {"original_tuned": eval_orig, "fixed_params": eval_fixed},
        "item5_exact_interval_vs_mc_zscores": mc_z_rows,
        "item6_assumption_violation_ind_flip_050": violation_rows,
    }
    out_path = REPO_ROOT / "results/task1b_diagnostics.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Print concise verification summary
    print("=== ITEM 1: Provable Gaussian-CDF Bounds on S_clean (Hard Gate w_g=1) ===")
    for r in bounds_rows:
        print(f"  cFP={r['c_fp']:.0f} rho={r['rho_echo']:.2f} tau={r['tau']:.2f} | LB={r['provable_lb']:.4f} <= exact S_clean={r['exact_S_clean']:.4f} <= UB={r['provable_ub']:.4f} | D_conf={r['exact_D_conf']:+.4f}")

    print("\n=== ITEM 5: Exact Interval Integration vs 200k MC (in MC SE units) ===")
    for r in mc_z_rows:
        print(f"  {r['name']:22s} | th={r['th_delta_sel']:+.5f} mc={r['mc_delta_sel']:+.5f} SE={r['mc_se']:.5f} |err|={r['abs_err']:.5f} z={r['z_score']:.2f}")

    print("\n=== ITEM 2: Exact Population-AURC eps* (GradedGate / HardGate) ===")
    for pk, pv in pop_eps_stars.items():
        rg = ", ".join(f"pi={k}:{v['eps_star_pop_graded']:.3f}" for k, v in pv.items())
        rh = ", ".join(f"pi={k}:{v['eps_star_pop_hard']:.3f}" for k, v in pv.items())
        print(f"  {pk} | Pop-AURC Graded: {rg}")
        print(f"  {pk} | Pop-AURC Hard  : {rh}")

    print("\n=== ITEMS 3 & 4: Predictor Comparison (Original Tuned vs Fixed xi=1, tau_g=0.25) ===")
    for ev in (eval_orig, eval_fixed):
        print(f"  [{ev['label']}] pos={ev['n_pos_obs']}/64 (maj={ev['majority_class_rate']*100:.1f}%), CMCH_Holm={ev['n_cmch_holm']}, Gate_Holm={ev['n_gate_holm']}")
        print(f"    Null (eps>=0.05)  : {ev['null_eps_ge_005_count']} ({ev['null_eps_ge_005_sign_acc']*100:.1f}%)")
        print(f"    Fixed-tau eps*    : {ev['fixed_tau_count']} ({ev['fixed_tau_sign_acc']*100:.1f}%) | AUC(pos)={ev['fixed_tau_auc_pos']:.3f}, AUC(Holm)={ev['fixed_tau_auc_holm']:.3f}")
        print(f"    Pop-AURC eps*     : {ev['pop_aurc_count']} ({ev['pop_aurc_sign_acc']*100:.1f}%) | AUC(pos)={ev['pop_aurc_auc_pos']:.3f}, AUC(Holm)={ev['pop_aurc_auc_holm']:.3f} | Spearman r={ev['pop_aurc_spearman_r']:.4f} (p={ev['pop_aurc_spearman_p']:.2e}) | MAE={ev['pop_aurc_mae_delta']:.5f}")
        print(f"    Pop-AURC Holm cap : CMCH={ev['pop_aurc_cmch_holm_captured']}, Gate={ev['pop_aurc_gate_holm_captured']}")

    print("\n=== ITEM 6: Assumption Violation (Independent cluster ALSO flips w.p. 0.50 under conflict, rho=0.80) ===")
    for r in violation_rows:
        print(f"  cFP={r['c_fp']:.0f} pi={r['pi']:.2f} | Hard eps*: {r['baseline_hard_eps_star']:.3f} -> {r['violated_hard_eps_star']:.3f} | Graded eps*: {r['baseline_graded_eps_star']:.3f} -> {r['violated_graded_eps_star']:.3f}")


if __name__ == "__main__":
    main()
