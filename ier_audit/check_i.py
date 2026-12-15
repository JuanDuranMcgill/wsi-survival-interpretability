"""Check I (interpretability): does the model use the tissue types as it says, and does what it uses matter for the
outcome?

From each round's coalition table (one risk per patient for every combination of kept tissue types):
- each patient's Shapley values of the risk, and from them each tissue type's share of what the model uses
  (|phi| / sum |phi|, averaged over patients and then rounds);
- the outcome-based Shapley values, with the C-index (within group) of each combination as payoff.
First question (only when the model states a weight per tissue type): Spearman rho between the weights and the shares,
exact permutation p (rules.faithful). Second question: Spearman rho between the shares and the outcome-based Shapley
values, with a patient bootstrap 95% interval (rules.prognostic).

Ported from analysis/region_shapley.py (Shapley), analysis/patient_bootstrap_shapley.py (bootstrap) and
analysis/pancan/check_i_bootstrap.py (pairs within group); tests pin the results to that code.
"""
import math

import numpy as np
from scipy.stats import spearmanr

from .rules import DEFAULTS, faithful, prognostic
from .stats import comparable

CORRS = {
    "fusion_weight_vs_shapley": ("fusion_weight", "shapley"),
    "local_share_vs_shapley": ("local_share", "shapley"),
    "fusion_weight_vs_local_share": ("fusion_weight", "local_share"),
}


def shapley_from_table(v, R):
    """Exact Shapley values. v: (2**R,) or (2**R, n), bit r of the row index set = tissue type r kept.
    Returns (R,) or (R, n)."""
    v = np.asarray(v, dtype=float)
    w = [math.factorial(k) * math.factorial(R - k - 1) / math.factorial(R) for k in range(R)]
    phi = np.zeros((R,) + v.shape[1:])
    for mask in range(1 << R):
        k = bin(mask).count("1")
        for r in range(R):
            if not (mask >> r) & 1:
                phi[r] += w[k] * (v[mask | (1 << r)] - v[mask])
    return phi


def interaction_from_table(v, R):
    """Shapley interaction index for every pair of tissue types. Returns (R, R) or (R, R, n)."""
    v = np.asarray(v, dtype=float)
    I = np.zeros((R, R) + v.shape[1:])
    if R < 2:
        return I
    w = [math.factorial(k) * math.factorial(R - k - 2) / math.factorial(R - 1) for k in range(R - 1)]
    for r in range(R):
        for s in range(r + 1, R):
            acc = np.zeros(v.shape[1:])
            for mask in range(1 << R):
                if (mask >> r) & 1 or (mask >> s) & 1:
                    continue
                k = bin(mask).count("1")
                acc = acc + w[k] * (v[mask | (1 << r) | (1 << s)] - v[mask | (1 << r)] - v[mask | (1 << s)] + v[mask])
            I[r, s] = I[s, r] = acc
    return I


def _prepare(rd, o, R):
    sub = o.loc[rd.patient_ids]
    raw = rd.coalition_risks.astype(np.float64)
    phi = np.abs(shapley_from_table(raw, R))
    return {"ids": rd.patient_ids,
            "K": comparable(sub["time"].to_numpy(), sub["event"].to_numpy(), sub["group"].to_numpy()),
            "risks": np.round(raw / 1e-8) * 1e-8,          # as the paper: ties within 1e-8 count as ties
            "share": phi / np.maximum(phi.sum(axis=0, keepdims=True), 1e-12),
            "w": None if rd.weights is None else rd.weights / rd.weights.sum()}


def _round_stats(rd, W, R):
    """W: (n, B) patient weights (bootstrap counts). Returns outcome Shapley (B, R), mean shares (B, R), payoffs."""
    K, risks = rd["K"], rd["risks"]
    W = W.astype(np.float32)
    den = np.einsum("ib,ib->b", W, K @ W)
    v = np.empty((risks.shape[0], W.shape[1]))
    for k in range(risks.shape[0]):
        r = risks[k]
        S = (r[:, None] > r[None, :]).astype(np.float32) + 0.5 * (r[:, None] == r[None, :])
        v[k] = np.einsum("ib,ib->b", W, (K * S) @ W) / den
    return shapley_from_table(v, R).T, (rd["share"] @ W / W.sum(axis=0)).T, v


def _correlations(fw, phi, share, names):
    vals = {"fusion_weight": fw, "shapley": phi, "local_share": share}
    return {n: float(spearmanr(vals[CORRS[n][0]], vals[CORRS[n][1]]).correlation) for n in names}


def _summarise(x):
    x = x[np.isfinite(x)]
    if not x.size:
        return {"median": float("nan"), "ci95": [float("nan"), float("nan")], "n_finite": 0}
    lo, med, hi = np.percentile(x, [2.5, 50, 97.5])
    return {"median": float(med), "ci95": [float(lo), float(hi)], "n_finite": int(x.size)}


def run_check_i(rounds, outcomes, B=DEFAULTS["i_boot_B"], seed=DEFAULTS["i_boot_seed"], chunk=250):
    if not rounds:
        raise ValueError("check I needs at least one coalition table")
    o = outcomes.frame()
    types = rounds[0].tissue_types
    R = len(types)
    rds = [_prepare(rd, o, R) for rd in rounds]
    has_w = rds[0]["w"] is not None
    names = list(CORRS) if has_w else ["local_share_vs_shapley"]
    fw = np.mean([rd["w"] for rd in rds], axis=0) if has_w else None

    phis, shares, full_c = [], [], []
    for rd in rds:
        phi, share, v = _round_stats(rd, np.ones((len(rd["ids"]), 1)), R)
        phis.append(phi[0])
        shares.append(share[0])
        full_c.append(v[-1, 0])
    phi_mean, share_mean = np.mean(phis, 0), np.mean(shares, 0)
    point = _correlations(fw, phi_mean, share_mean, names)

    cohort_ids = np.unique(np.concatenate([rd["ids"] for rd in rds]))
    pos = {pid: i for i, pid in enumerate(cohort_ids)}
    N = len(cohort_ids)
    rng = np.random.default_rng(seed)
    counts = np.stack([np.bincount(rng.integers(0, N, N), minlength=N) for _ in range(B)], axis=1)   # (N, B)
    phi_sum, share_sum = np.zeros((B, R)), np.zeros((B, R))
    for rd in rds:
        W_all = counts[[pos[p] for p in rd["ids"]]]
        for s in range(0, B, chunk):
            phi, share, _ = _round_stats(rd, W_all[:, s:s + chunk], R)
            phi_sum[s:s + chunk] += phi
            share_sum[s:s + chunk] += share
    phi_b, share_b = phi_sum / len(rds), share_sum / len(rds)
    reps = {n: np.array([_correlations(fw, phi_b[b], share_b[b], [n])[n] for b in range(B)]) for n in names}
    boot = {n: _summarise(reps[n]) for n in names}

    rho, ci = point["local_share_vs_shapley"], boot["local_share_vs_shapley"]["ci95"]
    return {"tissue_types": types, "n_rounds": len(rds), "n_patients": int(N), "B": B, "seed": seed,
            "weights_mean": None if fw is None else fw.tolist(), "local_share_mean": share_mean.tolist(),
            "shapley_cindex_mean": phi_mean.tolist(), "cindex_all_types_mean": float(np.mean(full_c)),
            "point": point, "bootstrap": boot,
            "faithful": faithful(fw, share_mean) if has_w else None,
            "prognostic": {"rho": rho, "ci95": ci, "pass": prognostic(rho, ci)}}
