"""Survival statistics used by the audit, equal to the paper's code (tests pin them to it).

comparable      K[i, j] = 1 when patient i had an event and j outlived i (or was censored at the same time), within
                group when groups are given (analysis/patient_bootstrap_shapley.comparable).
cindex          Harrell's C over comparable pairs inside each group, pairs pooled over groups
                (analysis/pancan/metrics.cindex_within).
patient_error   each patient's share of their comparable pairs that the model orders wrongly, within group; a pair
                counts only when the earlier time is strictly shorter and had an event (analysis/patient_error
                .symmetric_concordance_error). Patients in no pair get nan.
bh_fdr          Benjamini-Hochberg adjusted p-values (analysis/pathomic_vs_survival.bh_fdr).
"""
import numpy as np


def _groups(n, groups):
    return np.zeros(n, dtype=int) if groups is None else np.asarray(groups)


def comparable(times, events, groups=None):
    t = np.asarray(times, dtype=float)
    e = np.asarray(events).astype(bool)
    t_i, t_j = t[:, None], t[None, :]
    e_i, e_j = e[:, None], e[None, :]
    K = (e_i & ((t_j > t_i) | ((t_j == t_i) & ~e_j))).astype(np.float32)
    if groups is not None:
        g = np.asarray(groups)
        K *= (g[:, None] == g[None, :]).astype(np.float32)
    return K


def _pairs(t, e, r):
    ti, tj = t[:, None], t[None, :]
    earlier = ((ti < tj) | ((ti == tj) & (e[None, :] == 0))) & (e[:, None] == 1)
    np.fill_diagonal(earlier, False)
    ri, rj = r[:, None], r[None, :]
    num = np.where(earlier, np.where(ri > rj, 1.0, np.where(ri == rj, 0.5, 0.0)), 0.0).sum()
    return num, earlier.sum()


def cindex(times, events, risk, groups=None):
    t = np.asarray(times, dtype=float)
    e = np.asarray(events).astype(int)
    r = np.asarray(risk, dtype=float)
    s = _groups(len(t), groups)
    num = den = 0.0
    for g in np.unique(s):
        m = s == g
        a, b = _pairs(t[m], e[m], r[m])
        num, den = num + a, den + b
    return num / den if den else float("nan")


def _error_one_group(t, e, r):
    ti, tj = t[:, None], t[None, :]
    earlier = (ti < tj) & (e[:, None] == 1)
    pair = earlier | earlier.T
    np.fill_diagonal(pair, False)
    ri, rj = r[:, None], r[None, :]
    disc = np.where(earlier, np.where(ri > rj, 0.0, np.where(ri == rj, 0.5, 1.0)), 0.0)
    disc = disc + disc.T
    n_pairs = pair.sum(axis=1).astype(float)
    err = np.full(len(t), np.nan)
    ok = n_pairs > 0
    err[ok] = disc.sum(axis=1)[ok] / n_pairs[ok]
    return err, n_pairs


def patient_error(times, events, risk, groups=None):
    t = np.asarray(times, dtype=float)
    e = np.asarray(events, dtype=float)
    r = np.asarray(risk, dtype=float)
    s = _groups(len(t), groups)
    err, n = np.full(len(t), np.nan), np.zeros(len(t))
    for g in np.unique(s):
        m = s == g
        err[m], n[m] = _error_one_group(t[m], e[m], r[m])
    return err, n


def groups_without_pairs(times, events, groups, strict=False):
    """Groups with no comparable pair (one patient, or no event). strict=False: the C-index rule (an event and a
    censoring at the same time count as a pair); strict=True: the patient-error rule (the earlier time must be strictly
    shorter), under which such a group's patients get no patient error."""
    t = np.asarray(times, dtype=float)
    e = np.asarray(events).astype(int)
    s = np.asarray(groups)
    out = []
    for g in np.unique(s):
        m = s == g
        if strict:
            none = (_error_one_group(t[m], e[m].astype(float), np.zeros(m.sum()))[1] == 0).all()
        else:
            none = _pairs(t[m], e[m], np.zeros(m.sum()))[1] == 0
        if none:
            out.append(str(g))
    return sorted(out)


def bh_fdr(p):
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    prev = 1.0
    for rank in range(n - 1, -1, -1):
        i = order[rank]
        prev = min(prev, p[i] * n / (rank + 1))
        adj[i] = prev
    return np.clip(adj, 0, 1)
