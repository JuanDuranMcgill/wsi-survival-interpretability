"""A small synthetic cohort for the ier_audit tests: R tissue types, an additive model, an outcome it predicts."""
import numpy as np
import pandas as pd

from ier_audit.inputs import AuditInputs, CoalitionRound, FeatureFamily, Outcomes, Risk


def make_inputs(n=200, R=4, groups=2, seed=0, planted=0):
    """Tissue type `planted` gets the largest weight; the other weights fall in order. The outcome's log-hazard is
    the model's own risk (times 2), so the model is right, uses each type as stated, and the planted type matters
    most for both the risk and the outcome."""
    rng = np.random.default_rng(seed)
    types = [f"type{r}" for r in range(R)]
    w = np.linspace(0.55, 0.05, R)
    order = [planted] + [r for r in range(R) if r != planted]
    weights = np.empty(R)
    weights[order] = w
    ids = np.array([f"P{i:04d}" for i in range(n)])
    x = rng.normal(size=(n, R))
    group = np.array([f"g{k}" for k in rng.integers(0, groups, n)])
    lp = x @ weights
    t_event = rng.exponential(1.0 / (0.1 * np.exp(2 * lp)))
    t_cens = rng.exponential(15.0, n)
    time = np.round(np.minimum(t_event, t_cens), 3) + 0.001
    event = (t_event <= t_cens).astype(int)

    masks = np.array([[m >> r & 1 for r in range(R)] for m in range(2 ** R)], dtype=float)   # (2**R, R)
    cut = int(0.7 * n)
    rounds, total, count = [], np.zeros(n), np.zeros(n)
    for k, idx in enumerate([np.arange(0, cut), np.arange(n - cut, n)]):
        wk = weights * (1 + 0.02 * k)
        v = (masks * wk) @ x[idx].T                          # (2**R, len(idx))
        rounds.append(CoalitionRound(types, ids[idx], v, wk))
        total[idx] += v[-1]
        count[idx] += 1
    risk = Risk(ids, total / count)

    tissue = pd.DataFrame({"patient_id": ids, **{f"{t}_amount": x[:, r] for r, t in enumerate(types)},
                           **{f"noise{j}": rng.normal(size=n) for j in range(3)}})
    noise = pd.DataFrame({"patient_id": ids, **{f"cellnoise{j}": rng.normal(size=n) for j in range(4)}})
    clinical = pd.DataFrame({"patient_id": ids, "age": rng.normal(60, 10, n).round(),
                             "sex": rng.choice(["female", "male"], n), "stage": rng.choice(["I", "II", "III"], n),
                             "group": group})
    return AuditInputs(Outcomes(ids, time, event, group), risk, rounds,
                       [FeatureFamily("tissue", tissue, primary=True, use_in_r=True),
                        FeatureFamily("noise", noise, primary=True)], clinical)
