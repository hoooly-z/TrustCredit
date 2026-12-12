"""Budgeted counterfactual scenarios for the frozen TrustCredit models (NT$)."""
from functools import lru_cache
from numbers import Integral, Real

import numpy as np
import pandas as pd

from scripts.member3_pipeline import checked_freeze
from src.decision import Costs, LOW_RISK, decide
from src.features import RAW_FINANCIAL_FEATURES, build_features
from src.model import predict_risk

METHODS = ("CF0", "CF1", "CF2")
GRID_INTERVALS = 10
MAIN_THRESHOLD = Costs().threshold
LR_THRESHOLD = MAIN_THRESHOLD
PAY = "PAY_AMT1"
BILL = "BILL_AMT1"


@lru_cache(maxsize=1)
def _calibrator():
    _, calibrator = checked_freeze()
    return calibrator


def _grid(bill, budget, method):
    """Whole-NT$ changes, including zero and the largest affordable integer."""
    limit = int(min(bill, budget))
    levels = sorted({limit * i // GRID_INTERVALS for i in range(GRID_INTERVALS + 1)})
    reductions = [0] if method == "CF0" else levels
    return [(a, b) for a in levels for b in reductions if a + b <= budget]


def generate_recourse(x_raw, budget, method="CF2", top_k=3) -> list:
    """Return cost-ranked scenarios for one customer, or [] if none qualifies.

    Pass raw named financial fields as a mapping, Series or one-row DataFrame.
    A malformed request raises ValueError. Success requires a positive change,
    lower main risk and the method's target. Ties prefer lower main risk, then
    smaller payment increase. See report/member4_report.md for field definitions.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if isinstance(budget, bool) or not isinstance(budget, Real) or not np.isfinite(budget) or budget < 0:
        raise ValueError("budget must be a finite nonnegative NT$ amount")
    if isinstance(top_k, bool) or not isinstance(top_k, Integral) or top_k < 1:
        raise ValueError("top_k must be a positive integer")

    # Use the project's public raw-field validator. Only original fields enter
    # the candidate table; predict_risk rebuilds every derived field per scenario.
    raw = build_features(x_raw)[RAW_FINANCIAL_FEATURES]
    if len(raw) != 1:
        raise ValueError("generate_recourse expects exactly one customer")
    raw = raw.reset_index(drop=True)
    bill, payment = float(raw.at[0, BILL]), float(raw.at[0, PAY])
    if min(bill, budget) < 1:
        return []

    changes = _grid(bill, budget, method)
    a, b = np.asarray(changes).T
    candidates = raw.iloc[np.zeros(len(changes), dtype=int)].reset_index(drop=True)
    candidates[PAY] = payment + a
    candidates[BILL] = bill - b
    p_main = predict_risk(candidates, model_name="main")
    p_lr = predict_risk(candidates, model_name="lr")
    policy = decide(p_main, strategy="S3", calibrator=_calibrator())
    before = float(p_main[0])  # The grid starts with the unmodified customer.
    decisions = policy.decision.to_numpy()
    if decisions[0] == LOW_RISK:
        return []

    cost = a + b
    valid = (cost > 0) & (p_main < before) & (p_main <= MAIN_THRESHOLD)
    if method == "CF2":
        valid &= (p_lr <= LR_THRESHOLD) & (decisions == LOW_RISK)

    frozen = [col for col in RAW_FINANCIAL_FEATURES if col not in (PAY, BILL)]
    frozen_ok = candidates[frozen].eq(raw.loc[0, frozen]).all(axis=1).to_numpy()
    ranked = sorted(np.flatnonzero(valid), key=lambda i: (cost[i], p_main[i], a[i]))
    results = []
    for i in ranked[:top_k]:
        checks = {
            "budget": bool(cost[i] <= budget),
            "bounds": bool(0 <= a[i] <= bill and 0 <= b[i] <= bill
                           and candidates.at[i, PAY] == payment + a[i]
                           and candidates.at[i, BILL] == bill - b[i]),
            "frozen_fields": bool(frozen_ok[i]),
        }
        if not all(checks.values()):
            raise RuntimeError("Generated scenario failed the financial constraints")
        results.append({
            "method": method, "payment_increase": int(a[i]), "bill_decrease": int(b[i]),
            "payment_after": float(candidates.at[i, PAY]), "bill_after": float(candidates.at[i, BILL]),
            "cost": int(cost[i]), "budget": float(budget),
            "main_risk_before": before, "main_risk_after": float(p_main[i]),
            "lr_risk_before": float(p_lr[0]), "lr_risk_after": float(p_lr[i]),
            "decision_before": str(decisions[0]), "decision_after": str(decisions[i]),
            "set_before": policy.prediction_set.iat[0], "set_after": policy.prediction_set.iat[i],
            "constraint_checks": checks,
        })
    return results
