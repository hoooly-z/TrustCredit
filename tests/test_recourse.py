from copy import deepcopy
import json

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from scripts.member4_experiments import summarize
from src import recourse as cf
from src.data import load_split
from src.decision import LOW_RISK, REVIEW
from src.features import RAW_FINANCIAL_FEATURES


@pytest.fixture
def original():
    row = dict.fromkeys(RAW_FINANCIAL_FEATURES, 0)
    row.update(LIMIT_BAL=1000, BILL_AMT1=100, ID=42, AGE=35)
    return row


@pytest.fixture
def scoring(monkeypatch):
    def install(lr=0.1, s3_accepts=True):
        def predict(rows, model_name):
            if model_name == "lr":
                return np.full(len(rows), lr)
            improved = (rows.PAY_AMT1 >= 20) | (rows.BILL_AMT1 <= 90)
            return np.where(improved, cf.MAIN_THRESHOLD, 0.30)

        def decide(prob, strategy, calibrator):
            low = (prob <= cf.MAIN_THRESHOLD) & s3_accepts
            return pd.DataFrame({
                "decision": np.where(low, LOW_RISK, REVIEW),
                "prediction_set": [[0] if ok else [0, 1] for ok in low],
            })

        monkeypatch.setattr(cf, "predict_risk", predict)
        monkeypatch.setattr(cf, "decide", decide)
        monkeypatch.setattr(cf, "_calibrator", lambda: None)
    return install


def test_methods_minimum_cost_bounds_and_immutability(original, scoring):
    scoring(lr=cf.LR_THRESHOLD)
    source = deepcopy(original)
    for method, expected in (("CF0", 20), ("CF1", 10), ("CF2", 10)):
        plans = cf.generate_recourse(original, 50, method)
        assert original == source
        assert len(plans) == 3 and plans[0]["cost"] == expected
        assert [p["cost"] for p in plans] == sorted(p["cost"] for p in plans)
        assert len({(p["payment_increase"], p["bill_decrease"]) for p in plans}) == 3
        for p in plans:
            assert p["cost"] <= 50
            assert p["cost"] == p["payment_increase"] + p["bill_decrease"]
            assert all(p["constraint_checks"].values())
            assert p["decision_after"] == LOW_RISK
            assert p["method"] != "CF0" or p["bill_decrease"] == 0
        assert cf.generate_recourse(pd.Series(original), 50, method, 1) == plans[:1]
        json.dumps(plans, allow_nan=False)


@pytest.mark.parametrize("lr,s3", [(0.5, True), (0.1, False)])
def test_robust_method_requires_both_conditions(original, scoring, lr, s3):
    scoring(lr, s3)
    assert cf.generate_recourse(original, 50, "CF1")
    assert cf.generate_recourse(original, 50, "CF2") == []


def test_budget_bill_bounds_and_no_solution(original, scoring):
    scoring()
    assert cf.generate_recourse(original, 1) == []
    for bill, budget in [(0, 50), (-20, 50), (100, 0), (100, 0.5)]:
        assert cf.generate_recourse(dict(original, BILL_AMT1=bill), budget) == []
    changes = cf._grid(12.8, 100, "CF1")
    assert len(set(changes)) == len(changes) <= 121
    assert max(max(a, b) for a, b in changes) == 12


def test_low_risk_original(original, scoring):
    scoring()
    assert cf.generate_recourse(dict(original, PAY_AMT1=20), 100) == []


@pytest.mark.parametrize("kw", [{"budget": -1}, {"budget": np.inf}, {"budget": np.nan},
                                {"budget": True}, {"top_k": 0}, {"top_k": 1.5}, {"method": "CF3"}])
def test_invalid_requests(original, kw):
    with pytest.raises(ValueError):
        cf.generate_recourse(original, **({"budget": 50} | kw))


def test_input_contract(original):
    with pytest.raises(ValueError, match="one customer"):
        cf.generate_recourse(pd.DataFrame([original, original]), 100)
    del original["PAY_AMT1"]
    with pytest.raises(ValueError, match="PAY_AMT1"):
        cf.generate_recourse(original, 0)


def test_undefined_metrics_on_no_success():
    rows = pd.DataFrame([dict(ID=1, budget_fraction=0.10, method=m, returned=0,
                              cost=None, bill_before=100, decision_after=None, runtime_ms=1.2,
                              main_risk_before=0.5, main_risk_after=None, lr_risk_after=None,
                              violations=0) for m in cf.METHODS])
    table = summarize(rows)
    assert table.validity.eq(0).all() and table.policy_success.eq(0).all()
    assert table[["average_cost", "robustness", "constraint_violation"]].isna().all().all()


def test_official_validation_roundtrip():
    data = load_split("validation")
    # Choose the first eligible real validation customer who reaches the target
    # in this small preselected group; verify each returned amount independently.
    with threadpool_limits(limits=1):
        group = data.loc[(data.BILL_AMT1 > 0)].head(80)
        for _, row in group.iterrows():
            plans = cf.generate_recourse(row, row.BILL_AMT1 * 0.5)
            if plans:
                break
        assert plans
        for plan in plans:
            scenario = row.copy()
            scenario["PAY_AMT1"] += plan["payment_increase"]
            scenario["BILL_AMT1"] -= plan["bill_decrease"]
            assert cf.predict_risk(scenario, "main")[0] == pytest.approx(plan["main_risk_after"])
            assert cf.predict_risk(scenario, "lr")[0] == pytest.approx(plan["lr_risk_after"])
            assert plan["decision_after"] == LOW_RISK
