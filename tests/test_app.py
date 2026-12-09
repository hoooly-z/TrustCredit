"""Exercise the normal Streamlit entry point with the frozen project artifacts."""
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src import app_support
from src.data import PROJECT_ROOT, load_split
from src.model import predict_risk
from src.uncertainty import SplitConformal


@pytest.fixture
def app():
    return AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30).run()


def metric(app, label):
    return next(item.value for item in app.metric if item.label == label)


def test_overview_strategy_and_experiments(app):
    assert not app.exception and not app.error
    table = app_support.official_decisions()
    assert metric(app, "Customers") == "3,000"
    assert metric(app, "Total loss (cost points)") == f"{table.loc['S3', 'total_loss']:,.1f}"
    app.selectbox(key="overview_strategy").set_value("S0").run()
    assert metric(app, "Total loss (cost points)") == f"{table.loc['S0', 'total_loss']:,.1f}"

    app.switch_page("pages/experiments.py").run()
    assert not app.exception and not app.error
    assert set(app.dataframe[0].value.model) == {"HGB", "LR", "RF"}
    assert len(app.dataframe[2].value) == 9
    app.selectbox(key="fairness_strategy").set_value("S0")
    app.selectbox(key="fairness_group").set_value("AGE_GROUP").run()
    audited = app.dataframe[3].value
    assert set(audited.group) == {"AGE_GROUP"}
    assert set(audited.strategy) == {"S0"}


@pytest.mark.parametrize(("customer_id", "prediction_set", "action"), [
    (28, "{0}", "Routine"),
    (1, "{1}", "High risk"),
    (14, "{0, 1}", "Review"),
])
def test_assessment_scores_frozen_validation_customers(app, customer_id, prediction_set, action):
    app.switch_page("pages/assessment.py").run()
    app.selectbox(key="assessment_customer").set_value(customer_id).run()
    assert not app.exception and not app.error
    assert 0 <= float(metric(app, "Default probability").rstrip("%")) <= 100
    assert metric(app, "Conformal set") == prediction_set
    assert metric(app, "Recommended decision") == action
    assert len(app.dataframe[0].value) == 5


def test_assessment_routes_empty_set_to_review(app, monkeypatch):
    # The official alpha=0.1 freeze has q > 0.5. Use a real fitted narrow
    # calibrator to reach the empty-set branch without editing the freeze.
    calibrator = SplitConformal().fit(np.full(20, 0.4), np.zeros(20))
    monkeypatch.setattr(app_support, "scoring_calibrator", lambda: calibrator)
    app.switch_page("pages/assessment.py").run()
    app.selectbox(key="assessment_customer").set_value(14).run()
    assert not app.exception and not app.error
    assert metric(app, "Conformal set") == "∅"
    assert metric(app, "Recommended decision") == "Review"


def test_assessment_reports_missing_raw_field(app, monkeypatch):
    customer = load_split("validation").set_index("ID").loc[1].drop("PAY_2")
    monkeypatch.setattr(app_support, "select_customer", lambda key: customer)
    app.switch_page("pages/assessment.py").run()
    assert not app.exception
    assert "PAY_2" in app.error[0].value


def test_simulated_amounts_and_page_navigation(app):
    app.switch_page("pages/assessment.py").run()
    app.selectbox(key="assessment_customer").set_value(1).run()
    baseline = metric(app, "Default probability")
    app.number_input[0].set_value(500)
    app.number_input[1].set_value(800)
    app.button[0].click().run()
    customer = load_split("validation").set_index("ID").loc[1].copy()
    customer.BILL_AMT1 -= 500
    customer.PAY_AMT1 += 800
    assert not app.exception and not app.error
    changed = metric(app, "Default probability")
    assert changed == f"{predict_risk(customer)[0]:.2%}"
    assert changed != baseline

    app.switch_page("pages/recourse.py").run()
    assert not app.exception and not app.error
    assert app.selectbox(key="recourse_customer").value == 1
    assert metric(app, "Baseline HGB risk") == baseline


def test_recourse_budget_success_zero_and_no_solution(app):
    app.switch_page("pages/recourse.py").run()
    app.selectbox(key="recourse_customer").set_value(374).run()
    assert app.selectbox(key="method").value == "CF2"
    budget = app.number_input[0].value
    assert budget == 11493
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert app.dataframe
    assert metric(app, "New S3 decision") == "Routine"
    for plan in app.dataframe:
        assert 0 < plan.value["Change (NT$)"].abs().sum() <= budget

    app.number_input[0].set_value(0)
    app.button[0].click().run()
    assert not app.dataframe and "budget of NT$ 0" in app.info[0].value

    app.selectbox(key="recourse_customer").set_value(1).run()
    assert app.number_input[0].value == 1956
    app.number_input[0].set_value(1000)
    app.button[0].click().run()
    assert not app.exception and not app.error and not app.dataframe
    assert "no feasible plan" in app.info[0].value
