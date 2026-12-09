"""Shared data readers and display conventions for the Streamlit pages."""
import pandas as pd
import streamlit as st

from scripts.member3_pipeline import checked_freeze
from src.data import PROJECT_ROOT, load_split
from src.decision import HIGH_RISK, LOW_RISK, REVIEW, STRATEGIES
from src.features import RAW_FINANCIAL_FEATURES
from src.model import load_bundle

DECISION_LABELS = {LOW_RISK: "Routine", REVIEW: "Review", HIGH_RISK: "High risk"}
DECISION_COLORS = {LOW_RISK: "#20755C", REVIEW: "#B5781F", HIGH_RISK: "#B5544D"}
STRATEGY_LABELS = {
    "S0": "Fixed-threshold binary",
    "S1": "Cost-sensitive binary",
    "S2": "Expected-cost triage",
    "S3": "Conformal and cost-based triage",
}


@st.cache_data(show_spinner=False)
def read_results(filename):
    return pd.read_csv(PROJECT_ROOT / "results" / filename)


def official_decisions():
    results = read_results("decision_comparison.csv")
    return results.loc[results.source.eq("team_final")].set_index("strategy").loc[list(STRATEGIES)]


@st.cache_data(show_spinner=False)
def validation_customers():
    return load_split("validation").set_index("ID")[RAW_FINANCIAL_FEATURES]


@st.cache_resource(show_spinner="Verifying frozen models and conformal calibration…")
def scoring_calibrator():
    _, calibrator = checked_freeze()
    for alias in ("main", "lr"):
        load_bundle(alias, PROJECT_ROOT)
    return calibrator


def select_customer(key):
    customers = validation_customers()
    ids = customers.index.tolist()
    selected = st.session_state.get("customer_id", ids[0])
    customer_id = st.selectbox("Validation customer ID", ids, index=ids.index(selected), key=key, width=360)
    st.session_state["customer_id"] = customer_id
    return customers.loc[customer_id]


def format_set(prediction_set):
    return "{" + ", ".join(map(str, prediction_set)) + "}" if prediction_set else "∅"


def show_chart(chart, height=290):
    chart.update_layout(height=height, margin=dict(l=4, r=16, t=16, b=8))
    st.plotly_chart(chart, width="stretch", config={"displaylogo": False})
