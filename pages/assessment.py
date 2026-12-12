"""Score a historical customer and optional manual changes to the latest amounts."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.app_support import DECISION_LABELS, format_set, scoring_calibrator, select_customer, show_chart
from src.decision import Costs, decide
from src.explain import explain_customer
from src.features import BILL_FEATURES, PAYMENT_FEATURES, STATUS_FEATURES
from src.model import predict_risk
from src.recourse import BILL, PAY

MONTHS = ("Sep", "Aug", "Jul", "Jun", "May", "Apr")
FIELD_LABELS = {"LIMIT_BAL": "Credit limit"}
for month, status, bill, payment in zip(MONTHS, STATUS_FEATURES, BILL_FEATURES, PAYMENT_FEATURES):
    FIELD_LABELS[status] = f"{month} payment status"
    FIELD_LABELS[bill] = f"{month} bill amount"
    FIELD_LABELS[payment] = f"{month} payment amount"


def simulate(customer):
    with st.expander("Simulate the latest bill and payment"):
        limit = max(int(customer[BILL]), 0)
        if limit == 0:
            st.info("The latest bill is zero or negative. A positive bill is required to simulate adjustments.")
            return customer
        with st.form(f"assessment_changes_{customer.name}"):
            bill_col, payment_col = st.columns(2)
            bill = bill_col.number_input("Bill reduction (NT$)", 0, limit, 0)
            payment = payment_col.number_input("Payment increase (NT$)", 0, limit, 0)
            st.form_submit_button("Apply and reassess", type="primary")
    if bill is None or payment is None:
        raise ValueError("Enter both adjustment amounts, using 0 where applicable.")
    if bill or payment:
        st.caption(f"Simulated amounts · Bill reduced by NT$ {bill:,} · Payment increased by NT$ {payment:,}")
    adjusted = customer.copy()
    adjusted[BILL] -= bill
    adjusted[PAY] += payment
    return adjusted


st.title("Customer Risk Assessment")
st.caption("Calibrated HGB default probability · Frozen S3 decision policy")
customer = select_customer("assessment_customer")
calibrator = scoring_calibrator()
try:
    scenario = simulate(customer)
    result = decide(predict_risk(scenario), calibrator=calibrator).iloc[0]
    effects = explain_customer(scenario)
except ValueError as exc:
    st.error(f"Assessment failed. Check the financial fields.\n\n{exc}")
    st.stop()

prediction_set = result.prediction_set
risk = {(0,): "Low risk", (1,): "High risk"}.get(tuple(prediction_set), "Uncertain")
probability, level, conformal, action = st.columns(4)
probability.metric("Default probability", f"{result.probability:.2%}", border=True)
level.metric("Risk level", risk, border=True,
             help="A single class supports its corresponding risk level. Two classes or an empty set indicate uncertainty.")
conformal.metric("Conformal set", format_set(prediction_set), border=True,
                 help="0 represents no default and 1 represents default.")
action.metric("Recommended decision", DECISION_LABELS[result.decision], border=True,
              help=f"S3 uses the conformal set and a {Costs().threshold:.2%} cost-based threshold.")

history, factors = st.columns(2)
with history:
    with st.container(border=True):
        st.subheader("Billing and payment history", anchor=False)
        months = MONTHS[::-1]
        chart = go.Figure([
            go.Bar(name="Bill", x=months, y=customer[BILL_FEATURES].tolist()[::-1], marker_color="#20755C"),
            go.Bar(name="Payment", x=months, y=customer[PAYMENT_FEATURES].tolist()[::-1], marker_color="#92BDAB"),
        ])
        chart.update_layout(hovermode="x unified", legend=dict(orientation="h", y=1.14))
        chart.update_yaxes(title_text="NT$")
        show_chart(chart)
        st.caption("Original records, April–September 2005")

with factors:
    with st.container(border=True):
        st.subheader("Key model risk factors", anchor=False)
        st.dataframe(pd.DataFrame({
            "Financial field": effects.feature.map(FIELD_LABELS),
            "Current value": effects.current_value,
            "Reference value": effects.reference_value,
            "Risk change": effects.risk_change * 100,
        }), hide_index=True, column_config={
            "Current value": st.column_config.NumberColumn("Current", format="%.2f"),
            "Reference value": st.column_config.NumberColumn("Reference", format="%.2f"),
            "Risk change": st.column_config.NumberColumn("Risk change (pp)", format="%+.2f", help="Percentage points"),
        })
        st.caption("Each field is replaced with its training reference value in turn. Rows are ranked by absolute change.")

st.page_link("pages/recourse.py", label="Find recourse for this customer", icon=":material/arrow_forward:")
