"""Run the frozen counterfactual search from a customer's original record."""
import pandas as pd
import streamlit as st

from src.app_support import DECISION_LABELS, format_set, scoring_calibrator, select_customer
from src.decision import LOW_RISK, decide
from src.model import predict_risk
from src.recourse import BILL, LR_THRESHOLD, MAIN_THRESHOLD, METHODS, PAY, generate_recourse

METHOD_LABELS = {
    "CF0": "Increase payment only",
    "CF1": "Adjust bill and payment",
    "CF2": "Require both models and routine S3",
}


def show_plan(customer, plan):
    main, lr, decision = st.columns(3)
    main.metric("HGB default probability", f"{plan['main_risk_after']:.2%}", border=True,
                delta=f"{(plan['main_risk_after'] - plan['main_risk_before']) * 100:+.2f} percentage points",
                delta_color="inverse")
    lr.metric("LR default probability", f"{plan['lr_risk_after']:.2%}", border=True,
              delta=f"{(plan['lr_risk_after'] - plan['lr_risk_before']) * 100:+.2f} percentage points",
              delta_color="inverse")
    decision.metric("New S3 decision", DECISION_LABELS[plan["decision_after"]], border=True)
    st.caption(
        f"S3 decision {DECISION_LABELS[plan['decision_before']]} → {DECISION_LABELS[plan['decision_after']]} · "
        f"Conformal set {format_set(plan['set_before'])} → {format_set(plan['set_after'])}"
    )
    both_pass = plan["main_risk_after"] <= MAIN_THRESHOLD and plan["lr_risk_after"] <= LR_THRESHOLD
    st.write(f"Model agreement · {'Both models meet their targets' if both_pass else 'Only HGB meets its target'}")
    st.progress(
        plan["cost"] / plan["budget"],
        text=f"Budget used · NT$ {plan['cost']:,.0f} / NT$ {plan['budget']:,.0f}",
    )
    st.dataframe(pd.DataFrame({
        "Financial field": ["Latest bill", "Latest payment"],
        "Original amount (NT$)": [customer[BILL], customer[PAY]],
        "Scenario amount (NT$)": [plan["bill_after"], plan["payment_after"]],
        "Change (NT$)": [-plan["bill_decrease"], plan["payment_increase"]],
    }), hide_index=True)


st.title("Counterfactual Recourse")
st.caption("Search for alternative amounts for the latest bill and payment using the customer's original record.")
customer = select_customer("recourse_customer")
calibrator = scoring_calibrator()
main_risk = predict_risk(customer)[0]
lr_risk = predict_risk(customer, model_name="lr")[0]
original = decide([main_risk], calibrator=calibrator).iloc[0]

main, lr, action, bill = st.columns(4)
main.metric("Baseline HGB risk", f"{main_risk:.2%}", border=True)
lr.metric("Baseline LR risk", f"{lr_risk:.2%}", border=True)
action.metric("Baseline S3 decision", DECISION_LABELS[original.decision], border=True)
bill.metric("Latest bill", f"NT$ {customer[BILL]:,}", border=True)

with st.form(f"recourse_settings_{customer.name}"):
    budget_col, method_col = st.columns(2)
    budget = budget_col.number_input("Adjustment budget (NT$)", min_value=0, value=max(int(customer[BILL]) // 2, 0))
    method = method_col.selectbox(
        "Recourse method", METHODS, index=METHODS.index("CF2"),
        format_func=lambda code: f"{code} · {METHOD_LABELS[code]}", key="method",
    )
    st.caption(
        f"HGB must be at or below {MAIN_THRESHOLD:.2%}. "
        f"CF2 also requires LR at or below {LR_THRESHOLD:.2%} and a Routine S3 decision."
    )
    submitted = st.form_submit_button("Generate plans", type="primary")

st.caption("For classroom scenario analysis only. Causal effects, credit improvements, and formal financial advice "
           "are outside the model's scope.")
if submitted:
    if budget is None:
        st.error("Enter an adjustment budget.")
        st.stop()
    with st.spinner("Searching for feasible plans…"):
        plans = generate_recourse(customer, budget, method)
    if plans:
        st.subheader(f"Feasible plans ({len(plans)})", anchor=False)
        tabs = st.tabs([f"Plan {index} · NT$ {plan['cost']:,}" for index, plan in enumerate(plans, 1)])
        for tab, plan in zip(tabs, plans):
            with tab:
                show_plan(customer, plan)
    elif budget == 0:
        st.info("No feasible plan. A budget of NT$ 0 allows only zero adjustment.")
    elif customer[BILL] <= 0:
        st.info("No feasible plan. The latest bill is zero or negative.")
    elif original.decision == LOW_RISK:
        st.info("This customer already has a Routine decision.")
    else:
        st.info("The search found no feasible plan at this budget with the selected method.")
