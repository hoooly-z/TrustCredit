"""Institutional overview of the frozen Test comparison."""
import plotly.graph_objects as go
import streamlit as st

from src.app_support import DECISION_COLORS, DECISION_LABELS, STRATEGY_LABELS, official_decisions, show_chart
from src.decision import STRATEGIES

st.title("Portfolio Overview")
st.caption("UCI credit card clients · Frozen test set")

table = official_decisions()
strategy = st.selectbox(
    "Decision strategy", STRATEGIES, index=STRATEGIES.index("S3"),
    format_func=lambda code: f"{code} · {STRATEGY_LABELS[code]}", key="overview_strategy", width=360,
)
selected = table.loc[strategy]

customers, default, loss, accuracy = st.columns(4)
customers.metric("Customers", f"{selected.n:,.0f}", border=True)
default.metric("Observed default rate", f"{selected.n_default / selected.n:.2%}", border=True)
loss.metric("Total loss (cost points)", f"{selected.total_loss:,.1f}", border=True)
accuracy.metric("Automated accuracy", f"{selected.automatic_accuracy:.2%}", border=True)

distribution, comparison = st.columns(2)
with distribution:
    with st.container(border=True):
        st.subheader("Decision distribution", anchor=False)
        rates = selected[["low_risk_rate", "review_rate", "high_risk_rate"]].tolist()
        counts = [round(rate * selected.n) for rate in rates]
        chart = go.Figure(go.Bar(
            x=rates, y=list(DECISION_LABELS.values()), orientation="h",
            marker_color=list(DECISION_COLORS.values()),
            text=[f"{rate:.1%}" for rate in rates], textposition="outside",
            customdata=counts,
            hovertemplate="%{y} · %{customdata:,} customers (%{x:.2%})<extra></extra>",
        ))
        chart.update_yaxes(autorange="reversed")
        chart.update_xaxes(range=[0, 1.16], tickvals=[0, 0.25, 0.5, 0.75, 1], tickformat=".0%")
        show_chart(chart)
        st.caption(" · ".join(f"{label} {count:,}" for label, count in zip(DECISION_LABELS.values(), counts)))

with comparison:
    with st.container(border=True):
        st.subheader("Simulated loss by strategy", anchor=False)
        chart = go.Figure(go.Bar(
            x=table.index, y=table.total_loss,
            marker_color=["#146451" if code == strategy else "#A9C2B4" for code in table.index],
            texttemplate="%{y:,.1f}", textposition="outside",
            hovertemplate="%{x} · %{y:,.1f} cost points<extra></extra>",
        ))
        chart.update_yaxes(title_text="Cost points", range=[0, float(table.total_loss.max()) * 1.18])
        show_chart(chart)
        st.caption("False negative 5 · False positive 1 · Manual review 0.2")

st.page_link("pages/assessment.py", label="Assess a customer", icon=":material/arrow_forward:")
