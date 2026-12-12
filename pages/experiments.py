"""Read and display the published experiments without retraining on refresh."""
import plotly.graph_objects as go
import streamlit as st

from src.app_support import STRATEGY_LABELS, official_decisions, read_results, show_chart
from src.data import PROJECT_ROOT
from src.decision import STRATEGIES

FIGURES = PROJECT_ROOT / "results" / "figures"
FAIRNESS_GROUPS = {"SEX": "Sex", "AGE_GROUP": "Age group", "EDUCATION": "Education", "MARRIAGE": "Marital status"}


def percent(label):
    return st.column_config.NumberColumn(label, format="percent")


def show_model_results():
    results = read_results("model_metrics.csv").query("split == 'test'").copy()
    results["calibration"] = results.calibration.map({"base": "Uncalibrated", "sigmoid": "Sigmoid"})
    st.dataframe(results, hide_index=True, column_order=[
        "model", "calibration", "roc_auc", "pr_auc", "precision", "recall", "f1", "brier_score", "log_loss",
    ], column_config={
        "model": "Model", "calibration": "Calibration",
        "roc_auc": st.column_config.NumberColumn("ROC AUC", format="%.3f"),
        "pr_auc": st.column_config.NumberColumn("PR AUC", format="%.3f"),
        "precision": percent("Precision"), "recall": percent("Recall"),
        "f1": st.column_config.NumberColumn("F1", format="%.3f"),
        "brier_score": st.column_config.NumberColumn("Brier Score", format="%.3f"),
        "log_loss": st.column_config.NumberColumn("Log Loss", format="%.3f"),
    })
    curves = {"Calibration": "model_calibration_curve.png", "ROC": "model_roc_curve.png",
              "Precision-recall": "model_pr_curve.png"}
    curve = st.radio("Evaluation curve", list(curves), horizontal=True, key="model_curve")
    st.image(str(FIGURES / curves[curve]), width=700, caption=f"Frozen test set · {curve}")


def show_decision_results():
    st.dataframe(official_decisions().reset_index(), hide_index=True, column_order=[
        "strategy", "total_loss", "average_loss", "coverage", "review_rate",
        "automatic_accuracy", "false_low_rate", "false_high_rate",
    ], column_config={
        "strategy": "Strategy",
        "total_loss": st.column_config.NumberColumn("Total loss (cost points)", format="%.1f"),
        "average_loss": st.column_config.NumberColumn("Loss per customer", format="%.3f"),
        "coverage": percent("Conformal coverage"), "review_rate": percent("Review rate"),
        "automatic_accuracy": percent("Automated accuracy"),
        "false_low_rate": percent("False-negative rate"), "false_high_rate": percent("False-positive rate"),
    })
    losses, coverage = st.columns(2)
    losses.image(str(FIGURES / "financial_loss.png"), caption="Strategy comparison at default costs", width="stretch")
    coverage.image(str(FIGURES / "coverage_review.png"), caption="Coverage versus review rate", width="stretch")
    st.caption("Conformal coverage is measured across the test sample.")


def show_recourse_results():
    st.caption("E7/E8 · 300 test customers with positive bills who were assigned to manual review or high risk")
    st.dataframe(read_results("recourse_comparison.csv"), hide_index=True, column_order=[
        "budget_fraction", "method", "n_valid", "validity", "policy_success",
        "average_cost", "robustness", "constraint_violation",
    ], column_config={
        "budget_fraction": percent("Budget share"), "method": "Method", "n_valid": "Customers with plans",
        "validity": percent("Valid plan rate"), "policy_success": percent("New Routine rate"),
        "average_cost": st.column_config.NumberColumn("Mean cost (NT$)", format="%.0f"),
        "robustness": st.column_config.NumberColumn(
            "Both models pass", format="percent",
            help="Among customers with a valid plan, the share whose first plan meets both model targets.",
        ),
        "constraint_violation": percent("Violation rate"),
    })
    success, cost = st.columns(2)
    success.image(str(FIGURES / "recourse_budget_success.png"), width="stretch",
                  caption="Valid plan rate by budget")
    cost.image(str(FIGURES / "recourse_cost.png"), width="stretch", caption="Mean cost where all three methods succeed")


def show_fairness_results():
    strategy_col, group_col = st.columns(2)
    strategy = strategy_col.selectbox(
        "Audit strategy", STRATEGIES, index=STRATEGIES.index("S3"),
        format_func=lambda code: f"{code} · {STRATEGY_LABELS[code]}", key="fairness_strategy",
    )
    group = group_col.selectbox("Grouping", list(FAIRNESS_GROUPS), format_func=FAIRNESS_GROUPS.get,
                                key="fairness_group")
    rows = read_results("fairness_team_final.csv").query(
        "source == 'team_final' and strategy == @strategy and group == @group"
    ).copy()
    rows["is_unstable"] = rows.is_unstable.map({True: "Unstable", False: "Sufficient"})
    st.dataframe(rows, hide_index=True, column_order=[
        "group_value", "n", "actual_default_rate", "predicted_default_rate", "fpr", "fnr",
        "low_risk_rate", "review_rate", "high_risk_rate", "is_unstable",
    ], column_config={
        "group_value": "Group", "n": "Sample size", "actual_default_rate": percent("Observed default"),
        "predicted_default_rate": percent("Predicted default"), "fpr": percent("FPR"), "fnr": percent("FNR"),
        "low_risk_rate": percent("Routine"), "review_rate": percent("Manual review"),
        "high_risk_rate": percent("High risk"), "is_unstable": "Sample adequacy",
    })
    chart = go.Figure([
        go.Bar(name=label, x=rows.group_value, y=rows[column], marker_color=color,
               hovertemplate="%{x} · %{y:.2%}<extra>%{fullData.name}</extra>")
        for label, column, color in [
            ("FPR", "fpr", "#B5544D"), ("FNR", "fnr", "#20755C"), ("Review rate", "review_rate", "#B5781F"),
        ]
    ])
    chart.update_layout(barmode="group", legend=dict(orientation="h", y=1.14))
    chart.update_yaxes(tickformat=".0%", range=[0, 1])
    show_chart(chart, height=260)
    st.caption("The predicted default rate uses a 0.5 threshold. Policy FPR is calculated over all actual non-defaults "
               "and FNR over all actual defaults. Manual review is a separate outcome.")


st.title("Experiments and Fairness")
st.caption("Published results from the frozen test set")
models, decisions, recourse, fairness = st.tabs(["Model Evaluation", "Decisions and Coverage", "Recourse Methods", "Group Fairness"])
with models:
    show_model_results()
with decisions:
    show_decision_results()
with recourse:
    show_recourse_results()
with fairness:
    show_fairness_results()
