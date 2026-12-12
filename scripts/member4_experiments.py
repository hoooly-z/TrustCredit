"""Run E7/E8 on Validation or on the fixed Test cohort. Run from the repo root."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.member3_pipeline import checked_freeze
from src.data import load_split
from src.decision import HIGH_RISK, LOW_RISK, REVIEW, decide
from src.model import ROOT, digest, predict_risk
from src.recourse import GRID_INTERVALS, LR_THRESHOLD, MAIN_THRESHOLD, METHODS, generate_recourse

RATIOS = (0.10, 0.25, 0.50)
SEED = 42
MAX_CUSTOMERS = 300


def get_sample(split, size):
    _, cal = checked_freeze()
    raw = load_split(split)
    main = predict_risk(raw, model_name="main")
    lr = predict_risk(raw, model_name="lr")
    policy = decide(main, strategy="S3", calibrator=cal)
    source = raw.assign(main_before=main, lr_before=lr, decision_before=policy.decision.to_numpy())
    eligible = source.loc[source.decision_before.isin([REVIEW, HIGH_RISK]) & (source.BILL_AMT1 > 0)]
    return eligible.sort_values("ID").sample(min(size, len(eligible)), random_state=SEED), len(eligible)


def evaluate(samples):
    records = []
    for _, row in samples.iterrows():
        for fraction in RATIOS:
            budget = row.BILL_AMT1 * fraction
            for method in METHODS:
                start = perf_counter()
                plans = generate_recourse(row, budget, method)
                elapsed = (perf_counter() - start) * 1000
                best = plans[0] if plans else {}
                flags = [not all(p["constraint_checks"].values()) for p in plans]
                record = {
                    "ID": row.ID, "budget_fraction": fraction, "budget": budget, "method": method,
                    "bill_before": row.BILL_AMT1, "payment_before": row.PAY_AMT1,
                    "main_risk_before": row.main_before, "lr_risk_before": row.lr_before,
                    "decision_before": row.decision_before, "returned": len(plans),
                    "violations": sum(flags), "runtime_ms": elapsed,
                }
                for key in ("cost", "payment_increase", "bill_decrease", "main_risk_after",
                            "lr_risk_after", "decision_after"):
                    record[key] = best.get(key)
                records.append(record)
    return pd.DataFrame(records)


def summarize(records):
    common = records.groupby(["budget_fraction", "ID"]).returned.transform("min") > 0
    rows = []
    for (fraction, method), group in records.groupby(["budget_fraction", "method"], sort=True):
        success = group.loc[group.returned > 0]
        shared = group.loc[common.loc[group.index]]
        returned = group.returned.sum()
        rows.append({
            "budget_fraction": fraction, "method": method, "n": len(group), "n_valid": len(success),
            "validity": len(success) / len(group),
            "policy_success": group.decision_after.eq(LOW_RISK).sum() / len(group),
            "average_cost": success.cost.mean(),
            "normalized_cost": (success.cost / success.bill_before).mean(),
            "risk_reduction": (success.main_risk_before - success.main_risk_after).mean(),
            "robustness": ((success.main_risk_after <= MAIN_THRESHOLD)
                           & (success.lr_risk_after <= LR_THRESHOLD)).mean(),
            "runtime_ms": group.runtime_ms.mean(), "n_plans": returned,
            "constraint_violation": group.violations.sum() / returned if returned else np.nan,
            "n_common": len(shared), "common_average_cost": shared.cost.mean(),
        })
    return pd.DataFrame(rows)


def plot(summary, dest):
    dest.mkdir(parents=True, exist_ok=True)
    colors = ["#496184", "#267B75", "#AA5529"]
    for metric, scale, name, title, ylabel in [
        ("validity", 100, "budget_success", "Budget and counterfactual success", "Customers with a valid plan (%)"),
        ("common_average_cost", 1, "cost", "Cost for customers served by all three methods", "Mean proxy cost (NT$)"),
    ]:
        fig, ax = plt.subplots(figsize=(7.3, 4.3), layout="constrained")
        x = np.arange(len(RATIOS))
        for i, method in enumerate(METHODS):
            values = summary.loc[summary.method == method].set_index("budget_fraction").reindex(RATIOS)[metric] * scale
            bars = ax.bar(x + (i - 1) * 0.25, values, 0.23, color=colors[i], label=method)
            ax.bar_label(bars, labels=["" if pd.isna(v) else f"{v:,.1f}" for v in values], fontsize=8)
        labels = []
        for fraction in RATIOS:
            subset = summary.loc[summary.budget_fraction == fraction].iloc[0]
            n = subset.n if metric == "validity" else subset.n_common
            labels.append(f"{fraction:.0%} (n={n})")
        ax.set_xticks(x, labels)
        ax.set_xlabel("Budget as a share of the original positive bill")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")
        ax.margins(y=0.20)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.19), frameon=False)
        fig.savefig(dest / f"recourse_{name}.png", dpi=170)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--output", type=Path, help="Destination directory for this run")
    parser.add_argument("--limit", type=int, help="Smaller cohort for Validation smoke tests")
    args = parser.parse_args()
    if args.limit is not None and (args.split != "validation" or not 1 <= args.limit <= MAX_CUSTOMERS):
        parser.error("--limit is for Validation only and must be 1..300")
    out = args.output or (ROOT / "results" if args.split == "test" else ROOT / "results/member4_validation")
    out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        samples, eligible = get_sample(args.split, args.limit or MAX_CUSTOMERS)
        if samples.empty:
            raise ValueError("No eligible customers")
        rows = evaluate(samples)
    summary = summarize(rows)
    rows.to_csv(out / "recourse_customers.csv", index=False)
    summary.to_csv(out / "recourse_comparison.csv", index=False)
    plot(summary, out / "figures")
    inputs = ["src/recourse.py", "scripts/member4_experiments.py", "artifacts/member2_freeze.json",
              "artifacts/member3_freeze.json", f"data/processed/{args.split}.csv"]
    manifest = {
        "split": args.split, "eligible": eligible, "sample_size": len(samples), "seed": SEED,
        "ratios": RATIOS, "grid_intervals": GRID_INTERVALS, "currency_step_NTD": 1,
        "lambda": 1, "threshold_main": MAIN_THRESHOLD, "threshold_lr": LR_THRESHOLD,
        "top_k": 3, "numeric_threads": 1, "sha256": {name: digest(ROOT / name) for name in inputs},
    }
    (out / "recourse_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
