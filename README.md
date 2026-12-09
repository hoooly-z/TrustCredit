# TrustCredit Credit Risk Research Prototype

TrustCredit is a fintech course project that uses historical credit card data to study default prediction, model interpretation, uncertainty, cost-sensitive decisions, and group fairness. The repository includes data processing, frozen models, decision policies, experiment results, and research documentation. The application runs on a standard CPU.

## Features

| Module | Capabilities |
|---|---|
| Data governance | Raw data normalization, field schema, quality checks, fixed stratified splits, and file hash verification |
| Feature engineering and exploration | 19 raw financial features, 6 derived features, and training-set exploration with charts |
| Risk modeling | Logistic Regression, Random Forest, and HistGradientBoosting with saved models and sigmoid calibration for HGB and LR |
| Model interpretation | Validation-set permutation importance and per-customer feature substitutions using training reference values |
| Uncertainty and decisions | Split conformal prediction sets, four decision strategies (S0–S3), cost evaluation, and prespecified sensitivity analysis |
| Counterfactual recourse | Budget-constrained search with CF0, CF1, and CF2, two-model checks, and E7/E8 evaluations on real samples |
| Fairness auditing | Error rates, three decision rates, sample counts, and stability flags across sex, age, education, and marital-status groups |
| Experiment reproducibility | Freeze records for models and policies, input and output hashes, automated tests, and published result tables and charts |
| Streamlit application | Portfolio Overview, Customer Risk Assessment, Counterfactual Recourse, and Experiments and Fairness |

## Quick Start

Run the commands from the repository root. Use Python 3.11 and install both the frozen model dependencies and the application dependencies through `requirements.txt`.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv311
./.venv311/Scripts/python.exe -m pip install -r requirements.txt
./.venv311/Scripts/python.exe -m pip check
./.venv311/Scripts/python.exe -m streamlit run app.py --server.address 127.0.0.1
```

### macOS and Linux

```bash
python3.11 -m venv .venv311
./.venv311/bin/python -m pip install -r requirements.txt
./.venv311/bin/python -m pip check
./.venv311/bin/python -m streamlit run app.py --server.address 127.0.0.1
```

Open the local application once Streamlit starts. It reads the repository's fixed splits, frozen models, conformal configuration, and published results. It can run offline after installation. [Open TrustCredit](http://127.0.0.1:8501)

## Application Walkthrough

1. In **Portfolio Overview**, switch among S0–S3 to see the selected strategy's decisions and total loss, alongside the comparison of all four strategies.
2. In **Customer Risk Assessment**, select a Validation customer to see the default probability, conformal set, S3 decision, risk factors, and original account history. Expand the simulation controls to adjust the latest bill and payment and recompute the assessment.
3. Open **Counterfactual Recourse** from the assessment page to use the selected customer's original record. Choose CF0, CF1, or CF2 and generate plans. Each result shows before-and-after probabilities, decisions, budget use, and the financial adjustments.
4. In **Experiments and Fairness**, view the published test results and switch among model curves, audit strategies, and groupings.

Validation customer 1 illustrates a High risk decision and customer 28 illustrates a Routine decision. For customer 374, CF2 with an NT$ 11,493 budget returns a first plan costing NT$ 1,149. The HGB default probability changes from 18.51% to 13.59%, and the S3 decision moves from Review to Routine. Set the budget to 0 to see the no-plan message.

Run the following checks in the virtual environment. If an older checkout has line-ending differences in the frozen policy files, run `python -m scripts.member3_checkout` to restore the bytes that match the recorded hashes.

```bash
python -m src.data --verify
python -m scripts.member3_pipeline --stage verify
python -m pytest -q
```

## Data Preparation and Experiment Reproduction

- Download and prepare the data with `python -m src.data --prepare`. For a local copy of the source workbook, add `--source "data/raw/default of credit card clients.xls"`.
- To train a fresh model in an isolated checkout, prepare the fixed splits and frozen dependencies and use empty artifact output paths. Run `python -m src.train --stage development` to train, calibrate, and freeze the models. Once the model is frozen, run `python -m src.train --stage final-test` for the final evaluation. [Model integration and freeze instructions](report/member2_integration_handoff.md)
- Freeze the decision policy before evaluation. [Decision experiment workflow](docs/member3/README.md)
- To reproduce a small recourse experiment in its own output directory, run `python -m scripts.member4_experiments --split validation --limit 8 --output results/member4_validation`.

## Data and Conventions

The dataset contains records from 30,000 credit card clients in Taiwan in 2005. Amounts are in NT$. The label `y=1` indicates default in the following month and `y=0` indicates no default. [UCI Default of Credit Card Clients dataset](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)

| Split | Customers | Purpose |
|---|---:|---|
| Train | 18,000 | Model training and cross-validation |
| Prob-Cal | 3,000 | Probability calibration |
| Conf-Cal | 3,000 | Conformal calibration |
| Validation | 3,000 | Development checks and comparisons |
| Test | 3,000 | Final evaluation after freezing |

The shared splits use random seed 42 and stratify by label. Each customer ID belongs to one split. The split manifest at `data/processed/split_manifest.json` records the data file hashes. The Test split is reserved for evaluation after the main settings are frozen.

Raw records retain IDs, demographics, and outcome labels. By default, the shared feature builder excludes `ID`, `y`, `SEX`, `AGE`, `EDUCATION`, and `MARRIAGE` from model inputs. Negative bills and negative payment-status codes retain their original meaning. Derived ratios can exceed 1. The `payment_bill_proxy` is a proxy for historical payment behavior.

Field definitions are documented in `data/schema.json` and the data dictionary. The project notice describes redistribution and conversion. [Data dictionary](report/data_dictionary.md) · [Project notice](NOTICE.md)

## Core Interfaces

| Interface | Purpose |
|---|---|
| `load_split(name)` | Load shared raw fields and customer IDs |
| `build_features(X_raw)` | Extract financial inputs and recompute derived features for one record or a batch |
| `predict_risk(X_raw, model_name="main")` | Return one-dimensional default probabilities from calibrated HGB (`main`) or calibrated LR (`lr`) |
| `explain_customer(x_raw)` | Return one customer's risk changes after feature substitutions |
| `predict_set(probabilities, alpha=0.1)` | Return conformal prediction sets for the two outcome classes |
| `decide(probabilities, strategy="S3")` | Return probabilities, prediction sets, and decisions |
| `evaluate_policy(y_true, probabilities, strategy)` | Compute simulated loss, review rates, and related metrics |
| `generate_recourse(x_raw, budget, method="CF2", top_k=3)` | Search for a single customer's feasible plans and rank them by cost |
| `audit_fairness(data, predictions)` | Match record-level results by ID and compute group metrics |

For example, assess five Validation customers with S3.

```python
from src.data import load_split
from src.features import RAW_FINANCIAL_FEATURES
from src.model import predict_risk
from src.decision import decide

customers = load_split("validation").iloc[:5]
p = predict_risk(customers[RAW_FINANCIAL_FEATURES], model_name="main")
result = decide(p, strategy="S3")
result.insert(0, "ID", customers.ID.to_numpy())
print(result)
```

Probabilities use a 0–1 scale. Decision labels are `LOW_RISK`, `REVIEW`, and `HIGH_RISK`, with manual review counted as its own action. The fairness audit takes a complete evaluation set with exactly one row per `(ID, strategy)` and the columns `ID`, `strategy`, `probability`, and `decision`. The file `results/team_predictions_test.csv` provides these inputs.

The interface contract and audit methodology document the metrics in more detail. [Decision interface and metrics](docs/member3/interface_contract.md) · [Fairness audit methodology](report/fairness_methodology.md)

## Experiment Results and Documentation

| Results | Files |
|---|---|
| Data quality and exploration | `results/data_quality.json`, `results/eda/`, `results/figures/` |
| Model comparison and calibration | `results/model_metrics.csv`, `results/member2/`, and model evaluation figures |
| Four-strategy comparison | `results/decision_comparison.csv` |
| Sensitivity to cost, coverage, and review errors | `results/sensitivity_analysis.csv` |
| Per-customer decisions and final fairness audit | `results/team_predictions_test.csv`, `results/fairness_team_final.csv`, `results/fairness_team_final_gaps.csv` |
| Recourse methods and budget comparison | `results/recourse_comparison.csv`, `results/recourse_customers.csv` |
| Freeze and run records | `artifacts/member2_freeze.json`, `artifacts/member3_freeze.json`, `results/member3/` |

Research reports, presentation materials, and figure indexes are under `report/`. [Data and features](report/member1_report.md) · [Model and interpretation experiments](report/member2_report.md) · [Uncertainty and cost methods](report/member3_methods.md) · [Decision and sensitivity results](report/member3_results.md)

Official decision results carry the `team_final` label. Synthetic demos, reference model results, and reference Validation outputs retain their source labels and directories. Check the `source` column and run records when comparing outputs. Preserve prior run records and calibrate and freeze policies before a new test evaluation.

The recourse report documents the experiment commands, response fields, real sample cases, and results. The two recourse charts and record-level results are available for the application. [Counterfactual recourse report](report/member4_report.md)

## Project Structure

```text
TrustCredit/
├── app.py                Streamlit entry point and navigation
├── data/                 Raw data, fixed splits, schema, and manifest
├── config/               Prespecified experiment settings
├── src/                  Data, model, decision, recourse, and application integration
├── scripts/              Analysis, experiments, verification, and report generation
├── artifacts/            Frozen models, conformal calibration, and freeze records
├── results/              CSV files, figures, customer-level results, and run records
├── report/               Research, methodology, and presentation materials
├── tests/                Algorithm boundaries, data integrity, and application integration
├── pages/                The four Streamlit pages
└── notebooks/            Reserved for exploratory analysis
```

## Interpretation and Limitations

Simulated loss is measured in normalized cost points. A false negative costs 5 points, a false positive costs 1 point, and manual review costs 0.2 points. The base experiment assumes correct manual review, and sensitivity analyses evaluate symmetric review error rates of 5% and 10%. The cost model assumes unconstrained review capacity. Interpret automated accuracy alongside the review rate.

Conformal prediction gives marginal coverage under assumptions such as exchangeability. Historical data, duplicate financial profiles across IDs, proxy variables, and small groups limit what the results can establish. Bias can persist when sensitive attributes are excluded. Local feature substitutions measure model sensitivity. Causal effects and real-world credit improvements require separate evidence.

Method references include the introductory guide to conformal prediction and the probability calibration documentation. [Conformal prediction primer](https://arxiv.org/abs/2107.07511) · [Probability calibration documentation](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV.html)
