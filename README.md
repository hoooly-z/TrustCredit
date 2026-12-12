# TrustCredit 可信智能信贷决策研究原型

TrustCredit是一个金融科技课程项目，基于历史信用卡客户数据，研究信用风险预测、模型解释、不确定性量化、成本敏感决策和群体公平性。当前仓库提供数据处理、冻结模型、决策模块、实验结果及研究文档，可在普通CPU环境运行，无需GPU或付费API。

## 当前实现

| 模块 | 已实现内容 |
|---|---|
| 数据治理 | 原始数据整理、字段规范、数据质量检查、固定分层划分及文件哈希核验 |
| 特征工程与探索分析 | 19个原始金融特征、6个衍生特征、训练集EDA及图表 |
| 风险建模 | Logistic Regression、Random Forest、HistGradientBoosting；核心HGB与LR的Sigmoid概率校准及模型持久化 |
| 模型解释 | Validation上的Permutation Importance，以及基于训练集参考值的单客户特征替换分析 |
| 不确定性与决策 | Split Conformal预测集合、S0至S3四种策略、成本评价及预设敏感性分析 |
| 反事实风险改善 | CF0、CF1、CF2 预算约束搜索，双模型检查及 E7/E8 真实样本实验 |
| 公平性审计 | 性别、年龄、学历和婚姻群体的错误率、三类决策率、支持人数与统计稳定性标记 |
| 实验复现 | 模型与策略冻结记录、输入输出哈希、自动化测试、真实结果CSV和图表 |

后续集成内容包括 Streamlit 交互页面及端到端演示。

## 快速运行

正式模型要求Python 3.11及`requirements.lock.txt`中的依赖版本。以下命令从仓库根目录运行，适用于Windows PowerShell：

```powershell
py -3.11 -m venv .venv311
./.venv311/Scripts/python.exe -m pip install -r requirements.lock.txt
./.venv311/Scripts/python.exe -m pip check
./.venv311/Scripts/python.exe -m scripts.member3_checkout
./.venv311/Scripts/python.exe -m src.data --verify
./.venv311/Scripts/python.exe -m scripts.member3_pipeline --stage verify
```

Linux/macOS使用`python3.11 -m venv .venv311`创建环境，并将后续命令中的`./.venv311/Scripts/python.exe`替换为`./.venv311/bin/python`。

仓库已包含固定数据划分、冻结模型、共形配置和实验结果，读取与验证无需重新划分或训练。`member3_checkout`用于兼容已有检出中的换行差异，仅在转换后的字节与原冻结哈希完全匹配时恢复换行。

运行测试：

```powershell
./.venv311/Scripts/python.exe -m pytest -q
```

模型环境与冻结规则见[模型接口说明](report/member2_integration_handoff.md)，校准与决策实验流程见[决策模块运行说明](docs/member3/README.md)。

## 数据与使用约定

使用[UCI Default of Credit Card Clients数据集](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)，共30,000名客户，来源为2005年中国台湾地区信用卡数据。金额单位为NT$，标签`y=1`表示次月违约，`y=0`表示未违约。

| 数据子集 | 样本数 | 用途 |
|---|---:|---|
| Train | 18,000 | 模型训练与交叉验证 |
| Prob-Cal | 3,000 | 概率校准 |
| Conf-Cal | 3,000 | 共形预测校准 |
| Validation | 3,000 | 开发阶段检查与对照分析 |
| Test | 3,000 | 冻结后的最终评价 |

划分采用固定随机种子42并按标签分层，样本ID不跨子集。`data/processed/split_manifest.json`记录数据文件哈希；后续模块沿用已有划分。Test不用于训练或选择主要参数。

原始字段保留ID、人口属性和标签。模型特征由统一特征函数提取，默认排除ID、y、SEX、AGE、EDUCATION、MARRIAGE。负账单与负还款状态编码保留原含义，不直接当作异常删除。衍生比值允许超过1，`payment_bill_proxy`属于历史行为代理指标。

字段定义见[数据字典](report/data_dictionary.md)和`data/schema.json`；再分发与转换说明见[NOTICE](NOTICE.md)。

## 核心接口

| 接口 | 用途 |
|---|---|
| `load_split(name)` | 加载统一原始字段与样本ID |
| `build_features(X_raw)` | 提取金融字段并重算衍生特征，支持单条与批量 |
| `predict_risk(X_raw, model_name="main")` | 返回一维违约概率；`main`为校准HGB，`lr`为校准LR |
| `explain_customer(x_raw)` | 返回单客户参考值替换后的风险变化 |
| `predict_set(probabilities, alpha=0.1)` | 返回二分类共形预测集合 |
| `decide(probabilities, strategy="S3")` | 返回概率、预测集合与管理动作 |
| `evaluate_policy(y_true, probabilities, strategy)` | 计算模拟损失、审核率及相关指标 |
| `generate_recourse(x_raw, budget, method="CF2", top_k=3)` | 单客户预算搜索，返回按成本排序的可行方案 |
| `audit_fairness(data, predictions)` | 按ID对齐逐客户结果并计算群体指标 |

调用示例：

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

概率内部使用0至1，决策标签为`LOW_RISK`、`REVIEW`和`HIGH_RISK`。人工审核作为独立动作统计。公平性输入为每个`(ID, strategy)`恰好一行的完整评价集，包含`ID`、`strategy`、`probability`和`decision`；可直接使用`results/team_predictions_test.csv`。

详细约定见[决策接口与指标说明](docs/member3/interface_contract.md)和[公平性审计方法](report/fairness_methodology.md)。

## 实验结果与文档

| 内容 | 主要文件 |
|---|---|
| 数据质量与EDA | `results/data_quality.json`、`results/eda/`、`results/figures/` |
| 模型对比与概率校准 | `results/model_metrics.csv`、`results/member2/`及模型评估图 |
| 四种策略对照 | `results/decision_comparison.csv` |
| 成本、覆盖率与审核误判敏感性 | `results/sensitivity_analysis.csv` |
| 逐客户决策与正式公平性审计 | `results/team_predictions_test.csv`、`results/fairness_team_final.csv`、`results/fairness_team_final_gaps.csv` |
| 冻结与运行记录 | `artifacts/member2_freeze.json`、`artifacts/member3_freeze.json`、`results/member3/` |

报告入口：[数据与特征分析](report/member1_report.md)、[模型与解释实验](report/member2_report.md)、[不确定性与成本方法](report/member3_methods.md)、[决策与敏感性结果](report/member3_results.md)。对应答辩内容和图表索引保存在`report/`中。

正式决策结果标记为`team_final`。模拟演示、参考模型和参考Validation结果保留各自来源与目录，分析时应核对`source`及运行记录。复现实验应保留原记录，并遵循先校准和冻结、再评价Test的顺序。

成员 4 的实验命令、接口字段、真实演示客户和结果解读见[反事实优化报告](report/member4_report.md)。两张实验图和逐客户结果可供前端直接读取。

## 项目结构

```text
TrustCredit/
├── data/                 原始数据、固定划分、schema与清单
├── config/               预先指定的实验参数
├── src/                  数据、特征、模型、解释、共形与决策模块
├── scripts/              分析、实验、校验与报告生成入口
├── artifacts/            冻结模型、共形配置及冻结记录
├── results/              CSV、图表、逐客户结果与运行记录
├── report/               研究章节、方法说明与答辩内容
├── tests/                算法边界、数据完整性及接口测试
├── pages/                交互页面预留目录
└── notebooks/            探索分析预留目录
```

## 结果解释与局限

金融损失以归一化成本点计算，不代表真实货币损失。默认成本为误放行5、误判高风险1、审核0.2；基础实验假设审核正确，敏感性分析采用5%与10%的对称审核误判情景。审核容量未纳入当前成本模型，自动决策准确率需要结合审核率解读。

共形预测在交换性等条件下提供边际覆盖保证，不表示单客户90%的正确率。历史数据、不同ID之间的重复金融画像、代理变量和小群体样本不足均影响结果解释；排除敏感属性不意味着模型不存在偏差。局部特征替换展示模型敏感性，不代表因果关系或现实信用改善承诺。

方法参考：[共形预测入门](https://arxiv.org/abs/2107.07511)、[概率校准技术文档](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV.html)。
