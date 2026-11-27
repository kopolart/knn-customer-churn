<div align="center">

# 🛒 Customer Churn Prediction with K-Nearest Neighbors

### *From 10,000 raw transactions to a model you can actually defend*

**پیش‌بینی ریزش مشتری با الگوریتم K-Nearest Neighbors — یک پروژه کامل و قابل بازتولید**

[![CI](https://github.com/kopolart/knn-customer-churn/actions/workflows/ci.yml/badge.svg)](https://github.com/kopolart/knn-customer-churn/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kopolart/knn-customer-churn/blob/main/notebooks/KNN_Customer_Churn.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

</div>

---

> **The headline result is 87.85% accuracy — and that number is a trap.**
> A model that predicts *"nobody ever churns"* scores **89.10%** on this dataset without
> learning anything at all. This repository is built around that uncomfortable fact:
> it walks through the full KNN pipeline, then measures it with the metrics that
> actually matter when one class is ten times rarer than the other.

---

## 📑 Table of Contents

- [Why This Repository](#-why-this-repository)
- [Results at a Glance](#-results-at-a-glance)
- [The 87.9% Trap](#-the-879-trap)
- [The Pipeline](#-the-pipeline)
- [Dataset](#-dataset)
- [Repository Structure](#-repository-structure)
- [Quick Start](#-quick-start)
- [Notebook Walkthrough](#-notebook-walkthrough)
- [Evaluation, Metric by Metric](#-evaluation-metric-by-metric)
- [Design Decisions That Matter](#-design-decisions-that-matter)
- [Reproducibility](#-reproducibility)
- [Limitations & Roadmap](#-limitations--roadmap)
- [Tech Stack](#-tech-stack)
- [Citation](#-citation)
- [License](#-license)
- [Author](#-author)

---

## 🎯 Why This Repository

Most KNN tutorials stop at `model.score()` and call it a day. That works beautifully on
balanced toy data and fails quietly on real business problems, where the event you care
about is rare. Customer churn is exactly that problem: **only 10.9% of customers leave**,
so a classifier can look excellent while being useless.

This project is a complete, end-to-end reference implementation that:

- **Runs in one command** — `python train.py` rebuilds every number, figure and model artifact.
- **Runs in Colab** — the same steps as a readable, bilingual notebook.
- **Reports the uncomfortable metrics** — precision, recall, specificity and F1 alongside accuracy.
- **Explains its own choices** — why the scaler is fitted on the training split only, why the
  split is stratified, why `k = 5` is reported even though `k = 21` scores higher.
- **Stays honest** — no SMOTE, no resampling, no cherry-picked split. Just the baseline done
  properly, so the gap to a better model is measurable.

---

## 📊 Results At a Glance

Held-out test set: **2,000 customers** (20% stratified split, `random_state=42`).

| Metric | Score | What it means here |
|--------|------:|--------------------|
| **Accuracy** | **0.8785** | 87.85% of all predictions are correct |
| **Precision** (churn) | **0.2881** | Of the customers flagged as churners, 28.8% really left |
| **Recall** (churn) | **0.0780** | Of the customers who actually left, only 7.8% were caught |
| **Specificity** | **0.9764** | 97.6% of retained customers are correctly left alone |
| **F1-score** (churn) | **0.1227** | Harmonic mean of precision and recall |

**Confusion matrix**

|  | Predicted: retained | Predicted: churned |
|---|---:|---:|
| **Actual: retained** | TN = 1,740 | FP = 42 |
| **Actual: churned** | FN = 201 | TP = 17 |

<div align="center">
<img src="assets/confusion_matrix.png" alt="Confusion matrix with TN, FP, FN and TP" width="880">
</div>

---

## ⚠️ The 87.9% Trap

Three numbers tell the real story:

| Model | Accuracy | Churners caught |
|-------|---------:|----------------:|
| Predict *"retained"* for everyone (no ML at all) | **89.10%** | 0 of 218 |
| This KNN model, `k = 5` | 87.85% | **17 of 218** (7.8%) |
| This KNN model, `k = 21` (best on the sweep) | 89.05% | — |

The zero-effort baseline **beats** the model on accuracy. It is also worthless: it never
finds a single at-risk customer. What the KNN model buys you is a small, genuine signal —
it identifies 17 churners while raising only 42 false alarms — but its recall is far too
low for a retention campaign that would rather contact a few extra people than miss a
leaver.

That is the honest conclusion of this exercise, and it is the starting point for every
improvement in the [roadmap](#-limitations--roadmap): class weighting, resampling,
probability calibration, or a model that can express non-linear interactions.

<div align="center">
<img src="assets/class_distribution.png" alt="Class distribution: 8,910 retained vs 1,090 churned" width="720">
</div>

---

## 🔁 The Pipeline

```mermaid
flowchart TD
    A["Raw CSV<br/>10,000 x 14 columns"] --> B["Drop ID, free text, raw date"]
    B --> C["Encode gender<br/>One-hot encode country"]
    C --> D["Stratified split<br/>80% train / 20% test"]
    D --> E["StandardScaler<br/>fitted on the training split only"]
    E --> F["Sweep k = 1, 3, ..., 21"]
    F --> G["Final KNN model<br/>k = 5"]
    G --> H["Confusion matrix<br/>accuracy, precision, recall, specificity, F1"]
    H --> I["reports/results.json<br/>assets/*.png"]
    G --> J["models/knn_churn.joblib"]
    J --> K["predict.py<br/>churn probability per customer"]
```

---

## 📁 Dataset

**`data/Customer_Transactions.csv`** — 10,000 synthetic customer records, 14 columns,
**10.9% churn rate** (1,090 churned / 8,910 retained). Bundled with the repository so
every figure and metric can be reproduced offline.

| Column | Type | Role |
|--------|------|------|
| `age`, `annual_income`, `spending_score`, `num_purchases` | numeric | Behavioural and demographic signals |
| `avg_purchase_value`, `membership_years`, `website_visits_per_month`, `cart_abandon_rate` | numeric | Engagement and value signals |
| `gender`, `country` | categorical | Encoded before modelling (`LabelEncoder`, one-hot) |
| `churned` | 0 / 1 | **Target** |
| `customer_id`, `feedback_text`, `last_purchase_date` | — | Dropped: identifier, free text, raw date |

The full data dictionary, provenance and licence notes live in
**[data/README.md](data/README.md)**.

---

## 🗂 Repository Structure

```text
knn-customer-churn/
├── .github/workflows/ci.yml     # trains, asserts the metrics, smoke-tests inference
├── assets/                      # figures used by this README
│   ├── class_distribution.png
│   ├── confusion_matrix.png
│   ├── k_sweep.png
│   └── metrics.png
├── data/
│   ├── Customer_Transactions.csv
│   └── README.md                # data dictionary, provenance, licence
├── notebooks/
│   └── KNN_Customer_Churn.ipynb # the same pipeline, step by step, in Colab
├── reports/
│   └── results.json             # every metric, the k-sweep and the report text
├── train.py                     # one command: figures + metrics + model
├── predict.py                   # score new customers, with churn probability
├── requirements.txt
├── CITATION.cff
├── CONTRIBUTING.md
└── LICENSE
```

---

## 🚀 Quick Start

### Option A — Run it in Colab (zero setup)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kopolart/knn-customer-churn/blob/main/notebooks/KNN_Customer_Churn.ipynb)

The notebook opens directly from this repository. Its second cell uploads the dataset,
so you can either upload `data/Customer_Transactions.csv` from your machine or mount
Google Drive.

### Option B — Run it locally

```bash
git clone https://github.com/kopolart/knn-customer-churn.git
cd knn-customer-churn

python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS / Linux:  source .venv/bin/activate

pip install -r requirements.txt
python train.py
```

Expected output:

```text
rows=10,000  features=19  k=5
train=8,000  test=2,000  test_size=0.2
confusion matrix  TN=1,740  FP=42  FN=201  TP=17
accuracy     0.8785
precision    0.2881
recall       0.0780
specificity  0.9764
f1           0.1227
best k on the sweep: 21 (0.8905)
```

### Score new customers

```bash
python predict.py --limit 10                  # score the bundled dataset
python predict.py --data new_customers.csv --out predictions.csv
```

```text
 customer_id  churn_probability  predicted_churn   risk
           1                0.2                0 medium
           2                0.0                0    low
```

Each row gets a **churn probability** and a **risk band** (`low` < 0.10, `medium` < 0.30,
`high` otherwise), which is what a retention team can act on.

### Useful flags

| Flag | Default | Purpose |
|------|---------|---------|
| `--data` | `data/Customer_Transactions.csv` | Input CSV with the documented schema |
| `--test-size` | `0.20` | Share of the stratified test split |
| `--k` | `5` | Neighbours used by the final model |
| `--seed` | `42` | Split and reproducibility seed |
| `--no-figures` | off | Skip matplotlib (useful on headless CI) |

---

## 📓 Notebook Walkthrough

`notebooks/KNN_Customer_Churn.ipynb` mirrors `train.py` cell by cell — the same twelve
steps, in the same order, with the reasoning written next to the code.

| Step | What happens | Why it matters |
|-----:|--------------|----------------|
| 1 | Import libraries | `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn` |
| 2 | Upload the CSV | In Colab, `files.upload()` |
| 3 | `df.head()` | Sanity-check the schema before trusting it |
| 4 | `df.info()`, shape | 10,000 rows × 14 columns, mixed dtypes |
| 5 | Target distribution | Quantifies the 10.9% imbalance |
| 6 | Preprocessing | Drop 3 columns, encode `gender`, one-hot `country` |
| 7 | Stratified split | Keeps the 11% churn rate identical in train and test |
| 8 | `StandardScaler` | Fit on train only — no test leakage into the distances |
| 9 | `k` sweep | Train vs. test accuracy for `k = 1 … 21` |
| 10 | Train KNN (`k = 5`) | Plain Euclidean KNN over the scaled features |
| 11 | Confusion matrix | TN / FP / FN / TP instead of a single score |
| 12 | Metrics & bar chart | Accuracy, precision, recall, specificity, F1 |

---

## 🧪 Evaluation, Metric by Metric

Churn (`1`) is the positive class. With **TP = 17, FP = 42, FN = 201, TN = 1,740**:

| Metric | Formula | Value | Interpretation |
|--------|---------|------:|----------------|
| Accuracy | `(TP + TN) / N` | 0.8785 | Dominated by the majority class |
| Precision | `TP / (TP + FP)` | 0.2881 | 2 of every 3 churn alarms are false |
| Recall | `TP / (TP + FN)` | 0.0780 | Misses 92% of customers who leave |
| Specificity | `TN / (TN + FP)` | 0.9764 | Very good at leaving loyal customers alone |
| F1 | `2PR / (P + R)` | 0.1227 | The imbalance makes this collapse |

<div align="center">
<img src="assets/metrics.png" alt="Accuracy, precision, recall, specificity and F1-score" width="760">
</div>

**Choosing `k`.** The sweep peaks at `k = 21` (89.05%), while the reported model uses
`k = 5` (87.85%) — the value fixed by the exercise. Both are recorded in
`reports/results.json` so the comparison is visible rather than hidden. Notice how
quickly train accuracy falls from 100% at `k = 1`: that is KNN overfitting, in one chart.

<div align="center">
<img src="assets/k_sweep.png" alt="Train and test accuracy for k from 1 to 21" width="760">
</div>

---

## 🧭 Design Decisions That Matter

**The scaler is fitted on the training split only.**
KNN is distance-based, so feature scales decide the neighbours. Calling
`scaler.fit_transform(X)` on the full dataset before splitting leaks test-set statistics
into training and inflates the score. Here: `fit` on train, `transform` on test.

**The split is stratified.**
With 10.9% positives, an unlucky random split can produce a test set where churn is
materially rarer or more common than in training. `stratify=y` removes that variance.

**Three columns are dropped on purpose.**
`customer_id` is an arbitrary key, `feedback_text` would need an NLP pipeline, and
`last_purchase_date` is a raw date that would leak recency directly into the label.
Leaving any of them in produces a model that "works" for the wrong reason.

**`k` is swept, not assumed.**
Odd values from 1 to 21 are compared on test accuracy, and the curve is published. The
final `k = 5` is a deliberate choice for the exercise, not an accident.

**Every artifact is generated, never hand-edited.**
Figures, `reports/results.json` and the fitted model all come from `train.py`, so the
README cannot drift away from the code.

---

## ♻️ Reproducibility

- **Fixed seed** — `random_state=42` for the split and the model.
- **Deterministic pipeline** — no random sampling, no resampling tricks.
- **Bundled data** — `python train.py` reproduces every number in this README exactly.
- **CI on two Python versions** — GitHub Actions runs the pipeline on 3.10 and 3.12,
  asserts the metrics stay in a sane range, and smoke-tests `predict.py`.
- **Single source of truth** — `reports/results.json` is committed alongside the figures.

---

## 🛣 Limitations & Roadmap

This is a **baseline**, and the evaluation is designed to show why a baseline is not
enough. Natural next steps:

- [ ] **Class weighting** — `weights="distance"` plus resampling (SMOTE, random oversampling) to lift recall.
- [ ] **Better model families** — gradient boosting (XGBoost / LightGBM) or logistic regression with `class_weight="balanced"` as a cheap, strong baseline.
- [ ] **Probability calibration** — KNN probabilities are coarse (0, 0.2, 0.4 …); calibrate before using them for campaign targeting.
- [ ] **Cross-validated `k`** — replace the single 80/20 split with `StratifiedKFold` so `k` is chosen on a mean, not one lucky split.
- [ ] **Threshold tuning** — pick the decision threshold from a cost matrix (cost of a missed churner vs. cost of a wasted retention offer) instead of 0.5.
- [ ] **Feature work** — recency/frequency/monetary aggregates from purchase history, and text features from `feedback_text`.
- [ ] **Explainability** — permutation importance and SHAP values to explain *why* a customer is flagged.

---

## 🧰 Tech Stack

<div align="center">

| Layer | Tools |
|-------|-------|
| Language | Python 3.10+ |
| Modelling | scikit-learn (`KNeighborsClassifier`, `StandardScaler`, `LabelEncoder`) |
| Data | pandas, numpy |
| Visualisation | matplotlib, seaborn |
| Persistence | joblib |
| Environment | Google Colab, Jupyter, GitHub Actions |

</div>

---

## 📚 Citation

If this repository helps your work or teaching, please cite it:

```bibtex
@software{yousefi2026knnchurn,
  author  = {Yousefi, Ali (KopolArt)},
  title   = {Customer Churn Prediction with K-Nearest Neighbors},
  year    = {2026},
  url     = {https://github.com/kopolart/knn-customer-churn},
  license = {MIT}
}
```

A [`CITATION.cff`](CITATION.cff) file is included for GitHub’s citation widget.

---

## 📄 License

Code released under the **[MIT License](LICENSE)** — free to use, modify and share with
attribution. The bundled CSV is synthetic and provided for educational use; see
[data/README.md](data/README.md).

---

## 👤 Author

<div align="center">

**Ali Yousefi — KopolArt**

Senior .NET developer and web solutions architect, building open-source tools and
learning-in-public machine learning projects.

[![GitHub](https://img.shields.io/badge/GitHub-kopolart-181717?logo=github)](https://github.com/kopolart)
[![Website](https://img.shields.io/badge/Website-kopolart.ir-0A66C2?logo=googlechrome&logoColor=white)](https://kopolart.ir)

*If this project helped you, a ⭐ goes a long way.*

</div>
