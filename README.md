# AI-Powered Banking Fraud Detection & Investigation System

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-F7931E) ![GenAI](https://img.shields.io/badge/Generative%20AI-OpenAI-412991) ![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B)

## Live Demo

[![Launch Application](https://img.shields.io/badge/Live%20Demo-Launch%20Application-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](YOUR_STREAMLIT_URL)

## Project Overview

An end-to-end FinTech portfolio project combining **Machine Learning, Generative AI and interactive analytics** to identify suspicious banking transactions, prioritize fraud risks and assist human investigators with structured AI-generated reports.

**10,000 transactions · 6 ML algorithms compared · 96.30% optimized validation accuracy · 94.70% held-out test accuracy at the default threshold**

## Business Problem

Fraud detection teams must identify suspicious transactions while balancing missed fraud and unnecessary alerts. Accuracy alone can be misleading when fraudulent transactions are a minority. This project compares classifiers, optimizes a decision threshold using F1 score and integrates an LLM to summarize flagged transactions for human review.

## Key Features

- Bulk CSV transaction prediction with feature, category and numerical input validation.
- Fraud probability scoring and low, medium and high risk classification.
- Interactive monitoring dashboard with transaction counts, flagged amounts, risk distribution and probability charts.
- Transaction filtering, sorting and downloadable prediction results.
- OpenAI-powered investigation reports for selected suspicious transactions.
- Optional evaluation against actual labels, including confusion matrix, ROC-AUC, average precision and missed fraud analysis.

## Dataset

| Attribute | Value |
|---|---:|
| Transactions | 10,000 |
| Original columns | 20 |
| Input features before encoding | 18 |
| Legitimate transactions | 8,749 (87.49%) |
| Fraudulent transactions | 1,251 (12.51%) |
| Missing values | 0 |
| Target | `fraud_flag` |

Input features cover transaction amount, account age, login attempts, device risk, anomaly score, transfer frequency, payment channel, authentication type, transaction velocity, geographical distance and other behavioral indicators. Transaction ID and target are excluded from model inputs.

## Machine Learning Workflow

1. Exploratory data analysis and class distribution analysis.
2. Feature and target separation.
3. Stratified 80/10/10 split: 8,000 training, 1,000 validation and 1,000 test records (random state 42).
4. One-hot encoding and feature alignment; standardization for applicable models.
5. Train and compare six classification algorithms.
6. Select Logistic Regression and tune its hyperparameters using GridSearchCV.
7. Evaluate the selected model on held-out test data at the default threshold.
8. Optimize the decision threshold on validation data and serialize the final pipeline and input metadata with Joblib.

## Model Comparison

Recorded validation results from the training notebook:

| Algorithm | Accuracy | Precision | Recall | F1 | ROC-AUC | Avg. precision |
|---|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** | **96.00%** | **88.99%** | 77.60% | **0.8291** | **0.9811** | **0.9074** |
| K-Nearest Neighbors | 90.20% | 88.57% | 24.80% | 0.3875 | 0.8727 | 0.5592 |
| Decision Tree | 92.70% | 74.07% | 64.00% | 0.6867 | 0.8040 | 0.5191 |
| Random Forest | 95.70% | 86.61% | 77.60% | 0.8186 | 0.9792 | 0.8848 |
| Support Vector Machine | 95.40% | 87.62% | 73.60% | 0.8000 | 0.9803 | 0.8945 |
| XGBoost | 95.90% | 86.84% | 79.20% | 0.8285 | 0.9776 | 0.9011 |

**Selected model: Logistic Regression.** It achieved the highest validation accuracy, F1, ROC-AUC and average precision among the six baseline models. XGBoost had slightly higher recall at the default threshold.

### Hyperparameter Tuning

A scikit-learn pipeline combines `StandardScaler` and `LogisticRegression`. GridSearchCV evaluates 24 parameter combinations using five-fold cross-validation (120 fits), optimizing F1.

| Parameter | Selected value |
|---|---|
| C | 1 |
| Solver | liblinear |
| Class weight | None |
| Maximum iterations | 1000 |
| Best cross-validation F1 | 0.7812 |

Hyperparameter tuning retained the baseline validation accuracy and F1; it did not materially improve those metrics. The main measured improvement came from threshold optimization.

### Decision Threshold Optimization

Thresholds 0.10, 0.20, 0.30, 0.40 and 0.50 were evaluated on validation data. The selected threshold is **0.40**, which maximized F1 among the tested values.

| Validation metric | Default (0.50) | Optimized (0.40) |
|---|---:|---:|
| Accuracy | 96.00% | 96.30% |
| Precision | 88.99% | 86.07% |
| Recall | 77.60% | 84.00% |
| F1 score | 0.8291 | 0.8502 |
| Detected fraud | 97 | 105 |
| Missed fraud | 28 | 20 |
| False alerts | 12 | 17 |
| Total errors | 40 | 37 |

The optimized threshold detected eight additional fraud cases and reduced missed fraud by 28.57%, at the cost of five additional false alerts on the validation set.

### Held-Out Test Results

The notebook reports these results for 1,000 unseen transactions using the default 0.50 threshold:

| Metric | Result |
|---|---:|
| Accuracy | 94.70% |
| Precision | 79.51% |
| Recall | 77.60% |
| F1 score | 0.7854 |
| ROC-AUC | 0.9771 |
| Average precision | 0.8416 |

| Actual / Predicted | Legitimate | Fraud |
|---|---:|---:|
| Legitimate | 850 | 25 |
| Fraud | 28 | 97 |

The optimized 0.40 threshold has not been independently evaluated on the held-out test set in the supplied notebook. Validation and test metrics are reported separately to avoid overstating generalization.

## System Architecture

```mermaid
flowchart TD
    A[Banking transaction CSV] --> B[Validation and one-hot encoding]
    B --> C[Saved scaling and Logistic Regression pipeline]
    C --> D[Fraud probability]
    D --> E[Decision threshold 0.40]
    E --> F[Risk classification and monitoring dashboard]
    F --> G[Select suspected fraud transaction]
    G --> H[Structured prompt and OpenAI API]
    H --> I[Investigation report for human review]
    F --> J[CSV export and optional model evaluation]
```

## Generative AI Integration

The `src/ai_investigation.py` module uses the OpenAI Responses API with a configurable model (default `gpt-4.1-mini`). The prompt receives the selected transaction ID, amount, model probability, risk level, predicted status and decision threshold.

The report contains a transaction summary, risk assessment, available risk information, recommended investigation actions and conclusion. Prompt instructions prohibit invented transaction details and unsupported explanations of model predictions. This is an investigation assistant, not a model explainability engine or autonomous fraud decision system.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn, XGBoost |
| Optimization | GridSearchCV, threshold optimization |
| Visualization | Matplotlib, Seaborn, Plotly |
| Generative AI | OpenAI API, prompt engineering |
| Web application | Streamlit |
| Model persistence | Joblib |
| Configuration | python-dotenv, Streamlit Secrets |
| Version control | Git, GitHub |

## Project Structure

```text
AI-Banking-Fraud-Detection-System/
├── data/                  # Banking transaction datasets
├── models/
│   └── fraud_model.pkl    # Pipeline, feature metadata and threshold
├── notebooks/             # Model training and evaluation notebook
├── src/
│   ├── __init__.py
│   └── ai_investigation.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Getting Started

```bash
git clone https://github.com/davidcraj309-dev/AI-Banking-Fraud-Detection-System.git
cd AI-Banking-Fraud-Detection-System
pip install -r requirements.txt
```

Ensure the saved model bundle is located at `models/fraud_model.pkl`. To retrain, update the notebook's local CSV path to your dataset location and save the final model bundle in `models/`.

Create a local `.env` file for AI report generation:

```dotenv
OPENAI_API_KEY=your_api_key
OPENAI_MODEL=gpt-4.1-mini
```

For Streamlit Cloud, use application Secrets with root-level TOML entries:

```toml
OPENAI_API_KEY = "your_api_key"
OPENAI_MODEL = "gpt-4.1-mini"
```

Never commit real API credentials or `.env` files. A valid API key, model access and available API quota are required for report generation.

```bash
streamlit run app.py
```

Upload a CSV with the required input features, optionally select a binary actual fraud label column, analyze transactions and select a flagged transaction to generate a report.

## Limitations and Future Improvements

- Evaluate the optimized threshold on an independent test set.
- Validate probability calibration and performance on representative real-world data before production use.
- Add SHAP-based explanations to distinguish model evidence from LLM summaries.
- Add automated tests, drift monitoring, secure authentication and human review workflows.
- Restrict API access and avoid sending sensitive customer data to external services.

## Disclaimer

Educational portfolio prototype intended for simulated banking transactions. Suspected fraud is not confirmed fraud. Model predictions and AI-generated reports require human verification and must not be used independently for financial decisions.

## Developer

**David Chinnappa Raj** — Aspiring Generative AI Developer

[GitHub Profile](https://github.com/davidcraj309-dev)
