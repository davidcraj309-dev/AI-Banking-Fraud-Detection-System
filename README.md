# AI-Powered Banking Fraud Detection & Investigation System

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Launch%20Application-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://ai-parcel-damage-detection-cnn-f2wmqndira7af4ud3xw83r.streamlit.app/)

**[Launch Live Application](https://ai-parcel-damage-detection-cnn-f2wmqndira7af4ud3xw83r.streamlit.app/)**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-F7931E) ![GenAI](https://img.shields.io/badge/Generative%20AI-OpenAI-412991) ![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B)

An end-to-end FinTech portfolio project combining machine learning, fraud risk scoring, decision threshold optimization and Generative AI-assisted investigation to support the identification and review of suspicious banking transactions.

## Project Highlights

| Metric | Result |
|---|---:|
| Banking transactions | 10,000 |
| Input features | 18 |
| ML algorithms evaluated | 7 |
| Selected model | Logistic Regression |
| Optimized validation accuracy | 96.30% |
| Optimized validation recall | 84.00% |
| Optimized validation F1 score | 85.02% |
| Selected decision threshold | 0.40 |

## Business Problem

Banks need to identify suspicious transactions while minimizing missed fraud and unnecessary alerts. This project demonstrates how predictive machine learning can flag potentially fraudulent transactions and how an LLM can assist analysts by producing structured investigation reports.

## Key Features

- Banking transaction fraud classification and probability scoring.
- Exploratory data analysis and transaction risk visualization.
- Comparison of seven machine learning algorithms.
- Hyperparameter tuning and decision threshold optimization.
- Streamlit-based transaction analysis interface.
- OpenAI-powered investigation report generation using transaction context.
- Reusable trained model and feature metadata saved with Joblib.

## System Architecture

```mermaid
flowchart TD
    A[Banking Transaction Dataset] --> B[Data Analysis and Preprocessing]
    B --> C[Train / Validation / Test Split]
    C --> D[Train and Compare ML Models]
    D --> E[Logistic Regression Selection and Tuning]
    E --> F[Threshold Optimization]
    F --> G[Saved Model - Joblib]
    G --> H[Streamlit Application]
    H --> I[Fraud Probability and Classification]
    I --> J[OpenAI Investigation Assistant]
    J --> K[Investigation Report for Human Review]
```

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine learning | Scikit-learn, XGBoost |
| Generative AI | OpenAI API, Prompt Engineering |
| Model persistence | Joblib |
| Frontend | Streamlit |
| Development | Jupyter Notebook, Git, GitHub |

## Dataset Overview

The notebook uses 10,000 banking transactions with 20 original columns, including a transaction identifier and the target variable `fraud_flag`. Removing these two columns leaves 18 input features.

| Feature group | Examples |
|---|---|
| Transaction behavior | Amount, transfer frequency, daily transaction count, velocity score |
| Account information | Account age, average monthly balance |
| Security signals | Login attempts, device risk score, suspicious IP, authentication type |
| Transaction context | Payment channel, transaction hour, geographic distance, international flag |
| Additional signals | Anomaly score, failed transactions, session duration, card-present flag |

Target: `0` = Legitimate, `1` = Fraud.

## Machine Learning Workflow

1. Load and inspect the dataset; check missing values and duplicates.
2. Explore fraud distribution, transaction amounts, payment channels and correlations.
3. Remove transaction ID and separate features from the target.
4. Split the dataset using stratified sampling: 80% training, 10% validation and 10% testing.
5. Apply one-hot encoding, align feature columns and standardize inputs where required.
6. Train and compare classification algorithms.
7. Tune the selected Logistic Regression model.
8. Evaluate performance and optimize the classification threshold on validation data.
9. Save the final model, threshold and feature information using Joblib.

## Models Evaluated

- Logistic Regression
- Decision Tree
- Random Forest
- K-Nearest Neighbors (KNN)
- Gradient Boosting
- Support Vector Machine (SVM)
- XGBoost

**Final selected model: Logistic Regression.**

## Model Performance

### Threshold Optimization — Validation Set

| Metric | Default (0.50) | Optimized (0.40) |
|---|---:|---:|
| Accuracy | 96.00% | 96.30% |
| Precision | 88.99% | 86.07% |
| Recall | 77.60% | 84.00% |
| F1 score | 82.91% | 85.02% |
| Detected fraud | 97 | 105 |
| Missed fraud | 28 | 20 |
| False alerts | 12 | 17 |
| Total errors | 40 | 37 |

Lowering the threshold from 0.50 to 0.40 reduced missed fraud cases by **28.57%** on the validation set, with five additional false alerts. The threshold was selected by maximizing validation F1 score.

### Held-out Test Results — Default Model Decision

| Metric | Result |
|---|---:|
| Accuracy | 94.70% |
| Fraud precision | 79.51% |
| Fraud recall | 77.60% |
| Fraud F1 score | 78.54% |

| Actual / Predicted | Legitimate | Fraud |
|---|---:|---:|
| Legitimate | 850 | 25 |
| Fraud | 28 | 97 |

The test results above use the default model decision. Optimized-threshold results are reported separately on validation data and are not claimed as test performance.

## Generative AI Investigation Assistant

The machine learning model identifies potential fraud. The OpenAI-powered assistant uses transaction details and the model decision threshold to support investigation through structured natural-language reporting.

Example report sections:

- Transaction summary
- Risk assessment
- Available risk indicators
- Suggested investigation actions for human review

The LLM is an investigation aid, not the fraud classifier or a final decision-maker.

## Run Locally

```bash
git clone https://github.com/davidcraj309-dev/AI-Banking-Fraud-Detection-System.git
cd AI-Banking-Fraud-Detection-System
pip install -r requirements.txt
```

Configure your OpenAI API key in a local `.env` file or `.streamlit/secrets.toml`:

```toml
OPENAI_API_KEY = "your_api_key_here"
```

Never commit API keys to GitHub. Ensure the saved model is available at the path expected by the application.

```bash
streamlit run app.py
```

To retrain the model, open the training notebook and update its dataset path to your local CSV file.

## Business Value

- Prioritize potentially suspicious transactions for analyst review.
- Balance missed fraud against unnecessary investigation alerts.
- Support consistent investigation documentation.
- Demonstrate the integration of predictive ML and Generative AI in a FinTech workflow.

## Limitations and Future Enhancements

This is a portfolio prototype, not a production banking system. Results are specific to the notebook dataset. Future work includes independent dataset validation, optimized-threshold test evaluation, probability calibration, monitoring, secure API deployment and human approval workflows. Use only non-sensitive or appropriately anonymized transaction data with external AI services.

## Author

**David Raj** — Aspiring Generative AI Developer

[GitHub Profile](https://github.com/davidcraj309-dev)
