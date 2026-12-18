
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import plotly.express as px

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

from src.ai_investigation import generate_investigation_report


# 1. Page Configuration

st.set_page_config(
    page_title="AI Banking Fraud Detection",
    page_icon="🏦",
    layout="wide"
)

st.title(
    "AI-Powered Banking Fraud Detection and Investigation System"
)

st.caption("Using Machine Learning and Generative AI")


# 2. Load Trained Model

@st.cache_resource
def load_model():
    model_path = Path(__file__).resolve().parent / "models" / "fraud_model.pkl"
    return joblib.load(model_path)


saved = load_model()

model = saved["model"]
columns = saved["columns"]
threshold = saved["threshold"]
features = saved["sample_data"].columns.tolist()
categories = saved.get("categories", {})


# 3. Fraud Risk Categorization

def risk_level(probability):

    if probability >= max(0.80, threshold):
        return "High Risk"

    elif probability >= threshold:
        return "Medium Risk"

    else:
        return "Low Risk"


# 4. Initialize Session State

if "history" not in st.session_state:
    st.session_state.history = pd.DataFrame()

if "evaluation" not in st.session_state:
    st.session_state.evaluation = None


# 5. Create Navigation Tabs

dashboard, bulk, evaluation = st.tabs([
    "Monitoring Dashboard",
    "Bulk Prediction",
    "Model Evaluation"
])


# 6. Bulk Transaction Prediction

with bulk:

    st.subheader("Upload Banking Transactions")

    st.caption(
        f"Model Decision Threshold: {threshold:.2%}"
    )

    uploaded_file = st.file_uploader(
        "Upload CSV File",
        type="csv"
    )

    if uploaded_file is not None:

        try:

            data = pd.read_csv(uploaded_file)

            st.write("Dataset Preview")
            st.dataframe(data.head())

            st.write("Total Transactions:", len(data))

            # Optional Actual Fraud Column

            target_column = st.selectbox(
                "Actual Fraud Status Column (Optional)",
                ["None"] + data.columns.tolist()
            )

            if st.button("Analyze All Transactions"):

                # Clear Previous Results

                st.session_state.history = pd.DataFrame()
                st.session_state.evaluation = None
                st.session_state.pop("report", None)

                # Validate Required Columns

                missing_columns = [
                    col for col in features
                    if col not in data.columns
                ]

                if missing_columns:
                    raise ValueError(
                        f"Missing columns: {missing_columns}"
                    )

                # Select Required Input Features

                X = data[features].copy()

                # Prevent Target Leakage

                if target_column in features:
                    raise ValueError(
                        "The actual fraud target column must not "
                        "be included in the model input features."
                    )

                # Validate Missing Values

                if X.empty or X.isna().any().any():
                    raise ValueError(
                        "Empty dataset or missing values detected."
                    )

                # Validate Categorical Values

                for col, values in categories.items():

                    if col not in X.columns:
                        raise ValueError(
                            f"Missing categorical column: {col}"
                        )

                    if not X[col].isin(values).all():
                        raise ValueError(
                            f"Unknown category detected in {col}"
                        )

                    X[col] = pd.Categorical(
                        X[col],
                        categories=values
                    )

                # Convert Categorical Data

                encoded = pd.get_dummies(
                    X,
                    dtype=int
                )

                # Check Unexpected Encoded Columns

                unexpected_columns = [
                    col for col in encoded.columns
                    if col not in columns
                ]

                if unexpected_columns:
                    raise ValueError(
                        f"Unexpected features: {unexpected_columns}"
                    )

                # Match Training Columns

                encoded = encoded.reindex(
                    columns=columns,
                    fill_value=0
                )

                # Validate Numerical Input

                encoded = encoded.apply(
                    pd.to_numeric,
                    errors="raise"
                )

                if not np.isfinite(encoded.to_numpy()).all():
                    raise ValueError(
                        "Invalid numerical values detected."
                    )

                # Predict Fraud Probability

                fraud_index = list(model.classes_).index(1)

                probability = model.predict_proba(
                    encoded
                )[:, fraud_index]

                # Apply Optimized Decision Threshold

                predicted = np.where(
                    probability >= threshold,
                    1,
                    0
                )

                # Create Prediction Results

                results = data[features].copy()

                results["Fraud Probability"] = probability

                results["Predicted Fraud"] = predicted

                results["Status"] = np.where(
                    predicted == 1,
                    "Suspected Fraud",
                    "Legitimate"
                )

                # Categorize Fraud Risk

                results["Risk Level"] = results[
                    "Fraud Probability"
                ].apply(risk_level)

                # Create Transaction IDs

                if "transaction_id" in data.columns:

                    results["Transaction ID"] = (
                        data["transaction_id"].astype(str)
                    )

                else:

                    results["Transaction ID"] = [
                        f"TXN{i+1:04d}"
                        for i in range(len(results))
                    ]

                # Ensure Unique Transaction IDs

                if results["Transaction ID"].duplicated().any():

                    results["Transaction ID"] = [
                        f"TXN{i+1:04d}"
                        for i in range(len(results))
                    ]

                # Optional Model Evaluation

                if target_column != "None":

                    actual = pd.to_numeric(
                        data[target_column],
                        errors="raise"
                    )

                    if not actual.isin([0, 1]).all():
                        raise ValueError(
                            "Actual fraud labels must contain "
                            "only 0 and 1."
                        )

                    actual = actual.astype(int)

                    results["Actual Fraud"] = actual

                    results["Prediction Result"] = np.where(
                        actual == predicted,
                        "Correct",
                        "Incorrect"
                    )

                    # Calculate Confusion Matrix

                    tn, fp, fn, tp = confusion_matrix(
                        actual,
                        predicted,
                        labels=[0, 1]
                    ).ravel()

                    # Store Evaluation Metrics

                    metrics = {
                        "Accuracy": accuracy_score(
                            actual, predicted
                        ),

                        "Precision": precision_score(
                            actual, predicted,
                            zero_division=0
                        ),

                        "Recall": recall_score(
                            actual, predicted,
                            zero_division=0
                        ),

                        "F1 Score": f1_score(
                            actual, predicted,
                            zero_division=0
                        ),

                        "True Negative": int(tn),
                        "False Positive": int(fp),
                        "False Negative": int(fn),
                        "True Positive": int(tp)
                    }

                    # ROC-AUC and Average Precision

                    if actual.nunique() == 2:

                        metrics["ROC-AUC"] = roc_auc_score(
                            actual,
                            probability
                        )

                        metrics["Average Precision"] = (
                            average_precision_score(
                                actual,
                                probability
                            )
                        )

                    st.session_state.evaluation = metrics

                # Store Prediction Results

                st.session_state.history = results

                st.success(
                    "All Transactions Analyzed Successfully"
                )

        except Exception as e:

            st.error(f"Prediction failed: {e}")


# 7. Monitoring Dashboard

with dashboard:

    history = st.session_state.history

    if not history.empty:

        # Calculate Transaction Statistics

        total = len(history)

        fraud = (
            history["Status"] == "Suspected Fraud"
        ).sum()

        legitimate = total - fraud

        fraud_rate = (fraud / total) * 100

        flagged_amount = history.loc[
            history["Status"] == "Suspected Fraud",
            "transaction_amount"
        ].sum()

        # Display KPI Cards

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Total Transactions",
            total,
            border=True
        )

        c2.metric(
            "Predicted Legitimate",
            legitimate,
            border=True
        )

        c3.metric(
            "Suspected Fraud",
            fraud,
            border=True
        )

        c4, c5, c6 = st.columns(3)

        c4.metric(
            "Flagged Transaction Rate",
            f"{fraud_rate:.2f}%",
            border=True
        )

        c5.metric(
            "Flagged Transaction Amount",
            f"₹ {flagged_amount:,.2f}",
            border=True
        )

        c6.metric(
            "Decision Threshold",
            f"{threshold:.2%}",
            border=True
        )


        # 8. Transaction Analytics

        st.subheader("Transaction Analytics")

        chart1, chart2 = st.columns(2)

        with chart1:

            fig = px.pie(
                names=[
                    "Legitimate",
                    "Suspected Fraud"
                ],
                values=[
                    legitimate,
                    fraud
                ],
                hole=0.6,
                color=[
                    "Legitimate",
                    "Suspected Fraud"
                ],
                color_discrete_map={
                    "Legitimate": "#22A06B",
                    "Suspected Fraud": "#FF4B4B"
                },
                title="Transaction Classification"
            )

            st.plotly_chart(fig)

        with chart2:

            risk_counts = history[
                "Risk Level"
            ].value_counts().reset_index()

            risk_counts.columns = [
                "Risk Level",
                "Transactions"
            ]

            risk_fig = px.bar(
                risk_counts,
                x="Risk Level",
                y="Transactions",
                color="Risk Level",
                color_discrete_map={
                    "Low Risk": "#22A06B",
                    "Medium Risk": "#FFA500",
                    "High Risk": "#FF4B4B"
                },
                title="Transaction Risk Distribution"
            )

            st.plotly_chart(risk_fig)


        # 9. Fraud Probability Distribution

        st.subheader("Fraud Probability Distribution")

        probability_fig = px.histogram(
            history,
            x="Fraud Probability",
            color="Status",
            nbins=20,
            color_discrete_map={
                "Legitimate": "#22A06B",
                "Suspected Fraud": "#FF4B4B"
            }
        )

        probability_fig.update_xaxes(
            tickformat=".0%"
        )

        probability_fig.add_vline(
            x=threshold,
            line_dash="dash",
            annotation_text="Decision Threshold"
        )

        st.plotly_chart(probability_fig)


        # 10. Transaction Risk Analysis

        st.subheader("Transaction Risk Analysis")

        st.caption(
            f"Model Decision Threshold: {threshold:.2%}"
        )

        filter_col, sort_col = st.columns(2)

        with filter_col:

            selected_status = st.selectbox(
                "Filter Transactions",
                [
                    "All",
                    "Legitimate",
                    "Suspected Fraud"
                ]
            )

        with sort_col:

            sort_order = st.selectbox(
                "Sort Fraud Probability",
                [
                    "Highest to Lowest",
                    "Lowest to Highest",
                    "Original Order"
                ]
            )

        filtered_data = history.copy()

        # Filter Transactions

        if selected_status != "All":

            filtered_data = filtered_data[
                filtered_data["Status"] == selected_status
            ]

        # Sort Transactions

        if sort_order == "Highest to Lowest":

            filtered_data = filtered_data.sort_values(
                by="Fraud Probability",
                ascending=False
            )

        elif sort_order == "Lowest to Highest":

            filtered_data = filtered_data.sort_values(
                by="Fraud Probability",
                ascending=True
            )

        st.write(
            "Displayed Transactions:",
            len(filtered_data)
        )

        # Select Display Columns

        display_columns = [
            "Transaction ID",
            "transaction_amount",
            "Fraud Probability",
            "Risk Level",
            "Status"
        ]

        if "Actual Fraud" in filtered_data.columns:

            display_columns.extend([
                "Actual Fraud",
                "Predicted Fraud",
                "Prediction Result"
            ])

        # Display Transaction History

        st.dataframe(
            filtered_data[display_columns],

            column_config={

                "transaction_amount":
                    st.column_config.NumberColumn(
                        "Transaction Amount",
                        format="₹ %.2f"
                    ),

                "Fraud Probability":
                    st.column_config.ProgressColumn(
                        "Fraud Probability",
                        format="percent",
                        min_value=0,
                        max_value=1
                    )
            },

            hide_index=True
        )


        # 11. Download Prediction Results

        st.download_button(
            label="Download Prediction Results",
            data=history.to_csv(index=False),
            file_name="fraud_predictions.csv",
            mime="text/csv"
        )


        # 12. OpenAI Investigation Report

        st.divider()

        st.subheader("AI Investigation Report")

        suspicious = history[
            history["Status"] == "Suspected Fraud"
        ]

        if not suspicious.empty:

            selected = st.selectbox(
                "Select Suspicious Transaction",
                suspicious["Transaction ID"].tolist()
            )

            if st.button("Generate AI Investigation Report"):

                transaction = suspicious[
                    suspicious["Transaction ID"] == selected
                ].iloc[0]

                # Prepare Transaction Information

                report_data = {

                    "Transaction ID":
                        transaction["Transaction ID"],

                    "Amount":
                        transaction["transaction_amount"],

                    "Fraud Probability":
                        f"{transaction['Fraud Probability']:.2%}",

                    "Risk Level":
                        transaction["Risk Level"],

                    "Status":
                        transaction["Status"]
                }

                try:

                    with st.spinner("Generating Report..."):

                        report_text = (
                            generate_investigation_report(
                                report_data,
                                threshold
                            )
                        )

                    st.session_state.report = {
                        "id": selected,
                        "text": report_text
                    }

                except ValueError as e:
                    st.session_state.pop("report", None)
                    st.error(f"Configuration error: {e}")

                except Exception as e:
                    st.session_state.pop("report", None)
                    error_type = type(e).__name__
                    st.error(f"Report generation failed: {error_type}")
                    print(f"Investigation error: {error_type}")

            # Display Generated Report

            report = st.session_state.get("report")

            if report and report["id"] == selected:

                st.markdown(report["text"])

                st.download_button(
                    label="Download Investigation Report",
                    data=report["text"],
                    file_name="investigation_report.txt",
                    mime="text/plain"
                )

        else:

            st.info(
                "No suspicious transactions found."
            )

    else:

        st.info(
            "Upload a CSV file in Bulk Prediction."
        )


# 13. Model Evaluation

with evaluation:

    st.subheader("Model Performance Evaluation")

    metrics = st.session_state.evaluation

    if metrics is not None:

        st.caption(
            "Performance calculated using the actual "
            "labels in the uploaded CSV."
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Accuracy",
            f"{metrics['Accuracy']:.2%}",
            border=True
        )

        c2.metric(
            "Precision",
            f"{metrics['Precision']:.2%}",
            border=True
        )

        c3.metric(
            "Recall",
            f"{metrics['Recall']:.2%}",
            border=True
        )

        c4.metric(
            "F1 Score",
            f"{metrics['F1 Score']:.2%}",
            border=True
        )

        # Additional Evaluation Metrics

        if "ROC-AUC" in metrics:

            c5, c6 = st.columns(2)

            c5.metric(
                "ROC-AUC",
                f"{metrics['ROC-AUC']:.4f}",
                border=True
            )

            c6.metric(
                "Average Precision",
                f"{metrics['Average Precision']:.4f}",
                border=True
            )

        # Confusion Matrix

        st.subheader("Confusion Matrix")

        tn = metrics["True Negative"]
        fp = metrics["False Positive"]
        fn = metrics["False Negative"]
        tp = metrics["True Positive"]

        cm = [
            [tn, fp],
            [fn, tp]
        ]

        cm_fig = px.imshow(
            cm,
            text_auto=True,
            x=["Legitimate", "Fraud"],
            y=["Legitimate", "Fraud"],
            labels={
                "x": "Predicted Status",
                "y": "Actual Status",
                "color": "Transactions"
            },
            color_continuous_scale="Blues"
        )

        st.plotly_chart(cm_fig)

        # Fraud Detection Statistics

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Detected Fraud",
            tp,
            border=True
        )

        c2.metric(
            "Missed Fraud",
            fn,
            border=True
        )

        c3.metric(
            "False Alerts",
            fp,
            border=True
        )

        c4.metric(
            "Total Errors",
            fp + fn,
            border=True
        )

        # Actual vs Predicted Results

        st.subheader("Actual vs Predicted Results")

        st.dataframe(
            st.session_state.history[[
                "Transaction ID",
                "Actual Fraud",
                "Predicted Fraud",
                "Fraud Probability",
                "Prediction Result"
            ]],
            hide_index=True
        )

        # Missed Fraud Transactions

        st.subheader("Missed Fraud Transactions")

        missed_fraud = st.session_state.history[
            (st.session_state.history["Actual Fraud"] == 1) &
            (st.session_state.history["Predicted Fraud"] == 0)
        ]

        st.write(
            "Total Missed Fraud:",
            len(missed_fraud)
        )

        st.dataframe(
            missed_fraud,
            hide_index=True
        )

    else:

        st.info(
            "Upload a CSV containing actual fraud labels "
            "and select the target column to evaluate "
            "model performance."
        )


# 14. Footer

st.divider()

st.caption(
    "Machine Learning + Generative AI | Portfolio Prototype"
)
