from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st
from matplotlib import pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, auc

from preprocess import load_dataset, preprocess_for_inference

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_PATH = BASE_DIR / "data" / "online_fraud_detection_Large.csv"

INPUT_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
]


@st.cache_data
def load_transactions() -> pd.DataFrame:
    return load_dataset(DATA_PATH)


@st.cache_resource
def load_random_forest_model():
    return joblib.load(MODELS_DIR / "random_forest.pkl")


@st.cache_resource
def load_xgboost_model():
    return joblib.load(MODELS_DIR / "xgboost_model.pkl")


@st.cache_resource
def load_scaler():
    return joblib.load(MODELS_DIR / "scaler.pkl")


@st.cache_data
def load_feature_columns() -> list[str]:
    payload = json.loads((MODELS_DIR / "feature_columns.json").read_text(encoding="utf-8"))
    return payload["feature_columns"]


@st.cache_data
def load_evaluation_payload() -> dict:
    return json.loads((MODELS_DIR / "evaluation_dataset.json").read_text(encoding="utf-8"))


def get_label_from_probability(probability: float) -> str:
    return "Fraud" if probability >= 0.5 else "Legit"


def predict_random_forest(rf_model, rf_features_scaled: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rf_pred = rf_model.predict(rf_features_scaled)
    rf_prob = rf_model.predict_proba(rf_features_scaled)[:, 1]
    return rf_pred, rf_prob


def predict_xgboost(xgb_model, xgb_features_scaled: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xgb_pred = xgb_model.predict(xgb_features_scaled)
    xgb_prob = xgb_model.predict_proba(xgb_features_scaled)[:, 1]
    return xgb_pred, xgb_prob


def build_gauge_chart(title: str, probability: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=float(probability * 100.0),
            title={"text": title},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#1f77b4"},
                "steps": [
                    {"range": [0, 50], "color": "#c6efce"},
                    {"range": [50, 100], "color": "#ffc7ce"},
                ],
            },
        )
    )
    fig.update_layout(height=280, margin=dict(l=10, r=10, t=60, b=10))
    return fig


def style_fraud_rows(df: pd.DataFrame, prediction_column: str):
    def _highlight(row):
        flagged = row[prediction_column] == "Fraud"
        color = "background-color: #f8d7da" if flagged else ""
        return [color] * len(row)

    return df.style.apply(_highlight, axis=1)


def render_home_page(home_df: pd.DataFrame) -> None:
    st.subheader("Overview Dashboard")
    total_txn = int(home_df.shape[0])
    fraud_count = int(home_df["isFraud"].sum())
    fraud_rate = float((fraud_count / total_txn) * 100.0) if total_txn else 0.0
    avg_amount = float(home_df["amount"].mean()) if total_txn else 0.0

    card1, card2, card3, card4 = st.columns(4)
    card1.metric("Total Transactions", f"{total_txn:,}")
    card2.metric("Fraud Transactions", f"{fraud_count:,}")
    card3.metric("Fraud Rate", f"{fraud_rate:.2f}%")
    card4.metric("Avg Amount", f"{avg_amount:,.2f}")

    pie_df = pd.DataFrame(
        {"Class": ["Legit", "Fraud"], "Count": [total_txn - fraud_count, fraud_count]}
    )
    pie_chart = px.pie(pie_df, values="Count", names="Class", title="Fraud vs Legit")
    st.plotly_chart(pie_chart, use_container_width=True)

    bar_df = home_df.groupby("type")["isFraud"].sum().reset_index(name="fraud_count")
    bar_chart = px.bar(bar_df, x="type", y="fraud_count", title="Fraud Count by Transaction Type")
    st.plotly_chart(bar_chart, use_container_width=True)

    corr_df = home_df.copy()
    corr_df["errorBalanceOrig"] = (
        corr_df["oldbalanceOrg"] + corr_df["amount"] - corr_df["newbalanceOrig"]
    )
    corr_df["errorBalanceDest"] = (
        corr_df["oldbalanceDest"] - corr_df["amount"] - corr_df["newbalanceDest"]
    )
    numeric_cols = corr_df.select_dtypes(include=["number"]).columns
    corr_matrix = corr_df[numeric_cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(corr_matrix, cmap="coolwarm", ax=ax)
    ax.set_title("Correlation Heatmap")
    st.pyplot(fig, use_container_width=True)


def render_eda_page(eda_df: pd.DataFrame) -> None:
    st.subheader("Exploratory Data Analysis")
    
    eda_df_viz = eda_df.copy()
    eda_df_viz["Class"] = eda_df_viz["isFraud"].map({0: "Legit", 1: "Fraud"})

    fraud_df = eda_df_viz[eda_df_viz["isFraud"] == 1]
    total_fraud = int(fraud_df.shape[0])
    max_fraud_amount = float(fraud_df["amount"].max()) if not fraud_df.empty else 0.0
    most_common_type = fraud_df["type"].mode()[0] if not fraud_df.empty else "N/A"
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Fraud Cases", f"{total_fraud:,}")
    col2.metric("Max Fraud Amount", f"${max_fraud_amount:,.2f}")
    col3.metric("Most Exploited Type", str(most_common_type))
    
    st.markdown("---")
    tab1, tab2 = st.tabs(["Overview & Top Frauds", "Fraud Analysis Patterns"])
    
    with tab1:
        st.markdown("### Top Largest Fraudulent Transactions")
        if not fraud_df.empty:
            top_fraud = fraud_df.nlargest(10, "amount")[
                ["step", "type", "amount", "nameOrig", "newbalanceOrig", "nameDest"]
            ]
            st.dataframe(top_fraud, use_container_width=True, hide_index=True)
        else:
            st.info("No fraudulent transactions found in this dataset.")
            
    with tab2:
        colA, colB = st.columns(2)
        with colA:
            st.markdown("### Amount Distribution (Histogram)")
            hist_fig = px.histogram(
                eda_df_viz, 
                x="amount", 
                color="Class", 
                nbins=30,
                barmode="overlay",
                title="Transaction Amounts by Class"
            )
            st.plotly_chart(hist_fig, use_container_width=True)
            
        with colB:
            st.markdown("### Account Emptying (Scatter)")
            # Sample to prevent rendering too many points and crashing browser
            sample_df = eda_df_viz.sample(min(5000, len(eda_df_viz)))
            scatter_fig = px.scatter(
                sample_df,
                x="amount",
                y="newbalanceOrig",
                color="Class",
                title="Amount vs. New Origin Balance",
                labels={"amount": "Transaction Amount", "newbalanceOrig": "New Origin Balance"},
                opacity=0.7
            )
            st.plotly_chart(scatter_fig, use_container_width=True)


def render_model_evaluation_page(rf_model, xgb_model, feature_columns: list[str], eval_payload: dict) -> None:
    st.subheader("Model Evaluation")
    eval_y_true = np.array(eval_payload["y_test"])

    rf_predictions = np.array(eval_payload["rf_predictions"])
    rf_probabilities = np.array(eval_payload["rf_probabilities"])
    xgb_predictions = np.array(eval_payload["xgb_predictions"])
    xgb_probabilities = np.array(eval_payload["xgb_probabilities"])

    left_col, right_col = st.columns(2)

    with left_col:
        st.markdown("### Random Forest")
        rf_cm = confusion_matrix(eval_y_true, rf_predictions)
        rf_cm_fig = px.imshow(rf_cm, text_auto=True, title="RF Confusion Matrix")
        st.plotly_chart(rf_cm_fig, use_container_width=True)

        rf_fpr, rf_tpr, _ = roc_curve(eval_y_true, rf_probabilities)
        rf_auc_value = auc(rf_fpr, rf_tpr)
        rf_roc_fig = go.Figure()
        rf_roc_fig.add_trace(go.Scatter(x=rf_fpr, y=rf_tpr, mode="lines", name=f"RF ROC AUC={rf_auc_value:.3f}"))
        rf_roc_fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Baseline"))
        rf_roc_fig.update_layout(title="RF ROC Curve", xaxis_title="FPR", yaxis_title="TPR")
        st.plotly_chart(rf_roc_fig, use_container_width=True)

        rf_importance_df = pd.DataFrame(
            {"feature": feature_columns, "importance": rf_model.feature_importances_}
        ).sort_values("importance", ascending=False).head(15)
        rf_imp_fig = px.bar(rf_importance_df, x="importance", y="feature", orientation="h", title="RF Feature Importance")
        st.plotly_chart(rf_imp_fig, use_container_width=True)

    with right_col:
        st.markdown("### XGBoost")
        xgb_cm = confusion_matrix(eval_y_true, xgb_predictions)
        xgb_cm_fig = px.imshow(xgb_cm, text_auto=True, title="XGB Confusion Matrix")
        st.plotly_chart(xgb_cm_fig, use_container_width=True)

        xgb_fpr, xgb_tpr, _ = roc_curve(eval_y_true, xgb_probabilities)
        xgb_auc_value = auc(xgb_fpr, xgb_tpr)
        xgb_roc_fig = go.Figure()
        xgb_roc_fig.add_trace(
            go.Scatter(x=xgb_fpr, y=xgb_tpr, mode="lines", name=f"XGB ROC AUC={xgb_auc_value:.3f}")
        )
        xgb_roc_fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Baseline"))
        xgb_roc_fig.update_layout(title="XGB ROC Curve", xaxis_title="FPR", yaxis_title="TPR")
        st.plotly_chart(xgb_roc_fig, use_container_width=True)

        xgb_importance_df = pd.DataFrame(
            {"feature": feature_columns, "importance": xgb_model.feature_importances_}
        ).sort_values("importance", ascending=False).head(15)
        xgb_imp_fig = px.bar(
            xgb_importance_df, x="importance", y="feature", orientation="h", title="XGB Feature Importance"
        )
        st.plotly_chart(xgb_imp_fig, use_container_width=True)

    rf_metrics_payload = json.loads((MODELS_DIR / "rf_metrics.json").read_text(encoding="utf-8"))
    xgb_metrics_payload = json.loads((MODELS_DIR / "xgb_metrics.json").read_text(encoding="utf-8"))
    comparison_df = pd.DataFrame(
        {
            "Metric": ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
            "RandomForest": [
                rf_metrics_payload["accuracy"],
                rf_metrics_payload["precision"],
                rf_metrics_payload["recall"],
                rf_metrics_payload["f1"],
                rf_metrics_payload["roc_auc"],
            ],
            "XGBoost": [
                xgb_metrics_payload["accuracy"],
                xgb_metrics_payload["precision"],
                xgb_metrics_payload["recall"],
                xgb_metrics_payload["f1"],
                xgb_metrics_payload["roc_auc"],
            ],
        }
    )
    st.markdown("### Side-by-Side Metrics Comparison")
    st.dataframe(comparison_df, use_container_width=True)


def render_single_prediction_page(rf_model, xgb_model, scaler, feature_columns: list[str]) -> None:
    st.subheader("Single Prediction")
    with st.form("single_prediction_form"):
        input_step = st.number_input("Step", min_value=0, value=1)
        input_type = st.selectbox("Type", ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"])
        input_amount = st.number_input("Amount", min_value=0.0, value=1000.0)
        input_name_orig = st.text_input("nameOrig", value="C1231006815")
        input_old_org = st.number_input("oldbalanceOrg", min_value=0.0, value=10000.0)
        input_new_org = st.number_input("newbalanceOrig", min_value=0.0, value=9000.0)
        input_name_dest = st.text_input("nameDest", value="C1666544295")
        input_old_dest = st.number_input("oldbalanceDest", min_value=0.0, value=1000.0)
        input_new_dest = st.number_input("newbalanceDest", min_value=0.0, value=2000.0)
        submitted = st.form_submit_button("Predict")

    if submitted:
        single_input_df = pd.DataFrame(
            [
                {
                    "step": input_step,
                    "type": input_type,
                    "amount": input_amount,
                    "nameOrig": input_name_orig,
                    "oldbalanceOrg": input_old_org,
                    "newbalanceOrig": input_new_org,
                    "nameDest": input_name_dest,
                    "oldbalanceDest": input_old_dest,
                    "newbalanceDest": input_new_dest,
                    "isFraud": 0,
                }
            ]
        )
        _, transformed_scaled = preprocess_for_inference(single_input_df, scaler, feature_columns)

        rf_single_pred, rf_single_prob = predict_random_forest(rf_model, transformed_scaled)
        xgb_single_pred, xgb_single_prob = predict_xgboost(xgb_model, transformed_scaled)

        left_col, right_col = st.columns(2)
        with left_col:
            st.markdown("### Random Forest Result")
            st.metric("Prediction", get_label_from_probability(float(rf_single_prob[0])))
            st.metric("Fraud Probability", f"{float(rf_single_prob[0]) * 100:.2f}%")
            st.plotly_chart(build_gauge_chart("RF Fraud Risk", float(rf_single_prob[0])), use_container_width=True)

        with right_col:
            st.markdown("### XGBoost Result")
            st.metric("Prediction", get_label_from_probability(float(xgb_single_prob[0])))
            st.metric("Fraud Probability", f"{float(xgb_single_prob[0]) * 100:.2f}%")
            st.plotly_chart(build_gauge_chart("XGB Fraud Risk", float(xgb_single_prob[0])), use_container_width=True)


def render_batch_prediction_page(rf_model, xgb_model, scaler, feature_columns: list[str]) -> None:
    st.subheader("Batch Prediction")
    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
    if uploaded_file is None:
        st.info("Upload a CSV to run batch inference.")
        return

    batch_df = pd.read_csv(uploaded_file)
    missing_cols = [column for column in INPUT_COLUMNS if column not in batch_df.columns]
    if missing_cols:
        st.error(f"Missing required columns in uploaded file: {missing_cols}")
        return

    _, batch_scaled = preprocess_for_inference(batch_df[INPUT_COLUMNS], scaler, feature_columns)

    rf_batch_pred, rf_batch_prob = predict_random_forest(rf_model, batch_scaled)
    xgb_batch_pred, xgb_batch_prob = predict_xgboost(xgb_model, batch_scaled)

    rf_results_df = batch_df.copy()
    rf_results_df["rf_prediction"] = np.where(rf_batch_pred == 1, "Fraud", "Legit")
    rf_results_df["rf_fraud_probability"] = rf_batch_prob

    xgb_results_df = batch_df.copy()
    xgb_results_df["xgb_prediction"] = np.where(xgb_batch_pred == 1, "Fraud", "Legit")
    xgb_results_df["xgb_fraud_probability"] = xgb_batch_prob

    st.markdown("### Random Forest Batch Results")
    st.dataframe(style_fraud_rows(rf_results_df, "rf_prediction"), use_container_width=True)
    st.download_button(
        "Download RF Results",
        rf_results_df.to_csv(index=False).encode("utf-8"),
        file_name="random_forest_batch_predictions.csv",
        mime="text/csv",
    )

    st.markdown("### XGBoost Batch Results")
    st.dataframe(style_fraud_rows(xgb_results_df, "xgb_prediction"), use_container_width=True)
    st.download_button(
        "Download XGB Results",
        xgb_results_df.to_csv(index=False).encode("utf-8"),
        file_name="xgboost_batch_predictions.csv",
        mime="text/csv",
    )


def main() -> None:
    st.set_page_config(page_title="Financial Fraud Detection", layout="wide")
    st.title("Financial Fraud Detection System")
    if not DATA_PATH.exists():
        st.error("Dataset not found. Run train.py first or place online_fraud_detection_Large.csv in data folder.")
        return

    required_artifacts = [
        MODELS_DIR / "random_forest.pkl",
        MODELS_DIR / "xgboost_model.pkl",
        MODELS_DIR / "scaler.pkl",
        MODELS_DIR / "feature_columns.json",
        MODELS_DIR / "evaluation_dataset.json",
        MODELS_DIR / "rf_metrics.json",
        MODELS_DIR / "xgb_metrics.json",
    ]
    missing_artifacts = [str(path.name) for path in required_artifacts if not path.exists()]
    if missing_artifacts:
        st.warning(
            f"Missing model artifacts: {missing_artifacts}. Run `python train.py` from fraud_detection directory."
        )
        return

    app_df = load_transactions()
    rf_model = load_random_forest_model()
    xgb_model = load_xgboost_model()
    scaler = load_scaler()
    feature_columns = load_feature_columns()
    eval_payload = load_evaluation_payload()

    page = st.sidebar.radio(
        "Navigate",
        ["Home", "EDA", "Model Evaluation", "Single Prediction", "Batch Prediction"],
    )

    if page == "Home":
        render_home_page(app_df)
    elif page == "EDA":
        render_eda_page(app_df)
    elif page == "Model Evaluation":
        render_model_evaluation_page(rf_model, xgb_model, feature_columns, eval_payload)
    elif page == "Single Prediction":
        render_single_prediction_page(rf_model, xgb_model, scaler, feature_columns)
    elif page == "Batch Prediction":
        render_batch_prediction_page(rf_model, xgb_model, scaler, feature_columns)


if __name__ == "__main__":
    main()
