# Online Transaction Fraud Detection

A comprehensive machine learning-powered web application built with Streamlit to detect fraudulent online transactions. This system processes financial data, trains sophisticated models (Random Forest and XGBoost), and provides an interactive dashboard for data analysis and real-time fraud prediction.

## 🚀 How to Run Locally

Follow these steps to set up and run the project on your local machine:

1. **Clone the repository** (if you haven't already) and navigate to the project root:
   ```bash
   cd OnlineTransactionFraudDetection
   ```

2. **Create and activate a virtual environment**:
   *   **Windows**:
       ```bash
       python -m venv .venv
       .venv\Scripts\activate
       ```
   *   **Mac/Linux**:
       ```bash
       python3 -m venv .venv
       source .venv/bin/activate
       ```

3. **Install the required dependencies**:
   ```bash
   pip install -r fraud_detection/requirements.txt
   ```

4. **Prepare the dataset**:
   Ensure that the `online_fraud_detection.csv` file is placed inside the `fraud_detection/data/` directory.

5. **Train the Machine Learning Models**:
   Before running the app, you need to generate the models and necessary artifacts.
   ```bash
   cd fraud_detection
   python train.py
   ```
   *Note: This will read the dataset, train the Random Forest and XGBoost models, and save them in a new `models/` directory.*

6. **Run the Streamlit Web Application**:
   ```bash
   streamlit run app.py
   ```
   The application will open in your default web browser at `http://localhost:8501`.

---

## 📊 Dataset Attributes

The application relies on the `online_fraud_detection.csv` dataset, which contains the following columns:

*   **`step`**: Maps a unit of time in the real world. In this dataset, 1 step represents 1 hour of time.
*   **`type`**: The type of transaction mechanism used (e.g., `CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT`, `TRANSFER`).
*   **`amount`**: The total amount of the transaction in local currency.
*   **`nameOrig`**: The ID of the customer who started the transaction.
*   **`oldbalanceOrg`**: The initial balance of the origin account before the transaction.
*   **`newbalanceOrig`**: The new balance of the origin account after the transaction.
*   **`nameDest`**: The ID of the customer who is the recipient of the transaction.
*   **`oldbalanceDest`**: The initial balance of the recipient account before the transaction.
*   **`newbalanceDest`**: The new balance of the recipient account after the transaction.
*   **`isFraud`**: *(Target Variable)* Indicates whether the transaction was made by a fraudulent agent (1 = Fraud, 0 = Legit).
*   **`isFlaggedFraud`**: Indicates if the system's business rules flagged the transaction as an illegal attempt (typically for massive transfers).

---

## 🖥️ Application Pages & Functionalities

The Streamlit web application is divided into five main pages, accessible via the sidebar menu:

### 1. Home (Overview Dashboard)
Provides a high-level, at-a-glance summary of the entire dataset. 
*   **Key Metrics**: Displays the total number of transactions, total fraud count, overall fraud rate, and the average transaction amount.
*   **Visualizations**: Includes a pie chart comparing the ratio of Fraud vs. Legit transactions, a bar chart highlighting the fraud count across different transaction types, and a correlation heatmap to understand the relationships between numerical features.

### 2. Exploratory Data Analysis (EDA)
An interactive environment for deep-diving into the transaction data.
*   **Dynamic Filters**: Users can filter the dataset by Transaction Type, Amount Range, Step (Time) Range, and Fraud Class.
*   **Reactive Charts**: As filters are adjusted, the page dynamically updates three charts:
    *   **Fraud Cases by Type**: A bar chart revealing which transaction methods are most exploited.
    *   **Amount Distribution**: A box plot comparing the typical transaction amounts between legitimate and fraudulent activities.
    *   **Fraud Trend by Step/Hour**: A line chart mapping out when fraud occurs over time to spot temporal patterns.

### 3. Model Evaluation
A technical dashboard displaying the performance and accuracy of the trained Machine Learning models.
*   **Visual Metrics**: For both Random Forest and XGBoost, the page shows a Confusion Matrix, a ROC-AUC Curve, and a Feature Importance chart (indicating which dataset attributes the model relies on most).
*   **Side-by-Side Comparison**: A detailed dataframe comparing the Accuracy, Precision, Recall, F1-Score, and ROC-AUC of both models.

### 4. Single Prediction
A manual interface designed for testing individual transactions in real-time.
*   **Input Form**: Users can manually type in transaction details (Step, Type, Amount, Balances, etc.).
*   **Real-time Inference**: Upon submission, both the Random Forest and XGBoost models instantly analyze the input and return a prediction alongside a calculated "Fraud Probability" gauge chart.

### 5. Batch Prediction
A bulk processing tool for predicting multiple transactions simultaneously.
*   **File Upload**: Users can upload a CSV file containing unlabelled transaction data.
*   **Automated Processing**: The app processes the file and generates predictions using both models.
*   **Results**: Displays a styled, color-coded dataframe highlighting flagged fraudulent transactions, and provides a download button to export the detailed results back to a CSV file.
