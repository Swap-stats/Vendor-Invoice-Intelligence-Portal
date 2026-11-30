
# 📦 Vendor Invoice Intelligence Portal
### AI-Driven Freight Cost Prediction & Invoice Risk Flagging

## 📌 Project Overview

The **Vendor Invoice Intelligence Portal** is a machine learning-powered application designed to improve vendor invoice management through predictive analytics and automated risk detection.

The system leverages machine learning algorithms to predict freight costs and identify potentially abnormal invoices that require manual verification.

It aims to reduce financial leakage, minimize manual workload, improve invoice processing efficiency, and support better financial decision-making.

## 🎯 Project Objectives

- Predict freight costs based on invoice quantity and invoice amount.
- Identify potentially risky or abnormal vendor invoices.
- Automate invoice flagging for manual approval.
- Reduce financial discrepancies and unnecessary operational costs.
- Improve efficiency in vendor invoice verification.

## 🚀 Key Features

### 1. Freight Cost Prediction 🚚

- Predicts estimated freight costs using machine learning.
- Uses invoice quantity and invoice dollar amount as input features.
- Helps organizations forecast transportation expenses.
- Supports vendor cost analysis and budgeting.

### 2. Invoice Risk Flagging 🚨

- Identifies potentially abnormal vendor invoices.
- Uses invoice and purchasing-related features for risk assessment.
- Classifies invoices into two categories:
  - **0 – Normal Invoice**
  - **1 – Risky Invoice**
- Provides estimated risk probability.
- Helps identify invoices requiring manual approval.

### 3. Interactive Streamlit Dashboard 📊

- User-friendly web interface.
- Separate modules for freight prediction and invoice risk flagging.
- Real-time predictions based on user inputs.
- Displays prediction results and risk probability.

## 🧠 Machine Learning Models

The project uses the following algorithms:

| Model | Application |
|---|---|
| Linear Regression | Freight Cost Prediction |
| Decision Tree Regressor | Freight Cost Prediction |
| Random Forest Regressor | Freight Cost Prediction |
| Logistic Regression | Invoice Risk Classification |
| Decision Tree Classifier | Invoice Risk Classification |
| Random Forest Classifier | Invoice Risk Classification |

### Model Optimization

Hyperparameter tuning is performed using **GridSearchCV** to identify suitable model parameters.

The Random Forest Classifier is optimized using:

- Number of estimators
- Maximum depth
- Minimum samples split
- Minimum samples leaf
- Splitting criterion

F1-score is used as the GridSearchCV optimization metric for invoice classification.

## 🛠️ Technology Stack

**Programming Language**
- Python

**Data Analysis**
- Pandas
- NumPy

**Machine Learning**
- Scikit-learn
- SciPy
- Joblib

**Data Visualization**
- Plotly

**Frontend / Dashboard**
- Streamlit

**Development Environment**
- Jupyter Notebook
- Visual Studio Code

## 📂 Project Structure

```text
Vendor-Invoice-Intelligence/
│
├── app.py
│
├── inference/
│   ├── __init__.py
│   ├── predict_frieght.py
│   └── predict_invoice_flag.py
│
├── models/
│   ├── random_forest_model.pkl
│   └── freight_model.pkl
│
├── training/
│   ├── train_freight.py
│   └── train_invoice_flag.py
│
├── data/
│   └── dataset.csv
│
├── notebooks/
│   └── model_development.ipynb
│
├── requirements.txt
│
└── README.md
```

## ⚙️ Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/<Swap-stats>/Vendor-Invoice-Intelligence.git
```

### Step 2: Navigate to Project Directory

```bash
cd Vendor-Invoice-Intelligence
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**

```bash
venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

Alternatively, install the required libraries:

```bash
pip install pandas numpy scikit-learn scipy joblib streamlit plotly
```

### Step 5: Run the Application

```bash
streamlit run app.py
```

The application will open in your default browser.

## 📊 Application Workflow

1. Load and preprocess vendor invoice data.
2. Perform exploratory data analysis.
3. Engineer relevant invoice and purchasing features.
4. Train machine learning models.
5. Evaluate model performance.
6. Optimize selected models using GridSearchCV.
7. Save trained models using Joblib.
8. Load trained models through inference modules.
9. Accept invoice details through the Streamlit dashboard.
10. Generate freight predictions and invoice risk classifications.

## 📈 Business Impact

- **Cost Optimization:** Helps estimate freight expenses and identify unusual costs.
- **Risk Detection:** Highlights potentially abnormal invoices for further investigation.
- **Operational Efficiency:** Reduces repetitive manual invoice screening.
- **Financial Control:** Supports better monitoring of vendor invoice discrepancies.
- **Decision Support:** Provides data-driven insights for finance teams.

## 🔮 Future Enhancements

- Integration with ERP and accounting systems.
- Automated invoice data extraction using OCR.
- Vendor-wise risk analysis and profiling.
- Historical invoice anomaly detection.
- Automated alerts for high-risk invoices.
- Invoice document upload and verification.
- Explainable AI using SHAP.
- Cloud deployment and API integration.

## ⚠️ Disclaimer

The invoice classification model identifies potentially risky invoices based on patterns learned from the available training labels. Its predictions are intended to support manual review and should not be treated as definitive evidence of fraud.

## 👨‍💻 Author

Developed as a machine learning project focused on intelligent vendor invoice management, freight cost forecasting, and financial risk assessment.

---

**Vendor Invoice Intelligence Portal**  
*Smarter Predictions. Safer Invoices. Better Financial Decisions.*
