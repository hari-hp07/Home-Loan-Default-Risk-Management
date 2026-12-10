# Home-Loan-Default-Risk-Management

## Datasets
Due to GitHub's file size limits, all 7 dataset files (`application_train.csv`, `bureau.csv`, `bureau_balance.csv`, `credit_card_balance.csv`, `installments_payments.csv`, `POS_CASH_balance.csv`, and `previous_application.csv`) are hosted in GitHub Releases:
* [Download All Datasets (GitHub Releases)](https://github.com/hari-hp07/Home-Loan-Default-Risk-Management/releases/tag/DATASET)
*

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/sklearn-Latest-orange.svg)
![GitHub license](https://img.shields.io/github/license/mashape/apistatus.svg)

An end-to-end Machine Learning pipeline designed to predict whether a loan applicant will default (`TARGET = 1`) or successfully repay their loan (`TARGET = 0`). Utilizing diverse, highly relational alternative datasets (including credit bureau histories, credit cards, active/closed installment payments, and POS terminal data), this project tackles severe class imbalance and data complexity to secure a highly robust, leakage-free predictive model.

---

## 📌 Table of Contents
- [Project Overview](#-project-overview)
- [Dataset Architecture](#-dataset-architecture)
- [Key Features & Engineering](#-key-features--engineering)
- [Integrated Preprocessing Pipeline](#-integrated-preprocessing-pipeline)
- [Model Performance & Evaluation](#-model-performance--evaluation)
- [System Challenges & Mitigations](#-system-challenges--mitigations)
- [Project Structure & Deployment](#-project-structure--deployment)

---

## 🔍 Project Overview

Many individuals struggle to access credit because they have minimal or no formal credit history. Home Credit utilizes alternative data (e.g., telephone patterns, transaction history, previous loan structures) to broaden financial inclusion and assess applicant repayment capacity reliably. 

Our objective is to build a reliable classifier optimized for **ROC-AUC** (Area Under the Receiver Operating Characteristic Curve) to differentiate default risks in a severely imbalanced target domain (~8% defaults).

---

## 🗄️ Dataset Architecture

The application leverages information from 7 relational datasets aggregated and joined seamlessly using the client identifier `SK_ID_CURR`:

| Source Dataset | Description | Key Features Computed |
| :--- | :--- | :--- |
| **application_train** | Primary client profile, loan amount requested, and target label. | Domain ratios (Annuity, Income, Credit) |
| **bureau** | Historical lines of credit at other financial institutions. | Active vs Closed loan counts, total exposure |
| **bureau_balance** | Monthly behavior tracking for external credits. | Monthly statuses, aggregate loan duration |
| **previous_application** | History of loans formerly requested within Home Credit. | Approval vs Refusal rates, count of prior applications |
| **POS_CASH_balance** | Monthly balance tracking on point-of-sale or cash loans. | Historical counts, mean balances |
| **credit_card_balance** | Revolving credit card utilization statistics. | Balance-to-limit draw ratios, average payment delay |
| **installments_payments** | Granular payment details for previous Home Credit contracts. | Payment delays (Scheduled vs Actual), payment deficits |

---

## 🛠️ Key Features & Engineering

To capture risk trends, custom domain-level features were constructed safely (guarding against division-by-zero errors):
- **Credit-to-Income Ratio:** $\frac{\text{AMT\_CREDIT}}{\text{AMT\_INCOME\_TOTAL}}$
- **Annuity-to-Income Ratio:** $\frac{\text{AMT\_ANNUITY}}{\text{AMT\_INCOME\_TOTAL}}$
- **Credit-to-Annuity Ratio:** $\frac{\text{AMT\_CREDIT}}{\text{AMT\_ANNUITY}}$
- **Employment Years:** $\frac{\text{DAYS\_EMPLOYED}}{-365.25}$ (with anomalous `365243` values correctly mapped to `NaN` before scaling)
- **Payment Delays & Diff:** Difference between actual and scheduled payment days, alongside unpaid amounts.

---

## ⚙️ Integrated Preprocessing Pipeline

To ensure complete isolation of validation folders and eliminate any trace of **data leakage**, we built a modular `ColumnTransformer` integrated within an overall `Pipeline` structure:
1. **Numerical Imputation & Scaling:** Median value imputation followed by robust standard scaling (`StandardScaler`).
2. **Categorical Imputation & Encoding:** Categorical features handled using one-hot encoding with an unknown category bypass handler (`handle_unknown='ignore'`).
3. **Post-Split Fit:** Fitted exclusively on training subsets, keeping test validation fully untouched.

---

## 📊 Model Performance & Evaluation

Three modeling architectures were evaluated on an $80/20$ stratified train-test split to protect class proportions:

| Model Architecture | Accuracy | Precision | Recall (Sensitivity) | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 64.2% | 13.9% | 68.2% | 23.1% | 0.753 |
| **Decision Tree** | 71.0% | 14.1% | 55.4% | 22.5% | 0.702 |
| **Tuned Random Forest** | 70.2% | 15.9% | 62.8% | 25.4% | **0.750** |

### Hyperparameter Tuning Results
Applying `RandomizedSearchCV` paired with stratified K-Fold cross-validation on our custom pipeline yielded the optimal Random Forest parameters:
- **n_estimators**: 150
- **max_depth**: 12
- **Best CV ROC-AUC Score**: **0.7328**

---

## 🧠 System Challenges & Mitigations

- **RAM Capacity Exhaustion:** The datasets easily exceed Colab runtime thresholds. We resolved this through modular, sequential feature compilation, individual CSV extraction to clean checkpoints, and systematic garbage collection (`gc.collect()`).
- **Extreme Imbalance Handling:** Traditional accuracy metrics failed here. We prioritized **ROC-AUC** and implemented algorithmic class weighting (`class_weight='balanced'`) to boost sensitivity towards defaulting profiles.

---

## 🚀 Project Structure & Deployment

```bash
├── application_features.csv            # Engineered main application dataset
├── bureau_features.csv                 # Aggregated bureau behavior
├── final_home_credit_features.csv      # Unified multi-table merged dataset
├── optimized_credit_risk_pipeline.pkl  # Serialized leakage-free scikit-learn pipeline
├── best_random_forest_model.pkl        # Serialized tuned Random Forest model
└── README.md                           # Project Documentation
How to Deploy the Model
To load and utilize the fully trained pipeline in any production context:

import joblib

# Load the unified preprocessing and classifier pipeline
model_pipeline = joblib.load('optimized_credit_risk_pipeline.pkl')

# Inference on new applications
predictions = model_pipeline.predict(X_new)
probabilities = model_pipeline.predict_proba(X_new)[:, 1]
