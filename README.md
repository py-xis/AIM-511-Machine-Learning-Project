# 🏦 Loan Default Prediction System
**End-to-End Machine Learning Pipeline for Credit Risk Assessment**

---

## 📌 Overview

This project builds a scalable and robust machine learning pipeline to predict loan default risk using borrower financial and demographic data. The goal is to help financial institutions identify high-risk borrowers early and reduce potential credit losses.

The solution emphasizes strong data preprocessing, domain-driven feature engineering, and evaluation strategies aligned with real-world risk objectives.

---

## 🎯 Problem Statement

Loan default prediction is a classic imbalanced classification problem where default cases form a minority but have high financial impact.

**Objective:**  
Predict whether a borrower will default (`1`) or not (`0`), with a primary focus on maximizing recall for defaulters to minimize false negatives.

---

## 📊 Dataset Description

The dataset contains approximately **255,000 loan records** with **18 features**, including:

### Feature Categories
- **Financial Indicators:** Income, Loan Amount, Interest Rate, Debt-to-Income Ratio  
- **Credit History:** Credit Score, Number of Credit Lines  
- **Employment Stability:** Months Employed, Employment Type  
- **Demographics:** Age, Education, Marital Status  
- **Loan Attributes:** Loan Term, Loan Purpose, Co-signer Availability  

**Target Variable:**  
- `Default` (1 → Defaulted, 0 → Non-defaulted)

---

## 🔍 Exploratory Data Analysis (EDA)

Key observations from EDA:

- Significant **class imbalance**, with defaults constituting ~11–12% of the dataset  
- Presence of **outliers** in income, loan amount, and interest rate  
- Right-skewed distributions in several numerical features  
- Strong interactions between income, debt ratios, and loan size  

These insights guided preprocessing, feature engineering, and model evaluation decisions.

---

## 🧹 Data Preprocessing

### Outlier Handling
- Applied **IQR-based filtering** on numerical features to reduce noise and stabilize model training.

### Encoding
- One-hot encoding for nominal categorical variables  
- Ordinal encoding for education level to preserve natural ordering  
- Binary conversion for Yes/No features  

### Feature Scaling
- Standardization applied where required (KNN, SVM, MLP).

---

## 🧠 Feature Engineering

Domain-driven features were engineered to better capture borrower risk:

| Feature | Rationale |
|-------|-----------|
| Income / LoanAmount | Repayment capacity |
| CreditScore / Age | Credit maturity |
| LoanAmount × InterestRate | Overall interest burden |
| MonthsEmployed / Age | Employment stability |
| DTI × LoanAmount | Debt pressure relative to loan |

These features significantly improved the model’s ability to detect high-risk borrowers.

---

## ⚖️ Handling Class Imbalance

- Used **Stratified K-Fold Cross-Validation** to preserve class distribution across folds  
- Prioritized **Recall for the Default class** over accuracy  
- Leveraged ensemble models that naturally handle imbalanced data better  

The focus was on minimizing false negatives rather than maximizing raw accuracy.

---

## 🤖 Models Evaluated

Models evaluated using **10-fold stratified cross-validation**:

- Decision Tree  
- K-Nearest Neighbors  
- Random Forest  
- AdaBoost  
- XGBoost  
- LightGBM  
- Support Vector Classifier  
- Multi-Layer Perceptron  

---

## 🔧 Model Selection

### Final Model: XGBoost

XGBoost was selected due to:
- Strong and consistent cross-validation performance  
- Ability to model nonlinear feature interactions  
- Built-in regularization to control overfitting  
- Scalability for large tabular datasets  

Hyperparameters were optimized using **RandomizedSearchCV**.

---

## 📈 Evaluation Metrics

**Primary Metric:**  
- Recall (Default Class)

**Secondary Metrics:**  
- Accuracy  
- F1-score  

In credit risk scenarios, missing a defaulter is more costly than rejecting a safe applicant.

---

## ✅ Results Summary

- Achieved **~90% recall** for default prediction  
- Ensemble models outperformed linear baselines  
- Engineered financial ratios proved more informative than raw features  

The final model is suitable for risk screening and decision support systems.

---

## 🚀 Future Improvements

- Incorporate historical repayment behavior  
- Add temporal and behavioral features  
- Cost-sensitive learning with asymmetric loss  
- Ensemble stacking for further performance gains  
- Probability calibration for decision threshold tuning  

---

## 🛠️ Tech Stack

- **Language:** Python  
- **Libraries:**  
  - scikit-learn  
  - XGBoost  
  - LightGBM  
  - NumPy, Pandas  
  - Matplotlib, Seaborn  

---

## 📂 Repository Structure

```text
├── data/
│   ├── train.csv
│   └── test.csv
├── notebooks/
│   ├── eda.ipynb
│   └── modeling.ipynb
├── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   └── evaluate.py
├── README.md
└── requirements.txt
