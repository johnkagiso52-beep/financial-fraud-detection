# Fraud Detection in African Mobile Money Transactions

Machine learning and explainable AI (SHAP) applied to simulated mobile money transactions.

## Overview

Fraud is rare and hard to spot in mobile money data. This project compares nine classifiers for detecting it and uses SHAP to explain the predictions of the best one.

The data comes from **PaySim**, a synthetic mobile money simulator. It is not real customer data from African providers.

| Item | Value |
|---|---|
| Transactions | 6,362,620 |
| Fraud cases | 8,213 (about 0.13%) |
| Original columns | 11 |
| Modelling sample | 16,312 rows (8,156 fraud, 8,156 legitimate) |

## Problem and objectives

Mobile money is growing quickly across Africa, and so is fraud. Many models are hard to interpret, and much research focuses on banking data. This project aims to:

- Detect mobile money fraud with machine learning.
- Address class imbalance using undersampling and SMOTE.
- Make predictions transparent with SHAP.
- Use PaySim as a stand-in for African mobile money transactions.

## Method

1. **Exploration:** class distribution, transaction types and amounts.
2. **Cleaning:** removed identifier columns, `step` and `isFlaggedFraud`, then filtered rows with irregular balance patterns (this also removed 57 fraud cases).
3. **Feature engineering:** `balanceDiffOrig`, `balanceDiffDest` and one-hot encoded transaction type.
4. **Balancing:** randomly undersampled legitimate transactions to match the fraud count.
5. **Scaling and splitting:** standardised numeric features, then made a stratified 80/20 train/test split. SMOTE is applied to the training set, which is already balanced at that point, so it adds no meaningful synthetic data.
6. **Modelling and explanation:** trained nine models, cross-validated XGBoost and analysed it with SHAP.

## Results

Scores on the **balanced** test set (3,263 transactions):

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **XGBoost** | **96.54%** | 94.28% | 99.08% | **96.62%** |
| LightGBM | 96.48% | 94.28% | 98.96% | 96.56% |
| Random Forest | 96.35% | 93.50% | 99.63% | 96.47% |
| K-Nearest Neighbours | 96.32% | 94.31% | 98.59% | 96.40% |
| AdaBoost | 95.62% | 92.66% | 99.08% | 95.76% |
| Logistic Regression | 95.59% | 92.17% | 99.63% | 95.76% |
| Linear SVC | 95.43% | 91.82% | 99.75% | 95.62% |
| Decision Tree | 95.16% | 91.26% | 99.88% | 95.37% |
| Perceptron | 91.30% | 97.87% | 84.43% | 90.65% |

XGBoost had a mean F1 of **96.67%** in 5-fold stratified cross-validation on the training data.

### Key findings

- All fraud cases in the filtered data are `TRANSFER` or `CASH_OUT` transactions.
- SHAP ranks the change in the sender's balance (`balanceDiffOrig`) as the most influential feature, followed by the recipient's balance change and the amount.

## Actionable insights

- Prioritise monitoring of `TRANSFER` and `CASH_OUT` transactions.
- Add alerts for high-value transactions.
- Include balance-change checks in existing fraud rules.
- Show SHAP explanations to analysts to help them review alerts.
- Validate XGBoost on imbalanced, real-world data before any deployment.

## Limitations

- **Real-world precision would be far lower.** The test set is 50% fraud. Applying the same error rates to the filtered data's fraud rate (about 0.19%) gives an estimated XGBoost precision of only about 3%.
- **Post-transaction information:** the balance-change features use balances known only after a transaction, so the model is not suited to blocking payments before they happen.
- **Preprocessing order:** undersampling and scaling happen before the train/test split.
- **Synthetic data:** performance on real transactions is untested.

## Future work

- Test on real transaction data from a partner financial institution.
- Build a real-time API for transaction scoring.
- Explore deep learning models for sequential patterns.

## Getting started

Open `fraud_detection.ipynb` in Jupyter Notebook. It needs Python with the libraries listed under Tools (use scikit-learn 1.3.2 and imbalanced-learn 0.12.0).

The dataset is not included in this repository. Download PaySim from [Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1), then update the `pd.read_csv()` path in the notebook to point to your copy.

## Repository structure

```
├── fraud_detection.ipynb              # Analysis and modelling
├── Fraud_Detection_Presentation.pptx  # Project presentation
└── README.md
```

## Presentation

[View the project slides](Fraud_Detection_Presentation.pptx)

## Tools

Python, Jupyter Notebook, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, imbalanced-learn, XGBoost, LightGBM, SHAP

## Author

**John Kagiso Moloantoa**

Supervised coursework submitted to Dr Silas Verkijika, Sol Plaatje University.

