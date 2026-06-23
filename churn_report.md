# Customer Churn Prediction Analysis Report

This analysis was executed programmatically on the Telecom Customer Churn dataset (`data.csv`).

## 1. Customer Churn Overview
* **Active Customers (Retained):** 5,174 (73.5%)
* **Churned Customers:** 1,869 (26.5%)
* **Total Customers:** 7,043

An annual churn rate of **26.5%** represents a significant revenue leakage for the telecom company. Since acquiring a new customer is up to 5x more expensive than retaining an existing one, targeted retention campaigns are highly recommended.

---

## 2. Key Driver Insights (EDA Summary)
* **Contract Type:** Month-to-month contracts exhibit the highest churn rates. Customers on one-year and two-year contracts are significantly more loyal.
* **Internet Service Type:** Fiber optic subscribers churn at a much higher rate compared to DSL subscribers, suggesting potential pricing, reliability, or service quality issues.
* **Tenure:** Customer attrition is heavily concentrated in the first 1-12 months. Once a customer stays beyond 24 months, their churn risk drops dramatically.

---

## 3. Model Comparisons & Performance Evaluation

We trained and evaluated four machine learning classification models. The results on the 20% test set are summarized below:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.8070 | 0.6584 | 0.5668 | 0.6092 | 0.8416 |
| Random Forest | 0.7864 | 0.6237 | 0.4920 | 0.5501 | 0.8251 |
| Gradient Boosting | 0.7991 | 0.6542 | 0.5160 | 0.5770 | 0.8426 |
| Support Vector Machine | 0.7928 | 0.6444 | 0.4893 | 0.5562 | 0.7961 |

### Winning Model: **Logistic Regression**
**Logistic Regression** was chosen as the best-suited model because it optimizes the **F1-Score (0.6092)**, balancing precision and recall. For churn forecasting, catching as many true churners as possible (Recall: 0.5668) is crucial for successful customer retention campaigns.

---

## 4. Visualizations Generated
All plots have been saved under the `plots/` folder:
- **Churn Distribution**: [plots/churn_distribution.png](plots/churn_distribution.png)
- **Churn by Contract Type**: [plots/churn_by_contract.png](plots/churn_by_contract.png)
- **Churn by Internet Service Type**: [plots/churn_by_internet.png](plots/churn_by_internet.png)
- **Tenure Distribution Density**: [plots/tenure_distribution.png](plots/tenure_distribution.png)
- **Churn by Payment Method**: [plots/churn_by_payment.png](plots/churn_by_payment.png)
- **Churn by Tech Support Status**: [plots/churn_by_support.png](plots/churn_by_support.png)
- **Churn by Senior Citizen Status**: [plots/churn_by_senior.png](plots/churn_by_senior.png)
- **Monthly Charges Boxplot**: [plots/monthly_charges_distribution.png](plots/monthly_charges_distribution.png)
- **ROC Curves Comparison**: [plots/roc_comparison.png](plots/roc_comparison.png)
- **Confusion Matrix**: [plots/confusion_matrix.png](plots/confusion_matrix.png)
- **Feature Importances**: [plots/feature_importances.png](plots/feature_importances.png)
