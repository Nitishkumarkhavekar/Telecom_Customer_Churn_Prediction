# Telecom Customer Churn Prediction

![Python](https://img.shields.io/badge/Python-3776AB.svg?style=for-the-badge&logo=Python&logoColor=white)
![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=for-the-badge&logo=pandas&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikitlearn-F7931E.svg?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3F4F75.svg?style=for-the-badge&logo=Plotly&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626.svg?style=for-the-badge&logo=Jupyter&logoColor=white)

## Overview
Customer churn is defined as when customers or subscribers discontinue doing business with a firm or service.

In the highly competitive telecommunications market, customers can choose from a variety of service providers and switch providers actively. The industry experiences an annual churn rate of **15% to 25%**. 

Because retaining existing customers is significantly less expensive than acquiring new ones, predicting which customers are likely to leave allows companies to focus their retention resources on high-risk clients. The ultimate goal of this project is to model customer attrition, find key churn indicators, and establish an effective data-driven retention workflow.

---

## Objectives
1. **Status Analysis**: Determine the percentage of churned customers vs. retained customers.
2. **Feature Engineering & EDA**: Analyze characteristics and interactions across numerous channels to identify drivers of customer attrition.
3. **Machine Learning Classifier Search**: Train, evaluate, and compare classification models to identify the best suited model for predicting churn.

---

## Project Structure
```
├── data.csv                # Raw Telecom customer dataset (7,043 rows)
├── run_pipeline.py         # Automation script to preprocess, model, and compile notebook
├── churn_prediction.ipynb  # Fully annotated Jupyter Notebook for interactive execution
├── churn_report.md         # Detailed markdown report of metrics and findings
├── README.md               # Project documentation
└── plots/                  # Visualizations folder
    ├── churn_distribution.png
    ├── churn_by_contract.png
    ├── churn_by_internet.png
    ├── tenure_distribution.png
    ├── churn_by_payment.png
    ├── churn_by_support.png
    ├── churn_by_senior.png
    ├── monthly_charges_distribution.png
    ├── roc_comparison.png
    ├── confusion_matrix.png
    └── feature_importances.png
```

---

## Preprocessing & Data Cleaning
- **TotalCharges Imputation**: Coerced string spaces to NaNs and imputed missing values with the column median.
- **Label Encoding**: Mapped target column `Churn` ('Yes'/'No') to binary integer categories (1/0).
- **Categorical Columns**: Applied dummy/one-hot encoding to all categorical factors.
- **Continuous Scaling**: Scaled continuous inputs (`tenure`, `MonthlyCharges`, `TotalCharges`) using `StandardScaler` to optimize linear/distance-based algorithms (Logistic Regression, Support Vector Machine).

---

## Model Evaluation Results

Models were split into **80% training** and **20% testing** subsets, stratified to preserve the churn ratio.

| Model | Test Accuracy | Test Precision | Test Recall | Test F1-Score | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **80.70%** | **65.84%** | **56.68%** | **60.92%** | **84.16%** |
| **Gradient Boosting** | 79.91% | 65.42% | 51.60% | 57.70% | **84.26%** |
| **Support Vector Machine** | 79.28% | 64.44% | 48.93% | 55.62% | 79.61% |
| **Random Forest** | 78.64% | 62.37% | 49.20% | 55.01% | 82.51% |

### Key Business Insights
- **Month-to-month contracts** and **Fiber Optic internet services** are the most powerful predictors of customer churn.
- Customer attrition is heavily concentrated in the first **12 months** of service.
- **Logistic Regression** is the most suited model as it optimizes the **F1-Score (60.92%)** and **Recall (56.68%)**, minimizing the number of missed at-risk customers.

---

## Installation & Running

1. **Clone or navigate to the directory**:
   ```bash
   cd E:\Telecom-Customer-Churn-prediction
   ```
2. **Install required packages**:
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn openpyxl
   ```
3. **Execute pipeline to regenerate outputs**:
   ```bash
   python run_pipeline.py
   ```
4. **Open the interactive notebook**:
   ```bash
   jupyter notebook churn_prediction.ipynb
   ```

---

## Author
- **Nitishkumar Khavekar** (Rebuilt & Re-analyzed for modern analytics workflows)
