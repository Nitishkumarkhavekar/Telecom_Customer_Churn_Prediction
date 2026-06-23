import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
import os
import json

# Set aesthetic styling
sns.set_theme(style="whitegrid")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['figure.figsize'] = (10, 6)

print("Starting Customer Churn Analysis Pipeline...")

# Create outputs directory
os.makedirs("plots", exist_ok=True)

# 1. Load Data
df = pd.read_csv("data.csv")
print(f"Dataset loaded successfully. Shape: {df.shape}")

# 2. Preprocessing
# TotalCharges has missing values represented as spaces " "
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'].str.replace(' ', '', regex=False), errors='coerce')
# Impute missing TotalCharges with median
median_tc = df['TotalCharges'].median()
df['TotalCharges'] = df['TotalCharges'].fillna(median_tc)

# Encode Target Churn to 0 and 1
df['Churn_Numeric'] = df['Churn'].map({'Yes': 1, 'No': 0})

# 3. Exploratory Data Analysis & Plots
# Chart 1: Churn Distribution Pie Chart (Blue & Red)
churn_counts = df['Churn'].value_counts()
plt.figure(figsize=(7, 7))
plt.pie(churn_counts, labels=churn_counts.index, autopct='%1.1f%%', colors=['#3498db', '#e74c3c'], startangle=90, 
        textprops={'fontsize': 14, 'weight': 'bold'}, explode=(0, 0.1))
plt.title("Customer Churn Distribution", fontsize=16, weight='bold', pad=20)
plt.tight_layout()
plt.savefig("plots/churn_distribution.png", dpi=150)
plt.close()

# Chart 2: Churn by Contract Type (Green & Orange)
plt.figure(figsize=(10, 6))
sns.countplot(data=df, x='Contract', hue='Churn', palette=['#2ecc71', '#e67e22'])
plt.title("Churn Rate by Contract Type", fontsize=14, weight='bold', pad=15)
plt.xlabel("Contract Type", fontsize=12)
plt.ylabel("Number of Customers", fontsize=12)
plt.legend(title="Churn")
plt.tight_layout()
plt.savefig("plots/churn_by_contract.png", dpi=150)
plt.close()

# Chart 3: Churn by Internet Service Type (Purple & Slate)
plt.figure(figsize=(10, 6))
sns.countplot(data=df, x='InternetService', hue='Churn', palette=['#9b59b6', '#34495e'])
plt.title("Churn Rate by Internet Service Type", fontsize=14, weight='bold', pad=15)
plt.xlabel("Internet Service Type", fontsize=12)
plt.ylabel("Number of Customers", fontsize=12)
plt.legend(title="Churn")
plt.tight_layout()
plt.savefig("plots/churn_by_internet.png", dpi=150)
plt.close()

# Chart 4: Tenure Distribution for Churned vs Retained (Teal & Rust)
plt.figure(figsize=(10, 6))
sns.kdeplot(data=df[df['Churn'] == 'No'], x='tenure', fill=True, color='#1abc9c', label='Retained (Active)', alpha=0.5)
sns.kdeplot(data=df[df['Churn'] == 'Yes'], x='tenure', fill=True, color='#d35400', label='Churned', alpha=0.5)
plt.title("Tenure Distribution by Customer Status", fontsize=14, weight='bold', pad=15)
plt.xlabel("Tenure (Months)", fontsize=12)
plt.ylabel("Density", fontsize=12)
plt.legend()
plt.tight_layout()
plt.savefig("plots/tenure_distribution.png", dpi=150)
plt.close()

# Chart 5: Churn by Payment Method (Vibrant Rainbow Palette)
plt.figure(figsize=(12, 6))
sns.countplot(data=df, x='PaymentMethod', hue='Churn', palette=['#f1c40f', '#c0392b'])
plt.title("Churn Rate by Payment Method", fontsize=14, weight='bold', pad=15)
plt.xlabel("Payment Method", fontsize=12)
plt.ylabel("Number of Customers", fontsize=12)
plt.xticks(rotation=15)
plt.legend(title="Churn")
plt.tight_layout()
plt.savefig("plots/churn_by_payment.png", dpi=150)
plt.close()

# Chart 6: Churn by Tech Support Status (Emerald & Amethyst)
plt.figure(figsize=(10, 6))
sns.countplot(data=df, x='TechSupport', hue='Churn', palette=['#27ae60', '#8e44ad'])
plt.title("Churn Rate by Tech Support Status", fontsize=14, weight='bold', pad=15)
plt.xlabel("Tech Support Status", fontsize=12)
plt.ylabel("Number of Customers", fontsize=12)
plt.legend(title="Churn")
plt.tight_layout()
plt.savefig("plots/churn_by_support.png", dpi=150)
plt.close()

# Chart 7: Churn by Senior Citizen Status (Cyan & Crimson)
plt.figure(figsize=(10, 6))
sns.countplot(data=df, x='SeniorCitizen', hue='Churn', palette=['#00c2c2', '#d63031'])
plt.title("Churn Rate by Senior Citizen Status (0 = Non-Senior, 1 = Senior)", fontsize=14, weight='bold', pad=15)
plt.xlabel("Senior Citizen Status", fontsize=12)
plt.ylabel("Number of Customers", fontsize=12)
plt.legend(title="Churn")
plt.tight_layout()
plt.savefig("plots/churn_by_senior.png", dpi=150)
plt.close()

# Chart 8: Monthly Charges Distribution (Navy & Orange Boxplot)
plt.figure(figsize=(10, 6))
sns.boxplot(data=df, x='Churn', y='MonthlyCharges', palette=['#34495e', '#e67e22'])
plt.title("Monthly Charges Distribution by Churn Status", fontsize=14, weight='bold', pad=15)
plt.xlabel("Churn Status", fontsize=12)
plt.ylabel("Monthly Charges ($)", fontsize=12)
plt.tight_layout()
plt.savefig("plots/monthly_charges_distribution.png", dpi=150)
plt.close()


# 4. Modeling & Machine Learning
# Drop useless columns for model
X = df.drop(columns=['customerID', 'Churn', 'Churn_Numeric'])
y = df['Churn_Numeric']

# One-hot encode categorical features
X_encoded = pd.get_dummies(X, drop_first=True)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42, stratify=y)

# Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Models dictionary
models = {
    "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
    "Random Forest": RandomForestClassifier(random_state=42, n_estimators=100),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "Support Vector Machine": SVC(random_state=42, probability=True)
}

results = {}

for name, model in models.items():
    print(f"Training model: {name}...")
    if name == "Random Forest" or name == "Gradient Boosting":
        # Trees don't require scaled data, but we can use scaled data anyway or raw encoded
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1]
        
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    
    results[name] = {
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-Score": f1,
        "ROC-AUC": roc_auc,
        "predictions": y_pred,
        "probabilities": y_prob
    }

# 5. Determine the best model (using F1-Score)
best_model_name = max(results, key=lambda k: results[k]["F1-Score"])
best_model_metrics = results[best_model_name]
print(f"\nBest Model identified: {best_model_name} with F1-Score: {best_model_metrics['F1-Score']:.4f}")

# Chart 5: ROC Curves Comparison
plt.figure(figsize=(10, 7))
for name, metrics in results.items():
    fpr, tpr, _ = roc_curve(y_test, metrics["probabilities"])
    plt.plot(fpr, tpr, label=f"{name} (AUC = {metrics['ROC-AUC']:.3f})", lw=2)
plt.plot([0, 1], [0, 1], 'k--', label="Random Guess (AUC = 0.500)", lw=1)
plt.title("ROC Curves Comparison", fontsize=14, weight='bold', pad=15)
plt.xlabel("False Positive Rate", fontsize=12)
plt.ylabel("True Positive Rate", fontsize=12)
plt.legend()
plt.tight_layout()
plt.savefig("plots/roc_comparison.png", dpi=150)
plt.close()

# Chart 6: Confusion Matrix for the Best Model
best_y_pred = best_model_metrics["predictions"]
cm = confusion_matrix(y_test, best_y_pred)
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, annot_kws={'fontsize': 14, 'weight': 'bold'})
plt.title(f"Confusion Matrix: {best_model_name} (Best Model)", fontsize=14, weight='bold', pad=15)
plt.xlabel("Predicted Status (0 = Active, 1 = Churned)", fontsize=12)
plt.ylabel("Actual Status (0 = Active, 1 = Churned)", fontsize=12)
plt.tight_layout()
plt.savefig("plots/confusion_matrix.png", dpi=150)
plt.close()

# Chart 7: Feature Importance for the best Tree-based Model (using Random Forest as default if it's RF/GB)
tree_model = models["Gradient Boosting" if "Gradient Boosting" in results else "Random Forest"]
if best_model_name in ["Random Forest", "Gradient Boosting"]:
    tree_model = models[best_model_name]
    
importances = tree_model.feature_importances_
features_df = pd.DataFrame({
    'Feature': X_encoded.columns,
    'Importance': importances
}).sort_values('Importance', ascending=False).head(10)

plt.figure(figsize=(10, 6))
sns.barplot(data=features_df, x='Importance', y='Feature', palette="viridis")
plt.title("Top 10 Feature Importances", fontsize=14, weight='bold', pad=15)
plt.xlabel("Importance Score", fontsize=12)
plt.ylabel("Feature", fontsize=12)
plt.tight_layout()
plt.savefig("plots/feature_importances.png", dpi=150)
plt.close()

# 6. Generate Markdown Report
report_md = f"""# Customer Churn Prediction Analysis Report

This analysis was executed programmatically on the Telecom Customer Churn dataset (`data.csv`).

## 1. Customer Churn Overview
* **Active Customers (Retained):** {churn_counts['No']:,} ({churn_counts['No']/len(df)*100:.1f}%)
* **Churned Customers:** {churn_counts['Yes']:,} ({churn_counts['Yes']/len(df)*100:.1f}%)
* **Total Customers:** {len(df):,}

An annual churn rate of **{churn_counts['Yes']/len(df)*100:.1f}%** represents a significant revenue leakage for the telecom company. Since acquiring a new customer is up to 5x more expensive than retaining an existing one, targeted retention campaigns are highly recommended.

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
"""

for name, metrics in results.items():
    report_md += f"| {name} | {metrics['Accuracy']:.4f} | {metrics['Precision']:.4f} | {metrics['Recall']:.4f} | {metrics['F1-Score']:.4f} | {metrics['ROC-AUC']:.4f} |\n"

report_md += f"""
### Winning Model: **{best_model_name}**
**{best_model_name}** was chosen as the best-suited model because it optimizes the **F1-Score ({best_model_metrics['F1-Score']:.4f})**, balancing precision and recall. For churn forecasting, catching as many true churners as possible (Recall: {best_model_metrics['Recall']:.4f}) is crucial for successful customer retention campaigns.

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
"""

with open("churn_report.md", "w") as f:
    f.write(report_md)
print("Saved churn_report.md.")

# 7. Generate churn_prediction.ipynb programmatically
ipynb_data = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Telecom Customer Churn Prediction & Analysis\n",
                "**Author:** Nitishkumar Khavekar  \n",
                "**Goal:** Build a machine learning classification pipeline to predict customer churn and identify key drivers of customer attrition."
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 1. Imports & Configuration"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import pandas as pd\n",
                "import numpy as np\n",
                "import matplotlib.pyplot as plt\n",
                "import seaborn as sns\n",
                "from sklearn.model_selection import train_test_split\n",
                "from sklearn.preprocessing import StandardScaler\n",
                "from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve\n",
                "from sklearn.linear_model import LogisticRegression\n",
                "from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier\n",
                "from sklearn.svm import SVC\n",
                "import os\n",
                "\n",
                "sns.set_theme(style=\"whitegrid\")\n",
                "plt.rcParams['figure.figsize'] = (10, 6)"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 2. Load & Clean Data"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "df = pd.read_csv('data.csv')\n",
                "print(f\"Data Shape: {df.shape}\")\n",
                "\n",
                "# Clean TotalCharges: coerce spaces to NaN and impute with median\n",
                "df['TotalCharges'] = pd.to_numeric(df['TotalCharges'].str.replace(' ', '', regex=False), errors='coerce')\n",
                "df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())\n",
                "\n",
                "# Map target column Churn to numeric\n",
                "df['Churn_Numeric'] = df['Churn'].map({'Yes': 1, 'No': 0})\n",
                "df.head(2)"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 2.1 Metadata & Data Exploration\n",
                "Let's inspect the shapes, column types, and basic statistics of the dataset."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "outputs": [],
            "source": [
                "print(\"--- Data Information ---\")\n",
                "df.info()\n",
                "print(\"\\n--- Descriptive Statistics ---\")\n",
                "display(df.describe(include='all'))"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 2.2 Missing Values & Duplicates Diagnostics\n",
                "Let's inspect the dataset for any missing values or duplicate records."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "outputs": [],
            "source": [
                "missing_counts = df.isnull().sum()\n",
                "missing_percentages = (df.isnull().sum() / len(df)) * 100\n",
                "missing_df = pd.DataFrame({\n",
                "    'Missing Count': missing_counts,\n",
                "    'Percentage (%)': missing_percentages\n",
                "})\n",
                "print(\"--- Missing Values per Column ---\")\n",
                "display(missing_df)\n",
                "\n",
                "print(f\"\\nTotal Duplicated Rows: {df.duplicated().sum()}\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 3. Exploratory Data Analysis (EDA)\n",
                "Let's explore the percentage of churn and the features that drive customer attrition."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Churn Percentage (Blue & Red)\n",
                "churn_counts = df['Churn'].value_counts()\n",
                "plt.figure(figsize=(6, 6))\n",
                "plt.pie(churn_counts, labels=churn_counts.index, autopct='%1.1f%%', colors=['#3498db', '#e74c3c'], startangle=90, explode=(0, 0.1))\n",
                "plt.title('Customer Churn Distribution')\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "outputs": [],
            "source": [
                "# Churn by Contract Type (Green & Orange)\n",
                "sns.countplot(data=df, x='Contract', hue='Churn', palette=['#2ecc71', '#e67e22'])\n",
                "plt.title('Churn by Contract Type')\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "outputs": [],
            "source": [
                "# Churn by Internet Service (Purple & Slate)\n",
                "sns.countplot(data=df, x='InternetService', hue='Churn', palette=['#9b59b6', '#34495e'])\n",
                "plt.title('Churn by Internet Service')\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "outputs": [],
            "source": [
                "# Tenure density (Teal & Rust)\n",
                "sns.kdeplot(data=df[df['Churn']=='No'], x='tenure', fill=True, color='#1abc9c', label='Retained', alpha=0.5)\n",
                "sns.kdeplot(data=df[df['Churn']=='Yes'], x='tenure', fill=True, color='#d35400', label='Churned', alpha=0.5)\n",
                "plt.title('Tenure Distribution by Churn Status')\n",
                "plt.legend()\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "outputs": [],
            "source": [
                "# Churn by Payment Method (Yellow & Dark Red)\n",
                "plt.figure(figsize=(12, 6))\n",
                "sns.countplot(data=df, x='PaymentMethod', hue='Churn', palette=['#f1c40f', '#c0392b'])\n",
                "plt.title('Churn Rate by Payment Method')\n",
                "plt.xticks(rotation=15)\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "outputs": [],
            "source": [
                "# Churn by Tech Support Status (Emerald & Amethyst)\n",
                "sns.countplot(data=df, x='TechSupport', hue='Churn', palette=['#27ae60', '#8e44ad'])\n",
                "plt.title('Churn Rate by Tech Support Status')\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "outputs": [],
            "source": [
                "# Churn by Senior Citizen Status (Cyan & Crimson)\n",
                "sns.countplot(data=df, x='SeniorCitizen', hue='Churn', palette=['#00c2c2', '#d63031'])\n",
                "plt.title('Churn Rate by Senior Citizen Status')\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "outputs": [],
            "source": [
                "# Monthly Charges Distribution (Navy & Orange Boxplot)\n",
                "sns.boxplot(data=df, x='Churn', y='MonthlyCharges', palette=['#34495e', '#e67e22'])\n",
                "plt.title('Monthly Charges Distribution by Churn Status')\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 4. Feature Encoding & Preprocessing"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "X = df.drop(columns=['customerID', 'Churn', 'Churn_Numeric'])\n",
                "y = df['Churn_Numeric']\n",
                "\n",
                "# One-hot encoding\n",
                "X_encoded = pd.get_dummies(X, drop_first=True)\n",
                "\n",
                "# Split 80/20 train/test\n",
                "X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42, stratify=y)\n",
                "\n",
                "# Scaling continuous features\n",
                "scaler = StandardScaler()\n",
                "X_train_scaled = scaler.fit_transform(X_train)\n",
                "X_test_scaled = scaler.transform(X_test)\n",
                "print(f\"Preprocessed Train shape: {X_train.shape}\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 5. Model Training & Evaluation\n",
                "We evaluate Logistic Regression, Random Forest, Gradient Boosting, and SVM."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "models = {\n",
                "    \"Logistic Regression\": LogisticRegression(random_state=42, max_iter=1000),\n",
                "    \"Random Forest\": RandomForestClassifier(random_state=42, n_estimators=100),\n",
                "    \"Gradient Boosting\": GradientBoostingClassifier(random_state=42),\n",
                "    \"Support Vector Machine\": SVC(random_state=42, probability=True)\n",
                "}\n",
                "\n",
                "results = {}\n",
                "for name, model in models.items():\n",
                "    if name in [\"Random Forest\", \"Gradient Boosting\"]:\n",
                "        model.fit(X_train, y_train)\n",
                "        preds = model.predict(X_test)\n",
                "        probs = model.predict_proba(X_test)[:, 1]\n",
                "    else:\n",
                "        model.fit(X_train_scaled, y_train)\n",
                "        preds = model.predict(X_test_scaled)\n",
                "        probs = model.predict_proba(X_test_scaled)[:, 1]\n",
                "        \n",
                "    results[name] = {\n",
                "        \"Accuracy\": accuracy_score(y_test, preds),\n",
                "        \"Precision\": precision_score(y_test, preds),\n",
                "        \"Recall\": recall_score(y_test, preds),\n",
                "        \"F1-Score\": f1_score(y_test, preds),\n",
                "        \"ROC-AUC\": roc_auc_score(y_test, probs),\n",
                "        \"probs\": probs,\n",
                "        \"preds\": preds\n",
                "    }\n",
                "\n",
                "# Print results table\n",
                "res_df = pd.DataFrame(results).T.iloc[:, :5]\n",
                "res_df"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 6. Best Model Diagnostics\n",
                "Let's compare ROC Curves, confusion matrices, and feature importances."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# ROC Curve comparison\n",
                "plt.figure(figsize=(8, 6))\n",
                "for name, met in results.items():\n",
                "    fpr, tpr, _ = roc_curve(y_test, met[\"probs\"])\n",
                "    plt.plot(fpr, tpr, label=f\"{name} (AUC = {met['ROC-AUC']:.3f})\")\n",
                "plt.plot([0, 1], [0, 1], 'k--', label=\"Random Guess\")\n",
                "plt.title('ROC Curves Comparison')\n",
                "plt.xlabel('False Positive Rate')\n",
                "plt.ylabel('True Positive Rate')\n",
                "plt.legend()\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Best model confusion matrix (Gradient Boosting / Random Forest)\n",
                "best_model_name = max(results, key=lambda k: results[k]['F1-Score'])\n",
                "best_preds = results[best_model_name]['preds']\n",
                "cm = confusion_matrix(y_test, best_preds)\n",
                "\n",
                "sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)\n",
                "plt.title(f'Confusion Matrix: {best_model_name} (Best Model)')\n",
                "plt.xlabel('Predicted Label')\n",
                "plt.ylabel('True Label')\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Feature Importance for Tree models\n",
                "if best_model_name in [\"Random Forest\", \"Gradient Boosting\"]:\n",
                "    best_model = models[best_model_name]\n",
                "else:\n",
                "    best_model = models[\"Gradient Boosting\"]\n",
                "    \n",
                "importances = best_model.feature_importances_\n",
                "feats = pd.DataFrame({\n",
                "    'Feature': X_encoded.columns,\n",
                "    'Importance': importances\n",
                "}).sort_values('Importance', ascending=False).head(10)\n",
                "\n",
                "sns.barplot(data=feats, x='Importance', y='Feature', palette='viridis')\n",
                "plt.title(f'Top 10 Feature Importances ({best_model_name})')\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 7. Conclusions & Recommendations\n",
                "- Month-to-month contracts and Fiber Optic internet service are the primary drivers of churn. Offering loyalty discounts or contract conversions for month-to-month subscribers would have the highest business impact.\n",
                "- **Best Model:** `{best_model_name}` shows the highest F1-Score, making it the most suited model for predicting customer churn on this dataset."
            ]
        }
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 2
}

with open("churn_prediction.ipynb", "w") as f:
    json.dump(ipynb_data, f, indent=2)
print("Saved churn_prediction.ipynb.")

print("Analysis Pipeline completed successfully!")
