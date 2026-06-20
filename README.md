# CreditWise: Loan Approval Prediction

An end-to-end machine learning classification project that predicts whether a loan application is likely to be approved. The project translates a manual lending use case into a reproducible workflow covering data cleaning, exploratory analysis, feature preparation, model comparison, and evaluation.

> This repository is a portfolio and decision-support prototype. Its predictions should not replace human review or be used for real lending decisions without stronger validation, fairness analysis, governance, and regulatory review.

## Business Problem

SecureTrust Bank currently reviews loan applications manually using applicant income, employment, credit history, debt obligations, savings, collateral, and other information. Manual review can be slow and inconsistent, creating two business risks:

- Creditworthy applicants may be rejected, resulting in lost business.
- Higher-risk applicants may be approved, increasing potential financial losses.

CreditWise explores how supervised machine learning can support faster and more consistent initial screening before final human verification.

## Project Highlights

- Analyzed **1,000 loan applications** with **20 original columns**.
- Handled missing numerical and categorical values with mean and mode imputation.
- Removed the unique applicant identifier from the predictive feature set.
- Applied label encoding and one-hot encoding based on feature type.
- Compared **Logistic Regression**, **Gaussian Naive Bayes**, and **K-Nearest Neighbors**.
- Evaluated models using accuracy, precision, recall, F1-score, and confusion matrices.
- Engineered squared credit-score and debt-to-income features to capture non-linear effects.
- Improved Logistic Regression accuracy from **86.5% to 87.5%**.

## Dataset

The dataset contains personal, financial, employment, and credit attributes for each applicant.

| Category | Example features |
|---|---|
| Applicant profile | `Age`, `Gender`, `Marital_Status`, `Dependents`, `Education_Level` |
| Employment | `Employment_Status`, `Employer_Category` |
| Financial position | `Applicant_Income`, `Coapplicant_Income`, `Savings`, `Collateral_Value` |
| Credit and debt | `Credit_Score`, `Existing_Loans`, `DTI_Ratio` |
| Loan request | `Loan_Amount`, `Loan_Term`, `Loan_Purpose`, `Property_Area` |
| Target | `Loan_Approved` (`Yes` or `No`) |

The target distribution is moderately imbalanced: **70.2% rejected** and **29.8% approved**. This makes recall and F1-score useful alongside accuracy.

## Machine Learning Workflow

```text
Raw CSV data
    -> missing-value treatment
    -> identifier removal
    -> exploratory data analysis
    -> categorical encoding
    -> train/test split (80/20)
    -> feature scaling
    -> three-model comparison
    -> squared-feature engineering
    -> retraining and evaluation
```

The split uses `random_state=42` for repeatability. Numerical inputs are standardized before model training. The engineered experiment replaces `Credit_Score` and `DTI_Ratio` with their squared values.

## Model Results

### Baseline

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 86.50% | 78.33% | 77.05% | 77.69% |
| Gaussian Naive Bayes | 86.50% | 80.36% | 73.77% | 76.92% |
| KNN (`k=3`) | 74.00% | 57.38% | 57.38% | 57.38% |

### After Feature Engineering

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| **Logistic Regression** | **87.50%** | **79.03%** | **80.33%** | **79.67%** |
| Gaussian Naive Bayes | 86.50% | 78.33% | 77.05% | 77.69% |
| KNN (`k=3`) | 74.50% | 58.62% | 55.74% | 57.14% |

**Best observed model:** Logistic Regression after feature engineering. It correctly classified 175 of 200 test applications, with the confusion matrix `[[126, 13], [12, 49]]`.

These results are from one holdout split and should be treated as experiment results rather than final estimates of production performance.

## Repository Structure

```text
CreditWise/
|-- loan_approval_ml.ipynb    # Analysis, modeling, and evaluation
|-- loan approval data.csv    # Historical loan application dataset
|-- requirements.txt          # Python dependencies
`-- README.md                 # Project documentation
```

## Getting Started

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd CreditWise
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, activate it with:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Run the notebook

```bash
jupyter lab loan_approval_ml.ipynb
```

Run all cells from top to bottom. Keep `loan approval data.csv` in the repository root because the notebook loads it with a relative path.

## Technology Stack

- Python
- pandas and NumPy
- Matplotlib and Seaborn
- scikit-learn
- JupyterLab

## Limitations and Responsible Use

- The dataset is small and model performance is based on a single train/test split.
- Imputation and categorical encoders are fitted before the split in the current notebook. A production implementation should place every preprocessing step inside a scikit-learn `Pipeline` or `ColumnTransformer` fitted only on training data.
- No cross-validation, hyperparameter search, probability calibration, or threshold optimization is included.
- Sensitive features such as gender are present, but subgroup fairness metrics have not been evaluated.
- The dataset's provenance and representativeness must be established before drawing real-world conclusions.
- Real lending systems require explainability, drift monitoring, access controls, audit trails, and compliance review.

## Recommended Next Steps

1. Build a leakage-safe `ColumnTransformer` and model `Pipeline`.
2. Add stratified cross-validation and hyperparameter tuning.
3. Compare ROC-AUC and precision-recall AUC in addition to threshold-based metrics.
4. Evaluate fairness across relevant demographic and geographic groups.
5. Add feature-importance or SHAP-based explanations.
6. Package the selected model behind a tested API or lightweight web application.
7. Add automated tests and data-validation checks for reproducible deployment.

## Author

Developed as a machine learning portfolio project demonstrating classification, preprocessing, feature engineering, model evaluation, and responsible analysis for a financial-services use case.
