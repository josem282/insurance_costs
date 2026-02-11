# Insurance costs – ML Project
original dataset: https://www.kaggle.com/datasets/mirichoi1234/insurance

## Objective

Build and evaluate a supervised machine learning model to predict the target variable using structured demographic and health-related features.

---

## Dataset

**Source:** Medical Insurance dataset
**Features:**

* `age` (numeric)
* `sex` (categorical)
* `bmi` (numeric)
* `children` (numeric)
* `smoker` (categorical)
* `region` (categorical)

**Target:** insurance charges (transformed when necessary)

---

## Methodology

### 1. Exploratory Data Analysis (EDA)

* Distribution analysis
* Skewness detection
* Identification of potential outliers
* Feature-target relationship inspection

---

### 2. Preprocessing

Implemented using `ColumnTransformer` and `Pipeline`.

* **Scaling**: StandardScaler applied to numerical variables.
* **Encoding**: OneHotEncoder for categorical variables (`drop='first'` to avoid multicollinearity).
* **Log transformation** (when applied): used to reduce skewness in target distribution.

Encapsulation in `Pipeline` ensures:

* No data leakage
* Reproducibility
* Clean train/test separation

---

### 3. Model

* Logistic Regression (for classification tasks)
  or
* Linear Regression (for regression tasks, depending on notebook version)

Model trained on preprocessed data via pipeline integration.

---

## Evaluation

Depending on problem type:

### Classification

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix

### Regression

* MAE (Mean Absolute Error)
* R² score (log scale when target transformed)

Example result:

* MAE ≈ 3888 USD
* R² ≈ 0.80 (log scale)

Interpretation:

* The model explains ~80% of variance (log-transformed space).
* Average prediction error ≈ $3.9k.

---

## Feature Importance (Linear Coefficients)

Extracted from trained model after preprocessing.

Key driver:

* `smoker_yes` shows the strongest positive association with charges.

Interpretation must consider:

* Scaling applied to numeric features
* Log transformation (if used)
* One-hot encoding structure

---

## Key Concepts Applied

* Data leakage prevention
* Feature scaling
* One-hot encoding
* Multicollinearity handling (`drop='first'`)
* Pipeline encapsulation
* Log transformation for skewed distributions
* Model interpretability through coefficients

---

## Project Focus

This project emphasizes:

* Clean preprocessing structure
* Proper train/test separation
* Model evaluation beyond a single metric
* Interpretability of linear models
* Minimal but robust implementation