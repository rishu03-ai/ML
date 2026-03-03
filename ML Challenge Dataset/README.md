# 🤖 ML Challenge — Binary Fault Detection

**IEEE SB, GEHU — ML Arena Online Qualifier**

### 👥 Team: ML Agents
| Member | Name |
|---|---|
| 🧑‍💻 Member 1 | **Rishabh Thapliyal** |
| 🧑‍💻 Member 2 | **Sumit Joshi** |

---

A complete machine learning pipeline for binary fault detection using 47 numerical sensor features. The system classifies whether a device is operating **normally (Class 0)** or is **faulty (Class 1)**.

---

## 📋 Problem Statement

An embedded detection system captures 47 numerical measurements (F01–F47) during device activity cycles. The task is to build a classifier that accurately predicts whether each device is functioning normally or experiencing a fault condition.

- **Class 0** → Normal operation
- **Class 1** → Faulty condition

---

## 🏗️ Project Structure

```
├── Data_Exploration_and_Visualization.ipynb   # EDA — distributions, correlations, outliers, PCA, t-SNE
├── 01_Preprocessing.ipynb                     # Data cleaning, feature engineering, train/val split
├── 02_Baseline_Models.ipynb                   # Logistic Regression + Random Forest baselines
├── 03_XGBoost.ipynb                           # XGBoost with Optuna hyperparameter tuning
├── 04_LightGBM.ipynb                          # LightGBM with Optuna hyperparameter tuning
├── 05_CatBoost.ipynb                          # CatBoost classifier
├── 06_Ensemble_and_Submission.ipynb           # Weighted ensemble + threshold optimization → FINAL.csv
├── TRAIN.csv                                  # Training dataset (43,776 samples)
├── TEST.csv                                   # Test dataset (10,944 samples)
├── FINAL.csv                                  # Final submission file
├── processed/                                 # Preprocessed data artefacts
├── models/                                    # Saved trained models
├── predictions/                               # Model predictions (val + test)
├── results/                                   # Evaluation metrics
├── requirements.txt                           # Python dependencies
└── README.md                                  # This file
```

---

## 🔬 Approach

### 1. Exploratory Data Analysis
- Verified data quality: **zero missing values**, all features numeric
- Identified **44/47 features** as highly skewed → addressed with PowerTransform
- Found **17 highly correlated feature pairs** (|r| ≥ 0.85)
- Used **KS tests** to rank features by class separation power
- **PCA** analysis: 25 components needed for 95% variance
- **Zero train-test distribution drift** detected

### 2. Preprocessing
- Dropped near-zero variance feature (`F20`)
- Applied **Yeo-Johnson PowerTransform** for linear models
- Saved raw features separately for tree-based models
- **80/20 stratified train-validation split**

### 3. Models Trained
| Model | Description |
|---|---|
| **Logistic Regression** | Linear baseline |
| **Random Forest** | Tree-based baseline (300 trees) |
| **XGBoost** | Optuna-tuned gradient boosting |
| **LightGBM** | Optuna-tuned gradient boosting |
| **CatBoost** | Gradient boosting with ordered boosting |

### 4. Ensemble & Submission
- **Optimised weighted ensemble** of all 5 models using scipy minimize
- **Threshold optimization** on validation set for best F1 score
- Generated `FINAL.csv` with `ID` and `Class` columns

---

## ⚡ Quick Start

### Prerequisites
- Python 3.10+

### Setup

```bash
# Clone the repository
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

# Install dependencies
pip install -r requirements.txt
```

### Running the Pipeline

Run the notebooks **in order** — each one saves outputs that the next one consumes:

```bash
# Step 1: Preprocessing (saves processed data to processed/)
jupyter nbconvert --to notebook --execute --inplace 01_Preprocessing.ipynb

# Step 2: Baseline models (saves predictions to predictions/)
jupyter nbconvert --to notebook --execute --inplace 02_Baseline_Models.ipynb

# Step 3: XGBoost (saves predictions to predictions/)
jupyter nbconvert --to notebook --execute --inplace 03_XGBoost.ipynb

# Step 4: LightGBM (saves predictions to predictions/)
jupyter nbconvert --to notebook --execute --inplace 04_LightGBM.ipynb

# Step 5: CatBoost (saves predictions to predictions/)
jupyter nbconvert --to notebook --execute --inplace 05_CatBoost.ipynb

# Step 6: Ensemble + generate FINAL.csv
jupyter nbconvert --to notebook --execute --inplace 06_Ensemble_and_Submission.ipynb
```

Or open each notebook interactively in **Jupyter Notebook / VS Code** and run cells manually.

### Output

The final submission file `FINAL.csv` is generated in the root directory with columns:
```
ID    Class
1     1
2     0
3     1
...
```

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **scikit-learn** — preprocessing, baselines, evaluation
- **XGBoost** — gradient boosted trees
- **LightGBM** — fast gradient boosting
- **CatBoost** — ordered gradient boosting
- **Optuna** — Bayesian hyperparameter optimisation
- **pandas / numpy** — data manipulation
- **matplotlib / seaborn** — visualisation
- **scipy** — statistical tests, ensemble optimisation

---

## 📊 Key Results

- **5 models** trained and evaluated
- **Weighted ensemble** combines all models for best performance
- **Threshold-optimised** prediction for maximum F1 score
- Final predictions on 10,944 test samples saved to `FINAL.csv`

---

*ML Challenge — Team ML Agents (Rishabh Thapliyal & Sumit Joshi) — IEEE SB, GEHU*
