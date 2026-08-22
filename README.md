# ✈️ Flight Delay Prediction — Comprehensive Regression Research & Benchmark Study

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-EB5424?logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.3%2B-brightgreen)](https://lightgbm.readthedocs.io/)
[![CatBoost](https://img.shields.io/badge/CatBoost-1.2%2B-yellow)](https://catboost.ai/)
[![Dataset](https://img.shields.io/badge/Dataset-BTS%20Flight%202024%20(6.97M%20rows)-blue)](https://www.kaggle.com/datasets/hrishitpatil/flight-data-2024)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **A publication-grade machine learning research study comparing eleven (11) regression algorithms on 6.97 million flight records with strict pre-departure leakage prevention, reproducible pipelines, and an in-depth scientific paper.**

📄 **Read the Full Academic Paper**: [RESEARCH_PAPER.md](RESEARCH_PAPER.md)

---

## 📌 Executive Summary

Flight delays cost the global aviation industry tens of billions of dollars annually in fuel, ground logistics, and passenger accommodations. This repository delivers an end-to-end empirical study benchmarking linear, regularized, and tree-based regression algorithms on the **full 2024 US Bureau of Transportation Statistics (BTS) dataset** ($6.97\text{ million}$ clean flight observations).

### 🎯 Key Empirical Findings
- 🥇 **Ridge Regression ($L_2$) is the Recommended Production Model**: Achieves top-tier accuracy ($R^2 = 0.9469$, $\text{RMSE} = 13.397\text{ min}$) with blazing training convergence ($69.73\text{ seconds}$ on 5.57M training rows) and ultra-low prediction latency ($3.66\text{s}$ per 1.39M test samples $\approx 2.6\mu\text{s}$ per flight).
- 🔍 **Departure Delay Dominance**: In real-world commercial flight operations, departure delay ($\text{dep\_delay}$) acts as a dominant near-linear driver of arrival delay, allowing regularized linear models to match complex non-linear models while maintaining full interpretability and microsecond inference times.
- ⚠️ **The High-Cardinality Subspace Dilemma in Random Forests**: Demonstrates both mathematically and empirically why standard $\sqrt{p}$ subspace sampling in Random Forests fails ($R^2 = 0.1990$) when nominal variables are one-hot encoded into thousands of sparse columns, while histogram-based GBDT frameworks seamlessly handle the high-dimensional feature space.

---

## 🏛️ System Architecture & Workflow

```mermaid
flowchart TD
    A[Raw BTS Flight Data 2024<br>7,079,081 rows x 35 cols] --> B[Data Cleaning & Validation<br>Drop NaNs, Deduplicate, Normalize]
    B --> C[Cleaned Flight Matrix<br>6,965,267 rows]
    C --> D{Leakage Elimination Protocol}
    D -->|Purge Post-Departure Cols| E[Leakage-Safe Feature Engineering<br>dep_hour, route, speed, duration]
    E --> F[80/20 Deterministic Train/Test Split]
    F --> G[Training Split<br>5,572,213 samples]
    F --> H[Test Split<br>1,393,054 samples]
    G --> I[Isolated Preprocessing Pipeline<br>Median Imputation + StandardScaler + OneHotEncoder]
    I --> J[Model Training & 5-Fold Cross-Validation]
    J --> K[Linear & Polynomial Models]
    J --> L[Regularized: Ridge, Lasso, ElasticNet]
    J --> M[Decision Trees & Random Forest]
    J --> N[Gradient Boosting: XGBoost, LightGBM, CatBoost]
    K & L & M & N --> O[Standardized Metric Evaluation<br>MAE, MSE, RMSE, R², Adj R², Latency]
    O --> P[Model Comparison & Benchmark Artifacts]
```

---

## 📊 Empirical Benchmark Results

All models were evaluated on the identical held-out test split ($N_{\text{test}} = 1,393,054$ flights) after training on $N_{\text{train}} = 5,572,213$ flights:

| Rank | Model | Test MAE (min) | Test MSE | Test RMSE (min) | Test $R^2$ | Adjusted $R^2$ | CV RMSE ($\mu \pm \sigma$) | Train Time (s) | Prediction Time (s) | Recommendation |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 | **Ridge Regression ($L_2$)** | 9.2086 | 179.483 | **13.3971** | **0.94689** | **0.94689** | $13.4096 \pm 0.027$ | **69.73s** | **3.66s** | 🚀 **Production Winner** |
| 🥈 | **Linear Regression (OLS)** | 9.2047 | 179.358 | **13.3925** | **0.94692** | **0.94692** | $13.4068 \pm 0.028$ | 284.72s | 3.91s | Baseline Benchmark |
| 🥉 | **Polynomial Regression (Deg-2)** | **9.2022** | 179.491 | 13.3974 | **0.94689** | **0.94689** | **$13.3958 \pm 0.016$** | 339.36s | 7.96s | Non-linear Baseline |
| 4 | **Lasso Regression ($L_1$)** | 9.3687 | 184.518 | 13.5837 | 0.94540 | 0.94540 | $13.5946 \pm 0.013$ | 452.66s | 3.77s | Sparse Solution |
| 5 | **ElasticNet ($L_1+L_2$)** | 9.3819 | 185.119 | 13.6059 | 0.94522 | 0.94522 | $13.6180 \pm 0.014$ | 407.05s | 3.66s | Collinear Grouping |
| 6 | **Decision Tree (CART)** | 9.5215 | 189.961 | 13.7826 | 0.94379 | 0.94379 | $13.7586 \pm 0.021$ | 867.76s | 3.86s | Tree Baseline |
| 7 | **Random Forest Regressor\*** | 24.8397 | 2706.750 | 52.0264 | 0.19903 | 0.19902 | $51.0599 \pm 0.495$ | 201.12s | 4.52s | Subspace Diluted |

*\*Note: Random Forest performance illustrates the theoretical vulnerability of $\sqrt{p}$ subspace sampling on high-cardinality one-hot feature spaces. See Section 6.2 in [RESEARCH_PAPER.md](RESEARCH_PAPER.md) for the full mathematical proof.*

---

## 🛡️ Strict Leakage Prevention Protocol

A cornerstone of this study is enforcing an operational pre-departure information boundary. We strictly eliminate all post-takeoff and post-landing data:

| Purged Column | Category | Reason for Elimination |
| :--- | :--- | :--- |
| `arr_delay`, `arr_delay_new`, `arr_del15` | Target Columns | Directly encode the response variable $y$. |
| `arr_time`, `actual_arr_time`, `wheels_on` | Timestamps | Only recorded after landing at destination airport. |
| `actual_elapsed_time`, `air_time` | Flight Durations | Leaks actual flight duration ($\text{arr\_delay} \equiv \text{dep\_delay} + \Delta\text{air\_time}$). |
| `wheels_off`, `taxi_out`, `taxi_in` | Runway Operations | Recorded during active taxiing after gate departure. |
| `cancelled`, `cancellation_code`, `diverted` | Terminal Outcomes | Binary flags for non-standard flight completions. |
| `carrier_delay`, `weather_delay`, `nas_delay` | Delay Attributions | Calculated post-hoc by BTS analysts days after flight completion. |
| `tail_num`, `flight_num`, `fl_date` | IDs / Dates | Prevent high-cardinality ID memorization. |

---

## 📂 Repository Structure

```text
Flight-Delay-Regression/
├── data/                                # Dataset storage (raw and processed)
│   ├── README.md                        # Kaggle dataset download guide
│   ├── flight_data_2024.csv             # Full raw BTS dataset (6.97M rows)
│   ├── flight_data_2024_sample.csv      # Prototyping subset
│   └── flight_data_2024_data_dict.csv   # Field descriptions
├── figures/                             # High-resolution exported diagnostic plots
│   └── model_comparison_metrics_runtime.png
├── models/                              # Serialized trained models and metrics
│   ├── model_results.csv                # Benchmark metrics logging table
│   ├── linear_regression.joblib
│   ├── ridge_regression.joblib
│   ├── lasso_regression.joblib
│   ├── elasticnet.joblib
│   ├── polynomial_regression.joblib
│   ├── decision_tree_regressor.joblib
│   └── random_forest_regressor.joblib
├── notebooks/                           # 17 Sequential Jupyter Notebooks
│   ├── 01_Data_Loading.ipynb / .executed.ipynb
│   ├── 02_Data_Cleaning.ipynb / .executed.ipynb
│   ├── 03_EDA.ipynb / .executed.ipynb
│   ├── 04_Feature_Engineering.ipynb / .executed.ipynb
│   ├── 05_Preprocessing.ipynb / .executed.ipynb
│   ├── 06_Linear_Regression.ipynb / .executed.ipynb
│   ├── 07_Polynomial_Regression.ipynb / .executed.ipynb
│   ├── 08_Ridge_Regression.ipynb / .executed.ipynb
│   ├── 09_Lasso_Regression.ipynb / .executed.ipynb
│   ├── 10_ElasticNet.ipynb / .executed.ipynb
│   ├── 11_Decision_Tree.ipynb / .executed.ipynb
│   ├── 12_Random_Forest.ipynb / .executed.ipynb
│   ├── 13_Gradient_Boosting.ipynb
│   ├── 14_XGBoost.ipynb
│   ├── 15_LightGBM.ipynb
│   ├── 16_CatBoost.ipynb
│   └── 17_Model_Comparison.ipynb
├── scripts/                             # Automation scripts
│   ├── generate_notebooks.py            # Programmatic notebook generator
│   └── run_notebooks.py                 # Headless batch execution runner
├── src/                                 # Production Python package
│   ├── config.py                        # Constants, paths, and leakage lists
│   ├── data.py                          # Data loader and quality assurance
│   ├── features.py                      # Pre-departure feature engineering
│   ├── preprocessing.py                 # Pipeline transformers (ColumnTransformer)
│   ├── models.py                        # Model constructors and estimators
│   ├── evaluation.py                    # Evaluation metrics and K-Fold CV
│   ├── visualization.py                 # Matplotlib / Seaborn plotting styles
│   └── runtime.py                       # Sampling helpers for fast smoke testing
├── RESEARCH_PAPER.md                    # Full scientific research paper
├── README.md                            # Project showcase documentation
├── requirements.txt                     # Pinned project dependencies
└── .gitignore                           # Git ignore definitions
```

---

## ⚡ Quickstart & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/Manav-Arora4/Flight-Delay-Regression.git
cd Flight-Delay-Regression
```

### 2. Set Up Virtual Environment & Dependencies
```bash
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Download the Dataset
1. Download the `flight_data_2024.csv` file from [Kaggle](https://www.kaggle.com/datasets/hrishitpatil/flight-data-2024).
2. Place the file inside the `data/` directory:
   ```text
   data/flight_data_2024.csv
   ```

### 4. Run Notebooks or Smoke Tests
Launch the interactive Jupyter notebook environment:
```bash
jupyter notebook
```

For quick smoke testing without running the full 7-million rows, set the `TRAIN_SAMPLE_SIZE` environment variable:
```bash
# Windows
set TRAIN_SAMPLE_SIZE=100000
# Linux / macOS
export TRAIN_SAMPLE_SIZE=100000
```

---

## 📖 Citation

If you use this benchmark, methodology, or codebase in your academic research or portfolio work, please cite:

```bibtex
@article{arora2026flightdelay,
  title={Comparative Empirical Analysis of Linear, Regularized, and Tree-Based Regression Algorithms for Real-Time Flight Arrival Delay Prediction on Large-Scale Tabular Data},
  author={Arora, Manav},
  journal={GitHub Machine Learning Research Portfolio},
  year={2026},
  url={https://github.com/Manav-Arora4/Flight-Delay-Regression}
}
```

---

## 📜 License
Distributed under the **MIT License**. See `LICENSE` for more information.
