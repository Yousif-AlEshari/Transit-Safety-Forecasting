# Transit Safety Rate Analysis & Forecasting


This repository contains a single Jupyter notebook that explores, models, and forecasts a **safety incident rate (`Rate`)** from a U.S. transit dataset (`Updated_data.xlsx`). The workflow includes **feature selection**, **supervised regression baselines**, **time-series smoothing (SMA/EMA)**, a simple **LSTM forecaster**, and a small **linear programming** exercise.

> **Files**
>
> - `Transit_Safety_Rate.ipynb` – the full analysis.
> - `Updated_data.xlsx` – the data used by the notebook.

---

## What’s in the notebook

### 1) Data & preprocessing

- Loads `Updated_data.xlsx` (columns include agency info, service metrics, safety events, injuries, etc.).
- Categorical columns are **label-encoded**: `Agency`, `Organization Type`, `Mode`, `Type of Service`, `Primary UZA Name`.
- Target variable: **`Rate`** (continuous).
- Train/test split uses `random_state=0` for reproducibility.

### 2) Feature selection + regression baselines

**SelectKBest (f_regression, k=12)** → trained with:

- **DecisionTreeRegressor**
  - MSE ≈ **0.000911774854136**, R² ≈ **0.194**
- **KNeighborsRegressor**
  - MSE ≈ **0.000571969306904**, R² ≈ **0.494**

Top 12 features (from SelectKBest):

```text
- see notebook output -
```

Recursive Feature Elimination (RFE, n_features_to_select=16, estimator=DecisionTreeRegressor)

MSE ≈ 0.001, R² ≈ 0.199

Selected 16 features (from RFE):

```text
- see notebook output -
```

### 3) Time-series smoothing & forecasting

- Aggregations of Rate by Year (and by Month in visuals).
- Simple Moving Average (SMA) and Exponential Moving Average (EMA) on yearly rates:

  - SMA — MSE ≈ 1.218900000000e-07, R² ≈ 0.726
  ![SMA_Months](images/sma_months.png)

  - EMA — MSE ≈ 5.258000000000e-08, R² ≈ 0.882
  ![EMA_Months](images/ema_months.png)
- LSTM (Keras) on a filtered subset (`Organization Type == 'Corporation'`) with a single regressor `NumericDate`:

  - Train MSE ≈ 0.09, Test MSE ≈ 0.09
  - Train R² ≈ 0.526, Test R² ≈ 0.517

> The notebook also includes comparison bar charts and boxplots (MSE and R²) for the above models, plus yearly/monthly line charts with SMA/EMA overlays.

### 4) Task 2 — Linear programming

A small LP (SciPy `linprog`, simplex) that allocates effort across 9 actions under a budget constraint to *minimize injuries.*
**Optimal solution (from the notebook run):**

```text
x1..x8 = 10.0,  x9 = 0.0
Minimum Injuries = 450.0
```

## How to Run:
1. Clone the repository and ensure both the notebook and the `updated_data.xlsx` are in the root folder
2. Install Python 3.10+ and the dependencies:
```python
pip install -U pandas numpy scikit-learn matplotlib seaborn scipy keras tensorflow
```
3. Open the notebook and run the cells in order
>Tip: If you run into a SciPy warning about the simplex method, use `method="highs"` in `linprog`:


### Notes & limitations

- **Scaling in LSTM evaluation:** The notebook currently inverse-transforms predictions before computing R² but compares them to the **scaled** `y_true`. For a consistent metric, either compute metrics on the **scaled** space for both arrays, or inverse-transform **both** `y_pred` and `y_true` before computing R² / MSE:
```python
y_true_inv = scaler.inverse_transform(Y_test1)
y_pred_inv = scaler.inverse_transform(Y_test_pred)
r2_score(y_true_inv, y_pred_inv)
```

- **Window choices (SMA/EMA):** Yearly SMA window=2 and EMA span=2 (monthly visuals use 6). Different windows/spans will change smoothness and accuracy.

- **KNN/DT repeats:** Metrics were averaged across 25 identical train/test splits (same `random_state`), so the “averages” equal a single run. Consider cross-validation for more robust estimates.

- **Interpretability:** `Rate` is treated as a continuous target; consult your data dictionary to interpret it (e.g., per-VRM, per-UPT, etc.).

## Author 
Yousif Al Eshari 