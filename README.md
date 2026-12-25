<div align="center">

<img src="assets/hero_banner.png" alt="California Dreams Banner" width="100%"/>

# California Dreams
### *District Housing Valuation — Powered by Multiple Linear Regression*

[![Python](https://img.shields.io/badge/Python-3.10%2B-0369A1?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Linear%20Regression-EA580C?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![R2](https://img.shields.io/badge/Test%20R%C2%B2-0.5758-F59E0B?style=for-the-badge)](#actual-results--residual-diagnostics)
[![RMSE](https://img.shields.io/badge/Test%20RMSE-0.7456-0369A1?style=for-the-badge)](#actual-results--residual-diagnostics)

*Modeling median district home values across 20,640 California block groups, cross-verifying regression metrics from first principles, and diagnosing spatial & residual limits.*

</div>

---

## Table of Contents

- [Project Overview & Objectives](#project-overview--objectives)
- [Regression Workflow](#regression-workflow)
- [Dataset Description & Source](#dataset-description--source)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Model Training & Manual Metric Verification](#model-training--manual-metric-verification)
- [Actual Results & Residual Diagnostics](#actual-results--residual-diagnostics)
- [Installation & Execution](#installation--execution)
- [Key Findings, Limitations & Future Work](#key-findings-limitations--future-work)

---

## Project Overview & Objectives

**California Dreams** ([`notebooks/california_housing_regression.ipynb`](notebooks/california_housing_regression.ipynb)) builds an end-to-end tabular regression pipeline on the 1990 California Census housing dataset:

1. Explore geographic and socioeconomic factors driving median block-group home prices (`MedHouseVal`).
2. Train a baseline `LinearRegression` model on an 80/20 split (`random_state=42`).
3. **Verify every evaluation metric manually** (`MAE`, `MSE`, `RMSE`, `R²`) against `sklearn.metrics` to confirm exact numerical parity.
4. Diagnose where linear assumptions break down using residual plots and standardized feature weights.

---

## Regression Workflow

```mermaid
flowchart LR
    A["California Housing<br/>(20,640 rows × 8 features)"] --> B["Geospatial & Correlation EDA<br/>(Identify $500k cap)"]
    B --> C["80 / 20 Split<br/>Train: 16,512 | Test: 4,128"]
    C --> D["LinearRegression()<br/>OLS Closed-Form Fit"]
    D --> E["Dual Verification<br/>Manual NumPy == Sklearn"]
    E --> F["Residual & Weight Diagnostics<br/>R² = 0.5758 | RMSE = 0.7456"]

    style A fill:#0C2D48,color:#fff,stroke:#0369A1
    style D fill:#0369A1,color:#fff,stroke:#0C2D48
    style E fill:#EA580C,color:#fff,stroke:#0C2D48
    style F fill:#F59E0B,color:#111,stroke:#0C2D48
```

---

## Dataset Description & Source

* **Source:** `sklearn.datasets.fetch_california_housing()` (1990 U.S. Census, originally Pace & Barry 1997).
* **Size:** **20,640 block groups**, **8 numeric features**, **0 missing values**.
* **Target (`MedHouseVal`):** Median house value in units of **\$100,000** (mean `2.069`, capped at `5.00001`).

<details>
<summary><b>View All 8 Features & Summary Statistics</b></summary>

| Feature | Description | Mean | Min | Max |
| :--- | :--- | :---: | :---: | :---: |
| `MedInc` | Median income in block group (\$10k) | 3.871 | 0.500 | 15.000 |
| `HouseAge` | Median house age in block group | 28.639 | 1.000 | 52.000 |
| `AveRooms` | Average rooms per household | 5.429 | 0.846 | 141.909 |
| `AveBedrms` | Average bedrooms per household | 1.097 | 0.333 | 34.067 |
| `Population` | Block group population | 1425.48 | 3.000 | 35682.0 |
| `AveOccup` | Average household occupancy | 3.071 | 0.692 | 1243.33 |
| `Latitude` | Block group latitude | 35.632 | 32.540 | 41.950 |
| `Longitude` | Block group longitude | -119.570 | -124.350 | -114.310 |

</details>

---

## Exploratory Data Analysis

Plotting `Longitude` against `Latitude` immediately reveals California's coastal price gradient (San Francisco Bay Area, Los Angeles, and San Diego), while the target histogram exposes the **right-censored ceiling at `5.00001`** (\$500,001).

<div align="center">
  <img src="assets/california_geo_prices.png" alt="California Housing Geospatial Price Map" width="95%"/>
  <br/><sub><i>Figure 1: Spatial house value distribution colored by price and scaled by population (left), plus the censored target distribution (right).</i></sub>
</div>

<br/>

<div align="center">
  <img src="assets/correlation_heatmap.png" alt="Correlation Heatmap" width="75%"/>
  <br/><sub><i>Figure 2: Feature correlation matrix — <code>MedInc</code> exhibits the strongest positive correlation (<code>r = +0.69</code>) with median house value.</i></sub>
</div>

---

## Model Training & Manual Metric Verification

To ensure first-principles accuracy, all four regression metrics were computed manually from residuals and verified to match `sklearn.metrics` identically (test split `n = 4,128`):

| Verification Method | MAE | MSE | RMSE | $R^2$ |
| :--- | :---: | :---: | :---: | :---: |
| **Manual NumPy Expressions** | `0.533200` | `0.555892` | `0.745581` | `0.575788` |
| **Scikit-learn (`sklearn.metrics`)** | `0.533200` | `0.555892` | `0.745581` | `0.575788` |

---

## Actual Results & Residual Diagnostics

* **MAE (`0.5332`):** Predictions differ from true median district values by ~**\$53,320** on average.
* **RMSE (`0.7456`):** Substantially higher than MAE, signaling sensitivity to large outlier errors.
* **$R^2$ (`0.5758`):** Linear regression explains **57.6%** of target variance on the test split.

<div align="center">
  <img src="assets/actual_vs_predicted_and_residuals.png" alt="Actual vs Predicted and Residuals" width="95%"/>
  <br/><sub><i>Figure 3: Actual vs. Predicted scatter showing saturation near the $500k cap (left) and Residuals vs. Predicted revealing non-linear structure and outlier predictions (right).</i></sub>
</div>

<br/>

<div align="center">
  <img src="assets/feature_coefficients.png" alt="Standardized Linear Regression Weights" width="80%"/>
  <br/><sub><i>Figure 4: Standardized regression weights (1-SD effect size) — geography (<code>Latitude</code>, <code>Longitude</code>) and <code>MedInc</code> exert the largest influence once unit scales are normalized.</i></sub>
</div>

---

## Installation & Execution

```bash
git clone https://github.com/Hadjerkhaw/california-dreams.git
cd california-dreams
python -m venv venv
source venv/bin/activate # On Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/california_housing_regression.ipynb
```

---

## Key Findings, Limitations & Future Work

* **Key Findings:** Median income and coastal geography dominate California housing valuation, with OLS Linear Regression providing a transparent `R² = 0.5758` baseline.
* **Limitations:** Linear combinations of raw `Latitude` and `Longitude` cannot capture localized coastal pockets or non-linear neighborhood effects, and extreme `AveRooms` / `AveOccup` ratios distort predictions.
* **Future Improvements:** Engineer spatial distance features (distance to SF/LA coastline), apply log transforms to skewed ratios, and benchmark Gradient Boosted Trees or Random Forests.
