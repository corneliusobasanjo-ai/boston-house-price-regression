# Boston House Price Prediction: Linear Regression & Price-Driver Analysis

An end-to-end regression project that predicts median house prices in Boston-area towns and suburbs, and identifies **which neighbourhood factors drive property value**. The model is a statistically validated Ordinary Least Squares (OLS) model, interpreted for real-estate and policy decisions.

> Machine Learning (Regression) project, **Applied AI and Data Science Program – MIT Professional Education**

---

## Results at a glance

| Metric (original price scale) | Train | Test (unseen) |
|---|:---:|:---:|
| R² | 0.767 | **0.744** |
| RMSE ($1,000s) | 4.50 | **4.33** |
| MAE ($1,000s) | 3.05 | **2.59** |
| MAPE | 14.2% | **12.4%** |

- **5-fold cross-validation:** mean R² = 0.753. Performance does not depend on one lucky train/test split.
- **Regression assumptions checked:** residuals are centred on zero and approximately normal, and the Goldfeld–Quandt test (p = 0.70) supports constant error variance.
- **No sign of overfitting:** train and test R² differ by only about 2 points.

---

## Business question

What should a developer, investor or city planner focus on to understand and raise property values? The project had two goals:
1. **Predict** median home value (`MEDV`) from 12 neighbourhood features
2. **Explain** which features matter most, and by how much

## Data

506 census tracts from the Boston Standard Metropolitan Statistical Area (1970). There are 12 features, including crime rate (`CRIM`), rooms per dwelling (`RM`), nitric-oxide pollution (`NOX`), distance to employment centres (`DIS`), property-tax rate (`TAX`), pupil-teacher ratio (`PTRATIO`) and % lower-status population (`LSTAT`). The target is the median home value in $1,000s. The dataset was provided through the program and is **not included** in this repository.

---

## Approach

### 1. Exploratory data analysis
- Checked data quality: no missing values or duplicates; 80/20 train/test split (404 / 102 tracts)
- Univariate analysis of every feature (histograms, KDEs, boxplots) and of the target, which is right-skewed (skew 1.05) and capped at $50K
- Correlation analysis: `LSTAT` (r = −0.74) and `RM` (r = +0.71) are the strongest single predictors
- Found strong multicollinearity, e.g. `RAD`–`TAX` (r = 0.91)

<p align="center"><img src="images/correlation_heatmap.png" alt="Correlation heatmap" width="65%"></p>
<p align="center"><img src="images/key_features_vs_price.png" alt="Key features versus house price" width="90%"></p>

### 2. Preprocessing (leakage-safe)
- **Outlier capping** at 1.5 × IQR, with limits computed on the **training set only** and then applied to the test set
- **Min-max scaling** of continuous features (fitted on the training set), so coefficient sizes can be compared directly
- **Log-transform of the target**, `ln(1 + MEDV)`, which reduced skewness from 1.05 to −0.23

<p align="center"><img src="images/log_transform_target.png" alt="Target before and after log transform" width="80%"></p>

### 3. Modelling & validation
- OLS regression (`statsmodels`): R² = 0.777 and adjusted R² = 0.771 on the log scale; F-statistic p ≈ 10⁻¹¹⁹
- Significance testing of each predictor (9 of 12 significant at α = 0.05)
- Multicollinearity check with **Variance Inflation Factors (VIF)**
- Residual diagnostics: residuals vs fitted values, residual distribution, Q–Q plot, residual sequence, and the Goldfeld–Quandt test
- 5-fold cross-validation (`scikit-learn`)

<p align="center"><img src="images/residual_diagnostics.png" alt="Residual diagnostics" width="90%"></p>

---

## Key price drivers

Coefficients are on scaled features with a log target. Each figure is the estimated % change in median price when a feature moves from its lowest to its highest observed value, holding the other features constant: `% change = (e^β − 1) × 100`.

| Driver | Effect on median price | Implication |
|---|:---:|---|
| % lower-status population (`LSTAT`) | **−55.8%** | Neighbourhood socioeconomic conditions are the strongest single factor |
| Average rooms per dwelling (`RM`) | **+43.9%** | Living space commands the largest structural premium |
| Crime rate (`CRIM`) | **−33.5%** | Safety is a precondition for property value |
| Pupil-teacher ratio (`PTRATIO`) | **−29.1%** | Buyers pay a premium for better-resourced schools |

## Recommendations

- **Developers:** favour larger, multi-room layouts, where the price premium is clearest
- **Investors:** treat school quality and safety as leading indicators of neighbourhood value
- **Planners:** community investment, mixed-income development and school resourcing are the strongest levers for neighbourhood value
- **Next modelling steps:** use Ridge/Lasso regularization to handle multicollinearity; drop non-significant features (`ZN`, `INDUS`, `AGE`); benchmark against non-linear models such as Random Forest and Gradient Boosting

## Limitations

- **Historical data:** prices are 1970 values in $1,000s, so this is a modelling exercise, not a guide to today's market.
- **Capped target:** home values are capped at $50K, which compresses predictions at the high end.
- **Multicollinearity:** `RAD` and `CRIM` have VIF > 10, so the individual coefficients for correlated features should be read with care, even though overall predictions are stable.
- **Associations, not causes:** the coefficients describe correlations in this data. Demographic variables such as `LSTAT` need careful, responsible interpretation and should not be used for individual lending or pricing decisions.

---

## Tech stack

Python · pandas · NumPy · statsmodels · scikit-learn · SciPy · Matplotlib · Seaborn · Google Colab

## Repository structure

```
├── README.md
├── boston_house_price_regression.ipynb   # EDA → preprocessing → OLS → diagnostics → insights
├── requirements.txt
└── images/                               # figures used in this README
```

## How to run

1. Open the notebook in Google Colab or Jupyter.
2. Place the dataset CSV in your Google Drive and update the file path in the loading cell.
3. Run all cells.

---

## Author

**Cornelius Obasanjo, PhD**. Postdoctoral Fellow, MIT · Chemical Engineer applying AI/ML to materials, energy and health
[LinkedIn](https://www.linkedin.com/in/cornelius-obasanjo) · [GitHub](https://github.com/corneliusobasanjo-ai)
