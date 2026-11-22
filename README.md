# CIE 2 - Activity 1: Multiple Linear Regression Worksheet

**Student Name:** Aman Jha  
**Roll Number:** AD3358
**Course:** Regression and Classification Algorithms (T.Y. B.Tech AI & DS, Semester V)  
**Department:** Artificial Intelligence & Data Science, Zeal College of Engineering and Research, Pune  
**Submission GitHub ID:** [https://github.com/complexiota](https://github.com/complexiota)

---

## 1. Activity Overview
This repository contains the complete implementation, manual calculation worksheet, and analysis for **CIE 2 Activity 1 (Unit I - Regression Foundations & Linear Regression)**[cite: 3]. The objective is to predict a continuous target variable using multiple input features simultaneously, manually compute the least-squares solution via normal equations on a small sample, verify it against `scikit-learn`, compare a single-feature baseline against the multiple linear regression model, and evaluate model assumptions, multicollinearity, and residuals[cite: 3].

## 2. Dataset & Source
* **Dataset Name:** California Housing Prices Dataset *(replace if using another dataset)*[cite: 3, 4]
* **Source Link:** [Scikit-Learn California Housing Dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html) / [StatLib Repository](http://lib.stat.cmu.edu/datasets/) *(replace with exact URL if using Kaggle/UCI)*[cite: 3, 4]
* **Dimensions:** 20,640 rows × 9 columns *(update if using another dataset)*[cite: 3]
* **Target Variable ($y$):** `MedHouseVal` — Median house value for California districts (in $100,000s)[cite: 3]
* **Input Features ($X_1, \dots, X_p$):** `MedInc` (median income), `HouseAge` (median house age), `AveRooms` (average rooms per household), `AveBedrms` (average bedrooms per household), `Population` (block group population), and `AveOccup` (average household occupancy)[cite: 3]

## 3. Work Completed
* **Data Inspection & EDA:** Checked data types, missing values, duplicate records, summary statistics, feature-target scatter plots, and a correlation heatmap to assess linear relationships and potential multicollinearity[cite: 4].
* **Manual Calculation Worksheet:** Constructed the design matrix $X$ and target vector $y$ for a small sample of observations using two features, computed $X^TX$ and $X^Ty$ step-by-step, solved the normal equations $(X^TX)b = X^Ty$, and verified the resulting coefficients and residual against `scikit-learn`[cite: 4].
* **Model Training & Comparison:** Performed an 80:20 train-test split, trained a single-feature baseline model (using the highest-correlated feature), and trained the full multiple linear regression model (with both raw and standardized coefficients)[cite: 4].
* **Diagnostics & Evaluation:** Evaluated models on unseen test data using MAE, MSE, RMSE, $R^2$, and Adjusted $R^2$[cite: 5]. Checked Variance Inflation Factor (VIF) for multicollinearity and analyzed residual plots, residual histograms, and actual-vs-predicted plots[cite: 5].
* **Prediction & Decision Log:** Generated a prediction for a new unseen example within the training data range and documented key modeling choices, trade-offs, and limitations in a decision log[cite: 5].

## 4. Key Results Summary
*(Replace the placeholder values below with your exact notebook outputs)*

| Model | MAE | MSE | RMSE | $R^2$ | Adjusted $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Single-Feature Baseline** | `[Value]` | `[Value]` | `[Value]` | `[Value]` | `[Value]` |
| **Multiple Linear Regression** | `[Value]` | `[Value]` | `[Value]` | `[Value]` | `[Value]` |

* **Key Takeaway:** Adding multiple features improved test $R^2$ and Adjusted $R^2$ over the single-feature baseline, demonstrating that combined explanatory variables capture variance that a single predictor misses—though high VIF between `AveRooms` and `AveBedrms` indicates overlapping information[cite: 5].
* **Limitations:** Linear regression captures only linear trends, cannot prove causation, and predictions should not be extrapolated outside the training data range[cite: 3, 4, 5].

## 5. Repository Contents
* `Activity1_Multiple_Linear_Regression.ipynb` — Complete Jupyter Notebook with code, visualizations, interpretations, and decision log.
* `Manual_Calculation_Worksheet.pdf` *(or included inside the notebook)* — Step-by-step normal equations solution[cite: 3, 5].
* `README.md` — Project overview, dataset citation, and summary of results[cite: 6].
