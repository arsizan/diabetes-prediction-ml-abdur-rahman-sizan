# Diabetes Prediction System

An end-to-end machine learning classification project that predicts the survey-based diabetes indicator `Diabetes_binary` from 21 health and lifestyle features in the CDC BRFSS 2015 survey.

> **Medical disclaimer: education only.** This project was built to practise machine learning. The target is a *self-reported* survey answer, not a verified clinical diagnosis, and the model has not been clinically validated. Its output is **not** a diagnosis, a prediction of future diabetes, or medical advice, and it must not be used to screen, diagnose or treat anyone. If you are worried about diabetes, talk to a qualified health professional.

**Author:** Md. Abdur Rahman Sizan ([@arsizan](https://github.com/arsizan))
**Course:** Shohojcoding MLB Batch-2 · Instructor: Md. Mahabub Hasan Mamun

---

## Dataset

| | |
|---|---|
| Name | CDC Diabetes Health Indicators |
| Official source | UCI Machine Learning Repository, dataset 891: <https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators> |
| File used | `diabetes_binary_health_indicators_BRFSS2015.csv`, the **full binary file** with **253,680 rows**, 21 predictors and the target (not the 70,692-row balanced subset) |
| Survey year | 2015 (Behavioral Risk Factor Surveillance System, a US telephone health survey run by the CDC). The UCI repository linked the dataset in 2023; the data itself is from 2015. |
| Target | `Diabetes_binary`: **0** = no diabetes, **1** = prediabetes or diabetes (self-reported) |
| Class balance | 218,334 class 0 (86.07%) · 35,346 class 1 (13.93%) |

**Citation:** CDC Diabetes Health Indicators [Dataset]. (2017). UCI Machine Learning Repository. <https://doi.org/10.24432/C53919>

The CSV is included in this repository so the notebook runs as-is. It is public, de-identified survey data with no personal identifiers. If the file is missing, the notebook downloads the same dataset from UCI automatically.

## Repository contents

| File | What it is |
|---|---|
| `diabetes_prediction.ipynb` | The full project: data checks, EDA, preprocessing, models, evaluation, prediction demo and conclusion, saved with all outputs |
| `diabetes_binary_health_indicators_BRFSS2015.csv` | The dataset (253,680 rows) |
| `summary.pdf` / `summary.md` | One-page project summary |
| `requirements.txt` | Python packages needed to run the notebook |

## Method

1. **Data checks:** shape, types, missing values (none), duplicates (24,206 rows, 9.54%, kept because identical survey answers can come from different people), and value ranges for every column.
2. **EDA:** 11 plots in total, including the target distribution, BMI by class, and the diabetes rate by age, general health, high blood pressure, income and education, plus a correlation heatmap, with written findings.
3. **Split:** 80/20 stratified train/test split (`random_state=42`). The test set is used only for the final evaluation.
4. **Preprocessing** in a scikit-learn `ColumnTransformer` + `Pipeline` fitted on training data only:
   - binary features kept as 0/1;
   - numeric features (`BMI`, `MentHlth`, `PhysHlth`) median-imputed and standardised for the linear models;
   - ordinal features (`GenHlth`, `Age`, `Education`, `Income`) compared as scaled ordered codes vs one-hot encoding through cross-validation. One-hot was slightly better for the linear models.
5. **Models:** majority-class baseline, Logistic Regression, linear Support Vector Machine (`LinearSVC`), Random Forest and Gradient Boosting (`HistGradientBoostingClassifier`), all with balanced class weights. Hyperparameters were tuned with 5-fold stratified cross-validation on the training set, using PR-AUC as the score.
6. **Model selection:** Gradient Boosting had the best cross-validated PR-AUC (0.4349) and was chosen before looking at the test set.
7. **Threshold:** chosen from out-of-fold predictions on the training set (best F1), never from the test set.

## Results (test set, 50,736 respondents)

At the default threshold of 0.5:

| Model | Accuracy | Precision (1) | Recall (1) | F1 (1) | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Baseline (always "no diabetes") | 0.8607 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1393 |
| Logistic Regression | 0.7289 | 0.3099 | 0.7710 | 0.4421 | 0.8214 | 0.3997 |
| Linear SVM | 0.7254 | 0.3074 | 0.7749 | 0.4402 | 0.8211 | 0.4005 |
| Random Forest | 0.7461 | 0.3224 | 0.7466 | 0.4504 | 0.8245 | 0.4199 |
| **Gradient Boosting (selected)** | 0.7199 | 0.3059 | 0.7962 | 0.4420 | **0.8268** | **0.4225** |

The selected model at its tuned threshold of **0.660**:

| Accuracy | Precision (1) | Recall (1) | F1 (1) | TP | FN | FP | TN |
|---|---|---|---|---|---|---|---|
| 0.8095 | 0.3827 | 0.5992 | 0.4671 | 4,236 | 2,833 | 6,834 | 36,833 |

**What this means:** the baseline is 86% accurate but finds no positive cases, so accuracy is not a useful score here. The selected model ranks people about 3 times better than chance on PR-AUC. Raising the threshold from 0.5 to 0.660 cuts false alarms by 46% but almost doubles the number of missed positive cases; the right setting depends on whether missing a case or raising a false alarm costs more.

## Key findings

- Self-rated general health is the strongest signal: the class-1 rate rises from 2.5% ("excellent") to 37.9% ("poor").
- High blood pressure (24.4% vs 6.0%), high cholesterol, higher BMI (median 31 vs 27) and older age are clearly associated with the positive class.
- There is a strong income and education gradient (26.2% at $10-15k income vs 8.0% at $75k+), which is an association, not a cause.

## Limitations

- Self-reported, cross-sectional 2015 US survey data: undiagnosed cases are counted as negative, and patterns may not hold today or in other countries.
- Performance differs between groups: recall is 0.30 for ages 18-44 but 0.64 for 65+, 0.46 for incomes of $50k or more vs 0.74 under $25k, and 0.47 for college graduates vs 0.68 for high school or less. It is similar for women and men.
- Model scores are not calibrated probabilities (average score 0.376 vs a real prevalence of 0.139).
- No external clinical validation.

## How to run

**On your computer**

```bash
git clone <this-repository-url>
cd <repository-folder>
pip install -r requirements.txt
jupyter notebook diabetes_prediction.ipynb
```

Then run all cells (Kernel → Restart & Run All). It takes about 3-4 minutes on a normal laptop.

**On Kaggle or Google Colab:** upload `diabetes_prediction.ipynb`, then either upload the CSV next to it (Colab) or add it as a dataset (Kaggle). The notebook finds the file automatically. If it cannot find the CSV and the session has internet access, it downloads the data from UCI; run `pip install ucimlrepo` first if that package is missing.

All randomness is fixed with `random_state=42`. Exact numbers can differ slightly with other library versions; the saved outputs in the notebook come from scikit-learn 1.9.
