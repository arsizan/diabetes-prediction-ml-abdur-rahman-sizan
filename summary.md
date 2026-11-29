# Diabetes Prediction System: One-Page Summary

**Author:** Md. Abdur Rahman Sizan · **Course:** Shohojcoding MLB Batch-2 · **Education only, not a medical tool**

**Problem.** Classify the self-reported survey indicator `Diabetes_binary` (0 = no diabetes, 1 = prediabetes or diabetes) from 21 health and lifestyle answers, and evaluate the classifier honestly under class imbalance.

**Dataset.** CDC Diabetes Health Indicators, UCI Machine Learning Repository dataset 891 (BRFSS 2015 survey; <https://doi.org/10.24432/C53919>). The full binary file was used: 253,680 respondents, 21 predictors, no missing values, all values in their documented ranges. Classes: 86.07% class 0 and 13.93% class 1. The 24,206 duplicate rows (9.54%) were kept, because identical coarse survey answers can come from different people.

**Preprocessing.** 80/20 stratified split (`random_state=42`); the test set was used only for final evaluation. A `ColumnTransformer` inside a `Pipeline`, fitted on training data only: binary features kept as 0/1; `BMI`, `MentHlth` and `PhysHlth` median-imputed and standardised for the linear models; ordinal features (`GenHlth`, `Age`, `Education`, `Income`) one-hot encoded for the linear models (chosen over scaled codes by cross-validation) and kept as ordered codes for tree models. Imbalance was handled with balanced class weights, without copying or creating rows.

**Models.** Majority-class baseline, Logistic Regression, linear SVM, Random Forest and Gradient Boosting, tuned with 5-fold stratified cross-validation on the training set using PR-AUC.

**Best model: Gradient Boosting** (`HistGradientBoostingClassifier`), selected by cross-validated PR-AUC (0.4349) before using the test set.

| Test set (50,736) | Accuracy | Precision (1) | Recall (1) | F1 (1) | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Baseline | 0.8607 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1393 |
| Gradient Boosting, threshold 0.5 | 0.7199 | 0.3059 | 0.7962 | 0.4420 | 0.8268 | 0.4225 |
| Gradient Boosting, threshold 0.660 | 0.8095 | 0.3827 | 0.5992 | 0.4671 | 0.8268 | 0.4225 |

The 0.660 threshold was chosen from out-of-fold predictions on the training data (best F1). Compared with 0.5 it cuts false alarms by 46% (12,770 to 6,834) but misses almost twice as many positive cases (1,441 to 2,833). The baseline's 86% accuracy with zero recall shows why accuracy alone is misleading here.

**Three major findings**

1. **Self-rated general health is the strongest signal.** The class-1 rate rises from 2.5% ("excellent") to 37.9% ("poor"), and `GenHlth` is the most important feature for the model.
2. **Cardiometabolic factors cluster with diabetes.** The rate is 24.4% with high blood pressure vs 6.0% without; the median BMI is 31 in class 1 vs 27 in class 0. BMI, high cholesterol, high blood pressure and age follow `GenHlth` in importance.
3. **Strong socioeconomic gradient.** The rate falls from 26.2% (income $10-15k) to 8.0% ($75k+), and from 29.3% to 9.7% across education levels. This is an association, not a cause, and it carries into the model's errors.

**Limitation.** The model's errors are unevenly spread across groups: it finds only 30% of positive cases among people aged 18-44 versus 64% among people 65+, and 46% for incomes of $50k or more versus 74% under $25k. Combined with self-reported 2015 US survey data, uncalibrated scores (average 0.376 vs a prevalence of 0.139) and no clinical validation, the model is suitable for learning only, not for screening or diagnosis.
