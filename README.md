# Scikit-Learn Intro: Heart Disease Classification

A walkthrough of the end-to-end scikit-learn workflow, using a heart disease dataset to predict whether a patient has heart disease (`target`).

## Workflow covered

1. **Getting the data ready:** split features (`X`) and target (`y`), then `train_test_split`.
2. **Choosing a model:** `RandomForestClassifier` and its hyperparameters.
3. **Fitting and predicting:** train the model and make predictions on the test set.
4. **Evaluating:** accuracy, `classification_report` and `confusion_matrix`.
5. **Improving:** trying different `n_estimators`, `cross_val_score`, and `GridSearchCV`.
6. **Saving and loading models:** with both `pickle` and `joblib`.

## Files

| File | Description |
|---|---|
| `sklearn-intro.ipynb` | The notebook |
| `heart-disease (3).csv` | The dataset |
| `random_forest_v1.pkl` | Model saved with pickle |
| `random_forest_v1.joblip` | Model saved with joblib |

## Tools

Python · pandas · NumPy · Matplotlib · scikit-learn
