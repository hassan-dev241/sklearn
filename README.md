# Heart Disease Classifier

A random forest that predicts whether a patient has heart disease from 13 clinical measurements, built with scikit-learn. It reaches **about 83% accuracy** in 5-fold cross-validation. The full work is in [heart-disease-classifier.ipynb](heart-disease-classifier.ipynb).

This is a learning project, not a medical tool.

## Dataset

`heart-disease.csv` holds 303 patients, 13 features and a `target` column. It is a widely shared version of the Cleveland data from the [UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease) (Janosi, Steinbrunn, Pfisterer and Detrano, 1989).

- **Features:** age, sex, chest pain type, resting blood pressure, cholesterol, maximum heart rate, exercise-induced angina and others.
- **Classes:** 165 patients have `target` = 1 and 138 have `target` = 0.
- **Label meaning:** in this version of the file the labels appear to be reversed from the UCI original, so `target` = 0 means heart disease and 1 means no heart disease. This does not change the accuracy, but it matters when reading a prediction.

## Approach

1. **Split:** 75% train (227 patients) and 25% test (76 patients).
2. **Baseline model:** `RandomForestClassifier` with default settings (100 trees). Random forests work on these numeric columns without scaling.
3. **Evaluation:** accuracy, precision, recall, F1 and a confusion matrix.
4. **Tuning:** 100 to 190 trees, compared with 5-fold cross-validation and `GridSearchCV`. The best setting was 120 trees.
5. **Saving:** the model is saved with `pickle` and loaded back.

## Results

| Model | Measured on | Accuracy |
|---|---|---|
| Always predict the larger class | All 303 patients | 54.5% |
| Random forest, 100 trees | One test split (76 patients) | 81.6% |
| **Random forest, 120 trees** | **5-fold cross-validation** | **82.8%** |

Detail for the 100-tree model on the test split:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| `target` = 0 | 0.78 | 0.83 | 0.81 |
| `target` = 1 | 0.85 | 0.80 | 0.82 |

The cross-validation score is the one to trust. The train/test split is not seeded and the test set is small, so single-split accuracy changes on every run (between 76% and 89% in repeated runs). Changing the number of trees made little difference.

## How to run

Requires Python 3.12 or newer.

```bash
git clone https://github.com/hassan-dev241/heart-disease-classifier.git
cd heart-disease-classifier

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install numpy==2.5.3 pandas==3.0.5 matplotlib==3.11.2 scikit-learn==1.9.1 joblib==1.6.0 notebook==7.7.0
jupyter notebook heart-disease-classifier.ipynb
```

Then choose **Run > Run All Cells**. Running it overwrites `random_forest_v1.pkl` with a newly trained model.

## Using the saved model

```python
import pickle
import pandas as pd

with open("random_forest_v1.pkl", "rb") as f:
    model = pickle.load(f)

patients = pd.read_csv("heart-disease.csv").drop("target", axis=1)
print(model.predict(patients.head()))
```

The saved file is the last model from the tuning loop (190 trees, 81.8% in cross-validation). It needs scikit-learn 1.9.1. Only load pickle files you trust.

## Files

| File | Description |
|---|---|
| `heart-disease-classifier.ipynb` | Training, evaluation and tuning |
| `heart-disease.csv` | The dataset |
| `random_forest_v1.pkl` | The saved model |
