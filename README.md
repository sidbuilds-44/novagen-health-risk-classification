# NovaGen Health Risk Classification

A supervised machine learning notebook comparing linear, distance-based, tree-ensemble, and voting classifiers on `novagen_dataset.csv` to predict binary health risk (`Target`), prioritizing **recall** so fewer high-risk cases are missed.

## Dataset
- **File:** `novagen_dataset.csv` (9,549 rows, 23 columns, 0 missing values)
- **Target:** `Target` (binary: `0` = 4,570 rows, `1` = 4,979 rows)
- **Features (22):** Clinical, lifestyle, and encoded demographic/diet attributes (`Age`, `BMI`, `Blood_Pressure`, `Cholesterol`, `Glucose_Level`, `Heart_Rate`, `Sleep_Hours`, `Exercise_Hours`, `Water_Intake`, `Stress_Level`, `Smoking`, `Alcohol`, `Diet`, `MentalHealth`, `PhysicalActivity`, `MedicalHistory`, `Allergies`, `Diet_Type__Vegan`, `Diet_Type__Vegetarian`, `Blood_Group_AB`, `Blood_Group_B`, `Blood_Group_O`).

## Preprocessing & Split
- **Train/Test Split:** Stratified `80/20` split (`test_size=0.2, random_state=42`), resulting in **1,910 test samples** (`0`: 914, `1`: 996).
- **Feature Scaling:** `StandardScaler` fit on `x_train` and applied to `x_test` for scale-sensitive models (`LogisticRegression`, `KNeighborsClassifier`, and `VotingClassifier`). Tree ensembles (`RandomForestClassifier`, `GradientBoostingClassifier`) were trained on unscaled features.

## Model Comparison (Test Set, $n = 1{,}910$)

| Model | Accuracy | Recall (Class 1) | Precision (Class 1) | F1-Score (Class 1) |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression (`liblinear`, L2) | 0.8141 | 0.8283 | 0.82 | 0.82 |
| K-Nearest Neighbors (`k=5`, Euclidean) | 0.8832 | 0.8835 | 0.89 | 0.89 |
| Voting Classifier (Soft: LR + KNN + RF) | 0.9157 | 0.9297 | 0.91 | 0.92 |
| Gradient Boosting (`n_estimators=150`, `max_depth=3`) | 0.9304 | 0.9498 | 0.92 | 0.93 |
| **Random Forest (`n_estimators=200`)** | **0.9382** | **0.9588** | **0.93** | **0.94** |

**Selected Model:** **Random Forest** achieved the highest accuracy (**93.82%**) and recall (**95.88%**).

## Project Structure
```text
├── notebooks/
│   └── novagen_classification.ipynb
├── data/
│   └── novagen_dataset.csv
├── requirements.txt
└── README.md
```

## Setup & Usage
```bash
pip install -r requirements.txt
jupyter notebook notebooks/novagen_classification.ipynb
```
