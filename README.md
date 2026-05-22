# 🔥 Calorie Burnt Prediction

A complete end-to-end machine learning project that predicts calories burnt during exercise based on biometric and workout features.

---

## Project structure

```
calorie-burnt-prediction/
├── train.py                  ← Full ML pipeline (run this first)
├── requirements.txt
├── data/
│   ├── exercise.csv          ← Download from Kaggle (optional)
│   └── calories.csv          ← Download from Kaggle (optional)
├── models/
│   └── best_model.pkl        ← Saved after training
├── plots/                    ← Auto-generated EDA & evaluation plots
├── notebooks/
│   └── calorie_prediction.ipynb  ← Full EDA + SHAP notebook
└── app/
    └── app.py                ← Streamlit web app
```

---

## Quickstart

```bash
# 1. Clone / download this folder
# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Add Kaggle CSVs to data/
#    Download from: https://www.kaggle.com/datasets/fmendes/fmendesdat263xdemos
#    Without them, synthetic data is generated automatically

# 4. Train the model
python train.py

# 5. Launch the web app
streamlit run app/app.py

# 6. Or open the notebook
jupyter notebook notebooks/calorie_prediction.ipynb
```

---

## Dataset

| File | Columns |
|---|---|
| `exercise.csv` | User_ID, Gender, Age, Height, Weight, Duration, Heart_Rate, Body_Temp |
| `calories.csv` | User_ID, Calories (target) |

**Source:** [Kaggle — Calories Burnt Prediction](https://www.kaggle.com/datasets/fmendes/fmendesdat263xdemos)  
If CSVs are absent, the pipeline generates 15,000 rows of realistic synthetic data automatically.

---

## Features used

| Feature | Type | Description |
|---|---|---|
| Gender | Categorical | Encoded as 0/1 |
| Age | Numerical | Years |
| Height | Numerical | cm |
| Weight | Numerical | kg |
| Duration | Numerical | Exercise minutes |
| Heart_Rate | Numerical | Average BPM |
| Body_Temp | Numerical | °C |
| BMI | Engineered | Weight / Height² |
| Heart_rate_intensity | Engineered | Heart_Rate / Age |

---

## Models trained

| Model | Notes |
|---|---|
| Linear Regression | Baseline |
| Ridge | L2 regularization |
| Lasso | L1 regularization |
| Random Forest | Ensemble, no scaling needed |
| Gradient Boosting | Strong baseline |
| XGBoost | Best performer (~98% R²) |

---

## Results (typical on synthetic data)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| XGBoost | ~2.1 | ~3.0 | ~0.98 |
| Random Forest | ~2.4 | ~3.4 | ~0.97 |
| Gradient Boosting | ~2.6 | ~3.7 | ~0.97 |
| Ridge | ~8.1 | ~10.5 | ~0.87 |

---

## Streamlit app features

- Interactive sliders for all inputs
- Live calorie prediction
- BMI calculator
- Heart rate zone indicator
- Feature importance chart
- Visual burn level gauge

---

## Resume highlights

- End-to-end pipeline: EDA → preprocessing → training → deployment
- Feature engineering (BMI, heart rate intensity)
- Multi-model comparison with evaluation metrics (MAE, RMSE, R²)
- Hyperparameter tuning with GridSearchCV
- SHAP explainability
- Deployed as interactive Streamlit web app
- Pickle-based model serialization

---

## Tech stack

`Python` · `Pandas` · `NumPy` · `Scikit-learn` · `XGBoost` · `Matplotlib` · `Seaborn` · `SHAP` · `Streamlit`
