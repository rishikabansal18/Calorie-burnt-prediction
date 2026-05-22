"""
Calorie Burnt Prediction - Full ML Pipeline
============================================
Run: python train.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
import pickle

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("[INFO] XGBoost not installed. Skipping XGBoost model.")

warnings.filterwarnings("ignore")
os.makedirs("models", exist_ok=True)
os.makedirs("plots", exist_ok=True)

# ─────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────
def load_data():
    """Load and merge exercise + calories CSVs."""
    print("\n[1/6] Loading data...")

    # If you have the Kaggle CSVs, place them in the data/ folder.
    # Otherwise we generate a realistic synthetic dataset for demonstration.
    exercise_path = "data/exercise.csv"
    calories_path = "data/calories.csv"

    if os.path.exists(exercise_path) and os.path.exists(calories_path):
        exercise = pd.read_csv(exercise_path)
        calories = pd.read_csv(calories_path)
        df = pd.merge(exercise, calories, on="User_ID")
        print(f"   Loaded real dataset: {df.shape[0]} rows")
    else:
        print("   Real CSVs not found → generating synthetic dataset (15,000 rows)")
        np.random.seed(42)
        n = 15000
        gender = np.random.choice(["male", "female"], n)
        age = np.random.randint(20, 80, n)
        height = np.where(gender == "male",
                          np.random.normal(175, 8, n),
                          np.random.normal(163, 7, n))
        weight = np.where(gender == "male",
                          np.random.normal(80, 15, n),
                          np.random.normal(65, 12, n))
        duration = np.random.randint(10, 90, n)
        heart_rate = np.random.normal(95, 18, n).clip(60, 180)
        body_temp = np.random.normal(38.5, 0.7, n).clip(37, 41)

        # Realistic calorie formula (approximate MET-based)
        calories_val = (
            duration * 0.9
            + heart_rate * 0.8
            + weight * 0.4
            - age * 0.3
            + body_temp * 5
            + np.where(gender == "male", 20, 0)
            + np.random.normal(0, 8, n)
        ).clip(10, 400)

        df = pd.DataFrame({
            "Gender": gender,
            "Age": age,
            "Height": height.round(1),
            "Weight": weight.round(1),
            "Duration": duration,
            "Heart_Rate": heart_rate.round(1),
            "Body_Temp": body_temp.round(1),
            "Calories": calories_val.round(1),
        })

    print(f"   Shape: {df.shape}")
    return df


# ─────────────────────────────────────────
# 2. EDA
# ─────────────────────────────────────────
def run_eda(df):
    print("\n[2/6] Running EDA...")
    print(df.describe().round(2).to_string())
    print(f"\n   Missing values:\n{df.isnull().sum()}")

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle("Calorie Burnt Prediction — EDA", fontsize=15, fontweight="bold")

    numeric_cols = ["Duration", "Heart_Rate", "Body_Temp", "Weight", "Age", "Calories"]
    colors = ["#1D9E75", "#5DCAA5", "#378ADD", "#EF9F27", "#7F77DD", "#D85A30"]
    for ax, col, c in zip(axes.flatten(), numeric_cols, colors):
        ax.hist(df[col], bins=40, color=c, alpha=0.8, edgecolor="white")
        ax.set_title(col, fontsize=12)
        ax.set_ylabel("Count")
        ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig("plots/01_distributions.png", dpi=120, bbox_inches="tight")
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Correlations & Calories by Gender", fontsize=13)

    corr_cols = ["Duration", "Heart_Rate", "Body_Temp", "Weight", "Age", "Height", "Calories"]
    corr = df[corr_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, ax=axes[0], annot=True, fmt=".2f",
                cmap="RdYlGn", center=0, linewidths=0.5,
                cbar_kws={"shrink": 0.8})
    axes[0].set_title("Correlation matrix")

    if "Gender" in df.columns:
        for g, c in zip(["male", "female"], ["#378ADD", "#D4537E"]):
            sub = df[df["Gender"] == g]["Calories"]
            axes[1].hist(sub, bins=40, alpha=0.7, color=c, label=g.capitalize(), edgecolor="white")
        axes[1].set_title("Calories by gender")
        axes[1].set_xlabel("Calories")
        axes[1].set_ylabel("Count")
        axes[1].legend()
        axes[1].spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig("plots/02_correlations.png", dpi=120, bbox_inches="tight")
    plt.close()

    print("   Plots saved → plots/")


# ─────────────────────────────────────────
# 3. PREPROCESSING
# ─────────────────────────────────────────
def preprocess(df):
    print("\n[3/6] Preprocessing...")
    df = df.copy()

    # Encode gender
    le = LabelEncoder()
    df["Gender"] = le.fit_transform(df["Gender"])

    # Feature engineering
    df["BMI"] = (df["Weight"] / (df["Height"] / 100) ** 2).round(2)
    df["Heart_rate_intensity"] = (df["Heart_Rate"] / df["Age"]).round(3)
    df["Calories_per_min"] = None  # target leak — don't add this to X!

    features = [
        "Gender", "Age", "Height", "Weight",
        "Duration", "Heart_Rate", "Body_Temp",
        "BMI", "Heart_rate_intensity"
    ]
    target = "Calories"

    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"   Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")
    return X_train, X_test, y_train, y_test, features


# ─────────────────────────────────────────
# 4. TRAIN MODELS
# ─────────────────────────────────────────
def train_models(X_train, X_test, y_train, y_test):
    print("\n[4/6] Training models...")

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge":             Ridge(alpha=1.0),
        "Lasso":             Lasso(alpha=0.1),
        "Random Forest":     RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
    }
    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBRegressor(n_estimators=100, random_state=42,
                                          verbosity=0, n_jobs=-1)

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    results = {}
    for name, model in models.items():
        # Tree-based models don't need scaling
        if name in ("Random Forest", "Gradient Boosting", "XGBoost"):
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
        else:
            model.fit(X_train_sc, y_train)
            preds = model.predict(X_test_sc)

        mae  = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2   = r2_score(y_test, preds)
        results[name] = {"MAE": mae, "RMSE": rmse, "R2": r2, "model": model, "preds": preds}
        print(f"   {name:22s} | MAE={mae:.2f}  RMSE={rmse:.2f}  R²={r2:.4f}")

    return results, scaler


# ─────────────────────────────────────────
# 5. EVALUATE & PLOT
# ─────────────────────────────────────────
def evaluate(results, y_test):
    print("\n[5/6] Evaluating & plotting...")

    names  = list(results.keys())
    r2s    = [results[n]["R2"]   for n in names]
    maes   = [results[n]["MAE"]  for n in names]
    rmses  = [results[n]["RMSE"] for n in names]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Model Comparison", fontsize=14, fontweight="bold")
    palette = ["#9FE1CB"] * len(names)

    best_idx = int(np.argmax(r2s))
    for ax, vals, title, fmt in zip(
        axes,
        [r2s, maes, rmses],
        ["R² Score (higher = better)", "MAE (lower = better)", "RMSE (lower = better)"],
        ["{:.4f}", "{:.2f}", "{:.2f}"]
    ):
        bars = ax.bar(names, vals, color=palette, edgecolor="white")
        bars[best_idx].set_color("#1D9E75")
        ax.set_title(title, fontsize=11)
        ax.set_xticklabels(names, rotation=30, ha="right", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(vals) * 0.01,
                    fmt.format(v), ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig("plots/03_model_comparison.png", dpi=120, bbox_inches="tight")
    plt.close()

    # Actual vs predicted for best model
    best_name = names[best_idx]
    best_preds = results[best_name]["preds"]
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(y_test, best_preds, alpha=0.3, s=8, color="#1D9E75", label="Predictions")
    mn, mx = y_test.min(), y_test.max()
    ax.plot([mn, mx], [mn, mx], "r--", lw=1.5, label="Perfect prediction")
    ax.set_xlabel("Actual Calories", fontsize=12)
    ax.set_ylabel("Predicted Calories", fontsize=12)
    ax.set_title(f"Actual vs Predicted — {best_name}\nR²={results[best_name]['R2']:.4f}", fontsize=12)
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig("plots/04_actual_vs_predicted.png", dpi=120, bbox_inches="tight")
    plt.close()

    print(f"   Best model: {best_name} (R²={results[best_name]['R2']:.4f})")
    # Prefer XGBoost if available
    preferred = ["XGBoost", "Gradient Boosting", "Random Forest"]
    for p in preferred:
        if p in results:
            print(f"   Saving: {p}")
            return p, results[p]["model"]
    return best_name, results[best_name]["model"]


# ─────────────────────────────────────────
# 6. SAVE MODEL
# ─────────────────────────────────────────
def save_model(model, scaler, features, best_name):
    print("\n[6/6] Saving model...")
    artifact = {
        "model": model,
        "scaler": scaler,
        "features": features,
        "model_name": best_name,
    }
    with open("models/best_model.pkl", "wb") as f:
        pickle.dump(artifact, f)
    print("   Saved → models/best_model.pkl")


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
if __name__ == "__main__":
    df = load_data()
    run_eda(df)
    X_train, X_test, y_train, y_test, features = preprocess(df)
    results, scaler = train_models(X_train, X_test, y_train, y_test)
    best_name, best_model = evaluate(results, y_test)
    save_model(best_model, scaler, features, best_name)
    print("\n✅ Pipeline complete. Run `streamlit run app/app.py` to launch the web app.")
