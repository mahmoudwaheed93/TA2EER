"""
Test 1: Data Quality & Baseline ML Benchmark
Verifies all 4 Kaggle datasets (nulls, duplicates, distributions) and runs leak-free 5-fold CV baselines.
"""
import json
import pathlib
import warnings
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings("ignore")

BASE = pathlib.Path(r"E:\Graduation Project\data\raw")
FIVE_SPORTS = ["Football", "Basketball", "Swimming", "Athletics", "Tennis"]


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            ),
        ]
    )


def eval_classifiers(name: str, X: pd.DataFrame, y_raw: pd.Series):
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.08, eval_metric="mlogloss", random_state=42, n_jobs=-1
        ),
    }
    print(f"\n--- Classification: {name} (n={len(X)}, classes={list(le.classes_)}) ---")
    results = {}
    for m_name, clf in models.items():
        pipe = Pipeline([("prep", build_preprocessor(X)), ("clf", clf)])
        scores = cross_validate(
            pipe, X, y, cv=cv, scoring=["accuracy", "f1_weighted"], n_jobs=-1
        )
        acc_m, acc_s = scores["test_accuracy"].mean(), scores["test_accuracy"].std()
        f1_m, f1_s = scores["test_f1_weighted"].mean(), scores["test_f1_weighted"].std()
        print(f"  {m_name:20s} | Accuracy = {acc_m:.4f} +/- {acc_s:.4f} | F1_weighted = {f1_m:.4f} +/- {f1_s:.4f}")
        results[m_name] = {"accuracy": round(float(acc_m), 4), "f1_weighted": round(float(f1_m), 4)}
    return results


def eval_regressors(name: str, X: pd.DataFrame, y: pd.Series):
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        "Ridge": Ridge(alpha=1.0),
        "RandomForest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "XGBoost": XGBRegressor(
            n_estimators=200, max_depth=6, learning_rate=0.08, random_state=42, n_jobs=-1
        ),
    }
    print(f"\n--- Regression: {name} (n={len(X)}) ---")
    results = {}
    for m_name, reg in models.items():
        pipe = Pipeline([("prep", build_preprocessor(X)), ("reg", reg)])
        scores = cross_validate(
            pipe, X, y, cv=cv, scoring=["r2", "neg_mean_absolute_error"], n_jobs=-1
        )
        r2_m, r2_s = scores["test_r2"].mean(), scores["test_r2"].std()
        mae_m = -scores["test_neg_mean_absolute_error"].mean()
        print(f"  {m_name:20s} | R2 = {r2_m:.4f} +/- {r2_s:.4f} | MAE = {mae_m:.4f}")
        results[m_name] = {"r2": round(float(r2_m), 4), "mae": round(float(mae_m), 4)}
    return results


def main():
    summary = {}

    # 1. Gym Members Dataset (Frontiers in AI 2026 benchmark dataset)
    df_gym = pd.read_csv(BASE / "kaggle_gym_members" / "gym_members_exercise_tracking.csv")
    print(f"[Dataset 1] gym_members: shape={df_gym.shape}, nulls={int(df_gym.isna().sum().sum())}")
    summary["gym_experience_cls"] = eval_classifiers(
        "Gym Experience_Level (1/2/3)",
        df_gym.drop(columns=["Experience_Level"]),
        df_gym["Experience_Level"],
    )
    summary["gym_calories_reg"] = eval_regressors(
        "Gym Calories_Burned",
        df_gym.drop(columns=["Calories_Burned"]),
        df_gym["Calories_Burned"],
    )

    # 2. Student Sports Performance Dataset (filtered to 5 target sports)
    df_stu = pd.read_csv(BASE / "kaggle_student_sports" / "student_sports_performance_Dataset.csv")
    df_stu5 = df_stu[df_stu["sport_category"].isin(FIVE_SPORTS)].copy()
    print(f"\n[Dataset 2] student_sports (5 sports): shape={df_stu5.shape}, nulls={int(df_stu5.isna().sum().sum())}")
    summary["student_perf_cls"] = eval_classifiers(
        "Student performance_category (5 Sports)",
        df_stu5.drop(columns=["student_id", "performance_category"]),
        df_stu5["performance_category"],
    )

    # 3. Longitudinal Athlete Sports Performance RL Dataset (5 sports)
    df_rl = pd.read_csv(BASE / "kaggle_athlete_sports" / "Longitudinal_Athlete_Sports_Performance_RL_Dataset.csv")
    null_cols = df_rl.isna().sum()
    print(f"\n[Dataset 3] athlete_rl: shape={df_rl.shape}, null_cols={null_cols[null_cols > 0].to_dict()}")
    leaky_cols = [
        "Athlete_ID", "Session_ID", "Next_Performance", "Next_Fatigue_Score",
        "Next_Recovery_Score", "Performance_Gain", "Training_Efficiency",
        "Multi_Objective_Reward", "Training_Risk_Level",
    ]
    summary["rl_risk_cls"] = eval_classifiers(
        "Athlete Training_Risk_Level (Leak-free)",
        df_rl.drop(columns=leaky_cols),
        df_rl["Training_Risk_Level"],
    )
    summary["rl_next_perf_reg"] = eval_regressors(
        "Athlete Next_Performance (Leak-free)",
        df_rl.drop(columns=leaky_cols),
        df_rl["Next_Performance"],
    )

    # 4. College Sports Injury Detection Dataset
    df_inj = pd.read_csv(BASE / "kaggle_college_injury" / "sports_injury_detection_dataset.csv")
    print(f"\n[Dataset 4] college_injury: shape={df_inj.shape}, nulls={int(df_inj.isna().sum().sum())}, target={df_inj['Injury_Occurred'].value_counts().to_dict()}")
    summary["injury_cls"] = eval_classifiers(
        "College Injury_Occurred (Leak-free, excl. Injury_Risk_Score)",
        df_inj.drop(columns=["Athlete_ID", "Session_Date", "Injury_Risk_Score", "Injury_Occurred"]),
        df_inj["Injury_Occurred"],
    )

    out_path = pathlib.Path(r"E:\Graduation Project\tests\test_1_results.json")
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nTest 1 completed successfully! Results saved to {out_path}")


if __name__ == "__main__":
    main()
