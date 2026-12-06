"""Shared definitions for the Student Outcomes Prediction project (used by train.py and app.py)."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "student_dropout_academic_success.csv"
KAGGLE = ROOT / "data" / "personalized_learning_dataset.csv"
RESULTS = ROOT / "results"
SEED = 42

CATEGORICAL = ["Marital status", "Application mode", "Course", "Previous qualification", "Nacionality",
               "Mother's qualification", "Father's qualification", "Mother's occupation", "Father's occupation"]

COURSES = {1: "Biofuel Production Technologies", 2: "Animation and Multimedia Design",
           3: "Social Service (evening)", 4: "Agronomy", 5: "Communication Design", 6: "Veterinary Nursing",
           7: "Informatics Engineering", 8: "Equiniculture", 9: "Management", 10: "Social Service", 11: "Tourism",
           12: "Nursing", 13: "Oral Hygiene", 14: "Advertising and Marketing Management",
           15: "Journalism and Communication", 16: "Basic Education", 17: "Management (evening)"}
MARITAL = {1: "Single", 2: "Married", 3: "Widower", 4: "Divorced", 5: "Facto union", 6: "Legally separated"}


def load():
    d = pd.read_csv(DATA)
    d["Dropout"] = (d["Target"] == "Dropout").astype(int)
    return d


def stage_columns(d=None):
    """Feature sets for each stage, always taken from the raw CSV columns (ignores any added label columns)."""
    raw = list(pd.read_csv(DATA, nrows=0).columns)
    s1 = [c for c in raw if "1st sem" in c]
    s2 = [c for c in raw if "2nd sem" in c]
    enrol = [c for c in raw if c not in s1 + s2 + ["Target"]]
    return {"At enrolment": enrol, "After semester 1": enrol + s1, "After semester 2": enrol + s1 + s2}


def preprocessor(cols):
    cats = [c for c in CATEGORICAL if c in cols]
    nums = [c for c in cols if c not in cats]
    return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cats),
                              ("num", StandardScaler(), nums)])


def make_model(name, pos_rate=None, multiclass=False):
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=3000, class_weight=None if multiclass else "balanced")
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=300, class_weight=None if multiclass else "balanced",
                                      random_state=SEED, n_jobs=-1)
    if name == "XGBoost":
        kw = dict(n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.9, colsample_bytree=0.8,
                  random_state=SEED)
        if multiclass:
            return XGBClassifier(eval_metric="mlogloss", **kw)
        return XGBClassifier(eval_metric="logloss", scale_pos_weight=(1 - pos_rate) / pos_rate, **kw)
    raise ValueError(name)


def pipeline(name, cols, pos_rate=None, multiclass=False):
    return Pipeline([("prep", preprocessor(cols)), ("model", make_model(name, pos_rate, multiclass))])


MODELS = ["Logistic Regression", "Random Forest", "XGBoost"]


def age_group(a):
    return pd.cut(a, [0, 20, 24, 34, 100], labels=["17-20", "21-24", "25-34", "35+"])


# ─── Kaggle personalised learning dataset (comparison) ───
K_CAT = ["Gender", "Education_Level", "Course_Name", "Engagement_Level", "Learning_Style"]
K_NUM = ["Age", "Time_Spent_on_Videos", "Quiz_Attempts", "Quiz_Scores", "Forum_Participation",
         "Assignment_Completion_Rate", "Final_Exam_Score", "Feedback_Score"]


def load_kaggle():
    k = pd.read_csv(KAGGLE)
    k["Dropout"] = (k["Dropout_Likelihood"] == "Yes").astype(int)
    return k


def kaggle_pipeline(name, pos_rate):
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), K_CAT), ("num", StandardScaler(), K_NUM)])
    return Pipeline([("prep", pre), ("model", make_model(name, pos_rate))])


# ─── Fixed 20% hold-out split used for the charts in the app ───
def holdout_split(y):
    from sklearn.model_selection import train_test_split
    return train_test_split(np.arange(len(y)), test_size=0.2, random_state=SEED, stratify=y)
