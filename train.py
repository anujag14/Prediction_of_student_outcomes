"""
train.py: reproduces every cross-validated number shown in the app.

    python train.py

Writes results/cv_metrics.csv, results/cv_multiclass.csv, results/sanity_checks.json and results/versions.json.
All randomness is fixed with SEED = 42 (see so_core.py).
"""
import json
import platform

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.model_selection import StratifiedKFold, cross_validate

from so_core import (K_CAT, K_NUM, MODELS, RESULTS, SEED, kaggle_pipeline, load, load_kaggle, pipeline,
                     stage_columns)

SCORING = {"ROC-AUC": "roc_auc", "F1": "f1", "Recall": "recall", "Precision": "precision",
           "Balanced accuracy": "balanced_accuracy"}


def main():
    RESULTS.mkdir(exist_ok=True)
    d = load()
    y = d["Dropout"]
    pos = y.mean()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for stage, cols in stage_columns(d).items():
        for name in MODELS:
            r = cross_validate(pipeline(name, cols, pos), d[cols], y, cv=cv, scoring=SCORING)
            for metric in SCORING:
                v = r[f"test_{metric}"]
                rows.append({"Stage": stage, "Model": name, "Metric": metric, "Mean": v.mean(), "Std": v.std(),
                             "Folds": json.dumps([round(x, 4) for x in v])})
            print(f"{stage:18s} {name:20s} AUC {r['test_ROC-AUC'].mean():.3f} ± {r['test_ROC-AUC'].std():.3f}")
    pd.DataFrame(rows).to_csv(RESULTS / "cv_metrics.csv", index=False)

    # Three-outcome model (Dropout / Enrolled / Graduate) after semester 2
    cols = stage_columns(d)["After semester 2"]
    y3 = d["Target"].map({"Dropout": 0, "Enrolled": 1, "Graduate": 2})
    multi = []
    for name in MODELS:
        r = cross_validate(pipeline(name, cols, multiclass=True), d[cols], y3, cv=cv,
                           scoring={"Accuracy": "accuracy", "Macro F1": "f1_macro",
                                    "Balanced accuracy": "balanced_accuracy"})
        multi.append({"Model": name, **{m: r[f"test_{m}"].mean() for m in ["Accuracy", "Macro F1",
                                                                            "Balanced accuracy"]}})
    pd.DataFrame(multi).to_csv(RESULTS / "cv_multiclass.csv", index=False)

    # Sanity check: shuffled labels must give AUC close to 0.5 (no leakage in the pipeline)
    shuffled = np.random.default_rng(SEED).permutation(y.values)
    r = cross_validate(pipeline("XGBoost", cols, pos), d[cols], shuffled, cv=cv, scoring="roc_auc")
    checks = {"label_shuffle_auc_xgboost_sem2": float(r["test_score"].mean()),
              "majority_baseline_accuracy": float(1 - pos), "n_students": int(len(d)),
              "dropout_rate": float(pos)}
    (RESULTS / "sanity_checks.json").write_text(json.dumps(checks, indent=2))
    (RESULTS / "versions.json").write_text(json.dumps({
        "python": platform.python_version(), "scikit-learn": sklearn.__version__,
        "xgboost": xgboost.__version__, "pandas": pd.__version__, "numpy": np.__version__, "seed": SEED}, indent=2))
    print(json.dumps(checks, indent=2))

    # Same pipeline on the Kaggle personalised learning dataset, for comparison
    k = load_kaggle()
    yk = k["Dropout"]
    krows = []
    for name in MODELS:
        r = cross_validate(kaggle_pipeline(name, yk.mean()), k[K_CAT + K_NUM], yk, cv=cv, scoring=SCORING)
        for metric in SCORING:
            v = r[f"test_{metric}"]
            krows.append({"Model": name, "Metric": metric, "Mean": v.mean(), "Std": v.std()})
        print(f"Kaggle {name:20s} AUC {r['test_ROC-AUC'].mean():.3f}")
    pd.DataFrame(krows).to_csv(RESULTS / "kaggle_cv_metrics.csv", index=False)
    r = cross_validate(kaggle_pipeline("XGBoost", yk.mean()), k[K_CAT + K_NUM],
                       np.random.default_rng(SEED).permutation(yk.values), cv=cv, scoring="roc_auc")
    kchecks = {"label_shuffle_auc_xgboost": float(r["test_score"].mean()), "n_students": int(len(k)),
               "dropout_rate": float(yk.mean()), "majority_baseline_accuracy": float(1 - yk.mean())}
    (RESULTS / "kaggle_sanity_checks.json").write_text(json.dumps(kchecks, indent=2))
    print(json.dumps(kchecks, indent=2))


if __name__ == "__main__":
    main()
