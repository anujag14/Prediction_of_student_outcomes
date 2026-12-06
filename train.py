"""
train.py: reproduces every cross-validated number shown in the app.

    python train.py

Writes the cross-validated results (cv_*.csv, sanity checks, versions) and the hold-out predictions and SHAP
values that the app loads (holdout_*.csv, shap_*), so the app does not need to train anything when it starts.
All randomness is fixed with SEED = 42 (see so_core.py).
"""
import json
import platform

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.model_selection import StratifiedKFold, cross_validate

import shap

from so_core import (K_CAT, K_NUM, MODELS, RESULTS, SEED, holdout_split, kaggle_pipeline, load, load_kaggle,
                     pipeline, stage_columns)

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


def holdout():
    """Fit each model once on the fixed 80% split and save hold-out predictions and SHAP values for the app."""
    d = load()
    y = d["Dropout"]
    idx_tr, idx_te = holdout_split(y)
    pos = y.iloc[idx_tr].mean()
    real = pd.DataFrame({"idx": idx_te, "y": y.iloc[idx_te].values})
    arrays = {}
    for s_i, (stage, cols) in enumerate(stage_columns(d).items()):
        for name in MODELS:
            p = pipeline(name, cols, pos).fit(d[cols].iloc[idx_tr], y.iloc[idx_tr])
            real[f"{stage}|{name}"] = p.predict_proba(d[cols].iloc[idx_te])[:, 1]
            if name == "XGBoost":
                Xt = p.named_steps["prep"].transform(d[cols].iloc[idx_te])
                # SHAP on exactly the matrix the model sees; a dense copy is kept for colouring the chart
                arrays[f"sv_{s_i}"] = shap.TreeExplainer(p.named_steps["model"]).shap_values(Xt)
                arrays[f"Xt_{s_i}"] = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)
                arrays[f"names_{s_i}"] = np.array(p.named_steps["prep"].get_feature_names_out(), dtype=str)
    real.to_csv(RESULTS / "holdout_real.csv", index=False)
    np.savez_compressed(RESULTS / "shap_real.npz", **arrays)

    cols = stage_columns(d)["After semester 2"]
    y3 = d["Target"].map({"Dropout": 0, "Enrolled": 1, "Graduate": 2})
    m = pipeline("XGBoost", cols, multiclass=True).fit(d[cols].iloc[idx_tr], y3.iloc[idx_tr])
    pd.DataFrame({"idx": idx_te, "y": y3.iloc[idx_te].values,
                  "pred": m.predict(d[cols].iloc[idx_te])}).to_csv(RESULTS / "holdout_multiclass.csv", index=False)

    k = load_kaggle()
    yk = k["Dropout"]
    ktr, kte = holdout_split(yk)
    X = k[K_CAT + K_NUM]
    kag = pd.DataFrame({"idx": kte, "y": yk.iloc[kte].values})
    for name in MODELS:
        p = kaggle_pipeline(name, yk.iloc[ktr].mean()).fit(X.iloc[ktr], yk.iloc[ktr])
        kag[name] = p.predict_proba(X.iloc[kte])[:, 1]
        if name == "XGBoost":
            Xt = p.named_steps["prep"].transform(X.iloc[kte])
            names = [n.split("__", 1)[-1] for n in p.named_steps["prep"].get_feature_names_out()]
            sv = shap.TreeExplainer(p.named_steps["model"]).shap_values(Xt)
            orig = [next((c for c in K_CAT if n.startswith(c + "_")), n) for n in names]
            imp = pd.DataFrame(np.abs(sv), columns=orig).T.groupby(level=0).sum().T.mean().sort_values()
            imp.rename("mean_abs_shap").to_csv(RESULTS / "shap_kaggle.csv")
    kag.to_csv(RESULTS / "holdout_kaggle.csv", index=False)
    print("Hold-out predictions and SHAP values saved.")


if __name__ == "__main__":
    import sys
    if "--holdout-only" not in sys.argv:
        main()
    holdout()
