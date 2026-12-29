"""Time-split model training, calibration, evaluation and persistence."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, brier_score_loss, confusion_matrix)

MODEL_DIR = Path("artifacts")
TRAIN_END = "2015-08-24"
VALID_START, VALID_END = "2015-09-01", "2015-10-24"
TEST_START, TEST_END = "2015-11-01", "2015-12-24"

def temporal_split(table: pd.DataFrame):
    d = table.copy()
    d["date"] = pd.to_datetime(d["date"])
    train = d[d.date <= TRAIN_END]
    valid = d[d.date.between(VALID_START, VALID_END)]
    test = d[d.date.between(TEST_START, TEST_END)]
    if min(len(train), len(valid), len(test)) == 0:
        raise ValueError("Dataset does not cover the expected 2015 train/validation/test periods.")
    return train, valid, test

def _pipeline(model, numeric, categorical):
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical)
    ])
    return Pipeline([("pre", prep), ("clf", model)])

def _metrics(y, pred, prob):
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, prob)) if len(np.unique(y)) > 1 else None,
        "pr_auc": float(average_precision_score(y, prob)),
        "brier": float(brier_score_loss(y, prob)),
        "confusion_matrix": confusion_matrix(y, pred).tolist()
    }

def train_models(table: pd.DataFrame, model_dir: Path = MODEL_DIR):
    train, valid, test = temporal_split(table)
    from .features import feature_columns
    cols = feature_columns(table)
    categorical = [c for c in cols if table[c].dtype == "object"]
    numeric = [c for c in cols if c not in categorical]
    Xtr, ytr = train[cols], train.fail_7d.astype(int)
    Xv, yv = valid[cols], valid.fail_7d.astype(int)
    Xt, yt = test[cols], test.fail_7d.astype(int)
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=3000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=25, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=42)
    }
    results, fitted = {}, {}
    for name, estimator in candidates.items():
        pipe = _pipeline(estimator, numeric, categorical).fit(Xtr, ytr)
        # Calibration is learned on the validation period, never on test data.
        try:
            calibrated = CalibratedClassifierCV(estimator=pipe, method="sigmoid", cv="prefit")
        except TypeError:
            calibrated = CalibratedClassifierCV(estimator=pipe, method="sigmoid", cv="prefit")
        calibrated.fit(Xv, yv)
        pv = calibrated.predict_proba(Xv)[:, 1]
        thresholds = np.arange(0.10, 0.61, 0.01)
        threshold = max(thresholds, key=lambda t: f1_score(yv, (pv >= t).astype(int), zero_division=0))
        pt = calibrated.predict_proba(Xt)[:, 1]
        results[name] = {"threshold": float(threshold), **_metrics(yt, (pt >= threshold).astype(int), pt)}
        results[name]["validation_pr_auc"] = float(average_precision_score(yv, pv))
        fitted[name] = calibrated
    best = max(results, key=lambda name: results[name]["validation_pr_auc"])
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": fitted[best], "features": cols, "threshold": results[best]["threshold"],
                 "model_name": best}, model_dir / "smartrepair_model.joblib")
    (model_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    return best, results

def load_model(path: Path = MODEL_DIR / "smartrepair_model.joblib"):
    if not path.exists():
        raise FileNotFoundError("Trained model not found. Run: python main.py --train")
    return joblib.load(path)
