import json
import warnings

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split

from src.model import (FEATURES, HIGH_CUT, LOW_CUT, METRICS_PATH, MODEL_PATH, MODEL_VERSION, NUMERIC,
                       TARGET, build_model, load_data, risk_band)

SEED = 42
TOLERANCE = 0.002   # among models this close to the best CV AUC, take the one that fits training data least

FAMILIES = {
    "Logistic regression": (lambda **p: build_model(LogisticRegression(max_iter=1000, **p)),
                            {"model__C": [0.1, 1.0, 10.0]}),
    "Random forest": (lambda **p: build_model(RandomForestClassifier(300, random_state=SEED, n_jobs=-1, **p), scale=False),
                      {"model__min_samples_leaf": [5, 15, 30, 60]}),
    "Gradient boosting": (lambda **p: build_model(HistGradientBoostingClassifier(
        learning_rate=0.05, min_samples_leaf=40, random_state=SEED, **p), scale=False),
                          {"model__max_depth": [2, 3, 4], "model__max_iter": [100, 200]}),
}


def main():
    warnings.filterwarnings("ignore")
    df = load_data()
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    scoring = {"acc": "accuracy", "auc": "roc_auc"}

    reference = {"Always answer 'stays'": DummyClassifier(strategy="most_frequent"),
                 "Unrestricted random forest": build_model(
                     RandomForestClassifier(300, random_state=SEED, n_jobs=-1), scale=False)}
    comparison = {}
    for name, m in reference.items():
        r = cross_validate(m, X_tr, y_tr, cv=cv, scoring=scoring, return_train_score=True)
        comparison[name] = {"cv_accuracy": float(r["test_acc"].mean()), "cv_auc": float(r["test_auc"].mean()),
                            "train_accuracy": float(r["train_acc"].mean())}

    pool = []
    for name, (make, grid) in FAMILIES.items():
        gs = GridSearchCV(make(), grid, cv=cv, scoring=scoring, refit=False, return_train_score=True,
                          n_jobs=-1).fit(X_tr, y_tr)
        r = gs.cv_results_
        for i, p in enumerate(r["params"]):
            pool.append({"family": name, "params": {k.split("__")[1]: v for k, v in p.items()},
                         "cv_auc": float(r["mean_test_auc"][i]), "cv_accuracy": float(r["mean_test_acc"][i]),
                         "train_auc": float(r["mean_train_auc"][i]), "train_accuracy": float(r["mean_train_acc"][i])})
        fam = [c for c in pool if c["family"] == name]
        top = max(fam, key=lambda c: c["cv_auc"])
        comparison[name] = {k: top[k] for k in ("cv_auc", "cv_accuracy", "train_accuracy", "params")}
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in comparison[name].items()})

    best_auc = max(c["cv_auc"] for c in pool)
    chosen = min((c for c in pool if c["cv_auc"] >= best_auc - TOLERANCE), key=lambda c: c["train_auc"])
    print("selected", chosen)
    best = FAMILIES[chosen["family"]][0](**chosen["params"]).fit(X_tr, y_tr)

    p_te, p_tr = best.predict_proba(X_te)[:, 1], best.predict_proba(X_tr)[:, 1]
    bands = np.array([risk_band(v) for v in p_te])
    band_table = {b: {"share_of_people": float((bands == b).mean()),
                      "actual_churn_rate": float(y_te[bands == b].mean())} for b in ("lower", "moderate", "higher")}
    flagged = bands != "lower"
    test = {"accuracy": float(accuracy_score(y_te, p_te >= 0.5)), "auc": float(roc_auc_score(y_te, p_te)),
            "majority_accuracy": float(1 - y_te.mean()),
            "train_accuracy": float(accuracy_score(y_tr, p_tr >= 0.5)), "train_auc": float(roc_auc_score(y_tr, p_tr)),
            "recall_flagged": float(flagged[y_te == 1].mean()), "flagged_share": float(flagged.mean())}
    print(test, band_table)

    final = FAMILIES[chosen["family"]][0](**chosen["params"]).fit(X, y)   # refit on all customers for the app
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(final, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps({
        "version": MODEL_VERSION, "selected": chosen, "comparison": comparison, "test": test,
        "bands": band_table, "rows": len(df), "test_rows": len(X_te), "churn_rate": float(y.mean()),
        "feature_stats": {c: {"min": float(X[c].min()), "max": float(X[c].max()), "median": float(X[c].median())}
                          for c in NUMERIC}}, indent=2))


if __name__ == "__main__":
    main()
