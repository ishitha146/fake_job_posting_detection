"""Train and evaluate fake job posting classifiers.

Steps:
  1. Load the Kaggle EMSCAD dataset and run basic EDA (plots saved to reports/figures).
  2. Clean text and build credibility features (src/features.py).
  3. Compare several models with a stratified train/test split.
  4. Tune the decision threshold of the Random Forest with cross validation
     on the training set only, then evaluate on the held out test set.
  5. Save the final pipeline to models/model.joblib and metrics to reports/metrics.json.

Run:  python train.py
"""

import json
import os
import zipfile

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

from src.features import CREDIBILITY_FEATURES, build_features

SEED = 42
DATA_CSV = "data/fake_job_postings.csv"
DATA_ZIP = "data/fake_job_postings.zip"
FIG_DIR = "reports/figures"
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs("models", exist_ok=True)


def load_data() -> pd.DataFrame:
    if not os.path.exists(DATA_CSV):
        with zipfile.ZipFile(DATA_ZIP) as z:
            z.extractall("data")
    return pd.read_csv(DATA_CSV)


def eda(df: pd.DataFrame) -> None:
    print(f"Rows: {len(df):,}  Columns: {df.shape[1]}")
    print(df["fraudulent"].value_counts().rename({0: "real", 1: "fake"}).to_string())
    print(f"Duplicate rows (ignoring job_id): {df.drop(columns='job_id').duplicated().sum()}")

    missing = df.isna().mean().sort_values(ascending=False) * 100
    plt.figure(figsize=(8, 5))
    sns.barplot(x=missing.values, y=missing.index, color="#4C72B0")
    plt.xlabel("% missing")
    plt.title("Missing values per column")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/missing_values.png", dpi=120)
    plt.close()

    plt.figure(figsize=(5, 4))
    ax = sns.countplot(x=df["fraudulent"].map({0: "Real", 1: "Fake"}), color="#4C72B0")
    ax.bar_label(ax.containers[0])
    plt.xlabel("")
    plt.title("Class balance")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/class_balance.png", dpi=120)
    plt.close()

    feats = build_features(df)
    flags = ["has_company_logo", "has_questions", "has_company_profile",
             "has_salary_range", "telecommuting", "has_benefits"]
    rates = pd.DataFrame(
        [(f, v, df.loc[feats[f] == v, "fraudulent"].mean() * 100)
         for f in flags for v in (0, 1)],
        columns=["feature", "value", "fraud_rate"],
    )
    plt.figure(figsize=(8, 5))
    sns.barplot(data=rates, x="fraud_rate", y="feature", hue="value",
                palette=["#DD8452", "#4C72B0"])
    plt.xlabel("% of postings that are fake")
    plt.ylabel("")
    plt.title("Fraud rate by credibility feature")
    plt.legend(title="Value")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/fraud_rate_by_feature.png", dpi=120)
    plt.close()


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=3,
                                  stop_words="english", sublinear_tf=True), "text"),
        ("cred", MinMaxScaler(), CREDIBILITY_FEATURES),
    ])


def candidate_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(
            C=4.0, class_weight="balanced", max_iter=2000, random_state=SEED),
        "Linear SVM": CalibratedClassifierCV(
            LinearSVC(C=0.5, class_weight="balanced", random_state=SEED), cv=3),
        "Complement Naive Bayes": ComplementNB(alpha=0.3),
        "Random Forest": RandomForestClassifier(
            n_estimators=400, class_weight="balanced_subsample", min_samples_leaf=1,
            max_features="sqrt", n_jobs=-1, random_state=SEED),
    }


def metrics(y_true, proba, threshold=0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "threshold": threshold,
    }


def best_threshold(y_true, proba) -> float:
    prec, rec, thr = precision_recall_curve(y_true, proba)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    return float(thr[np.argmax(f1[:-1])])


def main() -> None:
    df = load_data()
    eda(df)

    # Data cleaning: drop exact duplicate postings so the same ad
    # cannot land in both train and test.
    before = len(df)
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "job_id"]).reset_index(drop=True)
    print(f"Dropped {before - len(df)} duplicate postings, {len(df):,} left")

    X = build_features(df)
    y = df["fraudulent"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    print(f"\nTrain: {len(X_train):,}  Test: {len(X_test):,}")

    results = {}
    print("\nModel comparison on the test set (threshold 0.5)")
    for name, clf in candidate_models().items():
        pipe = Pipeline([("prep", make_preprocessor()), ("clf", clf)])
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        results[name] = metrics(y_test, proba)
        r = results[name]
        print(f"  {name:<24} acc={r['accuracy']:.4f} P={r['precision']:.3f} "
              f"R={r['recall']:.3f} F1={r['f1']:.3f} ROC-AUC={r['roc_auc']:.3f}")

    # Final model: Random Forest with a tuned threshold.
    # The threshold comes from out-of-fold predictions on the training set,
    # so the test set is never used for any choice.
    final = Pipeline([("prep", make_preprocessor()),
                      ("clf", candidate_models()["Random Forest"])])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(final, X_train, y_train, cv=cv,
                            method="predict_proba")[:, 1]
    thr = best_threshold(y_train, oof)
    print(f"\nRandom Forest threshold tuned with 5-fold CV on train: {thr:.3f}")

    final.fit(X_train, y_train)
    proba = final.predict_proba(X_test)[:, 1]
    results["Random Forest (tuned threshold)"] = metrics(y_test, proba, thr)
    pred = (proba >= thr).astype(int)
    print(classification_report(y_test, pred, target_names=["Real", "Fake"], digits=3))

    # Plots for the final model
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=["Real", "Fake"], cmap="Blues", ax=ax, colorbar=False)
    ax.set_title("Random Forest, test set")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/confusion_matrix.png", dpi=120)
    plt.close()

    prec, rec, _ = precision_recall_curve(y_test, proba)
    plt.figure(figsize=(5, 4))
    plt.plot(rec, prec, color="#4C72B0")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-recall curve (AP = {average_precision_score(y_test, proba):.3f})")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/pr_curve.png", dpi=120)
    plt.close()

    comp = pd.DataFrame(results).T[["precision", "recall", "f1"]]
    comp.plot(kind="barh", figsize=(8, 5), color=["#4C72B0", "#55A868", "#DD8452"])
    plt.xlim(0, 1)
    plt.title("Fake class metrics on the test set")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/model_comparison.png", dpi=120)
    plt.close()

    # Top features by Random Forest importance
    names = final.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(final.named_steps["clf"].feature_importances_, index=names)
    top = imp.sort_values(ascending=False).head(20)
    top.index = [n.split("__", 1)[1] for n in top.index]
    plt.figure(figsize=(7, 6))
    sns.barplot(x=top.values, y=top.index, color="#4C72B0")
    plt.title("Top 20 features (Random Forest importance)")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/feature_importance.png", dpi=120)
    plt.close()

    joblib.dump({"pipeline": final, "threshold": thr}, "models/model.joblib", compress=3)
    with open("reports/metrics.json", "w") as f:
        json.dump({k: {m: round(v, 4) for m, v in r.items()} for k, r in results.items()},
                  f, indent=2)
    print("Saved models/model.joblib and reports/metrics.json")


if __name__ == "__main__":
    main()
