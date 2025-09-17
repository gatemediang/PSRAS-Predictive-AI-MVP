# train_model.py
"""
Train pipeline for Risk Assessment AI App.
Produces saved model artifacts in models/ and SHAP plots.
"""
import os
import joblib
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from utils.encoders import get_onehot_encoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
import shap
import matplotlib.pyplot as plt

# Ensure folders exist
os.makedirs("models", exist_ok=True)
os.makedirs("data", exist_ok=True)


# ------------- Helpers & feature-engineering ----------------
def add_features(df):
    """Add simple engineered features. Keep deterministic and explainable."""
    df = df.copy()
    bins = [-1, 30, 365, 365 * 3, 365 * 10]
    labels = ["<1m", "1m-1y", "1y-3y", "3y+"]
    df["release_recency_bucket"] = pd.cut(
        df["days_since_release"], bins=bins, labels=labels
    )
    df["high_past_convictions"] = (df["past_convictions_count"] >= 3).astype(int)
    # small interaction for demo
    df["age_x_compliance"] = df["age"] * df["compliance_rate"]
    return df


def get_feature_lists():
    numeric = [
        "age",
        "past_convictions_count",
        "days_since_release",
        "compliance_rate",
        "social_support_score",
        "housing_stability_score",
        "previous_rehab_programs",
        "psychometric_risk_score",
        "age_x_compliance",
    ]
    categorical = [
        "gender",
        "ethnicity",
        "most_serious_offence_type",
        "education_level",
        "employment_status",
        "release_recency_bucket",
    ]
    binary = ["substance_abuse_flag", "mental_health_flag", "high_past_convictions"]
    target = "reoffend_12m"
    return numeric, categorical, binary, target


def ensure_data():
    """Load dataset if exists, otherwise create it using generate_synthetic_data.py."""
    if not os.path.exists("data/risk_dataset.csv"):
        print("data/risk_dataset.csv not found — generating synthetic data...")
        # import generator function (assumes script is in the same folder)
        import generate_synthetic_data as gen

        df = gen.generate_data(n=5000)
        df.to_csv("data/risk_dataset.csv", index=False)
        return df
    else:
        return pd.read_csv("data/risk_dataset.csv")


# ------------- Main pipeline ----------------
def main():
    # 1) Load (or create) data
    df = ensure_data()
    print("Loaded data: ", df.shape)

    # 2) Feature engineering
    df = add_features(df)

    # 3) Define features
    numeric_features, categorical_features, binary_features, TARGET = (
        get_feature_lists()
    )
    all_features = numeric_features + categorical_features + binary_features

    # Quick sanity check: ensure columns exist
    missing = [c for c in all_features + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")

    # 4) Split: stratified 70/15/15
    X = df[all_features].copy()
    y = df[TARGET].copy()

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=42
    )
    val_fraction_of_remaining = 0.15 / (1 - 0.15)  # to get final 15% val
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval,
        y_trainval,
        test_size=val_fraction_of_remaining,
        stratify=y_trainval,
        random_state=42,
    )

    print("Shapes train/val/test:", X_train.shape, X_val.shape, X_test.shape)
    print("Prevalence train/val/test:", y_train.mean(), y_val.mean(), y_test.mean())

    # 5) Preprocessing pipeline
    numeric_transformer = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    # Create a version-compatible OneHotEncoder via shared utility
    ohe = get_onehot_encoder(handle_unknown="ignore", sparse_output=False)

    categorical_transformer = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", ohe),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
            ("bin", "passthrough", binary_features),
        ]
    )

    # Compute imbalance ratio for models that support weighting
    pos = int(y_train.sum())
    neg = int(len(y_train) - pos)
    scale_pos_weight = (neg / pos) if pos > 0 else 1.0

    # 6) Models to train
    models = {
        "logreg": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "rf": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            n_jobs=-1,
            random_state=42,
            class_weight="balanced",
        ),
        "xgb": XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            use_label_encoder=False,
            eval_metric="logloss",
            scale_pos_weight=scale_pos_weight,
            random_state=42,
        ),
    }

    results = {}
    for name, clf in models.items():
        print(f"\nTraining {name} ...")
        pipe = Pipeline([("preprocessor", preprocessor), ("clf", clf)])
        pipe.fit(X_train, y_train)
        # Evaluate on validation set
        y_val_prob = pipe.predict_proba(X_val)[:, 1]
        y_val_pred = (y_val_prob >= 0.5).astype(int)
        metrics = {
            "roc_auc": float(roc_auc_score(y_val, y_val_prob)),
            "pr_auc": float(average_precision_score(y_val, y_val_prob)),
            "accuracy": float(accuracy_score(y_val, y_val_pred)),
            "precision": float(precision_score(y_val, y_val_pred, zero_division=0)),
            "recall": float(recall_score(y_val, y_val_pred, zero_division=0)),
            "f1": float(f1_score(y_val, y_val_pred, zero_division=0)),
        }
        results[name] = metrics
        # Save pipeline
        joblib.dump(pipe, f"models/{name}_pipeline.joblib")
        print(f"Saved models/{name}_pipeline.joblib")
        print(f"{name} validation metrics:", metrics)

    # 7) Choose final model (pick best by roc_auc here)
    best_name = max(results.keys(), key=lambda k: results[k]["roc_auc"])
    print("\nSelected best model:", best_name)
    final_pipe = joblib.load(f"models/{best_name}_pipeline.joblib")

    # Determine a recommended threshold on validation set to maximize F1
    y_val_prob_final = final_pipe.predict_proba(X_val)[:, 1]
    candidate_thresholds = np.unique(
        np.quantile(y_val_prob_final, np.linspace(0, 1, 101))
    )
    best_thresh = 0.5
    best_f1 = -1.0
    for t in candidate_thresholds:
        y_pred_t = (y_val_prob_final >= t).astype(int)
        f1_t = f1_score(y_val, y_pred_t, zero_division=0)
        if f1_t > best_f1:
            best_f1 = f1_t
            best_thresh = float(t)
    print(
        f"Recommended threshold (max F1 on val): {best_thresh:.6f} (F1={best_f1:.4f})"
    )

    # 8) Final evaluation on test set
    y_test_prob = final_pipe.predict_proba(X_test)[:, 1]
    y_test_pred = (y_test_prob >= best_thresh).astype(int)
    final_metrics = {
        "roc_auc": float(roc_auc_score(y_test, y_test_prob)),
        "pr_auc": float(average_precision_score(y_test, y_test_prob)),
        "accuracy": float(accuracy_score(y_test, y_test_pred)),
        "precision": float(precision_score(y_test, y_test_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_test_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_test_pred, zero_division=0)),
    }
    print("Final test metrics:", final_metrics)

    # Save final pipeline
    joblib.dump(final_pipe, "models/final_pipeline.joblib")
    # Also save preprocessor separately for convenience
    joblib.dump(preprocessor, "models/preprocessor.joblib")

    # Save metrics to file
    with open("models/metrics.json", "w") as f:
        json.dump(
            {
                "validation": results,
                "final": final_metrics,
                "selected_model": best_name,
                "recommended_threshold": best_thresh,
            },
            f,
            indent=2,
        )

    # Persist threshold for app consumption
    with open("models/threshold.json", "w") as f:
        json.dump({"threshold": best_thresh}, f)

    # 9) SHAP explainability (sampled for speed)
    print("Computing SHAP values (sampled)...")
    # Build feature names for transformed data
    # Fit preprocessor on full training set to be safe (it was fit inside pipeline; refit here)
    preprocessor = preprocessor.fit(X_train)  # ensure transformer fitted
    # Get names: numeric + onehot categories + binary
    # numeric names are numeric_features
    ohe = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    cat_ohe_names = list(ohe.get_feature_names_out(categorical_features))
    feature_names = numeric_features + cat_ohe_names + binary_features

    # Transform a sample of test set
    X_test_trans = preprocessor.transform(X_test)
    # For SHAP we need the raw model (native)
    native_clf = final_pipe.named_steps["clf"]
    explainer = shap.TreeExplainer(native_clf)  # works for tree models
    # Use small sample for speed
    sample_idx = np.random.choice(
        np.arange(X_test_trans.shape[0]),
        size=min(500, X_test_trans.shape[0]),
        replace=False,
    )
    X_sample = X_test_trans[sample_idx]
    shap_values = explainer.shap_values(X_sample)

    # Save a summary plot
    plt.figure(figsize=(8, 6))
    shap.summary_plot(
        shap_values, X_sample, feature_names=feature_names, plot_type="bar", show=False
    )
    plt.tight_layout()
    plt.savefig("models/shap_summary.png", dpi=150)
    plt.close()
    print("Saved models/shap_summary.png")

    # Optionally save explainer (may not always be serializable across environments)
    try:
        joblib.dump(explainer, "models/shap_explainer.joblib")
        print("Saved models/shap_explainer.joblib")
    except Exception as e:
        print("Warning: could not save SHAP explainer:", e)

    # 10) Fairness checks: group-wise FPR/FNR by gender and ethnicity
    print("Running simple fairness checks...")

    def group_metrics(pipe, X_df, y_true, group_col, threshold=0.5):
        res = {}
        probs = pipe.predict_proba(X_df)[:, 1]
        preds = (probs >= threshold).astype(int)
        for g in X_df[group_col].unique():
            mask = X_df[group_col] == g
            yt = y_true[mask]
            yp = preds[mask]
            if len(yt) == 0:
                continue
            fp = int(((yp == 1) & (yt == 0)).sum())
            tn = int(((yp == 0) & (yt == 0)).sum())
            fn = int(((yp == 0) & (yt == 1)).sum())
            tp = int(((yp == 1) & (yt == 1)).sum())
            fpr = fp / (fp + tn) if (fp + tn) > 0 else None
            fnr = fn / (fn + tp) if (fn + tp) > 0 else None
            res[g] = {
                "count": int(mask.sum()),
                "fpr": fpr,
                "fnr": fnr,
                "prevalence": float(yt.mean()),
            }
        return res

    fairness_gender = group_metrics(final_pipe, X_test, y_test, "gender")
    fairness_eth = group_metrics(final_pipe, X_test, y_test, "ethnicity")
    print("Fairness by gender:", fairness_gender)
    print(
        "Fairness by ethnicity (sample):",
        {k: fairness_eth[k] for k in list(fairness_eth.keys())[:3]},
    )

    # Save fairness report
    with open("models/fairness_report.json", "w") as f:
        json.dump({"gender": fairness_gender, "ethnicity": fairness_eth}, f, indent=2)

    # Print sample head(10)
    sample_head = df.head(10).to_dict(orient="records")
    print("\nSample head(10):")
    for r in sample_head:
        print(r)

    print("\nTraining complete. Artifacts saved to models/")


if __name__ == "__main__":
    main()
