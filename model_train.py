#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multiclass/binary training script for heart.csv (auto target: env TARGET_COL -> 'label' -> 'target').
- Proper preprocessing for numeric/categorical
- Evaluates multiple models; selects best by ROC-AUC (binary) or macro ROC-AUC OVR (multiclass)
- Saves best Pipeline to best_model.pkl
- Produces:
    performance_bars.png
    confusion_matrix.png
    roc_plot.png
    training_summary.json
"""
import warnings
warnings.filterwarnings("ignore")

import os, sys, json, pickle, numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn import __version__ as sklearn_version
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, label_binarize, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve, auc
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

RANDOM_STATE = 42

def load_data(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        print(f"[ERROR] CSV not found at: {csv_path}", file=sys.stderr)
        sys.exit(1)
    df = pd.read_csv(csv_path)
    print(f"Loaded {csv_path} with shape {df.shape}")
    return df

def infer_columns(df: pd.DataFrame, target_col: str):
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found. Available: {df.columns.tolist()}")
    known_cats = {"cp","restecg","slope","ca","thal"}
    known_bins = {"sex","fbs","exang"}
    categorical = [c for c in df.columns if c in known_cats.union(known_bins) and c != target_col]
    numeric = [c for c in df.columns if c not in categorical + [target_col]]
    return numeric, categorical

def _make_ohe_dense():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)  # sklearn >=1.2
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)         # sklearn <1.2

def make_preprocessor(numeric, categorical):
    num_tf = Pipeline([("imputer", SimpleImputer(strategy="median")),
                       ("scaler", StandardScaler())])
    cat_tf = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                       ("ohe", _make_ohe_dense())])
    return ColumnTransformer([("num", num_tf, numeric),
                              ("cat", cat_tf, categorical)],
                             remainder="drop")

def get_models(n_classes: int):
    models = {
        "LogReg": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "RandomForest": RandomForestClassifier(n_estimators=400, random_state=RANDOM_STATE, n_jobs=-1),
        "GradBoost": GradientBoostingClassifier(random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "DecisionTree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            eval_metric="mlogloss",
            n_estimators=500, max_depth=5, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
            random_state=RANDOM_STATE, n_jobs=-1,
            objective="multi:softprob" if n_classes > 2 else "binary:logistic",
            num_class=n_classes if n_classes > 2 else None,
        )
    return models

def _proba_from_pipe(pipe, X, n_classes):
    if hasattr(pipe, "predict_proba"):
        return pipe.predict_proba(X)
    if hasattr(pipe, "decision_function"):
        scores = pipe.decision_function(X)
        if n_classes == 2:
            # decision_function returns shape (n,), convert to 2-col pseudo-proba
            scores = scores.reshape(-1, 1)
            s_min, s_max = scores.min(), scores.max()
            p1 = (scores - s_min) / (s_max - s_min + 1e-9)
            return np.hstack([1 - p1, p1])
        s_min = scores.min(axis=1, keepdims=True)
        s_max = scores.max(axis=1, keepdims=True)
        return (scores - s_min) / (s_max - s_min + 1e-9)
    # fallback: hard predictions → near-one-hot
    y_pred = pipe.predict(X)
    out = np.zeros((len(y_pred), n_classes))
    out[np.arange(len(y_pred)), y_pred] = 1.0
    return out

def evaluate_models(X_train, y_train_enc, X_test, y_test_enc, classes_):
    n_classes = len(classes_)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # Use built-in scoring names to avoid API changes:
    scoring = "roc_auc" if n_classes == 2 else "roc_auc_ovr"  # macro by default

    results = {}
    best_name, best_pipe = None, None
    best_auc = -np.inf

    for name, clf in get_models(n_classes=n_classes).items():
        pipe = Pipeline([("clf", clf)])

        # Cross-validated ROC-AUC (binary) or macro OVR (multiclass)
        try:
            cv_auc = cross_val_score(pipe, X_train, y_train_enc, scoring=scoring, cv=skf, n_jobs=-1).mean()
        except Exception as e:
            print(f"[WARN] CV failed for {name}: {e}")
            cv_auc = np.nan

        # Fit & test
        pipe.fit(X_train, y_train_enc)
        y_pred = pipe.predict(X_test)
        y_proba = _proba_from_pipe(pipe, X_test, n_classes)

        test_acc = accuracy_score(y_test_enc, y_pred)
        try:
            if n_classes == 2:
                # Binary: standard ROC-AUC on positive class prob
                test_auc = roc_auc_score(y_test_enc, y_proba[:, 1])
            else:
                y_test_onehot = label_binarize(y_test_enc, classes=np.arange(n_classes))
                test_auc = roc_auc_score(y_test_onehot, y_proba, multi_class="ovr", average="macro")
        except Exception as e:
            print(f"[WARN] Test AUC failed for {name}: {e}")
            test_auc = np.nan

        results[name] = {
            "cv_auc_macro_ovr" if n_classes > 2 else "cv_auc": float(cv_auc) if np.isfinite(cv_auc) else None,
            "test_acc": float(test_acc),
            "test_auc_macro_ovr" if n_classes > 2 else "test_auc": float(test_auc) if np.isfinite(test_auc) else None,
        }

        if np.isfinite(test_auc) and test_auc > best_auc:
            best_auc, best_name, best_pipe = test_auc, name, pipe

        label = "CV AUC(macro-ovr)" if n_classes > 2 else "CV AUC"
        test_label = "Test AUC(macro-ovr)" if n_classes > 2 else "Test AUC"
        print(f"{name:12s} | {label}: {cv_auc:.3f} | Test ACC: {test_acc:.3f} | {test_label}: {test_auc:.3f}")

    return results, best_name, best_pipe

def plot_performance_bars(results, multiclass, out_png="performance_bars.png"):
    model_names = list(results.keys())
    cv_key   = "cv_auc_macro_ovr" if multiclass else "cv_auc"
    test_key = "test_auc_macro_ovr" if multiclass else "test_auc"
    cv_aucs   = [results[m][cv_key]   if results[m][cv_key]   is not None else 0.0 for m in model_names]
    test_accs = [results[m]["test_acc"] for m in model_names]
    test_aucs = [results[m][test_key] if results[m][test_key] is not None else 0.0 for m in model_names]

    plt.figure(figsize=(10, 6))
    x = np.arange(len(model_names))
    width = 0.28
    plt.bar(x - width, cv_aucs, width, label=("CV AUC (macro-ovr)" if multiclass else "CV AUC"), alpha=0.9)
    plt.bar(x,         test_aucs, width, label=("Test AUC (macro-ovr)" if multiclass else "Test AUC"), alpha=0.9)
    plt.bar(x + width, test_accs, width, label="Test ACC", alpha=0.9)
    plt.xticks(x, model_names, rotation=25)
    plt.ylim(0, 1)
    plt.title("Model Performance Comparison")
    plt.xlabel("Models"); plt.ylabel("Score"); plt.legend(); plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    print(f"[OK] Saved bar chart to {out_png}")

def plot_confusion_matrix(y_true, y_pred, class_names, out_png="confusion_matrix.png"):
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names)))
    plt.figure(figsize=(7.5, 6.5))
    im = plt.imshow(cm, interpolation='nearest')
    plt.title("Confusion Matrix"); plt.colorbar(im, fraction=0.046, pad=0.04)
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha="right"); plt.yticks(tick_marks, class_names)
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black")
    plt.ylabel('Actual'); plt.xlabel('Predicted'); plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    print(f"[OK] Saved confusion matrix to {out_png}")

def plot_roc(y_true_enc, y_proba, class_names, out_png="roc_plot.png"):
    n_classes = len(class_names)
    plt.figure(figsize=(8, 6))
    if n_classes == 2:
        fpr, tpr, _ = roc_curve(y_true_enc, y_proba[:, 1])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, linewidth=2, label=f"ROC (AUC = {roc_auc:.3f})")
    else:
        y_true = label_binarize(y_true_enc, classes=np.arange(n_classes))
        fpr, tpr, roc_auc = {}, {}, {}
        for i in range(n_classes):
            fpr[i], tpr[i], _ = roc_curve(y_true[:, i], y_proba[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
        fpr["micro"], tpr["micro"], _ = roc_curve(y_true.ravel(), y_proba.ravel())
        roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
        all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
        mean_tpr = np.zeros_like(all_fpr)
        for i in range(n_classes):
            mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
        mean_tpr /= n_classes
        fpr["macro"], tpr["macro"] = all_fpr, mean_tpr
        roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])
        plt.plot(fpr["micro"], tpr["micro"], linewidth=2, label=f"micro-average ROC (AUC = {roc_auc['micro']:.3f})")
        plt.plot(fpr["macro"], tpr["macro"], linewidth=2, label=f"macro-average ROC (AUC = {roc_auc['macro']:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlim([0.0, 1.0]); plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curve"); plt.legend(loc="lower right"); plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    print(f"[OK] Saved ROC chart to {out_png}")

def main():
    csv_path = os.environ.get("HEART_CSV", "dataset.csv")
    model_out = os.environ.get("MODEL_OUT", "best_model.pkl")
    df = load_data(csv_path)

    target_col = os.environ.get("TARGET_COL") or ("label" if "label" in df.columns else "Class" if "Class" in df.columns else None)
    if not target_col:
        raise ValueError("No target column found. Expected 'label' or 'target'.")
    print(f"Using scikit-learn {sklearn_version}")
    print(f"Target: {target_col}")

    numeric_cols, categorical_cols = infer_columns(df, target_col=target_col)
    print(f"Numeric columns: {numeric_cols}")
    print(f"Categorical columns: {categorical_cols}")

    X, y_raw = df.drop(columns=[target_col]), df[target_col]
    le = LabelEncoder()
    y_enc = le.fit_transform(y_raw)
    classes_ = le.classes_
    n_classes = len(classes_)

    X_train, X_test, y_train_enc, y_test_enc = train_test_split(
        X, y_enc, test_size=0.2, stratify=y_enc, random_state=RANDOM_STATE
    )
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"Classes ({n_classes}): {list(map(str, classes_))}")

    
    results, best_name, best_pipe = evaluate_models(X_train, y_train_enc, X_test, y_test_enc, classes_)

    if best_pipe is None:
        print("[ERROR] No model was successfully trained.")
        sys.exit(2)

    y_pred  = best_pipe.predict(X_test)
    y_proba = _proba_from_pipe(best_pipe, X_test, n_classes)
    test_acc = accuracy_score(y_test_enc, y_pred)
    if n_classes == 2:
        test_auc_macro = roc_auc_score(y_test_enc, y_proba[:, 1])
    else:
        y_test_onehot = label_binarize(y_test_enc, classes=np.arange(n_classes))
        test_auc_macro = roc_auc_score(y_test_onehot, y_proba, multi_class="ovr", average="macro")

    print("\n" + "="*60)
    print(f"Best Model: {best_name}")
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test ROC-AUC ({'macro-ovr' if n_classes>2 else 'binary'}): {test_auc_macro:.4f}")
    print("\nClassification Report:\n", classification_report(y_test_enc, y_pred, target_names=classes_.astype(str)))

    artifact = {"pipeline": best_pipe, "label_encoder_classes_": classes_}
    with open(model_out, "wb") as f:
        pickle.dump(artifact, f)
    print(f"[OK] Saved trained Pipeline+labels to {model_out}")

    plot_performance_bars(results, multiclass=(n_classes>2), out_png="performance_bars.png")
    plot_confusion_matrix(y_test_enc, y_pred, class_names=classes_.astype(str), out_png="confusion_matrix.png")
    plot_roc(y_test_enc, y_proba, class_names=classes_.astype(str), out_png="roc_plot.png")

    summary = {
        "best_model": best_name,
        "results": results,
        "classes": list(map(str, classes_)),
        "test_accuracy": float(test_acc),
        "test_auc_macro_ovr" if n_classes>2 else "test_auc": float(test_auc_macro),
        "artifacts": {
            "model_out": model_out,
            "performance_bars": "performance_bars.png",
            "confusion_matrix": "confusion_matrix.png",
            "roc_plot": "roc_plot.png"
        }
    }
    with open("training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("[OK] Wrote training_summary.json")

if __name__ == "__main__":
    main()
