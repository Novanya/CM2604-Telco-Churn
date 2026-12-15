"""Reproducible CM2604 churn experiment. Run through run_coursework.py."""

import hashlib
import json
import platform
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV, RandomizedSearchCV, StratifiedKFold,
    cross_validate, train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED = 42
THRESHOLD = 0.5
DATA_URL = ("https://raw.githubusercontent.com/IBM/"
            "telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv")
DATA_SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"
RAW_NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
NUMERIC = RAW_NUMERIC + ["ServiceCount"]
ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
          "TechSupport", "StreamingTV", "StreamingMovies"]
CATEGORICAL = ["Partner", "Dependents", "PhoneService", "MultipleLines",
               "InternetService", *ADDONS, "Contract", "PaperlessBilling",
               "PaymentMethod"]
RAW_COLUMNS = {"customerID", "gender", "SeniorCitizen", "Churn",
               *RAW_NUMERIC, *CATEGORICAL}
# Model selection uses ranking only. Apply the 0.50 rule in scores().
SCORING = "average_precision"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def load_data(path):
    """Download only if absent, then verify the exact input and schema."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urllib.request.urlopen(DATA_URL, timeout=60) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != DATA_SHA256:
            raise ValueError("Downloaded dataset checksum differs from the recorded file.")
        path.write_bytes(payload)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DATA_SHA256:
        raise ValueError("Dataset checksum mismatch; restore the original IBM CSV.")
    data = pd.read_csv(path)
    validate_data(data)
    return data


def validate_data(data):
    if set(data.columns) != RAW_COLUMNS or len(data) != 7043:
        raise ValueError("Expected the original 7,043-row, 21-column Telco dataset.")
    if data.customerID.isna().any() or not data.customerID.is_unique:
        raise ValueError("Customer IDs must be present and unique.")
    if not data.Churn.isin(["Yes", "No"]).all():
        raise ValueError("Every target must be Yes or No.")


def prepare_frame(data):
    """Row-local cleaning and feature creation; no learned statistics."""
    data = data.copy()
    for col in data.select_dtypes(include="object"):
        data[col] = data[col].str.strip().replace("", np.nan)
    for col in RAW_NUMERIC:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    # Assumption: a new customer with no bill has accumulated zero charges.
    structural_zero = data.TotalCharges.isna() & data.tenure.eq(0)
    data.loc[structural_zero, "TotalCharges"] = 0.0
    data["ServiceCount"] = data[ADDONS].eq("Yes").sum(axis=1)
    return data


def make_features(data):
    # Selection explicitly excludes the ID, target and audit demographics.
    return prepare_frame(data)[NUMERIC + CATEGORICAL]


def build_pipeline(model, scale=True):
    numeric = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        numeric.append(("scale", StandardScaler()))
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessing = ColumnTransformer([
        ("num", Pipeline(numeric), NUMERIC),
        ("cat", categorical, CATEGORICAL),
    ])
    return Pipeline([
        ("features", FunctionTransformer(make_features, validate=False)),
        ("preprocess", preprocessing), ("model", model),
    ])


def predict_churn(probability):
    """Apply the same cut-off to every reported classification."""
    return (np.asarray(probability) >= THRESHOLD).astype(int)


def scores(y, probability):
    prediction = predict_churn(probability)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, prediction),
        "balanced_accuracy": balanced_accuracy_score(y, prediction),
        "precision": precision_score(y, prediction, zero_division=0),
        "recall": recall_score(y, prediction, zero_division=0),
        "f1": f1_score(y, prediction, zero_division=0),
        "roc_auc": roc_auc_score(y, probability),
        "ap": average_precision_score(y, probability),
        "brier": brier_score_loss(y, probability),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def save_figure(fig, directory, name):
    fig.savefig(directory / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def exploratory_analysis(raw, training, out):
    frame = prepare_frame(training)
    frame["ChurnFlag"] = frame.Churn.map({"No": 0, "Yes": 1})
    frame[NUMERIC].describe().T.to_csv(out / "numeric_statistics_train.csv")
    # Group tenure for exploration only. Models still use months as a number.
    bands = pd.cut(frame.tenure, [-1, 12, 24, 48, 72],
                   labels=["0-12", "13-24", "25-48", "49-72"])
    by_tenure = frame.groupby(bands, observed=True).ChurnFlag.agg(
        customers="size", churned="sum", churn_rate="mean")
    by_tenure.to_csv(out / "churn_by_tenure_train.csv")
    records = []
    for col in CATEGORICAL + ["gender", "SeniorCitizen"]:
        grouped = frame.groupby(col, dropna=False).ChurnFlag.agg(["count", "sum", "mean"])
        for group, row in grouped.iterrows():
            records.append({"feature": col, "category": str(group),
                            "n": int(row["count"]), "churned": int(row["sum"]),
                            "churn_rate": float(row["mean"])})
    pd.DataFrame(records).to_csv(out / "categorical_statistics_train.csv", index=False)
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Serif",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    counts = raw.Churn.value_counts().reindex(["No", "Yes"])
    bars = axes[0, 0].bar(["Stayed", "Churned"], counts, color=["0.7", "0.25"])
    axes[0, 0].bar_label(bars, padding=4)
    axes[0, 0].set(title="Class distribution | all customers", ylabel="Customers", ylim=(0, 5900))
    rates = frame.groupby("Contract").ChurnFlag.mean().reindex(
        ["Month-to-month", "One year", "Two year"])
    bars = axes[0, 1].bar(rates.index, rates * 100, color="0.45")
    axes[0, 1].bar_label(bars, fmt="%.1f%%", padding=4)
    axes[0, 1].set(title="Churn by contract | training only", ylabel="Churn (%)", ylim=(0, 50))
    for ax, col, label in zip(axes[1], ["tenure", "MonthlyCharges"], ["Tenure (months)", "Monthly charges"]):
        ax.boxplot([frame.loc[frame.ChurnFlag.eq(i), col] for i in [0, 1]],
                   tick_labels=["Stayed", "Churned"], showfliers=False,
                   medianprops={"color": "black"})
        ax.set(title=f"{label} | training only", ylabel=label)
    save_figure(fig, out / "figures", "eda_overview.png")
    corr = frame[NUMERIC + ["ChurnFlag"]].corr()
    corr.to_csv(out / "numeric_correlations_train.csv")
    fig, ax = plt.subplots(figsize=(6.6, 5), constrained_layout=True)
    im = ax.imshow(corr, cmap="Greys", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center",
                    color="white" if corr.iloc[i, j] > .45 else "black")
    fig.colorbar(im, ax=ax, label="Pearson correlation")
    ax.set_title("Numerical associations | training only")
    save_figure(fig, out / "figures", "numeric_correlations.png")


def audit_groups(test, y, probability):
    rows = []
    prediction = predict_churn(probability)
    y = np.asarray(y)
    for field in ["gender", "SeniorCitizen"]:
        for group in sorted(test[field].unique()):
            mask = test[field].to_numpy() == group
            tn, fp, fn, tp = confusion_matrix(y[mask], prediction[mask], labels=[0, 1]).ravel()
            rows.append({"field": field, "group": str(group), "n": int(mask.sum()),
                         "positives": int(tp + fn), "negatives": int(tn + fp),
                         "recall": tp / (tp + fn) if tp + fn else np.nan,
                         "fpr": fp / (fp + tn) if fp + tn else np.nan,
                         "selection_rate": float(prediction[mask].mean())})
    return pd.DataFrame(rows)


def bootstrap_intervals(y, probability, repetitions=1000):
    # Stratified resampling conditions on this test prevalence; no retraining.
    y, probability = np.asarray(y), np.asarray(probability)
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(y == value) for value in [0, 1]]
    estimates = []
    for _ in range(repetitions):
        idx = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        estimates.append([average_precision_score(y[idx], probability[idx]),
                          roc_auc_score(y[idx], probability[idx]),
                          f1_score(y[idx], predict_churn(probability[idx]))])
    bounds = np.quantile(estimates, [.025, .975], axis=0)
    return {metric: [float(bounds[0, i]), float(bounds[1, i])]
            for i, metric in enumerate(["ap", "roc_auc", "f1"])}


def evaluation_plots(y, predictions, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    tuned = [(key, p) for key, p in predictions.items() if key.endswith("Tuned")]
    for (name, probability), style in zip(tuned, ["-", "--", ":"]):
        fpr, tpr, _ = roc_curve(y, probability)
        precision, recall, _ = precision_recall_curve(y, probability)
        label = name.replace(" | Tuned", "")
        axes[0].plot(fpr, tpr, style, color="black", label=label)
        axes[1].plot(recall, precision, style, color="black", label=label)
    axes[0].plot([0, 1], [0, 1], color="0.65", linewidth=1)
    axes[1].axhline(np.mean(y), color="0.65", linewidth=1)
    axes[0].set(title="Held-out ROC curves", xlabel="False-positive rate", ylabel="Recall")
    axes[1].set(title="Held-out precision and recall", xlabel="Recall", ylabel="Precision")
    for ax in axes:
        ax.legend(fontsize=8, loc="lower left")
    save_figure(fig, out / "figures", "roc_pr_curves.png")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), constrained_layout=True)
    for ax, (name, probability) in zip(axes, tuned):
        cm = confusion_matrix(y, predict_churn(probability), labels=[0, 1])
        ax.imshow(cm, cmap="Greys", vmin=0, vmax=cm.max())
        for (i, j), value in np.ndenumerate(cm):
            ax.text(j, i, str(value), ha="center", va="center",
                    color="white" if value > cm.max() / 2 else "black")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Stay", "Churn"],
               yticklabels=["Stay", "Churn"], xlabel="Predicted", ylabel="Actual",
               title=name.replace(" | Tuned", ""))
    save_figure(fig, out / "figures", "confusion_matrices.png")


def prepare_data(root, out):
    raw = load_data(root / "data" / "Telco-Customer-Churn.csv")
    target = raw.Churn.map({"No": 0, "Yes": 1}).astype(int)
    train_idx, test_idx = train_test_split(np.arange(len(raw)), test_size=.2,
                                         stratify=target, random_state=SEED)
    train, test = raw.iloc[train_idx], raw.iloc[test_idx]
    x_train, x_test = train.drop(columns="Churn"), test.drop(columns="Churn")
    y_train, y_test = target.iloc[train_idx], target.iloc[test_idx]
    assert set(train.customerID).isdisjoint(set(test.customerID))
    split = np.full(len(raw), "train", dtype=object)
    split[test_idx] = "test"
    pd.DataFrame({"row_index": np.arange(len(raw)), "split": split}).to_csv(
        out / "split_manifest.csv", index=False)
    blank = pd.to_numeric(raw.TotalCharges, errors="coerce").isna()
    audit = {"rows": len(raw), "columns": len(raw.columns),
             "class_counts": raw.Churn.value_counts().to_dict(),
             "duplicate_ids": int(raw.customerID.duplicated().sum()),
             "repeated_profiles_with_target": int(raw.drop(columns="customerID").duplicated().sum()),
             "blank_totalcharges": int(blank.sum()),
             "blank_totalcharges_zero_tenure": int((blank & raw.tenure.eq(0)).sum()),
             "train_n": len(train), "test_n": len(test),
             "train_churned": int(y_train.sum()), "test_churned": int(y_test.sum())}
    write_json(out / "data_audit.json", audit)
    exploratory_analysis(raw, train, out)
    return x_train, x_test, y_train, y_test


def train_models(x_train, y_train, out, jobs):
    # Use one exact neighbour search method for both KNN runs.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    configurations = {
        "KNN": (KNeighborsClassifier(algorithm="kd_tree"), True,
                {"model__n_neighbors": [5, 11, 21, 41, 61],
                 "model__weights": ["uniform", "distance"], "model__p": [1, 2]}),
        "Logistic Regression": (LogisticRegression(max_iter=3000, random_state=SEED), True,
                {"model__C": [.01, .1, 1, 10, 100],
                 "model__class_weight": [None, "balanced"]}),
        "Random Forest": (RandomForestClassifier(random_state=SEED, n_jobs=1), False,
                {"model__n_estimators": [100, 300], "model__max_depth": [None, 8, 16],
                 "model__min_samples_leaf": [1, 4, 10],
                 "model__max_features": ["sqrt", .5],
                 "model__class_weight": [None, "balanced"]}),
    }
    fitted, cv_rows, chosen_params = {}, [], {}
    for name, (estimator, scale, grid) in configurations.items():
        print(f"Training and tuning {name}...", flush=True)
        pipe = build_pipeline(estimator, scale)
        baseline_cv = cross_validate(pipe, x_train, y_train, cv=cv,
                                     scoring=SCORING, n_jobs=jobs, error_score="raise")
        fitted[f"{name} | Baseline"] = clone(pipe).fit(x_train, y_train)
        cv_rows.append({"model": name, "setting": "Baseline",
                        "cv_ap_mean": baseline_cv["test_score"].mean(),
                        "cv_ap_std": baseline_cv["test_score"].std(), "candidates": 1})
        common = dict(scoring=SCORING, refit=True, cv=cv, n_jobs=jobs,
                      error_score="raise", return_train_score=False)
        if name == "Random Forest":
            search = RandomizedSearchCV(pipe, grid, n_iter=24,
                                        random_state=SEED, **common)
        else:
            search = GridSearchCV(pipe, grid, **common)
        search.fit(x_train, y_train)
        fitted[f"{name} | Tuned"] = search.best_estimator_
        chosen_params[name] = search.best_params_
        result = pd.DataFrame(search.cv_results_)
        result.to_csv(out / "searches" / f"{name.replace(' ', '_')}.csv", index=False)
        best = search.best_index_
        cv_rows.append({"model": name, "setting": "Tuned",
                        "cv_ap_mean": result.loc[best, "mean_test_score"],
                        "cv_ap_std": result.loc[best, "std_test_score"],
                        "candidates": len(result)})
    cv_table = pd.DataFrame(cv_rows)
    tuned_cv = cv_table.loc[cv_table.setting.eq("Tuned")]
    winner = tuned_cv.loc[tuned_cv.cv_ap_mean.idxmax(), "model"]
    chosen_key = f"{winner} | Tuned"
    # This record is written before any final test predictions are computed.
    write_json(out / "selection_before_test.json", {
        "selected_model": winner, "selection_metric": "training CV average precision",
        "decision_threshold": THRESHOLD, "best_parameters": chosen_params,
        "search_spaces": {k: v[2] for k, v in configurations.items()},
        "selected_at_utc": datetime.now(timezone.utc).isoformat()})
    cv_table.to_csv(out / "cross_validation.csv", index=False)
    return fitted, chosen_key


def evaluate_models(fitted, chosen_key, x_train, x_test, y_train, y_test, out):
    predictions, rows = {}, []
    dummy = DummyClassifier(strategy="most_frequent").fit(x_train, y_train)
    rows.append({"model": "Majority dummy", "setting": "Reference",
                 **scores(y_test, dummy.predict_proba(x_test)[:, 1])})
    for key, model in fitted.items():
        probability = model.predict_proba(x_test)[:, 1]
        predictions[key] = probability
        name, setting = key.split(" | ")
        row = {"model": name, "setting": setting, **scores(y_test, probability)}
        row.update({"train_" + k: v for k, v in
                    scores(y_train, model.predict_proba(x_train)[:, 1]).items()})
        rows.append(row)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "model_comparison.csv", index=False)
    pd.DataFrame({"row_index": x_test.index, "actual": y_test.to_numpy(),
                  **predictions}).to_csv(out / "test_predictions.csv", index=False)
    probability = predictions[chosen_key]
    audit_groups(x_test, y_test, probability).to_csv(out / "subgroup_audit.csv", index=False)
    write_json(out / "bootstrap_intervals.json", bootstrap_intervals(y_test, probability))
    evaluation_plots(y_test, predictions, out)
    return metrics


def explain_model(model, winner, x_test, y_test, out, jobs):
    # Post-selection interpretation only: these values never choose features/models.
    importance = permutation_importance(model, x_test, y_test,
                    scoring="average_precision", n_repeats=10, random_state=SEED, n_jobs=jobs)
    table = pd.DataFrame({"feature": x_test.columns, "mean_ap_drop": importance.importances_mean,
                          "std_ap_drop": importance.importances_std}).sort_values("mean_ap_drop")
    table.to_csv(out / "permutation_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    top = table.tail(8)
    ax.barh(top.feature, top.mean_ap_drop, xerr=top.std_ap_drop, color="0.45", capsize=2)
    ax.set(xlabel="Mean decrease in test average precision", title=f"{winner} feature importance")
    save_figure(fig, out / "figures", "feature_importance.png")


def run_experiment(root=None, jobs=2):
    root = Path(root) if root else Path(__file__).resolve().parent
    out = root / "outputs"
    for folder in [out, out / "figures", out / "searches", out / "models"]:
        folder.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    x_train, x_test, y_train, y_test = prepare_data(root, out)
    fitted, chosen_key = train_models(x_train, y_train, out, jobs)
    metrics = evaluate_models(fitted, chosen_key, x_train, x_test, y_train, y_test, out)
    winner = chosen_key.split(" | ")[0]
    explain_model(fitted[chosen_key], winner, x_test, y_test, out, jobs)
    joblib.dump(fitted[chosen_key], out / "models" / "selected_pipeline.joblib")
    feature_names = fitted[chosen_key].named_steps["preprocess"].get_feature_names_out()
    write_json(out / "run_info.json", {
        "seed": SEED, "cv_folds": 5, "jobs": jobs, "dataset_sha256": DATA_SHA256,
        "python": platform.python_version(), "numpy": np.__version__,
        "pandas": pd.__version__, "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__, "matplotlib": matplotlib.__version__,
        "joblib": joblib.__version__, "encoded_feature_count": len(feature_names),
        "encoded_features": feature_names.tolist(),
        "elapsed_seconds": time.perf_counter() - started,
        "completed_at_utc": datetime.now(timezone.utc).isoformat()})
    print(metrics[["model", "setting", "accuracy", "recall", "f1", "ap"]].to_string(index=False))
    print(f"Selected before testing: {winner}", flush=True)
    return metrics
