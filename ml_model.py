"""
ML part of the project: predict a person's supervision risk LEVEL (Low / Medium / High)
from the NIJ Recidivism dataset.

This module holds all the logic (cleaning, features, training, evaluation, prediction).
It is used by main.py (menu) and by the notebook in notebooks/.
"""
import re

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

import config

sns.set_theme(style="whitegrid")

SCORE_COL = "Supervision_Risk_Score_First"
LEVELS = ["Low", "Medium", "High"]
LEVEL_COLORS = ["#55A868", "#DD8452", "#C44E52"]

# Columns removed from the inputs. The score itself, the supervision level (decided from the
# score) and all recidivism outcomes would leak the answer or come from the future.
DROP_COLS = ["ID", SCORE_COL, "Supervision_Level_First", "Recidivism_Within_3years",
             "Recidivism_Arrest_Year1", "Recidivism_Arrest_Year2", "Recidivism_Arrest_Year3"]

COUNT_COLS = [
    "Dependents", "Prior_Arrest_Episodes_Felony", "Prior_Arrest_Episodes_Misd",
    "Prior_Arrest_Episodes_Violent", "Prior_Arrest_Episodes_Property",
    "Prior_Arrest_Episodes_Drug", "_v1", "Prior_Conviction_Episodes_Felony",
    "Prior_Conviction_Episodes_Misd", "Prior_Conviction_Episodes_Prop",
    "Prior_Conviction_Episodes_Drug", "Delinquency_Reports",
    "Program_Attendances", "Program_UnexcusedAbsences", "Residence_Changes",
]


# ----------------------------------------------------------------------------------------
# Plot helper
# ----------------------------------------------------------------------------------------
def save_plot(filename, show=False):
    """Save the current figure into outputs/. Only display it when show=True (notebook)."""
    plt.tight_layout()
    plt.savefig(config.OUTPUT_DIR / filename, dpi=120)
    if show:
        plt.show()
    plt.close()


# ----------------------------------------------------------------------------------------
# STEP 1: load and clean
# ----------------------------------------------------------------------------------------
def number_from_text(value):
    """'3 or more' -> 3, '10 or more' -> 10, blank -> NaN."""
    if pd.isna(value):
        return np.nan
    found = re.search(r"\d+", str(value))
    return float(found.group()) if found else np.nan


def load_and_prepare(path=config.NIJ_CSV):
    """Read the CSV and return df, X (inputs), y (risk level), numeric_cols, categorical_cols."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}. Put NIJ_DataSet.csv in the data/ folder.")

    df = pd.read_csv(path, na_values=[""])

    text_cols = df.select_dtypes(exclude="number").columns
    df[text_cols] = df[text_cols].apply(lambda col: col.str.strip())
    df = df.drop_duplicates()

    # Rows with no risk score cannot be used for learning
    df = df.dropna(subset=[SCORE_COL])

    # Target: Low (1-4), Medium (5-7), High (8-10)
    y = pd.cut(df[SCORE_COL], bins=[0, 4, 7, 10], labels=LEVELS).astype(str)

    X = df.drop(columns=DROP_COLS)

    # Ordered text categories -> numbers that keep their order
    X["Age_at_Release"] = X["Age_at_Release"].map(
        {"18-22": 0, "23-27": 1, "28-32": 2, "33-37": 3, "38-42": 4, "43-47": 5, "48 or older": 6})
    X["Prison_Years"] = X["Prison_Years"].map(
        {"Less than 1 year": 0, "1-2 years": 1, "Greater than 2 to 3 years": 2, "More than 3 years": 3})
    X["Education_Level"] = X["Education_Level"].map(
        {"Less than HS diploma": 0, "High School Diploma": 1, "At least some college": 2})

    # '3 or more' style counts -> numbers
    X[COUNT_COLS] = X[COUNT_COLS].apply(lambda col: col.map(number_from_text))

    X["Total_Prior_Arrests"] = X[["Prior_Arrest_Episodes_Felony", "Prior_Arrest_Episodes_Misd",
                                  "Prior_Arrest_Episodes_Violent", "Prior_Arrest_Episodes_Property",
                                  "Prior_Arrest_Episodes_Drug"]].sum(axis=1)
    X["Total_Prior_Convictions"] = X[["Prior_Conviction_Episodes_Felony", "Prior_Conviction_Episodes_Misd",
                                      "Prior_Conviction_Episodes_Prop",
                                      "Prior_Conviction_Episodes_Drug"]].sum(axis=1)

    # PUMA is an area code, not a quantity, so it is treated as a category
    X["Residence_PUMA"] = X["Residence_PUMA"].astype(str)

    numeric_cols = (
        ["Age_at_Release", "Education_Level", "Prison_Years",
         "Avg_Days_per_DrugTest", "DrugTests_THC_Positive", "DrugTests_Cocaine_Positive",
         "DrugTests_Meth_Positive", "DrugTests_Other_Positive",
         "Percent_Days_Employed", "Jobs_Per_Year",
         "Total_Prior_Arrests", "Total_Prior_Convictions"] + COUNT_COLS
    )
    X[numeric_cols] = X[numeric_cols].apply(pd.to_numeric, errors="coerce")
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    return df, X, y, numeric_cols, categorical_cols


def describe_data(df, X, y, numeric_cols):
    """Print basic statistics, outlier counts (IQR rule) and class balance."""
    print("Rows with a risk score:", len(df))
    print("\nBasic statistics (input features):")
    print(X[numeric_cols].describe().T.round(2).to_string())

    outlier_counts = {}
    for col in numeric_cols:
        s = X[col].dropna()
        if s.nunique() <= 2:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        outlier_counts[col] = int(((s < low) | (s > high)).sum())
    print("\nOutliers per numeric feature (IQR rule), top 10:")
    print(pd.Series(outlier_counts).sort_values(ascending=False).head(10).to_string())
    print("Outliers are reported but kept: tree-based models are not strongly affected by them.")

    shares = y.value_counts(normalize=True) * 100
    print("\nRisk level shares (%):\n", shares.round(1).to_string())
    print(f"The largest level is {shares.max() / shares.min():.2f} times the smallest.")


def eda_plots(df, X, y, numeric_cols, show=False):
    """Save the exploratory plots into outputs/."""
    sns.countplot(x=y, order=LEVELS, hue=y, hue_order=LEVELS, legend=False, palette=LEVEL_COLORS)
    plt.title("How many people are Low, Medium and High risk?")
    plt.xlabel("")
    save_plot("risk_01_level_counts.png", show)

    X[["Total_Prior_Arrests", "Jobs_Per_Year", "Percent_Days_Employed",
       "Age_at_Release"]].hist(bins=30, figsize=(12, 7), color="#4C72B0")
    plt.suptitle("Some input features")
    save_plot("risk_02_histograms.png", show)

    box_cols = ["Total_Prior_Arrests", "Percent_Days_Employed", "Jobs_Per_Year", "Age_at_Release"]
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    for ax, col in zip(axes, box_cols):
        sns.boxplot(x=y, y=X[col], order=LEVELS, hue=y, hue_order=LEVELS,
                    palette=LEVEL_COLORS, legend=False, ax=ax)
        ax.set_title(col)
        ax.set_xlabel("")
    save_plot("risk_03_boxplots_by_level.png", show)

    corr = X[numeric_cols].assign(risk_score=df.loc[X.index, SCORE_COL]).corr()
    plt.figure(figsize=(13, 11))
    sns.heatmap(corr, cmap="coolwarm", center=0)
    plt.title("Correlations between numeric inputs and the risk score")
    save_plot("risk_04_correlation_heatmap.png", show)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, col in zip(axes, ["Gender", "Race"]):
        (y == "High").groupby(X[col]).mean().mul(100).plot(kind="bar", ax=ax, color="#C44E52")
        ax.set_title(f"% High risk by {col}")
        ax.set_ylabel("% High risk")
        ax.tick_params(axis="x", rotation=0)
    save_plot("risk_05_high_risk_rate_by_group.png", show)

    X.assign(**{SCORE_COL: df.loc[X.index, SCORE_COL], "Risk_Level": y}).to_csv(
        config.OUTPUT_DIR / "cleaned_dataset.csv", index=False)


# ----------------------------------------------------------------------------------------
# STEP 3-4: split, preprocessing, models
# ----------------------------------------------------------------------------------------
def split_data(X, y):
    """70/30 stratified split, so each risk level has the same share in train and test."""
    return train_test_split(X, y, test_size=0.30, stratify=y, random_state=config.RANDOM_STATE)


def make_preprocessor(numeric_cols, categorical_cols):
    """Numeric: fill gaps with median + scale. Categorical: fill with 'Unknown' + one-hot."""
    return ColumnTransformer([
        ("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numeric_cols),
        ("cat", Pipeline([("fill", SimpleImputer(strategy="constant", fill_value="Unknown")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore",
                                                   sparse_output=False))]), categorical_cols),
    ])


def get_models():
    """name -> (model, grid of settings to tune or None)."""
    rs = config.RANDOM_STATE
    return {
        "Baseline (majority)": (DummyClassifier(strategy="most_frequent"), None),
        "Naive Bayes": (GaussianNB(), None),
        "Logistic Regression": (LogisticRegression(max_iter=1000, class_weight="balanced"),
                                {"model__C": [0.01, 0.1, 1, 10]}),
        "Decision Tree": (DecisionTreeClassifier(class_weight="balanced", random_state=rs),
                          {"model__max_depth": [3, 5, 10, None],
                           "model__min_samples_leaf": [5, 20]}),
        "Random Forest": (RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                                 random_state=rs, n_jobs=-1),
                          {"model__max_depth": [5, 10, None],
                           "model__min_samples_leaf": [1, 10]}),
        "Gradient Boosting": (GradientBoostingClassifier(n_estimators=100, random_state=rs),
                              {"model__learning_rate": [0.05, 0.1],
                               "model__max_depth": [2, 3]}),
    }


def train_all(X_train, y_train, numeric_cols, categorical_cols, verbose=True):
    """Fit every model; tune the ones that have a settings grid with 5-fold CV on TRAIN only."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
    fitted, cv_scores = {}, {}
    for name, (model, settings) in get_models().items():
        pipe = Pipeline([("prep", make_preprocessor(numeric_cols, categorical_cols)),
                         ("model", model)])
        if settings is None:
            fitted[name] = pipe.fit(X_train, y_train)
            cv_scores[name] = np.nan
        else:
            # macro F1 treats Low, Medium and High equally
            search = GridSearchCV(pipe, settings, cv=cv, scoring="f1_macro", n_jobs=-1)
            search.fit(X_train, y_train)
            fitted[name] = search.best_estimator_
            cv_scores[name] = search.best_score_
            if verbose:
                print(f"{name}: best settings {search.best_params_}, CV macro F1 {search.best_score_:.4f}")
    return fitted, cv_scores


# ----------------------------------------------------------------------------------------
# STEP 5: evaluation
# ----------------------------------------------------------------------------------------
def evaluate(fitted, cv_scores, X_test, y_test):
    """Return results table, predictions and probabilities for every model."""
    rows, preds, probas = [], {}, {}
    for name, model in fitted.items():
        pred = model.predict(X_test)
        preds[name] = pred
        probas[name] = model.predict_proba(X_test)
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision (macro)": precision_score(y_test, pred, average="macro", zero_division=0),
            "Recall (macro)": recall_score(y_test, pred, average="macro", zero_division=0),
            "F1 (macro)": f1_score(y_test, pred, average="macro", zero_division=0),
            "ROC-AUC (macro, one vs rest)": roc_auc_score(
                y_test, probas[name], multi_class="ovr", average="macro", labels=model.classes_),
            "CV macro F1 (train)": cv_scores[name],
        })
    results = pd.DataFrame(rows).set_index("Model").round(4)
    results.to_csv(config.OUTPUT_DIR / "risk_results_table.csv")
    return results, preds, probas


def result_plots(fitted, preds, probas, results, y_test, show=False):
    """Confusion matrices, Random Forest importance, ROC and PR curves of the best model."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, name in zip(axes.flat, fitted):
        sns.heatmap(confusion_matrix(y_test, preds[name], labels=LEVELS), annot=True, fmt="d",
                    cmap="Blues", cbar=False, ax=ax, xticklabels=LEVELS, yticklabels=LEVELS)
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    save_plot("risk_08_confusion_matrices.png", show)

    rf = fitted["Random Forest"]
    rf_importance = pd.Series(rf.named_steps["model"].feature_importances_,
                              index=rf.named_steps["prep"].get_feature_names_out())
    rf_top = rf_importance.sort_values(ascending=False).head(10)
    print("\nTop 10 features (Random Forest):\n", rf_top.round(4).to_string())
    rf_top.iloc[::-1].plot(kind="barh", figsize=(9, 6), color="#55A868")
    plt.title("Top 10 features for risk level - Random Forest")
    plt.xlabel("Importance")
    save_plot("risk_09_rf_feature_importance.png", show)

    best_name = results["CV macro F1 (train)"].idxmax()
    best_classes = list(fitted[best_name].classes_)
    best_proba = probas[best_name]

    plt.figure(figsize=(8, 7))
    for i, cls in enumerate(best_classes):
        fpr, tpr, _ = roc_curve((y_test == cls).astype(int), best_proba[:, i])
        plt.plot(fpr, tpr, label=f"{cls} vs the rest")
    plt.plot([0, 1], [0, 1], "k--", label="Random guessing")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC curves - {best_name}")
    plt.legend()
    save_plot("risk_06_roc_curves.png", show)

    plt.figure(figsize=(8, 7))
    for i, cls in enumerate(best_classes):
        truth = (y_test == cls).astype(int)
        precision, recall, _ = precision_recall_curve(truth, best_proba[:, i])
        ap = average_precision_score(truth, best_proba[:, i])
        plt.plot(recall, precision, label=f"{cls} (AP = {ap:.2f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall curves - {best_name}")
    plt.legend()
    save_plot("risk_07_pr_curves.png", show)


def fairness_report(y_test, pred, X_test, group_cols=("Race", "Gender")):
    """Compare the best model's quality across groups (a basic fairness check).

    For each group we show how many test people it has, accuracy, macro F1, and how often the
    model says 'High' compared with how often the true level is 'High'.
    """
    rows = []
    for col in group_cols:
        for group, idx in X_test.groupby(col).groups.items():
            truth = y_test.loc[idx]
            guess = pd.Series(pred, index=y_test.index).loc[idx]
            rows.append({
                "Attribute": col, "Group": group, "People": len(idx),
                "Accuracy": accuracy_score(truth, guess),
                "F1 (macro)": f1_score(truth, guess, average="macro", zero_division=0),
                "True High rate": (truth == "High").mean(),
                "Predicted High rate": (guess == "High").mean(),
            })
    report = pd.DataFrame(rows).round(4)
    report.to_csv(config.OUTPUT_DIR / "risk_fairness_by_group.csv", index=False)
    return report


# ----------------------------------------------------------------------------------------
# Full run, save/load, and prediction by ID
# ----------------------------------------------------------------------------------------
def run_training(show=False, make_plots=True):
    """Do everything (steps 1-5), save the best model to outputs/ and return a bundle dict."""
    df, X, y, numeric_cols, categorical_cols = load_and_prepare()
    describe_data(df, X, y, numeric_cols)
    if make_plots:
        eda_plots(df, X, y, numeric_cols, show)

    X_train, X_test, y_train, y_test = split_data(X, y)
    print("\nTraining rows:", len(X_train), "| Test rows:", len(X_test))

    fitted, cv_scores = train_all(X_train, y_train, numeric_cols, categorical_cols)
    results, preds, probas = evaluate(fitted, cv_scores, X_test, y_test)
    print("\nTEST SET RESULTS")
    print(results.to_string())

    if make_plots:
        result_plots(fitted, preds, probas, results, y_test, show)

    # The checker model is chosen by cross-validation on TRAIN data (never by test scores)
    best_name = results["CV macro F1 (train)"].idxmax()
    print(f"\nBest model by CV macro F1: {best_name}")

    fairness = fairness_report(y_test, preds[best_name], X_test)
    print("\nFAIRNESS CHECK (test set, best model):")
    print(fairness.to_string(index=False))

    bundle = {
        "best_name": best_name,
        "best_model": fitted[best_name],
        "train_ids": set(df.loc[X_train.index, "ID"]),
        "test_ids": set(df.loc[X_test.index, "ID"]),
        "results": results,
    }
    joblib.dump(bundle, config.MODEL_FILE)
    print(f"Saved model to {config.MODEL_FILE}")
    return bundle


def load_bundle():
    """Load the saved model, or return None if it is missing/unreadable (then retrain)."""
    if not config.MODEL_FILE.exists():
        return None
    try:
        return joblib.load(config.MODEL_FILE)
    except Exception as e:  # e.g. saved with a different scikit-learn version
        print(f"Could not load saved model ({e}). It will be retrained.")
        return None


def predict_by_id(bundle, person_id, prepared=None):
    """Predict the risk level for one dataset ID. Returns a dict, or None if the ID is unknown."""
    df, X, _, _, _ = prepared or load_and_prepare()
    matches = df.index[df["ID"] == person_id]
    if len(matches) == 0:
        return None
    row = matches[0]
    model = bundle["best_model"]
    chances = pd.Series(model.predict_proba(X.loc[[row]])[0], index=model.classes_)
    return {
        "id": person_id,
        "predicted": model.predict(X.loc[[row]])[0],
        "chances": chances,
        "true_score": df.loc[row, SCORE_COL],
        "split": "TRAIN (model has seen this record)" if person_id in bundle["train_ids"]
                 else "TEST (held out, not used for training)",
        "model_name": bundle["best_name"],
    }
