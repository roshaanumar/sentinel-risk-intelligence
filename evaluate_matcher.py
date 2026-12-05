"""
Evaluate the entity research assistant's matching step on the labelled test set.

Every row of data/entity_matching_test_cases.csv is a (query, record) pair with a ground-truth
entity_match_label (MATCH / POSSIBLE_MATCH / NO_MATCH). We compare two matchers:

  1. Name only  - what a plain database search does: any record whose name contains the query
                  is treated as a MATCH. This is the baseline.
  2. Identity   - entity_search.identity_label(): name or alias, then country and date of birth.

The test set is only used for testing (nothing is trained on it), so all rows are test rows.
Run:  python evaluate_matcher.py      (results go to outputs/)
"""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

import config
from entity_search import identity_label

LABELS = ["MATCH", "POSSIBLE_MATCH", "NO_MATCH"]


def name_only(row):
    """Baseline: the query text appears in the record's name."""
    return "MATCH" if str(row["test_query"]).lower() in str(row["entity_name"]).lower() else "NO_MATCH"


def identity(row):
    return identity_label(row, row["test_query"], row["query_country"], row["query_dob"])


def evaluate(path=config.ENTITY_CSV, show=False):
    data = pd.read_csv(path, keep_default_na=False)
    y_true = data["entity_match_label"]
    preds = {"Name only (baseline)": data.apply(name_only, axis=1),
             "Identity matcher": data.apply(identity, axis=1)}

    table = pd.DataFrame({
        name: {"Accuracy": accuracy_score(y_true, p),
               "F1 (macro)": f1_score(y_true, p, labels=LABELS, average="macro", zero_division=0),
               # the costly mistake: telling the user a stranger IS the person they searched for
               "Wrong MATCH (false positives)": int(((p == "MATCH") & (y_true != "MATCH")).sum())}
        for name, p in preds.items()}).T.round(4)

    print(f"Test pairs: {len(data)}  |  labels: {y_true.value_counts().to_dict()}\n")
    print(table.to_string(), "\n")
    for name, p in preds.items():
        print(f"--- {name} ---")
        print(classification_report(y_true, p, labels=LABELS, zero_division=0))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (name, p) in zip(axes, preds.items()):
        cm = confusion_matrix(y_true, p, labels=LABELS)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=LABELS, yticklabels=LABELS)
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    plt.tight_layout()
    plt.savefig(config.OUTPUT_DIR / "entity_01_matcher_confusion.png", dpi=120)
    if show:
        plt.show()
    plt.close()

    table.to_csv(config.OUTPUT_DIR / "entity_matcher_results.csv")
    wrong = data[preds["Identity matcher"] != y_true]
    print(f"Identity matcher mistakes: {len(wrong)}")
    if len(wrong):
        print(wrong[["record_id", "test_query", "entity_name", "entity_match_label", "match_reason"]].to_string(index=False))
    return table


if __name__ == "__main__":
    evaluate()
