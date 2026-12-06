"""
Rule-based part of the research agent: turn one NIJ record + the ML prediction into a report.

The rules are simple, readable thresholds on the record's history (prior arrests, convictions,
revocations, gang affiliation, drug tests, employment ...). They are NOT learned from data; they
give a second, explainable opinion that we compare with the ML model. When the two disagree,
the disagreement is reported as a conflict.

Race and gender are deliberately left out of the profile and the rules, and are never sent to the
LLM, so the written assessment cannot be based on them.
"""
import pandas as pd

from ml_model import number_from_text

# Shown in the report and sent to the LLM (race, gender and the recidivism outcomes are not)
PROFILE_COLS = [
    "Age_at_Release", "Education_Level", "Dependents", "Prison_Offense", "Prison_Years",
    "Gang_Affiliated", "Prior_Arrest_Episodes_Felony", "Prior_Arrest_Episodes_Misd",
    "Prior_Arrest_Episodes_Violent", "Prior_Arrest_Episodes_GunCharges",
    "Prior_Arrest_Episodes_DVCharges", "Prior_Conviction_Episodes_Felony",
    "Prior_Conviction_Episodes_Viol", "Prior_Revocations_Parole", "Prior_Revocations_Probation",
    "Residence_Changes", "Program_Attendances", "Program_UnexcusedAbsences",
    "DrugTests_THC_Positive", "DrugTests_Cocaine_Positive", "DrugTests_Meth_Positive",
    "DrugTests_Other_Positive", "Percent_Days_Employed", "Jobs_Per_Year",
]


def _num(value):
    """'3 or more' -> 3, 'Yes'/'No' -> 1/0, blank -> None."""
    if pd.isna(value):
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str) and value.lower() in ("yes", "true"):
        return 1.0
    if isinstance(value, str) and value.lower() in ("no", "false"):
        return 0.0
    out = number_from_text(value)
    return None if pd.isna(out) else float(out)


def _clean(value):
    """NaN -> None and numpy numbers -> plain Python, so the report converts to JSON cleanly."""
    if pd.isna(value):
        return None
    value = value.item() if hasattr(value, "item") else value
    return round(value, 3) if isinstance(value, float) else value


def rule_factors(rec):
    """Return (risk_factors, protective_factors) as lists of plain-English strings."""
    risk, protective = [], []
    n = {k: _num(rec.get(k)) for k in PROFILE_COLS}

    if rec.get("Age_at_Release") in ("18-22", "23-27"):
        risk.append(f"Young at release ({rec['Age_at_Release']})")
    if rec.get("Age_at_Release") in ("43-47", "48 or older"):
        protective.append(f"Older at release ({rec['Age_at_Release']})")
    if n["Gang_Affiliated"] == 1:
        risk.append("Gang affiliated")
    if (n["Prior_Arrest_Episodes_Felony"] or 0) >= 5:
        risk.append(f"Many prior felony arrests ({rec['Prior_Arrest_Episodes_Felony']})")
    if (n["Prior_Arrest_Episodes_Violent"] or 0) >= 2:
        risk.append(f"Repeated violent arrests ({rec['Prior_Arrest_Episodes_Violent']})")
    if n["Prior_Arrest_Episodes_GunCharges"] == 1:
        risk.append("Prior gun charges")
    if n["Prior_Arrest_Episodes_DVCharges"] == 1:
        risk.append("Prior domestic violence charges")
    if (n["Prior_Conviction_Episodes_Felony"] or 0) >= 2:
        risk.append(f"Several prior felony convictions ({rec['Prior_Conviction_Episodes_Felony']})")
    if n["Prior_Conviction_Episodes_Felony"] == 0:
        protective.append("No prior felony convictions")
    if n["Prior_Conviction_Episodes_Viol"] == 1:
        risk.append("Prior violent conviction")
    if n["Prior_Revocations_Parole"] == 1 or n["Prior_Revocations_Probation"] == 1:
        risk.append("Parole or probation revoked before")
    positive_tests = [k.split("_")[1] for k in ("DrugTests_THC_Positive", "DrugTests_Cocaine_Positive",
                                               "DrugTests_Meth_Positive", "DrugTests_Other_Positive")
                      if (n[k] or 0) > 0]
    if positive_tests:
        risk.append(f"Positive drug tests ({', '.join(positive_tests)})")
    if n["Percent_Days_Employed"] is not None:
        if n["Percent_Days_Employed"] < 0.25:
            risk.append(f"Rarely employed ({n['Percent_Days_Employed']:.0%} of days)")
        elif n["Percent_Days_Employed"] >= 0.75:
            protective.append(f"Mostly employed ({n['Percent_Days_Employed']:.0%} of days)")
    if (n["Residence_Changes"] or 0) >= 2:
        risk.append(f"Unstable housing ({rec['Residence_Changes']} residence changes)")
    if rec.get("Education_Level") == "At least some college":
        protective.append("Some college education")
    return risk, protective


def rule_level(risk, protective):
    """Simple points rule: each risk factor +1, each protective factor -1."""
    points = len(risk) - len(protective)
    if points >= 5:
        return "High", points
    if points >= 2:
        return "Medium", points
    return "Low", points


def dataset_context(record, df):
    """
    Compare the person with the rest of the NIJ dataset ("research" in the same dataset):
    - percentile of their prior felony arrests and employment among all people
    - a peer group of people with the same age group and prison offense: how many of them have a
      High recorded risk score, and how many were re-arrested within 3 years.
    The person themself is left out of the peer group.
    """
    others = df[df["ID"] != record["ID"]]
    felony = others["Prior_Arrest_Episodes_Felony"].map(number_from_text)
    employed = pd.to_numeric(others["Percent_Days_Employed"], errors="coerce")
    out = {}
    mine = _num(record.get("Prior_Arrest_Episodes_Felony"))
    if mine is not None:
        out["felony_arrests_percentile"] = round(float((felony < mine).mean() * 100), 1)
    mine = _num(record.get("Percent_Days_Employed"))
    if mine is not None:
        out["employment_percentile"] = round(float((employed.dropna() < mine).mean() * 100), 1)

    peers = others[others["Age_at_Release"] == record["Age_at_Release"]]
    out["peer_group"] = f"age {record['Age_at_Release']}"
    if not pd.isna(record["Prison_Offense"]):  # offense is blank for some people
        peers = peers[peers["Prison_Offense"] == record["Prison_Offense"]]
        out["peer_group"] += f", offense {record['Prison_Offense']}"
    out["peer_count"] = int(len(peers))
    if len(peers):
        out["peer_high_risk_pct"] = round(float((peers["Supervision_Risk_Score_First"] >= 8).mean() * 100), 1)
        rearrest = peers["Recidivism_Within_3years"].astype(str).str.lower().eq("yes")
        out["peer_rearrest_3y_pct"] = round(float(rearrest.mean() * 100), 1)
    return out


def research(person_id, prediction, record, df):
    """
    Build the rule-based report for one NIJ record.
    prediction: dict from ml_model.predict_by_id(); record: that person's row (pandas Series);
    df: the whole NIJ dataset, used for the comparison with similar people.
    """
    print(f"Researching NIJ record {person_id}...")
    risk, protective = rule_factors(record)
    level, points = rule_level(risk, protective)
    ml_level = prediction["predicted"]
    chances = {k: round(float(v), 3) for k, v in prediction["chances"].items()}

    conflicts = []
    if level != ml_level:
        conflicts.append(f"The ML model says {ml_level} but the simple rules say {level}.")
    if max(chances.values()) < 0.5:
        conflicts.append("The ML model is unsure: no level has more than 50% probability.")

    summary = (f"The ML model ({prediction['model_name']}) predicts {ml_level.upper()} risk "
               f"({chances[ml_level]:.0%}). The rules find {len(risk)} risk factor(s) and "
               f"{len(protective)} protective factor(s), which points to {level.upper()}.")
    summary += " Both agree." if not conflicts or level == ml_level else " They disagree."

    return {
        "record": {"id": int(person_id), "split": prediction["split"],
                   "profile": {k: _clean(record.get(k)) for k in PROFILE_COLS}},
        "ml_prediction": {"model": prediction["model_name"], "level": ml_level,
                          "probabilities": chances, "confidence": chances[ml_level]},
        "dataset_context": dataset_context(record, df),
        "rules": {"risk_factors": risk, "protective_factors": protective,
                  "points": points, "level": level},
        "verification": {"conflicts": conflicts},
        "summary": summary,
        # The recorded score is the answer the model tries to predict. It is shown to the user as
        # a check, but NOT sent to the LLM.
        "recorded_score": _clean(prediction["true_score"]),
    }


def evaluate_rules(df, ids):
    """
    How well do the hand-written rules alone match the recorded risk level?
    Run on the TEST ids so it is comparable with the ML results. Returns (accuracy, table).
    """
    from ml_model import LEVELS
    part = df[df["ID"].isin(ids)]
    true = pd.cut(part["Supervision_Risk_Score_First"], bins=[0, 4, 7, 10], labels=LEVELS).astype(str)
    pred = part.apply(lambda r: rule_level(*rule_factors(r))[0], axis=1)
    table = pd.crosstab(true, pred, rownames=["Recorded"], colnames=["Rules"]).reindex(
        index=LEVELS, columns=LEVELS, fill_value=0)
    return float((true == pred).mean()), table
