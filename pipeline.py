"""The whole research workflow for one NIJ record ID, used by main.py and by the notebook.

look up record -> ML prediction -> dataset comparison + rule-based report -> LLM analysis -> saved report

Everything comes from the one project dataset, data/NIJ_DataSet.csv.
"""
import logging
from datetime import datetime

import llm
import ml_model
from report_writer import build_markdown, save_report
from researcher import research


def run_research(person_id, bundle, prepared=None, save=True):
    """
    Research one NIJ record. bundle is the trained model (ml_model.load_bundle() / run_training()),
    prepared is the output of ml_model.load_and_prepare() (pass it in to avoid reloading the CSV).
    Never raises for normal problems: issues go in out['warnings'] / out['error'] / out['ai_error'].
    """
    prepared = prepared or ml_model.load_and_prepare()
    df = prepared[0]
    out = {"person_id": person_id, "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
           "llm": llm.provider_label(), "warnings": [], "report": None, "ai": None,
           "ai_error": None, "error": None, "files": []}

    # 1. look up the record and 2. ML prediction
    prediction = ml_model.predict_by_id(bundle, person_id, prepared)
    if prediction is None:
        out["error"] = f"ID {person_id} is not in the dataset."
        out["markdown"] = build_markdown(out)
        return out
    record = df.loc[df["ID"] == person_id].iloc[0]
    if prediction["split"].startswith("TRAIN"):
        out["warnings"].append("The model was trained on this record, so its prediction looks better "
                               "than it would on a new person. Pick a TEST record for a fair demo.")
    logging.info(f"Record {person_id}: ML predicted {prediction['predicted']}")

    # 3. dataset comparison + rule-based report
    out["report"] = research(person_id, prediction, record, df)

    # 4. LLM analysis
    try:
        out["ai"] = llm.analyze_research(out["report"])
        logging.info("AI analysis completed")
    except Exception as e:
        out["ai_error"] = str(e)
        logging.error(f"AI analysis failed: {e}")

    # 5. markdown report + save
    out["markdown"] = build_markdown(out)
    if save:
        md_path, json_path = save_report(out)
        out["files"] = [str(md_path), str(json_path)]
    return out
