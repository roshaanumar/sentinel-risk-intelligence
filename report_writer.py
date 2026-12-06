"""Turn one research run into a readable Markdown report and save it (Markdown + JSON)."""
import json
from datetime import datetime

import config


def _pretty(name):
    return name.replace("_", " ").replace("Episodes ", "")


def _bullets(items, empty="none"):
    return [f"- {x}" for x in items] if items else [f"- {empty}"]


def build_markdown(out):
    """out is the dict returned by pipeline.run_research()."""
    report, ai = out["report"], out["ai"]
    lines = [f"# Risk Research Report: NIJ record {out['person_id']}", "",
             f"*Generated {out['timestamp']}  |  Dataset: NIJ Recidivism Challenge  |  LLM: {out['llm']}*", ""]
    if out["warnings"]:
        lines += ["> **Warnings**", ">"] + [f"> - {w}" for w in out["warnings"]] + [""]
    if report is None:
        return "\n".join(lines + [f"No report: {out['error']}", ""])

    # 1. Record
    rec = report["record"]
    lines += ["## 1. Record from the dataset", "",
              f"Record {rec['id']} is in the **{rec['split']}** part of the data. "
              "Race and gender are not shown and are not sent to the LLM.", "",
              "| Feature | Value |", "|---|---|"]
    lines += [f"| {_pretty(k)} | {'-' if v is None else v} |" for k, v in rec["profile"].items()]
    lines.append("")

    # 2. ML prediction
    ml = report["ml_prediction"]
    lines += ["## 2. ML prediction", "",
              f"- **Model:** {ml['model']}",
              f"- **Predicted risk level:** {ml['level'].upper()}",
              "- **Probabilities:** " + ", ".join(f"{k} {v:.0%}" for k, v in ml["probabilities"].items()),
              f"- **Recorded score in the dataset (check only, not given to the LLM):** {report['recorded_score']}/10",
              ""]

    # 3. Dataset context
    ctx = report["dataset_context"]
    lines += ["## 3. Compared with the rest of the dataset", ""]
    if "felony_arrests_percentile" in ctx:
        lines.append(f"- More prior felony arrests than {ctx['felony_arrests_percentile']}% of people")
    if "employment_percentile" in ctx:
        lines.append(f"- Employed on more days than {ctx['employment_percentile']}% of people")
    lines.append(f"- Peer group ({ctx['peer_group']}): {ctx['peer_count']} people")
    if ctx.get("peer_count"):
        lines += [f"  - {ctx['peer_high_risk_pct']}% of them have a High recorded risk score",
                  f"  - {ctx['peer_rearrest_3y_pct']}% of them were re-arrested within 3 years"]
    lines.append("")

    # 4. Rule-based report
    rules = report["rules"]
    lines += ["## 4. Rule-based report", "", "**Risk factors**"] + _bullets(rules["risk_factors"])
    lines += ["", "**Protective factors**"] + _bullets(rules["protective_factors"])
    lines += ["", f"- **Rule points:** {rules['points']}  ->  **rule level: {rules['level'].upper()}**",
              f"- **Conflicts:** {' '.join(report['verification']['conflicts']) or 'none'}",
              f"- **Summary:** {report['summary']}", ""]

    # 5. AI analysis
    lines += [f"## 5. AI risk analysis ({out['llm']})", ""]
    if ai:
        lines += [f"- **Risk level:** {ai['risk_level']}",
                  f"- **Confidence:** {ai['confidence']:.2f}",
                  f"- **Key risk factors:** {'; '.join(map(str, ai['key_risk_factors'])) or 'none'}",
                  f"- **Protective factors:** {'; '.join(map(str, ai['protective_factors'])) or 'none'}",
                  f"- **Conflicts:** {'; '.join(map(str, ai['conflicts'])) or 'none'}",
                  f"- **Evidence reliability:** {ai['evidence_reliability']}", "",
                  "**Overall assessment**", "", str(ai["overall_assessment"])]
    else:
        lines.append(f"AI analysis failed: {out['ai_error']}")
    lines += ["", "---",
              "*Research/education project only. Not a validated risk tool. Do not use for parole, "
              "hiring or any real decision.*", ""]
    return "\n".join(lines)


def save_report(out):
    """Write outputs/report_id<ID>_<time>.md and .json; return the two paths."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    md_path = config.OUTPUT_DIR / f"report_id{out['person_id']}_{stamp}.md"
    json_path = config.OUTPUT_DIR / f"report_id{out['person_id']}_{stamp}.json"
    md_path.write_text(out["markdown"], encoding="utf-8")
    payload = {k: v for k, v in out.items() if k != "markdown"}
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return md_path, json_path
