"""Turn one research run into a readable Markdown report and save it (Markdown + JSON)."""
import json
import re
from datetime import datetime

import config


def _cell(value):
    """Make a value safe for a Markdown table cell."""
    return str(value if value is not None else "-").replace("|", "/").replace("\n", " ")[:120]


def build_markdown(out):
    """out is the dict returned by pipeline.run_research()."""
    report, ai = out["report"], out["ai"]
    lines = [f"# Research Report: {out['query']}", "",
             f"*Generated {out['timestamp']}  |  LLM: {out['llm']}*", ""]

    if out["warnings"]:
        lines += ["> **Warnings**", ">"] + [f"> - {w}" for w in out["warnings"]] + [""]

    # 1. Database matches (all of them, with the identity check)
    known = ", ".join(f"{k}: {out[k]}" for k in ("country", "dob") if out.get(k)) or "name only"
    lines += ["## 1. Database matches", "", f"Known details used for the identity check: {known}", ""]
    records = out["db_results"]
    if records:
        lines += ["| Identity | Name | Type | Country | Date of birth | Risk category | Event | Confidence | Source |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in records:
            lines.append("| " + " | ".join(_cell(r.get(k)) for k in (
                "identity", "entity_name", "entity_type", "country", "date_of_birth", "risk_category",
                "event_type", "confidence", "source_organization")) + " |")
        if report.get("excluded_namesakes"):
            lines += ["", f"{report['excluded_namesakes']} record(s) marked NO_MATCH belong to a different "
                          "person/company and are left out of the risk assessment below."]
    else:
        lines.append("No database matches found.")
    lines.append("")

    # 2. Rule-based summary
    ra = report["risk_assessment"]
    lines += ["## 2. Rule-based summary", "",
              f"- **Matches:** {report['matches']['count']}",
              f"- **Sources:** {report['sources']['count']}",
              f"- **Risk categories:** {', '.join(ra['categories']) or 'none'}",
              f"- **Average confidence:** {ra['confidence']:.2f}",
              f"- **Identity confidence:** {ra['identity_confidence']:.2f}",
              f"- **Conflicts:** {'; '.join(report['verification']['conflicts']) or 'none'}",
              f"- **Summary:** {report['summary']}", ""]

    # 3. Web search
    lines += ["## 3. Web search results", ""]
    if out["web_results"]:
        for i, w in enumerate(out["web_results"], 1):
            lines += [f"{i}. **{w.get('title')}**  ", f"   <{w.get('href')}>  ",
                      f"   {(w.get('body') or '')[:250]}"]
    else:
        lines.append("No web results (offline, or the search failed).")
    lines.append("")

    # 4. AI analysis
    lines += [f"## 4. AI analysis ({out['llm']})", ""]
    if ai:
        lines += [f"- **Entity:** {ai['entity']}",
                  f"- **Confidence:** {ai['confidence']:.2f}",
                  f"- **Risk categories:** {', '.join(map(str, ai['risk_categories'])) or 'none'}",
                  f"- **Conflicts:** {'; '.join(map(str, ai['conflicts'])) or 'none'}",
                  f"- **Evidence reliability:** {ai['evidence_reliability']}", "",
                  "**Overall assessment**", "", str(ai["overall_assessment"])]
    else:
        lines.append(f"AI analysis failed: {out['ai_error']}")
    lines += ["", "---",
              "*Research/education project only. Not a validated risk tool. Database records may be "
              "synthetic test data. Do not use for hiring, sanctions or any real decision.*", ""]
    return "\n".join(lines)


def save_report(out):
    """Write outputs/report_<name>_<time>.md and .json; return the two paths."""
    slug = re.sub(r"[^a-z0-9]+", "_", out["query"].lower()).strip("_")[:40] or "entity"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    md_path = config.OUTPUT_DIR / f"report_{slug}_{stamp}.md"
    json_path = config.OUTPUT_DIR / f"report_{slug}_{stamp}.json"
    md_path.write_text(out["markdown"], encoding="utf-8")
    payload = {k: v for k, v in out.items() if k != "markdown"}
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return md_path, json_path
