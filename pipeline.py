"""The whole research workflow in one function, used by main.py and by the notebook.

database search -> identity check -> web search -> rule-based report -> LLM analysis -> saved report
"""
import logging
from datetime import datetime

import llm
from entity_search import identity_label, search
from report_writer import build_markdown, save_report
from researcher import research
from web_search import web_search


def run_research(query, country="", dob="", save=True):
    """
    Research one person/company. Never raises for normal problems: issues go in out['warnings'].

    country and dob (YYYY-MM-DD) are optional. When given, each database match gets an identity
    label (MATCH / POSSIBLE_MATCH / NO_MATCH) and records that are clearly a different person or
    company (NO_MATCH) are left out of the risk assessment, so a namesake's record cannot raise
    the risk of the person searched for.
    """
    query = " ".join(query.split())
    out = {"query": query, "country": country, "dob": dob, "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
           "llm": llm.provider_label(), "warnings": [], "db_results": [], "web_results": [],
           "report": None, "ai": None, "ai_error": None, "files": []}

    # 1. database search (a missing CSV is a warning, not a crash)
    try:
        out["db_results"] = search(query)
    except FileNotFoundError as e:
        out["warnings"].append(str(e).splitlines()[0] + " Continuing without database matches.")
    logging.info(f"Database search: {len(out['db_results'])} matches for '{query}'")
    for rec in out["db_results"]:
        rec["identity"] = identity_label(rec, query, country, dob)
    relevant = [r for r in out["db_results"] if r["identity"] != "NO_MATCH"]

    # 2. web search
    out["web_results"] = web_search(query)
    if not out["web_results"]:
        out["warnings"].append("Web search returned nothing (offline or blocked).")

    # 3. rule-based report
    out["report"] = research(query, relevant)
    out["report"]["excluded_namesakes"] = len(out["db_results"]) - len(relevant)

    # 4. LLM analysis
    try:
        out["ai"] = llm.analyze_research(out["report"], out["web_results"])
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
