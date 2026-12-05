"""Gemini analysis: compare database matches with web results and return structured JSON."""
import json
import re

import config

_client = None  # created on first use, so the app still starts when no API key is set


def _get_client():
    global _client
    if _client is None:
        from google import genai  # imported here so the ML menu works even without google-genai
        _client = genai.Client()  # reads GEMINI_API_KEY (or GOOGLE_API_KEY) from the environment
    return _client


def _generate(prompt):
    """Send a prompt to Gemini and return the text answer."""
    interaction = _get_client().interactions.create(model=config.GEMINI_MODEL, input=prompt)
    return interaction.output_text


def _extract_json(text):
    """Pull the JSON object out of the model answer (handles ```json fences and extra text)."""
    text = text.strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"Model did not return JSON: {text[:200]}")
    return json.loads(text[start:end + 1])


def analyze_research(report, web_results):
    """Ask Gemini to combine the database report and the web results into one assessment."""
    prompt = f"""
You are a research analysis assistant.

Analyze the research data and web search results below.

RESEARCH DATA:

{json.dumps(report, indent=2, default=str)}

WEB SEARCH RESULTS:

{json.dumps(web_results, indent=2, default=str)}

Use BOTH the research data and web search results in your analysis.

Return your answer as JSON with exactly these fields:

{{
    "entity": "name of the researched entity",
    "confidence": 0.0,
    "risk_categories": [],
    "conflicts": [],
    "evidence_reliability": "",
    "overall_assessment": ""
}}

RULES:

- Only use information contained in the research data and web search results.
- Do not invent facts.
- Do not assume that two records with the same name represent the same person.
- Compare the web search results with the research matches.
- If a web result appears to refer to a different person, mark it as unrelated.
- If evidence conflicts, mention the conflict.
- If there is not enough information to verify an identity, say so.
- Remember that this is synthetic test data.
- Return ONLY valid JSON.
"""
    return _extract_json(_generate(prompt))
