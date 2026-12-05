"""LLM analysis: compare database matches with web results and return structured JSON.

Two providers (choose with LLM_PROVIDER in .env):
  ollama  - local Llama through the Ollama app (default, free, private, no API key)
  gemini  - Google Gemini in the cloud (needs GEMINI_API_KEY)
"""
import json
import urllib.error
import urllib.request

import config

_gemini_client = None  # created on first use, so the app starts even without a key

EXPECTED_KEYS = {
    "entity": "", "confidence": 0.0, "risk_categories": [], "conflicts": [],
    "evidence_reliability": "", "overall_assessment": "",
}


# ----------------------------------------------------------------------------------------
# Gemini
# ----------------------------------------------------------------------------------------
def _gemini_generate(prompt):
    global _gemini_client
    if _gemini_client is None:
        from google import genai  # imported here so Ollama users do not need google-genai
        _gemini_client = genai.Client()  # reads GEMINI_API_KEY from the environment
    interaction = _gemini_client.interactions.create(model=config.GEMINI_MODEL, input=prompt)
    return interaction.output_text


# ----------------------------------------------------------------------------------------
# Ollama (local Llama) - plain HTTP, no extra Python package needed
# ----------------------------------------------------------------------------------------
def _ollama_call(path, payload=None, timeout=600):
    url = config.OLLAMA_URL.rstrip("/") + path
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Cannot reach Ollama at {config.OLLAMA_URL} ({e.reason}). "
            f"Open the Ollama app (or run 'ollama serve') and try again.") from e


def ollama_model_name():
    """Return the model to use: OLLAMA_MODEL if set, else an installed Llama, else the first one."""
    installed = [m["name"] for m in _ollama_call("/api/tags", timeout=15).get("models", [])]
    if not installed:
        raise RuntimeError("Ollama has no models installed. Run: ollama pull llama3.2")
    if config.OLLAMA_MODEL:
        for name in installed:
            if name == config.OLLAMA_MODEL or name.split(":")[0] == config.OLLAMA_MODEL:
                return name
        raise RuntimeError(f"Model '{config.OLLAMA_MODEL}' is not installed. Installed: {installed}")
    for name in installed:
        if "llama" in name.lower():
            return name
    return installed[0]


def _ollama_generate(prompt):
    payload = {
        "model": ollama_model_name(),
        "prompt": prompt,
        "stream": False,
        "format": "json",                                 # makes Ollama return valid JSON
        "options": {"num_ctx": 8192, "temperature": 0},   # bigger context, repeatable answers
    }
    return _ollama_call("/api/generate", payload)["response"]


# ----------------------------------------------------------------------------------------
# Shared
# ----------------------------------------------------------------------------------------
def provider_label():
    """Short text saying which LLM will be used (for printing and reports)."""
    if config.LLM_PROVIDER == "gemini":
        return f"Gemini ({config.GEMINI_MODEL})"
    try:
        return f"Ollama ({ollama_model_name()})"
    except Exception:
        return "Ollama (not reachable)"


def _generate(prompt):
    if config.LLM_PROVIDER == "gemini":
        return _gemini_generate(prompt)
    return _ollama_generate(prompt)


def _extract_json(text):
    """Pull the JSON object out of the model answer (handles ```json fences and extra text)."""
    text = text.strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"Model did not return JSON: {text[:200]}")
    return json.loads(text[start:end + 1])


def _normalize(result):
    """Small models sometimes skip fields or use the wrong type; fill gaps so printing never fails."""
    out = dict(EXPECTED_KEYS)
    out.update({k: v for k, v in result.items() if k in EXPECTED_KEYS})
    for key in ("risk_categories", "conflicts"):
        if not isinstance(out[key], list):
            out[key] = [out[key]] if out[key] else []
    try:
        out["confidence"] = float(out["confidence"])
    except (TypeError, ValueError):
        out["confidence"] = 0.0
    return out


def _compact_report(report, max_records=10, max_text=300):
    """Shrink the report before sending it, so a local model's context window is not overflowed."""
    small = json.loads(json.dumps(report, default=str))
    records = small.get("matches", {}).get("records", [])[:max_records]
    for rec in records:
        if isinstance(rec.get("evidence_text"), str):
            rec["evidence_text"] = rec["evidence_text"][:max_text]
    small["matches"]["records"] = records
    return small


def analyze_research(report, web_results):
    """Ask the LLM to combine the database report and the web results into one assessment."""
    web_small = [{"title": r.get("title"), "url": r.get("href"), "snippet": (r.get("body") or "")[:300]}
                 for r in web_results]
    prompt = f"""
You are a research analysis assistant.

Analyze the research data and web search results below.

RESEARCH DATA:

{json.dumps(_compact_report(report), indent=2)}

WEB SEARCH RESULTS:

{json.dumps(web_small, indent=2)}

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
    return _normalize(_extract_json(_generate(prompt)))
