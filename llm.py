"""LLM analysis: read the research report for one NIJ record and return a structured assessment as JSON.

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
    "record_id": "", "risk_level": "", "confidence": 0.0, "key_risk_factors": [],
    "protective_factors": [], "conflicts": [], "evidence_reliability": "", "overall_assessment": "",
}
LIST_KEYS = ("key_risk_factors", "protective_factors", "conflicts")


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
    for key in LIST_KEYS:
        if not isinstance(out[key], list):
            out[key] = [out[key]] if out[key] else []
    try:
        out["confidence"] = float(out["confidence"])
    except (TypeError, ValueError):
        out["confidence"] = 0.0
    return out


def _for_llm(report):
    """Copy of the report without the recorded score (the answer the model is predicting)."""
    small = json.loads(json.dumps(report, default=str))
    small.pop("recorded_score", None)
    return small


def analyze_research(report):
    """Ask the LLM to write an assessment of one NIJ record from the research report."""
    prompt = f"""
You are a research analysis assistant for a university project on the NIJ Recidivism
Forecasting Challenge dataset (Georgia, USA). Records are anonymised; you only see an ID.

Below is the research report for one record. It contains:
- record.profile: the person's history from the dataset (race and gender are deliberately removed)
- ml_prediction: a machine-learning model's predicted supervision risk level (Low / Medium / High)
  and its probabilities
- dataset_context: how this person compares with everyone else in the dataset and with a peer group
- rules: risk and protective factors found by simple hand-written rules, and the level they suggest
- verification.conflicts: disagreements already found

RESEARCH REPORT:

{json.dumps(_for_llm(report), indent=2)}

Return your answer as JSON with exactly these fields:

{{
    "record_id": "the record ID",
    "risk_level": "Low, Medium or High: your overall reading",
    "confidence": 0.0,
    "key_risk_factors": [],
    "protective_factors": [],
    "conflicts": [],
    "evidence_reliability": "",
    "overall_assessment": ""
}}

RULES:

- Only use information in the report. Do not invent facts about the person.
- Never guess or mention race, gender, name or any identity.
- Explain whether the ML model and the rules agree, and why they might not.
- If the ML probabilities are close to each other, say the prediction is uncertain.
- confidence is a number from 0 to 1.
- This is a research exercise, not a real decision. Say so briefly in overall_assessment.
- Return ONLY valid JSON.
"""
    return _normalize(_extract_json(_generate(prompt)))
