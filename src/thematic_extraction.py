
"""
thematic_extraction.py
----------------------
Task 2 extraction utilities.
"""
import re
import json
import ollama

EXTRACTOR_MODEL = "llama3.1:8b"

THEME_KEYWORDS = {
    "education":  ["education", "school", "student", "teacher", "literacy", "university", "enrol"],
    "health":     ["health", "mortality", "disease", "life expectancy", "medical", "hospital", "healthcare"],
    "inequality": ["inequality", "discrimination", "marginal", "disparit", "exclusion", "poverty gap"],
    "economy":    ["economy", "economic", "income", "gdp", "gni", "wage", "gross"],
    "gender":     ["gender", "women", "woman", "female", "male", "equality between"],
    "climate":    ["climate", "environment", "emission", "pollution", "sustainab", "ecolog"],
    "employment": ["employment", "unemployment", "job", "labour", "labor", "worker", "workforce"],
}


def count_themes(full_text):
    """Count case-insensitive keyword occurrences per theme."""
    text = full_text.lower()
    counts = {}
    for theme, keywords in THEME_KEYWORDS.items():
        counts[theme] = sum(len(re.findall(re.escape(k), text)) for k in keywords)
    return counts


def extract_strengths_challenges(full_text, model=EXTRACTOR_MODEL):
    """Ask the LLM for 5-8 strengths and 5-8 challenges as strict JSON."""
    text = full_text[:12000]
    prompt = f"""You are analysing a UN Human Development Report for Serbia (2005).

From the text, identify the country's KEY STRENGTHS and KEY CHALLENGES for human development.
Give between 5 and 8 items for each. Each item must be a short phrase (max 8 words).

Return ONLY valid JSON in exactly this form, no preamble:
{{"strengths": ["...", "..."], "challenges": ["...", "..."]}}

TEXT:
{text}

JSON:"""
    resp = ollama.generate(model=model, prompt=prompt, options={"temperature": 0.2})
    raw = resp["response"].strip()
    try:
        s, e = raw.find("{"), raw.rfind("}") + 1
        return json.loads(raw[s:e])
    except Exception:
        return {"strengths": [], "challenges": [], "error": raw[:200]}


def extract_indicators(full_text, model=EXTRACTOR_MODEL):
    """Extract core numerical indicators as JSON. Missing values -> null."""
    text = full_text[:14000]
    prompt = f"""You are extracting numerical indicators from a UN Human Development Report (Serbia 2005).

Return ONLY valid JSON with these keys. If a value is NOT explicitly stated in the text,
use null. Do NOT invent or estimate numbers.

{{
  "hdi_value": null,
  "hdi_rank": null,
  "life_expectancy_years": null,
  "expected_years_schooling": null,
  "mean_years_schooling": null,
  "gni_per_capita": null,
  "population": null
}}

TEXT:
{text}

JSON:"""
    resp = ollama.generate(model=model, prompt=prompt, options={"temperature": 0.0})
    raw = resp["response"].strip()
    try:
        s, e = raw.find("{"), raw.rfind("}") + 1
        return json.loads(raw[s:e])
    except Exception:
        return {"error": raw[:200]}
