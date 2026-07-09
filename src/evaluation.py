
"""
evaluation.py
-------------
Task 1 evaluation: use an INDEPENDENT judge model (mistral) to assess the
quality of summaries produced by the extractor model (llama3.1).
    evaluate_summary() -> JSON scores (1-5) + short justification
"""
import json
import ollama

JUDGE_MODEL = "mistral:7b"


def evaluate_summary(chapter_title, source_text, summary, model=JUDGE_MODEL):
    """
    Judge one summary against its source chapter.
    Returns a dict with three 1-5 scores and a justification.
    Uses a strict JSON-only prompt so the output is machine-readable.
    """
    src = source_text[:6000]   # keep within context window
    prompt = f"""You are a strict evaluator of text summaries. You did NOT write the summary.

Compare the SUMMARY against the SOURCE TEXT for the chapter "{chapter_title}".
Score each criterion from 1 (poor) to 5 (excellent):
- consistency: does the summary avoid contradicting the source?
- completeness: does it capture the main points of the source?
- factual_alignment: are all stated facts supported by the source?

Return ONLY valid JSON, no preamble, in exactly this form:
{{"consistency": <int>, "completeness": <int>, "factual_alignment": <int>, "justification": "<one sentence>"}}

SOURCE TEXT:
{src}

SUMMARY:
{summary}

JSON:"""
    resp = ollama.generate(model=model, prompt=prompt, options={"temperature": 0.0})
    raw = resp["response"].strip()

    # Robust parse: extract the first {...} block, then json.loads
    try:
        start, end = raw.find("{"), raw.rfind("}") + 1
        return json.loads(raw[start:end])
    except Exception:
        # Fallback so one bad parse never crashes the whole run
        return {"consistency": None, "completeness": None,
                "factual_alignment": None, "justification": f"PARSE_ERROR: {raw[:150]}"}
