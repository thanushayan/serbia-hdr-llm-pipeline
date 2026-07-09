
"""
llm_utils.py
------------
Thin wrapper around the Ollama Python client plus Task 1 summarisation logic.
    call_llm()             -> single generation call to a local model
    summarise_chapter()    -> <100-word summary of one chapter
    extract_key_results()  -> report-level bullet points
"""
import ollama

# Model roles (set once, reused everywhere)
EXTRACTOR_MODEL = "llama3.1:8b"   # summarisation / extraction
JUDGE_MODEL     = "mistral:7b"    # independent evaluation (Step 6)


def call_llm(prompt, model=EXTRACTOR_MODEL, temperature=0.2):
    """
    Send one prompt to a local Ollama model and return the text response.
    Low temperature (0.2) keeps summaries factual and reproducible.
    """
    resp = ollama.generate(
        model=model,
        prompt=prompt,
        options={"temperature": temperature},
    )
    return resp["response"].strip()


def summarise_chapter(chapter_title, chapter_text, model=EXTRACTOR_MODEL):
    """
    Produce a concise (<100 word) summary of a single chapter.
    The prompt is optimised: it fixes the role, sets a hard word limit,
    and forbids preamble so the output is clean and consistent.
    """
    # Truncate very long chapters to keep within the model context window.
    text = chapter_text[:8000]
    prompt = f"""You are an expert analyst summarising a UN Human Development Report.

Summarise the chapter titled "{chapter_title}" in FEWER THAN 100 WORDS.
Focus on the main findings, themes, and any key figures.
Write in plain, factual prose. Do NOT add a preamble, title, or bullet points.

CHAPTER TEXT:
{text}

SUMMARY (under 100 words):"""
    return call_llm(prompt, model=model)


def extract_key_results(full_text, model=EXTRACTOR_MODEL):
    """
    Produce 5-7 report-level key result bullet points for the whole report.
    Uses the executive-summary-heavy opening of the document.
    """
    text = full_text[:12000]
    prompt = f"""You are an expert analyst reading a UN Human Development Report for Serbia (2005).

From the text below, list the 5 to 7 MOST IMPORTANT key results of the whole report.
Return ONLY a bullet list, one finding per line starting with "- ".
Each bullet must be a single concise sentence. No preamble, no conclusion.

REPORT TEXT:
{text}

KEY RESULTS:"""
    return call_llm(prompt, model=model)
