
"""
pdf_processing.py
-----------------
Task 1 utilities for the Serbia 2005 Human Development Report pipeline.
    extract_text_from_pdf()  -> raw text, skipping image cover pages
    clean_text()             -> fix hyphenation, strip headers/footers, whitespace
    segment_into_chapters()  -> split cleaned text into labelled chapter chunks
"""
import re
import json
import pdfplumber

# Running headers/footers that repeat on nearly every page of this report.
HEADER_FOOTER_PATTERNS = [
    r"HUMAN DEVELOPMENT REPORT 2005 SERBIA",
    r"STRENGTH OF DIVERSITY",
]


def extract_text_from_pdf(pdf_path, skip_pages=(0, 1)):
    """
    Extract text from each page. Pages 0-1 are scanned image covers with no
    extractable text, so they are skipped. Returns list of (page_index, text).
    """
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            if i in skip_pages:
                continue
            pages.append((i, page.extract_text() or ""))   # None-safe
    return pages


def clean_text(text):
    """
    Clean extracted text:
      1. Remove soft hyphens (U+00AD) that split words e.g. 'expre-ssed'.
      2. Join hyphen+newline line wraps.
      3. Strip repeating headers/footers.
      4. Normalise whitespace.
    """
    text = text.replace("\u00ad", "")            # remove soft hyphens
    text = re.sub(r"-\s*\n\s*", "", text)        # join hyphen-broken wraps
    for pattern in HEADER_FOOTER_PATTERNS:
        text = re.sub(pattern, "", text)
    text = re.sub(r"[ \t]+", " ", text)          # collapse spaces
    text = re.sub(r"\n{3,}", "\n\n", text)       # collapse blank lines
    return text.strip()


# Chapter map from the report's Contents page: (label, start_marker)
CHAPTER_MARKERS = [
    ("Executive Summary",                "EXECUTIVE SUMMARY"),
    ("Introduction to Multiculturalism", "INTRODUCTION TO MULTICULTURALISM"),
    ("Part I: Conceptual Issues",        "CONCEPTUAL ISSUES RELATING TO MULTICULTURALISM"),
    ("Part II: Policy Responses",        "POLICY RESPONSES AND APPROACHES TO MULTICULTURALISM"),
    ("Part III: Concluding Remarks",     "CONCLUDING REMARKS AND RECOMMENDATIONS"),
    ("Part IV: Annex",                   "MAIN SOCIO"),
    ("References",                       "REFERENCES"),
]


def segment_into_chapters(full_text):
    """
    Split full cleaned text into chapters using CHAPTER_MARKERS.
    Slices text between consecutive marker positions.
    Returns list of {"chapter": label, "text": chunk}.
    """
    positions = []
    # start searching past the Contents/TOC region to avoid matching it
    body_start = full_text.find("EXECUTIVE SUMMARY", 2000)
    search_anchor = body_start if body_start != -1 else 0
    for label, marker in CHAPTER_MARKERS:
        idx = full_text.find(marker, search_anchor if positions else 0)
        if idx != -1:
            positions.append((idx, label))
    positions.sort()

    chapters = []
    for j, (start, label) in enumerate(positions):
        end = positions[j + 1][0] if j + 1 < len(positions) else len(full_text)
        chapters.append({"chapter": label, "text": full_text[start:end].strip()})
    return chapters


if __name__ == "__main__":
    RAW_PDF   = "/content/serbia_hdr_pipeline/data/raw/serbia2005.pdf"
    CLEAN_TXT = "/content/serbia_hdr_pipeline/data/processed/clean_text.txt"
    CHAP_JSON = "/content/serbia_hdr_pipeline/data/processed/chapters.json"

    pages = extract_text_from_pdf(RAW_PDF)
    print(f"Extracted {len(pages)} text pages.")

    full_clean = "\n\n".join(clean_text(t) for _, t in pages)
    with open(CLEAN_TXT, "w", encoding="utf-8") as f:
        f.write(full_clean)
    print(f"Cleaned text saved -> {CLEAN_TXT}  ({len(full_clean)} chars)")

    chapters = segment_into_chapters(full_clean)
    with open(CHAP_JSON, "w", encoding="utf-8") as f:
        json.dump(chapters, f, ensure_ascii=False, indent=2)

    print(f"\nSegmented into {len(chapters)} chapters:")
    for c in chapters:
        print(f"  - {c['chapter']:<35} {len(c['text']):>7} chars")
