from typing import Optional
import spacy
import re
import logging

logger = logging.getLogger(__name__)

# List of critical policy/legal keywords to boost detection quality
IMPORTANT_KEYWORDS = {"must", "shall", "required", "prohibited", "not allowed", "will", "responsibility", "mandatory"}

# Load a small spacy model for sentence boundary detection
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    logger.warning("Spacy model 'en_core_web_sm' not found. Creating a blank 'en' model with sentencizer.")
    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")


def extract_paragraph_identifier(text: str) -> Optional[str]:
    """
    Extracts a paragraph, section, or rule identifier (e.g. '3.1', '5.1', '8.1', '2.4') from text.
    """
    if not text:
        return None
    m = re.match(r'^\s*(?:paragraph|section|rule|article|clause)\s+(\d+(?:\.\d+)*[a-zA-Z]?)', text, re.IGNORECASE)
    if m:
        return m.group(1)
    m2 = re.match(r'^\s*(\d+(?:\.\d+)+)\b', text)
    if m2:
        return m2.group(1)
    return None


def is_regulatory_heading(text: str) -> bool:
    """
    Identifies if a text fragment functions as a regulatory paragraph or section heading.
    """
    return extract_paragraph_identifier(text) is not None


def is_standalone_heading(text: str) -> bool:
    """
    Checks if a sentence is a standalone regulatory heading without operative body text.
    Preserves headings like 'Paragraph 5.1 — Limit on Loan Repayment Obligations'.
    """
    pid = extract_paragraph_identifier(text)
    if not pid:
        return False
    words = text.split()
    if len(words) > 14:
        return False
    if re.search(r'[.!?]$', text.strip()):
        return False
    lower = text.lower()
    # If it contains core operative verbs, it's not merely a heading
    if any(k in lower for k in ['shall', 'must', 'cannot', 'defined as', 'constitute', 'fails to', 'exceed']):
        return False
    return True


def is_continuation_sentence(text: str) -> bool:
    """
    Checks if a sentence is a dependent continuation of the previous clause
    (e.g. begins with an anaphoric pronoun, exception, condition, or referential phrase).
    """
    if extract_paragraph_identifier(text):
        return False
    lower = text.lower().strip()
    return bool(
        re.search(r'^(?:this|these|it|such|that)\s+', lower) or
        re.search(r'^(?:however|for this purpose|in such cases|penalty,?\s*if any|the outflows|qualifying assets)\b', lower) or
        re.search(r'^(?:provided that|unless|until|except that|wherein)\b', lower)
    )


def is_useful_clause(clause: str) -> bool:
    """
    Heuristic-based filtering of meaningful policy clauses.
    Signal-boosts sentences containing critical legal/policy terms or regulatory identifiers.
    """
    words = clause.split()
    
    # 1. Reject absolute noise (< 4 words)
    if len(words) < 4:
        return False

    # 2. Never discard regulatory paragraph/section headings
    if is_regulatory_heading(clause):
        return True
        
    # 3. Smart legal boost: keep short sentences if they contain powerful keywords
    if any(keyword in clause.lower() for keyword in IMPORTANT_KEYWORDS):
        return True
    
    # 4. Reject potential non-regulatory headings/titles (short + no terminal punctuation)
    if len(words) < 10 and not re.search(r'[.!?:]$', clause.strip()):
        return False

    return True


def segment_clauses(text: str) -> list[str]:
    """
    Segments raw text into clean, structured policy clauses while avoiding duplicates,
    preserving regulatory paragraph identifiers, and ensuring complete clause continuity.
    """
    if not text:
        return []

    # Optimized spaCy pipeline execution
    with nlp.select_pipes(disable=["ner", "lemmatizer", "attribute_ruler"]):
        doc = nlp(text)
    
    raw_sents = [re.sub(r'\s+', ' ', s.text).strip().rstrip(",;:") for s in doc.sents if s.text.strip()]
    processed = []
    pending_heading = None

    for sent in raw_sents:
        if is_standalone_heading(sent):
            if pending_heading:
                processed.append(pending_heading)
            pending_heading = sent
            continue

        current_text = sent
        if pending_heading:
            sep = ": " if not re.search(r'[:\.\-]\s*$', pending_heading) else " "
            current_text = f"{pending_heading}{sep}{sent}"
            pending_heading = None

        if processed and is_continuation_sentence(current_text):
            processed[-1] = f"{processed[-1]} {current_text}"
        else:
            processed.append(current_text)

    if pending_heading:
        processed.append(pending_heading)

    clauses = []
    seen = set()

    for c in processed:
        # Layout normalization
        clean_clause = re.sub(r'[\n\t\r]+', ' ', c)
        clean_clause = re.sub(r'\s+', ' ', clean_clause).strip().rstrip(",;:")
        
        # Deduplication and Heuristic Filtering
        if clean_clause and clean_clause not in seen:
            if is_useful_clause(clean_clause):
                clauses.append(clean_clause)
                seen.add(clean_clause)
            
    logger.info(f"Segmented {len(clauses)} clauses from input text after deduplication and filtering.")
    return clauses
