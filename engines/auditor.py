import re
from typing import Any
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SIMILARITY_THRESHOLD = 0.35


def _extract_numbers(text: str) -> set[str]:
    """Extract numeric tokens (e.g., 29, 50, 14, 2:00) from text."""
    return set(re.findall(r"\b\d+(?::\d+)?(?:\.\d+)?\b", text))


def audit_response(context: str, response: str) -> dict[str, Any]:
    """
    Verify whether an AI-generated response is grounded in the given context.
    Checks for empty inputs, numeric hallucinations, and semantic/lexical overlap.
    """
    if not context or not context.strip() or not response or not response.strip():
        return {
            "status": "INVALID",
            "trust_score": 0.0,
            "reason": "Context and response must both be non-empty.",
            "ungrounded_numbers": [],
        }

    # 1. Numeric Fact-Check: Every number in the response must exist in the context
    context_numbers = _extract_numbers(context)
    response_numbers = _extract_numbers(response)
    ungrounded_numbers = sorted(response_numbers - context_numbers)

    if ungrounded_numbers:
        return {
            "status": "FLAGGED",
            "trust_score": 0.10,
            "reason": f"Response contains numbers not found in context: {ungrounded_numbers}",
            "ungrounded_numbers": ungrounded_numbers,
        }

    # 2. TF-IDF Cosine Similarity Check
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform([context.strip(), response.strip()])
    similarity = float(cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0])
    trust_score = round(min(1.0, similarity), 2)

    if trust_score < SIMILARITY_THRESHOLD:
        return {
            "status": "FLAGGED",
            "trust_score": trust_score,
            "reason": "Low alignment between response and provided context.",
            "ungrounded_numbers": [],
        }

    return {
        "status": "GROUNDED",
        "trust_score": trust_score,
        "reason": "Response aligns with the provided context.",
        "ungrounded_numbers": [],
    }