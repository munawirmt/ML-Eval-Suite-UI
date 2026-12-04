import re
from typing import Any
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

EVIDENCE_THRESHOLD = 0.25


def _split_sentences(text: str) -> list[str]:
    """Split resume text into clean, non-empty sentences."""
    parts = re.split(r"[.\n;]+", text)
    return [p.strip() for p in parts if p.strip()]


def match_resume_to_jd(resume_text: str, requirements: list[str]) -> dict[str, Any]:
    """
    Match each JD requirement against resume sentences and return grounded
    evidence sentences, match scores, and missing requirements.
    """
    clean_reqs = [r.strip() for r in requirements if r and r.strip()]
    if not clean_reqs:
        return {
            "status": "INVALID",
            "match_rate": 0.0,
            "matched_count": 0,
            "missing_count": 0,
            "results": [],
        }

    sentences = _split_sentences(resume_text or "")
    if not sentences:
        return {
            "status": "INVALID",
            "match_rate": 0.0,
            "matched_count": 0,
            "missing_count": len(clean_reqs),
            "results": [
                {
                    "requirement": req,
                    "status": "MISSING_EVIDENCE",
                    "confidence": 0.0,
                    "evidence_sentence": None,
                }
                for req in clean_reqs
            ],
        }

    vectorizer = TfidfVectorizer(stop_words="english")
    sentence_vectors = vectorizer.fit_transform(sentences)
    req_vectors = vectorizer.transform(clean_reqs)
    sim_matrix = cosine_similarity(req_vectors, sentence_vectors)

    results: list[dict[str, Any]] = []
    matched_count = 0

    for idx, req in enumerate(clean_reqs):
        row_scores = sim_matrix[idx]
        best_sent_idx = int(row_scores.argmax())
        best_score = round(float(row_scores[best_sent_idx]), 2)

        if best_score >= EVIDENCE_THRESHOLD:
            matched_count += 1
            results.append(
                {
                    "requirement": req,
                    "status": "MATCHED",
                    "confidence": best_score,
                    "evidence_sentence": sentences[best_sent_idx],
                }
            )
        else:
            results.append(
                {
                    "requirement": req,
                    "status": "MISSING_EVIDENCE",
                    "confidence": best_score,
                    "evidence_sentence": None,
                }
            )

    missing_count = len(clean_reqs) - matched_count
    match_rate = round(matched_count / len(clean_reqs), 2)

    return {
        "status": "COMPLETED",
        "match_rate": match_rate,
        "matched_count": matched_count,
        "missing_count": missing_count,
        "results": results,
    }